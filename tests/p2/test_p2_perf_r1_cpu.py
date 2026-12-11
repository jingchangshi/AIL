"""CPU-only verification tests for PERF-R1: unified forward_layers_resident and CID lifecycle convergence."""

from __future__ import annotations

import ast
from pathlib import Path
import re

import pytest
import torch

from ail.backends.pypto.backend import PyPTOBackend
from ail.backends.pypto.decoder_layer import (
    LayerExecutionEvent,
    PyPTODecoderLayerRunner,
    PyPTOGdnCompositeExecutor,
    PyPTOGdnSharedExecutor,
    alloc_decoder_layer_weights,
)
from ail.backends.pypto.p2_contracts import (
    DEFAULT_P2_BASELINE_CHUNK_TOKENS,
    MAX_REGISTERED_CALLABLE_IDS,
    TARGET_P2_PERF_CALLABLE_BUDGET,
    build_default_p2_callable_ledger,
    build_p2_baseline_callable_ledger,
    build_p2_perf_callable_ledger,
)
from ail.backends.pypto.qwen3_8_runner import PyPTOQwen38Runner
from ail.contracts.backend import BackendTarget, BufferHandle, BufferSpec, ExecutionResult
from ail.contracts.errors import BackendError, CompilationError, UnsupportedShapeError
from ail.models.qwen3_8_gdn.full_weights import make_synthetic_model_weights
from tests.p2.test_qwen3_8_full_a5 import (
    _make_a5_test_cfg,
    _make_cpu_full_contract_backend,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _RecordingObserver:
    def __init__(self) -> None:
        self.events: list[LayerExecutionEvent] = []
        self.layer_outputs: list[tuple[int, BufferHandle]] = []

    def on_layer_event(self, event: LayerExecutionEvent) -> None:
        self.events.append(event)

    def on_layer_output(self, layer_idx: int, out_buf: BufferHandle) -> None:
        self.layer_outputs.append((layer_idx, out_buf))


def _attach_cid_cache_worker(backend: PyPTOBackend) -> dict[int, int]:
    """Attach a ChipWorker-compatible `_cid_cache` to the fake CPU worker."""
    worker = backend._worker
    cid_cache: dict[int, int] = {}
    worker._cid_cache = cid_cache
    orig_register = worker.register

    def _register_with_cid(compiled: object) -> object:
        chip_key = id(getattr(compiled, "chip_callable", compiled))
        if chip_key not in cid_cache:
            cid_cache[chip_key] = len(cid_cache)
        return orig_register(compiled)

    worker.register = _register_with_cid
    return cid_cache


@pytest.mark.cpu
def test_r1_forward_layers_resident_contract_observer_and_guards(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _make_a5_test_cfg(layers=4)
    model_w = make_synthetic_model_weights(cfg, seed=20261220)
    backend = _make_cpu_full_contract_backend(monkeypatch, tmp_path / "bk_r1")
    runner = PyPTODecoderLayerRunner(
        backend,
        cfg,
        prefill_chunk_tokens=64,
        max_seq=160,
        use_layer_composite=False,
        use_attn_composite=False,
        use_mlp_composite=False,
    )
    try:
        runner.prepare(prefill=True, decode=True, max_seq=160)
        res_layers = tuple(alloc_decoder_layer_weights(backend, lw, cfg) for lw in model_w.layers)
        state = runner.alloc_model_state(cfg.layer_types, max_seq=160)
        x_chunk = backend.alloc_buffer(BufferSpec((64, cfg.hidden_size), "bf16", "io", zero_init=True))
        out_chunk = backend.alloc_buffer(BufferSpec((64, cfg.hidden_size), "bf16", "io", zero_init=True))
        x_dec = backend.alloc_buffer(BufferSpec((1, cfg.hidden_size), "bf16", "io", zero_init=True))
        try:
            # 1. Prefill chunk via forward_layers_resident with observer + capture_layer_outputs=True
            obs = _RecordingObserver()
            pre_h2d = int(backend.stats()["h2d_bytes"])
            pre_d2h = int(backend.stats()["d2h_bytes"])
            out_buf, captured, res = runner.forward_layers_resident(
                x_chunk,
                res_layers,
                state,
                valid_tokens=64,
                physical_capacity=64,
                out_buf=out_chunk,
                capture_layer_outputs=True,
                observer=obs,
                fuse_mlp_residual=False,
            )
            assert isinstance(res, ExecutionResult)
            assert out_buf is out_chunk
            assert state.seq_pos == 64
            assert res.metadata["inter_layer_h2d_bytes"] == 0
            assert res.metadata["inter_layer_d2h_bytes"] == 0
            assert res.copy_bytes_h2d == 0
            assert int(backend.stats()["h2d_bytes"]) == pre_h2d
            # Only the 4 diagnostic capture_layer_outputs copy_d2h calls should occur.
            assert captured is not None and len(captured) == 4
            for i in range(4):
                assert tuple(captured[i].shape) == (64, cfg.hidden_size)
            assert int(backend.stats()["d2h_bytes"]) - pre_d2h == 4 * 64 * cfg.hidden_size * 2

            # 4 layers * 6 stages (norm1, mixer, res1, norm2, ffn, res2) = 24 events
            assert len(obs.events) == 24
            assert [e.stage for e in obs.events[:6]] == ["norm1", "mixer", "res1", "norm2", "ffn", "res2"]
            assert [e.layer_type for e in obs.events[::6]] == list(cfg.layer_types)
            assert [idx for idx, _ in obs.layer_outputs] == [0, 1, 2, 3]
            assert all(buf is out_chunk for _, buf in obs.layer_outputs)

            # 2. Decode step with out_buf=None & capture_layer_outputs=False -> zero H2D/D2H
            obs_dec = _RecordingObserver()
            pre_d2h_dec = int(backend.stats()["d2h_bytes"])
            dec_out, dec_cap, dec_res = runner.forward_layers_resident(
                x_dec,
                res_layers,
                state,
                valid_tokens=1,
                physical_capacity=1,
                out_buf=None,
                capture_layer_outputs=False,
                observer=obs_dec,
            )
            assert dec_cap is None
            assert dec_out is not x_dec
            assert tuple(dec_out.shape) == (1, cfg.hidden_size)
            assert state.seq_pos == 65
            assert dec_res.copy_bytes_h2d == 0
            assert dec_res.copy_bytes_d2h == 0
            assert dec_res.metadata["inter_layer_h2d_bytes"] == 0
            assert dec_res.metadata["inter_layer_d2h_bytes"] == 0
            assert int(backend.stats()["d2h_bytes"]) == pre_d2h_dec
            # 3 GDN * 9 launches + 1 Attn * 14 launches = 41 launches (composite GDN 1-launch)
            assert dec_res.metadata["host_launch_count"] == 3 * 9 + 14

            # 3. PERF-R3 integrated: valid_tokens < physical_capacity succeeds on capacity=64,
            # while valid_tokens > physical_capacity is rejected cleanly without poisoning state.
            tail_out, tail_cap, tail_res = runner.forward_layers_resident(
                x_chunk,
                res_layers,
                state,
                valid_tokens=17,
                physical_capacity=64,
                out_buf=out_chunk,
                capture_layer_outputs=True,
            )
            assert tail_out is out_chunk
            assert state.seq_pos == 82
            assert tail_res.metadata["tail_decode_steps"] == 0
            assert tail_res.metadata["inter_layer_h2d_bytes"] == 0
            assert tail_res.metadata["inter_layer_d2h_bytes"] == 0
            assert tail_cap is not None and len(tail_cap) == 4
            assert all(tuple(t.shape) == (17, cfg.hidden_size) for t in tail_cap.values())

            with pytest.raises(UnsupportedShapeError, match="exceeds physical_capacity"):
                runner.forward_layers_resident(
                    x_chunk,
                    res_layers,
                    state,
                    valid_tokens=65,
                    physical_capacity=64,
                )
            assert state.is_valid is True
            assert state.seq_pos == 82

            # 4. Run another 64-token chunk (82 -> 146), then capacity overflow (146 + 64 > 160)
            # marks state invalid BEFORE executing any layer
            runner.forward_layers_resident(
                x_chunk,
                res_layers,
                state,
                valid_tokens=64,
                physical_capacity=64,
            )
            assert state.seq_pos == 146
            runs_before = backend.run_count
            with pytest.raises(UnsupportedShapeError, match="capacity overflow"):
                runner.forward_layers_resident(
                    x_chunk,
                    res_layers,
                    state,
                    valid_tokens=64,
                    physical_capacity=64,
                )
            assert backend.run_count == runs_before
            assert state.is_valid is False
            assert state.seq_pos == 146

            # 5. Execution error mid-stack marks state invalid and leaves seq_pos unadvanced
            runner.reset_model_state(state)
            assert state.is_valid is True and state.seq_pos == 0

            def _boom_run(*_args: object, **_kwargs: object) -> object:
                raise RuntimeError("injected device run failure")

            monkeypatch.setattr(backend._worker, "run", _boom_run)
            with pytest.raises(BackendError, match="injected device run failure"):
                runner.forward_layers_resident(
                    x_dec,
                    res_layers,
                    state,
                    valid_tokens=1,
                    physical_capacity=1,
                )
            assert state.is_valid is False
            assert state.seq_pos == 0
        finally:
            if not bool(backend.stats()["poisoned"]):
                for buf in (x_chunk, out_chunk, x_dec):
                    if buf.is_valid:
                        backend.free_buffer(buf)
                runner.free_model_state(state)
                for lw in res_layers:
                    for h in lw.all_handles():
                        if h.is_valid:
                            backend.free_buffer(h)
    finally:
        runner.close()
        backend.close()


@pytest.mark.cpu
def test_r1_qwen38_64l_decode_step_executes_exact_947_launches_via_unified_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg64 = _make_a5_test_cfg(layers=64)
    model_w = make_synthetic_model_weights(cfg64, seed=20261221)
    backend = _make_cpu_full_contract_backend(monkeypatch, tmp_path / "bk_947")
    cid_cache = _attach_cid_cache_worker(backend)
    runner = PyPTOQwen38Runner(backend, cfg64, max_seq=160)
    try:
        runner.prepare()
        runner.load_weights(model_w)
        runner.prefill([1, 2, 3, 4])

        runs_before = backend.run_count
        logits = runner.decode_step(5)
        runs_after = backend.run_count

        assert isinstance(logits, torch.Tensor)
        assert tuple(logits.shape) == (1, cfg64.vocab_size)
        assert runs_after - runs_before == 67
        assert runner.last_execution_result is not None
        assert runner.last_execution_result.metadata["host_launch_count"] == 67
        assert runner.last_execution_result.metadata["inter_layer_h2d_bytes"] == 0
        assert runner.last_execution_result.metadata["inter_layer_d2h_bytes"] == 0

        summary = runner.profile_summary()
        assert summary["last_decode_host_launches"] == 67
        assert summary["component_launch_counts"] == {
            "gdn_48_layers": 48,
            "full_attention_16_layers": 16,
            "ffn_64_layers": 0,
            "norm_residual_129n_128r": 1,
            "lm_head_embed": 2,
        }
        assert summary["active_registered_handles"] == 10
        assert summary["worker_occupied_cids"] == len(cid_cache) == 10
        assert summary["remaining_cid_headroom"] == MAX_REGISTERED_CALLABLE_IDS - 10
        assert summary["callable_resource_status"] == {
            "active_registered_handles": 10,
            "worker_occupied_cids": 10,
            "max_registered_callable_ids": 64,
            "remaining_cid_headroom": 54,
        }
    finally:
        runner.close()
        backend.close()


@pytest.mark.cpu
def test_r1_backend_cid_observability_and_close_prepare_zero_extra_cids(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _make_a5_test_cfg(layers=4)
    model_w = make_synthetic_model_weights(cfg, seed=20261222)

    # 1. Mock worker WITHOUT `_cid_cache` -> `worker_occupied_cids` & `remaining_cid_headroom` are None
    backend_no_cid = _make_cpu_full_contract_backend(monkeypatch, tmp_path / "bk_nocid")
    try:
        st_no = backend_no_cid.callable_resource_status()
        assert st_no == {
            "active_registered_handles": 0,
            "worker_occupied_cids": None,
            "max_registered_callable_ids": 64,
            "remaining_cid_headroom": None,
        }
        stats_no = backend_no_cid.stats()
        assert stats_no["active_registered_handles"] == 0
        assert stats_no["worker_occupied_cids"] is None
    finally:
        backend_no_cid.close()

    # 2. Worker WITH `_cid_cache` -> repeated runner.close() + new_runner.prepare() consumes 0 extra CIDs
    backend = _make_cpu_full_contract_backend(monkeypatch, tmp_path / "bk_cid")
    cid_cache = _attach_cid_cache_worker(backend)
    compile_calls = 0
    orig_compile = backend.compile

    def _counting_compile(*args: object, **kwargs: object) -> object:
        nonlocal compile_calls
        compile_calls += 1
        return orig_compile(*args, **kwargs)

    monkeypatch.setattr(backend, "compile", _counting_compile)
    try:
        runner1 = PyPTOQwen38Runner(backend, cfg, max_seq=160, owns_backend=False)
        runner1.prepare()
        cids_initial = len(cid_cache)
        compile_initial = compile_calls
        assert cids_initial == 10
        assert backend.callable_resource_status() == {
            "active_registered_handles": 10,
            "worker_occupied_cids": 10,
            "max_registered_callable_ids": 64,
            "remaining_cid_headroom": 54,
        }
        assert backend.get_registered_handle(
            f"p2_embed_tokens_v{cfg.vocab_size}_h{cfg.hidden_size}"
        ) is not None

        runner1.close()
        # Composite layer close unregisters its 5 handles, while worker CIDs remain 10.
        st_after_close = backend.callable_resource_status()
        assert st_after_close["active_registered_handles"] == 5
        assert st_after_close["worker_occupied_cids"] == 10

        # Repeated close/prepare cycles with owns_backend=False consume 0 extra CIDs and 0 recompiles!
        for _ in range(3):
            r_next = PyPTOQwen38Runner(backend, cfg, max_seq=160, owns_backend=False)
            r_next.prepare()
            assert len(cid_cache) == cids_initial
            assert compile_calls == compile_initial
            assert backend.callable_resource_status()["active_registered_handles"] == 10
            r_next.load_weights(model_w)
            out = r_next.prefill([1, 2, 3])
            assert tuple(out.shape) == (1, cfg.vocab_size)
            r_next.close()

        # Simulate high worker CID occupancy (62/64) even with lower active handles:
        # existing max_seq=160 still prepares (0 new CIDs), whereas new max_seq=320 is blocked!
        for k in range(1000, 1000 + (62 - len(cid_cache))):
            cid_cache[k] = len(cid_cache)
        assert backend.callable_resource_status()["worker_occupied_cids"] == 62

        r_reuse = PyPTOQwen38Runner(backend, cfg, max_seq=160, owns_backend=False)
        r_reuse.prepare()
        assert len(cid_cache) == 62
        r_reuse.close()

        r_overflow = PyPTOQwen38Runner(backend, cfg, max_seq=320, owns_backend=False)
        with pytest.raises(CompilationError, match="Worker CID budget exceeded"):
            r_overflow.prepare()
        r_overflow.close()
    finally:
        backend.close()


@pytest.mark.cpu
def test_r1_p2_contracts_ledgers_and_code_hygiene() -> None:
    p20_ledger = build_default_p2_callable_ledger()
    assert p20_ledger.total_callables == 23
    assert p20_ledger.prefill_chunk_tokens == 128

    baseline_ledger = build_p2_baseline_callable_ledger()
    assert baseline_ledger.prefill_chunk_tokens == DEFAULT_P2_BASELINE_CHUNK_TOKENS == 64
    assert baseline_ledger.total_callables == 31
    assert baseline_ledger.total_callables < MAX_REGISTERED_CALLABLE_IDS

    perf_ledger = build_p2_perf_callable_ledger()
    assert perf_ledger.total_callables <= TARGET_P2_PERF_CALLABLE_BUDGET == 16
    assert perf_ledger.total_callables < MAX_REGISTERED_CALLABLE_IDS

    # AST & path hygiene checks across modified files
    personal_home_re = re.compile(r"/" + r"home/[A-Za-z0-9._-]+")
    type_ignore_tok = "type:" + " ignore"
    for rel in (
        "ail/contracts/backend.py",
        "ail/backends/pypto/backend.py",
        "ail/backends/pypto/decoder_layer.py",
        "ail/backends/pypto/p2_contracts.py",
        "ail/backends/pypto/qwen3_8_runner.py",
        "tests/p2/test_p2_perf_r1_cpu.py",
    ):
        path = REPO_ROOT / rel
        src = path.read_text(encoding="utf-8")
        assert type_ignore_tok not in src, f"Found {type_ignore_tok} in {rel}"
        assert not personal_home_re.search(src), f"Found personal home path in {rel}"
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if rel != "ail/backends/pypto/backend.py" and rel != "ail/contracts/backend.py":
                if isinstance(node, ast.ImportFrom) and node.module == "typing":
                    imported = {a.name for a in node.names}
                    assert "Any" not in imported, f"Found typing.Any in {rel}"
                    assert "cast" not in imported, f"Found typing.cast in {rel}"
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "cast", f"Found cast() call in {rel}"


@pytest.mark.cpu
def test_r4_step3_decoder_layer_composite_gdn_default_and_1launch_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg4 = _make_a5_test_cfg(layers=4)
    model4 = make_synthetic_model_weights(cfg4, seed=20261240)
    bk_comp = _make_cpu_full_contract_backend(monkeypatch, tmp_path / "bk_comp")
    dr_comp = PyPTODecoderLayerRunner(
        bk_comp,
        cfg4,
        prefill_chunk_tokens=64,
        max_seq=160,
        use_layer_composite=False,
        use_attn_composite=False,
        use_mlp_composite=False,
    )
    try:
        assert dr_comp.use_gdn_composite is True
        assert dr_comp.gdn_decode_variant == "auto_jit"
        assert isinstance(dr_comp.gdn_executor, PyPTOGdnCompositeExecutor)
        dr_comp.prepare(prefill=True, decode=True, max_seq=160)
        assert dr_comp.registered_program_count() == 20
        assert dr_comp.registered_program_count() < MAX_REGISTERED_CALLABLE_IDS

        layers4 = tuple(alloc_decoder_layer_weights(bk_comp, lw, cfg4) for lw in model4.layers)
        st = dr_comp.alloc_model_state(cfg4.layer_types, max_seq=160)
        x64 = bk_comp.alloc_buffer(BufferSpec((64, cfg4.hidden_size), "bf16", "io", zero_init=True))
        x1 = bk_comp.alloc_buffer(BufferSpec((1, cfg4.hidden_size), "bf16", "io", zero_init=True))
        try:
            obs_pre = _RecordingObserver()
            dr_comp.forward_layers_resident(
                x64,
                layers4,
                st,
                valid_tokens=17,
                physical_capacity=64,
                observer=obs_pre,
                fuse_mlp_residual=False,
            )
            gdn_pre_mixers = [
                e for e in obs_pre.events if e.layer_type == "linear_attention" and e.stage == "mixer"
            ]
            assert len(gdn_pre_mixers) == 3
            assert all(e.launch_count == 1 for e in gdn_pre_mixers)

            obs_dec = _RecordingObserver()
            dr_comp.forward_layers_resident(
                x1,
                layers4,
                st,
                valid_tokens=1,
                physical_capacity=1,
                observer=obs_dec,
                fuse_mlp_residual=False,
            )
            gdn_dec_mixers = [
                e for e in obs_dec.events if e.layer_type == "linear_attention" and e.stage == "mixer"
            ]
            assert len(gdn_dec_mixers) == 3
            assert all(e.launch_count == 1 for e in gdn_dec_mixers)
        finally:
            dr_comp.free_model_state(st)
            for b in (x64, x1):
                if b.is_valid:
                    bk_comp.free_buffer(b)
            for lw in layers4:
                for h in lw.all_handles():
                    if h.is_valid:
                        bk_comp.free_buffer(h)
    finally:
        dr_comp.close()
        bk_comp.close()

    # Legacy opt-out flag preserves PyPTOGdnSharedExecutor & 947-launch 64L behavior.
    cfg64 = _make_a5_test_cfg(layers=64)
    model64 = make_synthetic_model_weights(cfg64, seed=20261241)
    bk_leg = _make_cpu_full_contract_backend(monkeypatch, tmp_path / "bk_leg")
    q_leg = PyPTOQwen38Runner(
        bk_leg,
        cfg64,
        max_seq=160,
        use_gdn_composite=False,
        use_layer_composite=False,
        use_attn_composite=False,
        use_mlp_composite=False,
    )
    try:
        assert isinstance(q_leg._decoder_runner.gdn_executor, PyPTOGdnSharedExecutor)
        q_leg.prepare()
        assert q_leg.registered_callable_count() == 32
        q_leg.load_weights(model64)
        q_leg.prefill([1, 2, 3, 4])
        r0 = bk_leg.run_count
        q_leg.decode_step(5)
        assert bk_leg.run_count - r0 == 947
    finally:
        q_leg.close()
        bk_leg.close()


@pytest.mark.cpu
def test_r4_step4_layer_composite_and_multi_runtime_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg4 = _make_a5_test_cfg(layers=4)
    model4 = make_synthetic_model_weights(cfg4, seed=20261242)
    for rt in ("tensormap_and_ringbuffer", "percounter", "host_build_graph"):
        bk = _make_cpu_full_contract_backend(monkeypatch, tmp_path / f"bk_{rt}")
        monkeypatch.setattr(bk, "_runtime_name", rt)
        monkeypatch.setattr(
            bk,
            "_target",
            BackendTarget(
                bk._target.backend_type, bk._target.execution_mode, rt, bk._target.device_id
            ),
        )
        q = PyPTOQwen38Runner(bk, cfg4, max_seq=160)
        try:
            assert q.DEFAULT_PRODUCTION_RUNTIME == "percounter"
            assert q._runtime == rt
            dr = q._decoder_runner
            assert dr.use_layer_composite is True
            assert dr.use_attn_composite is True
            assert dr.use_mlp_composite is True
            assert dr.use_gdn_composite is True
            q.prepare()
            expected_cids = (
                11
                if q.use_llla_block_decode
                else (10 if rt == "tensormap_and_ringbuffer" else 9)
            )
            expected_dr_cids = 7 if rt == "tensormap_and_ringbuffer" else 6
            assert q.registered_callable_count() == expected_cids
            assert q.registered_callable_count() <= TARGET_P2_PERF_CALLABLE_BUDGET
            assert dr.registered_program_count() == expected_dr_cids

            q.load_weights(model4)
            logits_pre = q.prefill([i % cfg4.vocab_size for i in range(17)])
            assert tuple(logits_pre.shape) == (1, cfg4.vocab_size)
            assert q.last_execution_result is not None
            assert q.last_execution_result.metadata["tail_decode_steps"] == 0
            assert q.last_execution_result.metadata["inter_layer_h2d_bytes"] == 0
            assert q.last_execution_result.metadata["inter_layer_d2h_bytes"] == 0
            expected_pre_launches = (1 + 3 * 2 + 1) + 2 if rt == "tensormap_and_ringbuffer" else (1 + 3 + 1) + 2
            assert q.last_execution_result.metadata["host_launch_count"] == expected_pre_launches

            expected_dec_launches = 3 if q.use_llla_block_decode else 7
            r0 = bk.run_count
            logits_dec = q.decode_step(7)
            assert tuple(logits_dec.shape) == (1, cfg4.vocab_size)
            assert bk.run_count - r0 == expected_dec_launches
            assert q.last_execution_result.metadata["host_launch_count"] == expected_dec_launches
            assert q.last_execution_result.metadata["inter_layer_h2d_bytes"] == 0
            assert q.last_execution_result.metadata["inter_layer_d2h_bytes"] == 0

            # Verify multi-max_seq state allocation + execution (+2 Attn CIDs, +1 LLLA decode block if enabled)
            st_192 = q.alloc_state(max_seq=192)
            try:
                out_192 = q.prefill([1, 2, 3], state=st_192)
                assert tuple(out_192.shape) == (1, cfg4.vocab_size)
                assert q.registered_callable_count() == expected_cids + 1
                dec_192 = q.decode_step(4, state=st_192)
                assert tuple(dec_192.shape) == (1, cfg4.vocab_size)
                expected_dec_192_cids = expected_cids + (3 if q.use_llla_block_decode else 2)
                assert q.registered_callable_count() == expected_dec_192_cids
            finally:
                q.free_state(st_192)
        finally:
            q.close()
            bk.close()
