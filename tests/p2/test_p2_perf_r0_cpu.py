"""CPU-only verification tests for PERF-R0: path utils, [STRACE] trace, runner decomposition, and held-out determinism."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import re

import pytest
import torch

from ail.backends.pypto.backend import PyPTOBackend
from ail.backends.pypto.qwen3_8_runner import PyPTOQwen38Runner
from ail.backends.pypto.strace import (
    StraceAggregate,
    StraceSession,
    parse_strace_invocations,
    parse_strace_spans,
)
from ail.contracts.backend import BackendTarget, ProfileTrace
from ail.models.qwen3_8_gdn.full_weights import make_synthetic_model_weights
from experiments.p2_perf.heldout_sequences import (
    FROZEN_HELDOUT_SEQUENCES,
    PERF_SEQ_CODE_BIT,
    PERF_SEQ_EN_ARCH,
    PERF_SEQ_ID_134,
    PERF_SEQ_ZH_SCHED,
    stream_cpu_golden_for_sequences,
    verify_heldout_checksums,
)
from runners.config import load_runtime_config
from tests.p1._path_utils import (
    resolve_deps_dir,
    resolve_pypto_lib_gdn_dir,
    resolve_real_layer0_paths,
    resolve_weights_dir,
)
from tests.p2.test_qwen3_8_full_a5 import (
    _build_synthetic_pt_model_dir,
    _make_a5_test_cfg,
    _make_cpu_full_contract_backend,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.cpu
def test_r0_path_utils_and_config_weights_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_ws = tmp_path / "ws"
    fake_wt = fake_ws / ".ail_worktrees" / "r0"
    (fake_wt / "configs").mkdir(parents=True)
    (fake_wt / "configs" / "p0_default.toml").write_text(
        (REPO_ROOT / "configs" / "p0_default.toml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (fake_ws / ".ail_deps" / "pypto-lib" / "models" / "qwen3_8_27b").mkdir(parents=True)
    (fake_ws / ".ail_weights" / "qwen3_8_27b").mkdir(parents=True)
    (fake_ws / ".ail_weights" / "qwen3_8_27b" / "linear_attn_layer0.pt").write_bytes(b"pt")

    for var in ("AIL_DEPS_DIR", "AIL_GDN_WEIGHTS_DIR", "AIL_FULL_WEIGHTS_DIR", "AIL_P2_WEIGHTS_DIR", "AIL_WEIGHTS_DIR"):
        monkeypatch.delenv(var, raising=False)

    assert resolve_deps_dir(fake_wt) == fake_ws / ".ail_deps"
    assert resolve_pypto_lib_gdn_dir(fake_wt) == fake_ws / ".ail_deps" / "pypto-lib" / "models" / "qwen3_8_27b"
    assert resolve_weights_dir(fake_wt) == fake_ws / ".ail_weights" / "qwen3_8_27b"
    pt_path, manifest_path = resolve_real_layer0_paths(fake_wt)
    assert pt_path == fake_ws / ".ail_weights" / "qwen3_8_27b" / "linear_attn_layer0.pt"
    assert manifest_path == fake_ws / ".ail_weights" / "qwen3_8_27b" / "linear_attn_layer0.manifest.json"

    cfg = load_runtime_config(repo_root=REPO_ROOT, environ={"AIL_WEIGHTS_DIR": str(fake_ws / ".ail_weights")})
    assert cfg.weights_dir == fake_ws / ".ail_weights"
    assert cfg.to_sanitized_dict()["weights_dir_configured"] is True


@pytest.mark.cpu
def test_r0_strace_parser_tmr_and_hbg_spans() -> None:
    tmr_log = "\n".join([
        "[STRACE] v=1 pid=101 tid=1 inv=1 hid=abcd depth=0 name=chip.run ts=1000000 dur=500000",
        "[STRACE] v=1 pid=101 tid=1 inv=1 hid=abcd depth=1 name=chip.run.bind ts=1010000 dur=50000",
        "[STRACE] v=1 pid=101 tid=1 inv=1 hid=abcd depth=1 name=chip.run.stage_inputs ts=1060000 dur=40000",
        "[STRACE] v=1 pid=101 tid=1 inv=1 hid=abcd depth=1 name=chip.run.prepare_execution ts=1100000 dur=60000",
        "[STRACE] v=1 pid=101 tid=1 inv=1 hid=abcd depth=1 name=chip.run.runner_run ts=1160000 dur=300000",
        "[STRACE] v=1 pid=101 tid=1 inv=1 hid=abcd depth=2 name=chip.run.runner_run.device_wall ts=1170000 dur=250000",
        "[STRACE] v=1 pid=101 tid=1 inv=1 hid=abcd depth=3 name=chip.run.runner_run.device_wall.orch ts=1180000 dur=120000 clk=dev",
        "[STRACE] v=1 pid=101 tid=1 inv=1 hid=abcd depth=3 name=chip.run.runner_run.device_wall.sched ts=1200000 dur=180000 clk=dev",
        "[STRACE] v=1 pid=101 tid=1 inv=1 hid=abcd depth=1 name=chip.run.validate ts=1460000 dur=20000",
    ])
    spans = parse_strace_spans(tmr_log)
    assert len(spans) == 9
    invs = parse_strace_invocations(tmr_log)
    assert len(invs) == 1
    inv = invs[0]
    assert inv.host_wall_us == pytest.approx(500.0)
    assert inv.bind_us == pytest.approx(50.0)
    assert inv.stage_inputs_us == pytest.approx(40.0)
    assert inv.prepare_execution_us == pytest.approx(60.0)
    assert inv.runner_run_us == pytest.approx(300.0)
    assert inv.device_wall_us == pytest.approx(250.0)
    assert inv.orch_us == pytest.approx(120.0)
    assert inv.sched_us == pytest.approx(180.0)
    # Effective union of [1180000..1300000] and [1200000..1380000] = 200000 ns = 200 us
    assert inv.effective_us == pytest.approx(200.0)
    assert inv.device_init_teardown_us == pytest.approx(50.0)
    assert inv.dispatch_overhead_us == pytest.approx(250.0)
    assert inv.sync_wait_us == pytest.approx(50.0)
    assert inv.aicore_wall_us is None
    assert inv.task_count is None
    assert inv.kernel_count is None

    hbg_log = "\n".join([
        "[STRACE] v=1 pid=202 tid=1 inv=7 hid=ef01 depth=0 name=chip.run ts=2000000 dur=180000 tasks=4",
        "[STRACE] v=1 pid=202 tid=1 inv=7 hid=ef01 depth=1 name=chip.run.runner_run ts=2020000 dur=140000",
        "[STRACE] v=1 pid=202 tid=1 inv=7 hid=ef01 depth=2 name=chip.run.runner_run.device_wall ts=2030000 dur=120000",
        "[STRACE] v=1 pid=202 tid=1 inv=7 hid=ef01 depth=3 name=chip.run.runner_run.aicore_wall ts=2040000 dur=90000",
    ])
    hbg_inv = parse_strace_invocations(hbg_log)[0]
    assert hbg_inv.device_wall_us == pytest.approx(120.0)
    assert hbg_inv.aicore_wall_us == pytest.approx(90.0)
    assert hbg_inv.device_init_teardown_us == pytest.approx(30.0)
    assert hbg_inv.orch_us is None
    assert hbg_inv.sched_us is None
    assert hbg_inv.task_count == 4
    assert hbg_inv.kernel_count is None


@pytest.mark.cpu
def test_r0_backend_opt_in_strace_and_runner_decomposition(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg64 = _make_a5_test_cfg(layers=4)
    model_w = make_synthetic_model_weights(cfg64, seed=20261215)
    backend = _make_cpu_full_contract_backend(monkeypatch, tmp_path / "bk_strace")

    inv_counter = 0
    orig_worker_run = backend._worker.run

    def strace_emitting_run(compiled_program: object, *args: object) -> object:
        nonlocal inv_counter
        res = orig_worker_run(compiled_program, *args)
        if backend.strace_active:
            inv_counter += 1
            base_ts = inv_counter * 1_000_000
            lines = (
                f"[STRACE] v=1 pid=99 tid=1 inv={inv_counter} hid=cafe depth=0 name=chip.run ts={base_ts} dur=4000\n"
                f"[STRACE] v=1 pid=99 tid=1 inv={inv_counter} hid=cafe depth=1 name=chip.run.bind ts={base_ts + 100} dur=500\n"
                f"[STRACE] v=1 pid=99 tid=1 inv={inv_counter} hid=cafe depth=1 name=chip.run.stage_inputs ts={base_ts + 600} dur=300\n"
                f"[STRACE] v=1 pid=99 tid=1 inv={inv_counter} hid=cafe depth=1 name=chip.run.prepare_execution ts={base_ts + 900} dur=400\n"
                f"[STRACE] v=1 pid=99 tid=1 inv={inv_counter} hid=cafe depth=1 name=chip.run.runner_run ts={base_ts + 1400} dur=2400\n"
                f"[STRACE] v=1 pid=99 tid=1 inv={inv_counter} hid=cafe depth=2 name=chip.run.runner_run.device_wall ts={base_ts + 1500} dur=1800\n"
                f"[STRACE] v=1 pid=99 tid=1 inv={inv_counter} hid=cafe depth=3 name=chip.run.runner_run.device_wall.orch ts={base_ts + 1600} dur=1000 clk=dev\n"
                f"[STRACE] v=1 pid=99 tid=1 inv={inv_counter} hid=cafe depth=3 name=chip.run.runner_run.device_wall.sched ts={base_ts + 1800} dur=1200 clk=dev\n"
            )
            os.write(2, lines.encode("utf-8"))
        return res

    monkeypatch.setattr(backend._worker, "run", strace_emitting_run)
    runner = PyPTOQwen38Runner(backend, cfg64, max_seq=160)
    try:
        runner.prepare()
        runner.load_weights(model_w)

        # Inactive by default -> zero overhead, device_time_ms=None, profile=None
        assert backend.strace_active is False
        runner.prefill([1, 2, 3, 4])
        assert runner.last_execution_result is not None
        assert runner.last_execution_result.device_time_ms is None
        assert runner.last_execution_result.profile is None

        # Warmup then reset_profiling_stats()
        runner.decode_step(5)
        runner.reset()
        runner.reset_profiling_stats(warmup_decode_steps=1, warmup_prefill_calls=1)

        log_path = tmp_path / "runner_strace.log"
        with backend.strace_session(log_path):
            assert backend.strace_active is True
            runner.generate([10, 11, 12], max_new_tokens=3, eos_token_ids=())
            assert runner.last_execution_result is not None
            assert runner.last_execution_result.device_time_ms is not None
            assert isinstance(runner.last_execution_result.profile, ProfileTrace)

        assert backend.strace_active is False
        assert log_path.is_file()

        summary = runner.profile_summary()
        assert summary["cold_vs_steady_state"]["warmup_decode_steps"] == 1  # type: ignore[index]
        assert summary["cold_vs_steady_state"]["steady_decode_steps"] == 2  # type: ignore[index]

        decomp = summary["decode_step_decomposition_ms"]
        assert isinstance(decomp, dict)
        assert decomp["strace_available"] is True
        total_ms = float(decomp["total_step_host_ms"])
        reconstructed = (
            float(decomp["python_loop_glue_ms"])
            + float(decomp["output_token_selection_ms"])
            + float(decomp["host_dispatch_overhead_ms"])
            + float(decomp["device_wall_ms"])
        )
        assert abs(total_ms - reconstructed) <= max(1e-6, 0.01 * total_ms)
        assert float(decomp["accounting_residual_pct"]) < 1.0
        assert decomp["aicore_wall_ms"] == "NOT_RUN"

        exec_counts = summary["execution_counts"]
        assert isinstance(exec_counts, dict)
        assert exec_counts["task_count"] == "NOT_RUN"
        assert exec_counts["kernel_count"] == "NOT_RUN"
        assert int(exec_counts["runtime_invocation_count"]) > 0

        traffic = summary["traffic_summary"]
        assert isinstance(traffic, dict)
        assert traffic["measured_hardware_pmu"] == "NOT_RUN"

        bd = summary["decode_latency_breakdown_ms"]
        assert isinstance(bd, dict)
        assert set(bd) == {
            "gdn_48_layers_ms",
            "full_attention_16_layers_ms",
            "ffn_64_layers_ms",
            "norm_residual_129n_128r_ms",
            "lm_head_embed_argmax_ms",
            "host_runtime_dispatch_overhead_ms",
            "total_decode_step_ms",
        }
        assert float(bd["host_runtime_dispatch_overhead_ms"]) > 0.0
    finally:
        runner.close()
        backend.close()


@pytest.mark.cpu
def test_r0_heldout_sequences_checksums_and_code_hygiene() -> None:
    assert len(PERF_SEQ_ID_134.token_ids) == 134
    assert len(PERF_SEQ_EN_ARCH.token_ids) == 41
    assert len(PERF_SEQ_ZH_SCHED.token_ids) == 54
    assert len(PERF_SEQ_CODE_BIT.token_ids) == 42
    assert len(FROZEN_HELDOUT_SEQUENCES) == 3

    wdir = resolve_weights_dir(REPO_ROOT)
    report = verify_heldout_checksums(wdir)
    assert report["perf_seq_en_arch"]["sha256_16"] == "19178a67c7b7dc10"
    assert report["perf_seq_zh_sched"]["sha256_16"] == "c1424f04f4486907"
    assert report["perf_seq_code_bit"]["sha256_16"] == "39bb71fdeaf125ab"

    # Zero personal paths in experiments/p2_perf & tests/p1/_path_utils.py & ail/backends/pypto/strace.py
    personal_home_re = re.compile(r"/" + r"home/[A-Za-z0-9._-]+")
    for p in [
        *(REPO_ROOT / "experiments" / "p2_perf").glob("*.py"),
        REPO_ROOT / "tests" / "p1" / "_path_utils.py",
        REPO_ROOT / "ail" / "backends" / "pypto" / "strace.py",
    ]:
        text = p.read_text(encoding="utf-8")
        assert not personal_home_re.search(text), f"Personal home path in {p}"

    # Zero typing.Any / typing.cast / type: ignore in strace.py & qwen3_8_runner.py
    for rel in ("ail/backends/pypto/strace.py", "ail/backends/pypto/qwen3_8_runner.py"):
        path = REPO_ROOT / rel
        src = path.read_text(encoding="utf-8")
        assert "type: ignore" not in src
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "typing":
                imported = {a.name for a in node.names}
                assert "Any" not in imported
                assert "cast" not in imported
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "cast"


@pytest.mark.cpu
def test_r0_stream_cpu_golden_for_sequences_synthetic(tmp_path: Path) -> None:
    cfg = _make_a5_test_cfg(layers=4)
    model_w = make_synthetic_model_weights(cfg, seed=20261216)
    pt_dir = tmp_path / "pt_model"
    _build_synthetic_pt_model_dir(pt_dir, cfg, model_w)

    res = stream_cpu_golden_for_sequences(
        pt_dir,
        cfg,
        {
            "seq0": {
                "prefill_ids": [1, 2, 3, 4, 5],
                "decode_ids": [6, 7],
                "max_seq": 32,
            }
        },
        include_bf16=True,
        max_seq=32,
    )
    assert "seq0" in res
    assert tuple(res["seq0"]["prefill_logits"].shape) == (1, cfg.vocab_size)
    assert tuple(res["seq0"]["prefill_logits_bf16"].shape) == (1, cfg.vocab_size)
    assert len(res["seq0"]["decode_logits"]) == 2
    assert len(res["seq0"]["decode_logits_bf16"]) == 2
    assert torch.isfinite(res["seq0"]["prefill_logits"]).all()


@pytest.mark.cpu
def test_r0_strace_session_buffers_split_invocations(tmp_path: Path) -> None:
    log_path = tmp_path / "split_strace.log"
    sess = StraceSession(log_path)
    sess.start()
    try:
        os.write(
            2,
            b"[STRACE] v=1 pid=10 tid=1 inv=5 hid=aa depth=1 name=chip.run.bind ts=100 dur=5000\n"
            b"[STRACE] v=1 pid=10 tid=1 inv=5 hid=aa depth=2 name=chip.run.runner_run.device_wall",
        )
        assert sess.consume_invocations() == []

        os.write(
            2,
            b" ts=200 dur=10000\n"
            b"[STRACE] v=1 pid=10 tid=1 inv=5 hid=aa depth=0 name=chip.run ts=50 dur=20000\n",
        )
        invs = sess.consume_invocations()
        assert len(invs) == 1
        assert invs[0].inv == 5
        assert invs[0].bind_us == pytest.approx(5.0)
        assert invs[0].device_wall_us == pytest.approx(10.0)
        assert invs[0].host_wall_us == pytest.approx(20.0)
    finally:
        sess.stop()


@pytest.mark.cpu
def test_r0_bench_scripts_import_and_cli_help() -> None:
    import experiments.p2_perf.bench_baseline as bb
    import experiments.p2_perf.bench_components as bc

    assert bb.REPO_ROOT.is_dir()
    assert bc.REPO_ROOT.is_dir()
    assert len(bc.COMPONENTS) >= 5
    assert bc.RUNTIMES == ("tensormap_and_ringbuffer", "percounter", "host_build_graph")
