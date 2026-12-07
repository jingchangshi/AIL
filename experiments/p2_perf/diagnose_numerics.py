"""Diagnostic harness for AIL P2-PERF numerical regressions on Ascend950 PR.

Supports:
1. ``synth4``: Fast 4-layer (LLLA) production-dims synthetic repro across
   Mode A (TMR non-composite), Mode B (percounter component-composite), and
   Mode C (percounter layer-composite) vs CPU BF16/FP32 layer-by-layer golden.
2. ``step-a``: Full 64-layer 3-way replay on identical frozen inputs
   (``perf_seq_id_134``, ``seq_t130``, ``seq_t17``) comparing both fixed
   teacher-forced decode logits (against ``cpu_golden_cache``) and
   independent ``runner.generate()`` greedy outputs.
3. ``step-b-npu``: Full 64-layer NPU capture of per-layer hidden outputs and
   resident states (``conv_state``, ``recurrent_state``, ``k_cache``,
   ``v_cache``) across prefill tail -> decode step 0/1 (or specified steps)
   saved to ``.pt`` bundles under the evidence directory.
4. ``step-b-cpu``: CPU-only streaming 64-layer BF16/FP32 reference comparison
   against captured Mode A/B/C ``.pt`` bundles (run after releasing Card 2).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, replace
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import torch

from ail.backends.pypto.backend import PyPTOBackend
from ail.backends.pypto.checkpoint import (
    StreamingCheckpointLoader,
    release_host_memory,
)
from ail.backends.pypto.p2_contracts import P21_FULL_64L_DUAL_REF_CONTRACT
from ail.backends.pypto.qwen3_8_runner import (
    PyPTOQwen38Runner,
    resolve_physical_device_id,
)
from ail.contracts.backend import BackendTarget
from ail.models.qwen3_8_gdn.full_config import QWEN3_8_27B_FULL_CONFIG, Qwen38FullConfig
from ail.models.qwen3_8_gdn.full_golden import (
    attn_decoder_layer_decode_step,
    attn_decoder_layer_prefill,
    eval_logits_metrics,
    eval_tensor_metrics,
    gdn_decoder_layer_decode_step,
    gdn_decoder_layer_prefill,
    qwen3_rms_norm,
)
from ail.models.qwen3_8_gdn.full_state import DEFAULT_P2_MAX_SEQ, GdnRequestState
from ail.models.qwen3_8_gdn.full_weights import (
    AttnDecoderLayerWeights,
    GdnDecoderLayerWeights,
    make_synthetic_model_weights,
)
from ail.models.qwen3_8_gdn.tokenizer import IM_END_TOKEN_ID, IM_START_TOKEN_ID
from experiments.p2_perf.heldout_sequences import PERF_SEQ_ID_134, token_ids_sha256_16
from runners.config import load_runtime_config

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS_DIR = REPO_ROOT.parent.parent / ".ail_weights" / "qwen3_8_27b"
DEFAULT_EVIDENCE_DIR = (
    REPO_ROOT.parent.parent / ".ail_evidence" / "p2_perf" / "rework_20261207" / "numerics"
)
DEFAULT_GOLDEN_CACHE_DIR = REPO_ROOT.parent.parent / ".ail_evidence" / "p2_perf" / "cpu_golden_cache"
AGENT_GATES_ROOT = REPO_ROOT.parent.parent / ".ail_worktrees" / "perf-r0-gates"
AGENT_GATES_LOCK_ROOT = Path("/run/lock/agent-gates")


@dataclass(frozen=True)
class ReplayModeSpec:
    name: str
    runtime_kind: str
    use_layer_composite: bool
    use_gdn_composite: bool
    use_attn_composite: bool
    use_mlp_composite: bool
    gdn_decode_variant: str = "auto_jit"
    gdn_core_out_dtype: str = "bf16"
    lm_head_out_dtype: str = "bf16"


MODE_SPECS: dict[str, ReplayModeSpec] = {
    "mode_a_tmr": ReplayModeSpec(
        name="mode_a_tmr",
        runtime_kind="tensormap_and_ringbuffer",
        use_layer_composite=False,
        use_gdn_composite=False,
        use_attn_composite=False,
        use_mlp_composite=False,
    ),
    "mode_a_percounter": ReplayModeSpec(
        name="mode_a_percounter",
        runtime_kind="percounter",
        use_layer_composite=False,
        use_gdn_composite=False,
        use_attn_composite=False,
        use_mlp_composite=False,
    ),
    "mode_b_comp": ReplayModeSpec(
        name="mode_b_comp",
        runtime_kind="percounter",
        use_layer_composite=False,
        use_gdn_composite=True,
        use_attn_composite=True,
        use_mlp_composite=True,
    ),
    "mode_c_layer": ReplayModeSpec(
        name="mode_c_layer",
        runtime_kind="percounter",
        use_layer_composite=True,
        use_gdn_composite=True,
        use_attn_composite=True,
        use_mlp_composite=True,
    ),
    "mode_c_tmr": ReplayModeSpec(
        name="mode_c_tmr",
        runtime_kind="tensormap_and_ringbuffer",
        use_layer_composite=True,
        use_gdn_composite=True,
        use_attn_composite=True,
        use_mlp_composite=True,
    ),
}


def build_target_sequences() -> dict[str, list[int]]:
    """Return frozen token IDs for ``perf_seq_id_134``, ``seq_t130``, ``seq_t17``."""
    ids_17 = [
        IM_START_TOKEN_ID,
        8948,
        198,
        2610,
        525,
        264,
        10950,
        17847,
        13,
        IM_END_TOKEN_ID,
        198,
        IM_START_TOKEN_ID,
        872,
        198,
        9707,
        11,
        2117,
    ]
    ids_130 = [
        IM_START_TOKEN_ID,
        8948,
        198,
        2610,
        525,
        264,
        10950,
        17847,
        13,
        IM_END_TOKEN_ID,
        198,
        IM_START_TOKEN_ID,
        872,
        198,
    ]
    while len(ids_130) < 129:
        ids_130.extend([100 + (len(ids_130) % 500), 220, 15, 16, 17, 11])
    ids_130 = ids_130[:129] + [IM_END_TOKEN_ID]
    return {
        "perf_seq_id_134": list(PERF_SEQ_ID_134.token_ids),
        "seq_t130": ids_130,
        "seq_t17": ids_17,
    }


@contextmanager
def _open_device_exclusive(device_id: str = "1", wait_seconds: float = 15.0):
    """Acquire AgentGates exclusive device window for authorized physical Card ``device_id``."""
    if device_id not in ("1", "2"):
        raise ValueError(f"Only authorized diagnostic devices '1' or '2' allowed, got {device_id!r}")
    if str(AGENT_GATES_ROOT) not in sys.path:
        sys.path.insert(0, str(AGENT_GATES_ROOT))
    from agent_gates import locking
    from agent_gates.device_runtime import open_device_window

    lease_file = locking.lock_path(f"npu:{device_id}", AGENT_GATES_LOCK_ROOT)
    os.environ["AGENT_GATES_DEVICE_LOCK_ROOT"] = str(AGENT_GATES_LOCK_ROOT)
    os.environ["AGENT_GATES_DEVICE_LEASE_PATH"] = str(lease_file)
    os.environ["AGENT_GATES_DEVICE_LEASE_RESOURCE"] = f"npu:{device_id}"

    rt_cfg = load_runtime_config(repo_root=REPO_ROOT)
    phys = resolve_physical_device_id(rt_cfg.logical_device_id)
    if phys != int(device_id):
        raise RuntimeError(
            f"Refusing to run NPU: logical_device_id={rt_cfg.logical_device_id} resolves to "
            f"physical card {phys}, expected {device_id} "
            f"(set ASCEND_RT_VISIBLE_DEVICES={device_id} AIL_LOGICAL_DEVICE_ID=0)"
        )
    with open_device_window(device_id, exclusive=True, wait_seconds=wait_seconds):
        yield rt_cfg.logical_device_id


def _make_runner(
    mode: ReplayModeSpec,
    cfg: Qwen38FullConfig,
    *,
    logical_device_id: int,
    compile_root: Path,
    max_seq: int,
    verify_live_hbm: bool,
) -> tuple[PyPTOBackend, PyPTOQwen38Runner]:
    try:
        from pypto.runtime import configure_log

        configure_log("warn", sync_pypto=True)
    except Exception:
        pass
    rt_cfg = load_runtime_config(repo_root=REPO_ROOT)
    target = BackendTarget(
        backend_type=rt_cfg.backend_type,
        execution_mode="onboard",
        runtime_kind=mode.runtime_kind,
        device_id=logical_device_id,
    )
    backend = PyPTOBackend(
        target=target,
        compile_root=compile_root,
        save_kernels=False,
    )
    runner = PyPTOQwen38Runner(
        backend,
        cfg,
        max_seq=max_seq,
        runtime=mode.runtime_kind,
        gdn_core_out_dtype=mode.gdn_core_out_dtype,
        use_gdn_composite=mode.use_gdn_composite,
        gdn_decode_variant=mode.gdn_decode_variant,
        use_layer_composite=mode.use_layer_composite,
        use_attn_composite=mode.use_attn_composite,
        use_mlp_composite=mode.use_mlp_composite,
        lm_head_out_dtype=mode.lm_head_out_dtype,
        verify_live_hbm=verify_live_hbm,
    )
    return backend, runner


def _load_golden_cache(seq_name: str, token_ids: list[int], cache_dir: Path) -> dict[str, Any]:
    sha16 = token_ids_sha256_16(token_ids)
    exact = cache_dir / f"{seq_name}_{sha16}.pt"
    if exact.is_file():
        return torch.load(exact, map_location="cpu", weights_only=False)
    matches = sorted(cache_dir.glob(f"{seq_name}_*.pt"))
    if len(matches) == 1:
        return torch.load(matches[0], map_location="cpu", weights_only=False)
    raise FileNotFoundError(
        f"Expected 1 golden cache file for {seq_name} under {cache_dir}, found {matches}"
    )


def _oracle_decode_tokens(golden: dict[str, Any], steps: int) -> list[int]:
    pre = golden["prefill_logits_bf16"]
    toks: list[int] = [int(torch.argmax(pre[-1].to(torch.float32)).item())]
    dec_list = golden["decode_logits_bf16"]
    for idx in range(steps - 1):
        toks.append(int(torch.argmax(dec_list[idx][-1].to(torch.float32)).item()))
    return toks


def _compact_logits_summary(
    dual: dict[str, Any],
    bf16_m: dict[str, Any],
    fp32_m: dict[str, Any],
    actual_logits: torch.Tensor,
    bf16_logits: torch.Tensor,
    fp32_logits: torch.Tensor,
) -> dict[str, Any]:
    return {
        "passed": bool(dual["passed"]),
        "actual_top1": int(torch.argmax(actual_logits[-1].to(torch.float32)).item()),
        "vs_bf16_rel_l2": float(bf16_m["rel_l2"]),
        "vs_bf16_cos": float(bf16_m["cos_sim"]),
        "vs_bf16_argmax_match": bool(bf16_m["argmax_match"]),
        "vs_bf16_golden_top1": int(torch.argmax(bf16_logits[-1].to(torch.float32)).item()),
        "vs_bf16_margin": float(bf16_m["top1_top2_margin"]),
        "vs_fp32_rel_l2": float(fp32_m["rel_l2"]),
        "vs_fp32_cos": float(fp32_m["cos_sim"]),
        "vs_fp32_argmax_match": bool(fp32_m["argmax_match"]),
        "vs_fp32_golden_top1": int(torch.argmax(fp32_logits[-1].to(torch.float32)).item()),
    }


def _slice_state_dict(state: Any, kv_len: int) -> dict[str, Any]:
    return {
        "seq_pos": int(state.seq_pos),
        "conv_states": {int(k): v.clone() for k, v in state.conv_states.items()},
        "recurrent_states": {int(k): v.clone() for k, v in state.recurrent_states.items()},
        "k_caches": {int(k): v[:kv_len].clone() for k, v in state.k_caches.items()},
        "v_caches": {int(k): v[:kv_len].clone() for k, v in state.v_caches.items()},
    }


def _compare_tensor_brief(actual: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    m = eval_tensor_metrics(actual.to(torch.float32), ref.to(torch.float32))
    return {
        "rel_l2": float(m["rel_l2"]),
        "cos_sim": float(m["cos_sim"]),
        "max_abs": float(m["max_abs"]),
        "nan_count": int(m["nan_count"]),
    }


def run_synth4(
    *,
    modes: list[str],
    out_dir: Path,
    device_id: str = "1",
    decode_steps: int = 2,
    max_seq: int = 512,
) -> Path:
    """Run fast 4-layer (LLLA) production-dims synthetic repro across modes vs CPU BF16/FP32."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = replace(
        QWEN3_8_27B_FULL_CONFIG,
        name="Qwen3.8-Diag-4L",
        num_hidden_layers=4,
        layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
        vocab_size=256,
        max_position_embeddings=max_seq,
    )
    weights = make_synthetic_model_weights(cfg, seed=20261207)
    base_seqs = build_target_sequences()
    synth_seqs = {
        name: [int(t) % cfg.vocab_size for t in toks]
        for name, toks in base_seqs.items()
    }
    dec_toks = {
        name: [(i + 17) % cfg.vocab_size for i in range(decode_steps)]
        for name in synth_seqs
    }

    npu_captures: dict[str, dict[str, Any]] = {}
    with _open_device_exclusive(device_id) as logical_dev:
        for mode_name in modes:
            spec = MODE_SPECS[mode_name]
            compile_root = out_dir / "build_synth4" / mode_name
            backend, runner = _make_runner(
                spec,
                cfg,
                logical_device_id=logical_dev,
                compile_root=compile_root,
                max_seq=max_seq,
                verify_live_hbm=False,
            )
            try:
                runner.prepare(prefill=True, decode=True)
                runner.load_weights(weights, verify_sha256=False, validate_full_inventory=False)
                mode_out: dict[str, Any] = {}
                for seq_name, prompt in synth_seqs.items():
                    runner.reset()
                    pre_logits, pre_layers = runner.prefill(
                        prompt, capture_layer_outputs=True
                    )
                    pre_state = _slice_state_dict(runner.snapshot_state(), len(prompt) + 4)
                    steps_out: list[dict[str, Any]] = []
                    for s_idx, tok in enumerate(dec_toks[seq_name]):
                        d_logits, d_layers = runner.decode_step(
                            tok, capture_layer_outputs=True
                        )
                        d_state = _slice_state_dict(
                            runner.snapshot_state(), len(prompt) + s_idx + 5
                        )
                        steps_out.append({
                            "token_id": tok,
                            "logits": d_logits.detach().cpu(),
                            "layers": {int(k): v.detach().cpu() for k, v in d_layers.items()},
                            "state": d_state,
                        })
                    mode_out[seq_name] = {
                        "prefill_logits": pre_logits.detach().cpu(),
                        "prefill_layers": {
                            int(k): v.detach().cpu() for k, v in pre_layers.items()
                        },
                        "prefill_state": pre_state,
                        "decode": steps_out,
                    }
                npu_captures[mode_name] = mode_out
            finally:
                runner.close()
                backend.close()

    # Release Card 2 BEFORE running CPU layer-by-layer BF16/FP32 references.
    report: dict[str, Any] = {"config": "4L_LLLA_hidden5120_vocab256", "sequences": {}}
    for seq_name, prompt in synth_seqs.items():
        seq_rep: dict[str, Any] = {"len": len(prompt), "valid_t_tail": ((len(prompt) - 1) % 64) + 1}
        ids_t = torch.tensor(prompt, dtype=torch.int64)
        for dtype_tag, mlp_dt, gdn_lin_dt, attn_dt in (
            ("cpu_bf16", torch.bfloat16, torch.bfloat16, torch.bfloat16),
            ("cpu_fp32", torch.float32, torch.float32, torch.float32),
        ):
            emb_w = weights.embed_tokens
            h_pre = emb_w[ids_t].to(torch.bfloat16 if dtype_tag == "cpu_bf16" else torch.float32)
            h_decs = [
                emb_w[torch.tensor([tok], dtype=torch.int64)].to(h_pre.dtype)
                for tok in dec_toks[seq_name]
            ]
            pre_layer_refs: dict[int, torch.Tensor] = {}
            pre_state_refs: dict[str, dict[int, torch.Tensor]] = {
                "conv": {},
                "rec": {},
                "k": {},
                "v": {},
            }
            dec_layer_refs: list[dict[int, torch.Tensor]] = [{} for _ in dec_toks[seq_name]]
            dec_state_refs: list[dict[str, dict[int, torch.Tensor]]] = [
                {"conv": {}, "rec": {}, "k": {}, "v": {}} for _ in dec_toks[seq_name]
            ]
            for l_idx, (ltype, lw) in enumerate(zip(cfg.layer_types, weights.layers)):
                if ltype == "linear_attention":
                    assert isinstance(lw, GdnDecoderLayerWeights)
                    st = GdnRequestState.zeros(cfg.gdn_config)
                    h_pre, st = gdn_decoder_layer_prefill(
                        h_pre,
                        lw,
                        cfg,
                        st,
                        gdn_compute_dtype=torch.float32,
                        mlp_compute_dtype=mlp_dt,
                        gdn_linear_compute_dtype=gdn_lin_dt,
                    )
                    pre_layer_refs[l_idx] = h_pre.clone()
                    pre_state_refs["conv"][l_idx] = st.conv_state.clone()
                    pre_state_refs["rec"][l_idx] = st.recurrent_state.clone()
                    for s_idx in range(len(h_decs)):
                        h_decs[s_idx], st = gdn_decoder_layer_decode_step(
                            h_decs[s_idx],
                            lw,
                            cfg,
                            st,
                            gdn_compute_dtype=torch.float32,
                            mlp_compute_dtype=mlp_dt,
                            gdn_linear_compute_dtype=gdn_lin_dt,
                        )
                        dec_layer_refs[s_idx][l_idx] = h_decs[s_idx].clone()
                        dec_state_refs[s_idx]["conv"][l_idx] = st.conv_state.clone()
                        dec_state_refs[s_idx]["rec"][l_idx] = st.recurrent_state.clone()
                else:
                    assert isinstance(lw, AttnDecoderLayerWeights)
                    kc = torch.zeros((max_seq, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
                    vc = torch.zeros_like(kc)
                    h_pre, kc, vc = attn_decoder_layer_prefill(
                        h_pre, lw, cfg, kc, vc, seq_pos=0, compute_dtype=attn_dt
                    )
                    pre_layer_refs[l_idx] = h_pre.clone()
                    pre_state_refs["k"][l_idx] = kc[: len(prompt)].clone()
                    pre_state_refs["v"][l_idx] = vc[: len(prompt)].clone()
                    for s_idx in range(len(h_decs)):
                        h_decs[s_idx], kc, vc = attn_decoder_layer_decode_step(
                            h_decs[s_idx],
                            lw,
                            cfg,
                            kc,
                            vc,
                            seq_pos=len(prompt) + s_idx,
                            compute_dtype=attn_dt,
                        )
                        dec_layer_refs[s_idx][l_idx] = h_decs[s_idx].clone()
                        kv_end = len(prompt) + s_idx + 1
                        dec_state_refs[s_idx]["k"][l_idx] = kc[:kv_end].clone()
                        dec_state_refs[s_idx]["v"][l_idx] = vc[:kv_end].clone()

            seq_rep[dtype_tag] = {}
            for mode_name in modes:
                cap = npu_captures[mode_name][seq_name]
                pre_cmp = {
                    f"L{l_idx}": _compare_tensor_brief(
                        cap["prefill_layers"][l_idx][-1:], pre_layer_refs[l_idx][-1:]
                    )
                    for l_idx in range(cfg.num_hidden_layers)
                }
                for l_idx, lt in enumerate(cfg.layer_types):
                    if lt == "linear_attention":
                        pre_cmp[f"L{l_idx}_conv"] = _compare_tensor_brief(
                            cap["prefill_state"]["conv_states"][l_idx],
                            pre_state_refs["conv"][l_idx],
                        )
                        pre_cmp[f"L{l_idx}_rec"] = _compare_tensor_brief(
                            cap["prefill_state"]["recurrent_states"][l_idx],
                            pre_state_refs["rec"][l_idx],
                        )
                    else:
                        pre_cmp[f"L{l_idx}_k"] = _compare_tensor_brief(
                            cap["prefill_state"]["k_caches"][l_idx][: len(prompt)],
                            pre_state_refs["k"][l_idx],
                        )
                        pre_cmp[f"L{l_idx}_v"] = _compare_tensor_brief(
                            cap["prefill_state"]["v_caches"][l_idx][: len(prompt)],
                            pre_state_refs["v"][l_idx],
                        )
                dec_cmp = []
                for s_idx in range(decode_steps):
                    d_cap = cap["decode"][s_idx]
                    step_d: dict[str, Any] = {
                        f"L{l_idx}": _compare_tensor_brief(
                            d_cap["layers"][l_idx], dec_layer_refs[s_idx][l_idx]
                        )
                        for l_idx in range(cfg.num_hidden_layers)
                    }
                    for l_idx, lt in enumerate(cfg.layer_types):
                        if lt == "linear_attention":
                            step_d[f"L{l_idx}_conv"] = _compare_tensor_brief(
                                d_cap["state"]["conv_states"][l_idx],
                                dec_state_refs[s_idx]["conv"][l_idx],
                            )
                            step_d[f"L{l_idx}_rec"] = _compare_tensor_brief(
                                d_cap["state"]["recurrent_states"][l_idx],
                                dec_state_refs[s_idx]["rec"][l_idx],
                            )
                        else:
                            kv_end = len(prompt) + s_idx + 1
                            step_d[f"L{l_idx}_k"] = _compare_tensor_brief(
                                d_cap["state"]["k_caches"][l_idx][:kv_end],
                                dec_state_refs[s_idx]["k"][l_idx],
                            )
                            step_d[f"L{l_idx}_v"] = _compare_tensor_brief(
                                d_cap["state"]["v_caches"][l_idx][:kv_end],
                                dec_state_refs[s_idx]["v"][l_idx],
                            )
                    dec_cmp.append(step_d)
                seq_rep[dtype_tag][mode_name] = {"prefill": pre_cmp, "decode": dec_cmp}
        report["sequences"][seq_name] = seq_rep

    out_path = out_dir / "synth4_diagnostics.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote synth4 report: {out_path}")
    return out_path


def run_step_a(
    *,
    modes: list[str],
    seq_names: list[str],
    decode_steps: int,
    gen_steps: int,
    weights_dir: Path,
    golden_dir: Path,
    out_dir: Path,
    device_id: str = "1",
    max_seq: int = DEFAULT_P2_MAX_SEQ,
) -> Path:
    """Run full 64-layer 3-way replay on identical teacher-forced inputs and runner.generate()."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "step_a_3way_replay.json"
    all_seqs = build_target_sequences()
    selected = {k: all_seqs[k] for k in seq_names}
    goldens = {k: _load_golden_cache(k, v, golden_dir) for k, v in selected.items()}

    report: dict[str, Any] = {
        "decode_steps": decode_steps,
        "gen_steps": gen_steps,
        "modes": {},
    }
    if out_path.is_file():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(existing.get("modes"), dict):
                report["modes"].update(existing["modes"])
        except Exception:
            pass

    with _open_device_exclusive(device_id) as logical_dev:
        for mode_name in modes:
            spec = MODE_SPECS[mode_name]
            t_start = time.perf_counter()
            compile_root = out_dir / "build_64l" / mode_name
            backend, runner = _make_runner(
                spec,
                QWEN3_8_27B_FULL_CONFIG,
                logical_device_id=logical_dev,
                compile_root=compile_root,
                max_seq=max_seq,
                verify_live_hbm=True,
            )
            mode_rep: dict[str, Any] = {"spec": spec.__dict__, "sequences": {}}
            report["modes"][mode_name] = mode_rep
            try:
                runner.prepare(prefill=True, decode=True)
                runner.load_weights(weights_dir)
                for seq_name, prompt in selected.items():
                    g = goldens[seq_name]
                    oracle_toks = _oracle_decode_tokens(g, decode_steps)

                    runner.reset()
                    pre_logits = runner.prefill(prompt)
                    assert isinstance(pre_logits, torch.Tensor)
                    pre_bf16 = eval_logits_metrics(pre_logits, g["prefill_logits_bf16"])
                    pre_fp32 = eval_logits_metrics(pre_logits, g["prefill_logits"])
                    pre_dual = P21_FULL_64L_DUAL_REF_CONTRACT.evaluate_dual_logits(
                        pre_bf16, pre_fp32, is_decode=False
                    )

                    dec_rows: list[dict[str, Any]] = []
                    failed_steps: list[int] = []
                    for step in range(decode_steps):
                        tok_in = oracle_toks[step]
                        step_logits = runner.decode_step(tok_in)
                        assert isinstance(step_logits, torch.Tensor)
                        d_bf16 = eval_logits_metrics(step_logits, g["decode_logits_bf16"][step])
                        d_fp32 = eval_logits_metrics(step_logits, g["decode_logits"][step])
                        d_dual = P21_FULL_64L_DUAL_REF_CONTRACT.evaluate_dual_logits(
                            d_bf16, d_fp32, is_decode=True
                        )
                        if not bool(d_dual["passed"]):
                            failed_steps.append(step)
                        row = {"step": step, "token_in": tok_in}
                        row.update(
                            _compact_logits_summary(
                                d_dual,
                                d_bf16,
                                d_fp32,
                                step_logits,
                                g["decode_logits_bf16"][step],
                                g["decode_logits"][step],
                            )
                        )
                        dec_rows.append(row)

                    eff_gen = (
                        min(gen_steps, decode_steps, 4)
                        if mode_name == "mode_a_tmr" and gen_steps > 4
                        else min(gen_steps, decode_steps)
                    )
                    gen_ids: list[int] = []
                    first_gen_mismatch: int | None = None
                    if eff_gen > 0:
                        runner.reset()
                        gen_ids = runner.generate(
                            prompt, max_new_tokens=eff_gen, eos_token_ids=()
                        )
                        first_gen_mismatch = next(
                            (
                                i
                                for i, (a, b) in enumerate(zip(gen_ids, oracle_toks[:eff_gen]))
                                if a != b
                            ),
                            None,
                        )
                    mode_rep["sequences"][seq_name] = {
                        "prompt_len": len(prompt),
                        "valid_t_tail": ((len(prompt) - 1) % 64) + 1,
                        "prefill": _compact_logits_summary(
                            pre_dual,
                            pre_bf16,
                            pre_fp32,
                            pre_logits,
                            g["prefill_logits_bf16"],
                            g["prefill_logits"],
                        ),
                        "failed_decode_steps": failed_steps,
                        "decode_steps": dec_rows,
                        "oracle_tokens": oracle_toks,
                        "generate_steps_checked": eff_gen,
                        "generate_tokens": gen_ids,
                        "generate_matches_oracle": (
                            gen_ids == oracle_toks[:eff_gen] if eff_gen > 0 else None
                        ),
                        "first_generate_mismatch_step": first_gen_mismatch,
                    }
                    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                    print(
                        f"[step-a] mode={mode_name} seq={seq_name} "
                        f"pre_bf16={pre_bf16['rel_l2']:.4f} failed_steps={failed_steps} "
                        f"gen_match={gen_ids == oracle_toks[:eff_gen] if eff_gen > 0 else 'skipped'} "
                        f"first_mm={first_gen_mismatch}",
                        flush=True,
                    )
            except Exception as exc:
                mode_rep["error"] = f"{type(exc).__name__}: {exc}"
                out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                print(f"[step-a] ERROR mode={mode_name}: {type(exc).__name__}: {exc}", flush=True)
            finally:
                mode_rep["elapsed_sec"] = round(time.perf_counter() - t_start, 2)
                out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                try:
                    runner.close()
                except Exception:
                    pass
                try:
                    backend.close()
                except Exception:
                    pass
                gc.collect()

    print(f"Wrote Step A report: {out_path}", flush=True)
    return out_path


def run_step_b_npu(
    *,
    modes: list[str],
    seq_names: list[str],
    capture_decode_steps: int,
    weights_dir: Path,
    golden_dir: Path,
    out_dir: Path,
    device_id: str = "1",
    max_seq: int = DEFAULT_P2_MAX_SEQ,
) -> Path:
    """Capture 64-layer hidden outputs and device states across prefill and decode steps."""
    cap_dir = out_dir / "captures"
    cap_dir.mkdir(parents=True, exist_ok=True)
    all_seqs = build_target_sequences()
    selected = {k: all_seqs[k] for k in seq_names}
    goldens = {k: _load_golden_cache(k, v, golden_dir) for k, v in selected.items()}

    saved_paths: dict[str, dict[str, str]] = {}
    with _open_device_exclusive(device_id) as logical_dev:
        for mode_name in modes:
            spec = MODE_SPECS[mode_name]
            compile_root = out_dir / "build_64l" / mode_name
            backend, runner = _make_runner(
                spec,
                QWEN3_8_27B_FULL_CONFIG,
                logical_device_id=logical_dev,
                compile_root=compile_root,
                max_seq=max_seq,
                verify_live_hbm=True,
            )
            saved_paths[mode_name] = {}
            try:
                runner.prepare(prefill=True, decode=True)
                runner.load_weights(weights_dir)
                for seq_name, prompt in selected.items():
                    oracle_toks = _oracle_decode_tokens(goldens[seq_name], capture_decode_steps)
                    runner.reset()
                    pre_logits, pre_layers = runner.prefill(
                        prompt, capture_layer_outputs=True
                    )
                    pre_state = _slice_state_dict(runner.snapshot_state(), len(prompt) + 4)

                    dec_captures: list[dict[str, Any]] = []
                    for step in range(capture_decode_steps):
                        tok = oracle_toks[step]
                        d_logits, d_layers = runner.decode_step(
                            tok, capture_layer_outputs=True
                        )
                        d_state = _slice_state_dict(
                            runner.snapshot_state(), len(prompt) + step + 5
                        )
                        dec_captures.append({
                            "step": step,
                            "token_in": tok,
                            "logits": d_logits.detach().cpu(),
                            "layers": {int(k): v.detach().cpu() for k, v in d_layers.items()},
                            "state": d_state,
                        })

                    bundle = {
                        "mode": mode_name,
                        "seq_name": seq_name,
                        "prompt": prompt,
                        "oracle_tokens": oracle_toks,
                        "prefill_logits": pre_logits.detach().cpu(),
                        "prefill_layers_tail": {
                            int(k): v[-16:].detach().cpu() for k, v in pre_layers.items()
                        },
                        "prefill_state": pre_state,
                        "decode": dec_captures,
                    }
                    pt_path = cap_dir / f"{mode_name}__{seq_name}.pt"
                    torch.save(bundle, pt_path)
                    saved_paths[mode_name][seq_name] = str(pt_path)
                    print(f"[step-b-npu] saved {pt_path}")
            finally:
                runner.close()
                backend.close()
                gc.collect()

    manifest_path = out_dir / "step_b_npu_manifest.json"
    manifest_path.write_text(json.dumps(saved_paths, indent=2), encoding="utf-8")
    return manifest_path


def run_step_b_cpu(
    *,
    modes: list[str],
    seq_names: list[str],
    decode_steps: int,
    weights_dir: Path,
    golden_dir: Path,
    out_dir: Path,
    max_seq: int = DEFAULT_P2_MAX_SEQ,
    include_fp32: bool = True,
) -> Path:
    """Compare captured NPU 64L per-layer outputs/states against streaming CPU BF16/FP32."""
    cap_dir = out_dir / "captures"
    all_seqs = build_target_sequences()
    selected = {k: all_seqs[k] for k in seq_names}
    goldens = {k: _load_golden_cache(k, v, golden_dir) for k, v in selected.items()}

    bundles: dict[str, dict[str, dict[str, Any]]] = {}
    for mode_name in modes:
        bundles[mode_name] = {}
        for seq_name in seq_names:
            pt_path = cap_dir / f"{mode_name}__{seq_name}.pt"
            if pt_path.is_file():
                bundles[mode_name][seq_name] = torch.load(
                    pt_path, map_location="cpu", weights_only=False
                )

    # First compute direct Mode-to-Mode diff (Mode C/B vs Mode A or Mode C vs Mode B).
    direct_mode_diff: dict[str, Any] = {}
    ref_mode = next(
        (m for m in ("mode_a_percounter", "mode_a_tmr", "mode_b_comp") if m in bundles and bundles[m]),
        None,
    )
    if ref_mode is not None:
        for seq_name in seq_names:
            if seq_name not in bundles[ref_mode]:
                continue
            ref_b = bundles[ref_mode][seq_name]
            seq_diffs: dict[str, Any] = {}
            for cand_mode in modes:
                if cand_mode == ref_mode or seq_name not in bundles[cand_mode]:
                    continue
                cand_b = bundles[cand_mode][seq_name]
                pre_rows = []
                for l_idx, lt in enumerate(QWEN3_8_27B_FULL_CONFIG.layer_types):
                    row: dict[str, Any] = {
                        "layer": l_idx,
                        "type": lt,
                        "hidden_last": _compare_tensor_brief(
                            cand_b["prefill_layers_tail"][l_idx][-1:],
                            ref_b["prefill_layers_tail"][l_idx][-1:],
                        ),
                    }
                    if lt == "linear_attention":
                        row["conv_state"] = _compare_tensor_brief(
                            cand_b["prefill_state"]["conv_states"][l_idx],
                            ref_b["prefill_state"]["conv_states"][l_idx],
                        )
                        row["recurrent_state"] = _compare_tensor_brief(
                            cand_b["prefill_state"]["recurrent_states"][l_idx],
                            ref_b["prefill_state"]["recurrent_states"][l_idx],
                        )
                    else:
                        plen = len(ref_b["prompt"])
                        row["k_cache"] = _compare_tensor_brief(
                            cand_b["prefill_state"]["k_caches"][l_idx][:plen],
                            ref_b["prefill_state"]["k_caches"][l_idx][:plen],
                        )
                        row["v_cache"] = _compare_tensor_brief(
                            cand_b["prefill_state"]["v_caches"][l_idx][:plen],
                            ref_b["prefill_state"]["v_caches"][l_idx][:plen],
                        )
                    pre_rows.append(row)

                dec_rows: list[list[dict[str, Any]]] = []
                for step in range(min(decode_steps, len(cand_b["decode"]), len(ref_b["decode"]))):
                    c_d = cand_b["decode"][step]
                    r_d = ref_b["decode"][step]
                    s_rows: list[dict[str, Any]] = []
                    kv_end = len(ref_b["prompt"]) + step + 1
                    for l_idx, lt in enumerate(QWEN3_8_27B_FULL_CONFIG.layer_types):
                        s_row: dict[str, Any] = {
                            "layer": l_idx,
                            "type": lt,
                            "hidden": _compare_tensor_brief(
                                c_d["layers"][l_idx], r_d["layers"][l_idx]
                            ),
                        }
                        if lt == "linear_attention":
                            s_row["conv_state"] = _compare_tensor_brief(
                                c_d["state"]["conv_states"][l_idx],
                                r_d["state"]["conv_states"][l_idx],
                            )
                            s_row["recurrent_state"] = _compare_tensor_brief(
                                c_d["state"]["recurrent_states"][l_idx],
                                r_d["state"]["recurrent_states"][l_idx],
                            )
                        else:
                            s_row["k_cache"] = _compare_tensor_brief(
                                c_d["state"]["k_caches"][l_idx][:kv_end],
                                r_d["state"]["k_caches"][l_idx][:kv_end],
                            )
                            s_row["v_cache"] = _compare_tensor_brief(
                                c_d["state"]["v_caches"][l_idx][:kv_end],
                                r_d["state"]["v_caches"][l_idx][:kv_end],
                            )
                        s_rows.append(s_row)
                    dec_rows.append(s_rows)
                seq_diffs[f"{cand_mode}_vs_{ref_mode}"] = {
                    "prefill": pre_rows,
                    "decode": dec_rows,
                }
            direct_mode_diff[seq_name] = seq_diffs

    # Streaming CPU BF16 (+ optional FP32) layer-by-layer reference comparison.
    cfg = QWEN3_8_27B_FULL_CONFIG
    loader = StreamingCheckpointLoader(weights_dir, cfg)
    embed_w = loader.load_tensor("model.language_model.embed_tokens.weight")

    pre_bf16_h: dict[str, torch.Tensor] = {}
    dec_bf16_h: dict[str, list[torch.Tensor]] = {}
    pre_fp32_h: dict[str, torch.Tensor] = {}
    dec_fp32_h: dict[str, list[torch.Tensor]] = {}
    oracle_map: dict[str, list[int]] = {}
    for seq_name, prompt in selected.items():
        toks = _oracle_decode_tokens(goldens[seq_name], decode_steps)
        oracle_map[seq_name] = toks
        ids_t = torch.tensor(prompt, dtype=torch.int64)
        pre_bf16_h[seq_name] = embed_w[ids_t].to(torch.bfloat16).contiguous()
        dec_bf16_h[seq_name] = [
            embed_w[torch.tensor([t], dtype=torch.int64)].to(torch.bfloat16).contiguous()
            for t in toks
        ]
        if include_fp32:
            pre_fp32_h[seq_name] = embed_w[ids_t].to(torch.float32).contiguous()
            dec_fp32_h[seq_name] = [
                embed_w[torch.tensor([t], dtype=torch.int64)].to(torch.float32).contiguous()
                for t in toks
            ]
    del embed_w
    release_host_memory()

    cpu_vs_npu: dict[str, dict[str, Any]] = {
        seq_name: {
            mode_name: {"vs_bf16": {"prefill": [], "decode": [[] for _ in range(decode_steps)]}}
            for mode_name in modes
        }
        for seq_name in seq_names
    }
    if include_fp32:
        for seq_name in seq_names:
            for mode_name in modes:
                cpu_vs_npu[seq_name][mode_name]["vs_fp32"] = {
                    "prefill": [],
                    "decode": [[] for _ in range(decode_steps)],
                }

    for l_idx, lt in enumerate(cfg.layer_types):
        lw = loader.load_decoder_layer_weights(l_idx)
        for seq_name, prompt in selected.items():
            plen = len(prompt)
            for ref_tag, h_pre_map, h_dec_map, mlp_dt, gdn_lin_dt, attn_dt in (
                (
                    ("vs_bf16", pre_bf16_h, dec_bf16_h, torch.bfloat16, torch.bfloat16, torch.bfloat16),
                    ("vs_fp32", pre_fp32_h, dec_fp32_h, torch.float32, torch.float32, torch.float32),
                )
                if include_fp32
                else (("vs_bf16", pre_bf16_h, dec_bf16_h, torch.bfloat16, torch.bfloat16, torch.bfloat16),)
            ):
                if lt == "linear_attention":
                    assert isinstance(lw, GdnDecoderLayerWeights)
                    st = GdnRequestState.zeros(cfg.gdn_config)
                    h_pre, st = gdn_decoder_layer_prefill(
                        h_pre_map[seq_name],
                        lw,
                        cfg,
                        st,
                        gdn_compute_dtype=torch.float32,
                        mlp_compute_dtype=mlp_dt,
                        gdn_linear_compute_dtype=gdn_lin_dt,
                    )
                    h_pre_map[seq_name] = h_pre
                    for mode_name in modes:
                        b = bundles.get(mode_name, {}).get(seq_name)
                        if b is None:
                            continue
                        cpu_vs_npu[seq_name][mode_name][ref_tag]["prefill"].append({
                            "layer": l_idx,
                            "type": lt,
                            "hidden_last": _compare_tensor_brief(
                                b["prefill_layers_tail"][l_idx][-1:], h_pre[-1:]
                            ),
                            "conv_state": _compare_tensor_brief(
                                b["prefill_state"]["conv_states"][l_idx], st.conv_state
                            ),
                            "recurrent_state": _compare_tensor_brief(
                                b["prefill_state"]["recurrent_states"][l_idx], st.recurrent_state
                            ),
                        })
                    for step in range(decode_steps):
                        h_d, st = gdn_decoder_layer_decode_step(
                            h_dec_map[seq_name][step],
                            lw,
                            cfg,
                            st,
                            gdn_compute_dtype=torch.float32,
                            mlp_compute_dtype=mlp_dt,
                            gdn_linear_compute_dtype=gdn_lin_dt,
                        )
                        h_dec_map[seq_name][step] = h_d
                        for mode_name in modes:
                            b = bundles.get(mode_name, {}).get(seq_name)
                            if b is None or step >= len(b["decode"]):
                                continue
                            bd = b["decode"][step]
                            cpu_vs_npu[seq_name][mode_name][ref_tag]["decode"][step].append({
                                "layer": l_idx,
                                "type": lt,
                                "hidden": _compare_tensor_brief(bd["layers"][l_idx], h_d),
                                "conv_state": _compare_tensor_brief(
                                    bd["state"]["conv_states"][l_idx], st.conv_state
                                ),
                                "recurrent_state": _compare_tensor_brief(
                                    bd["state"]["recurrent_states"][l_idx], st.recurrent_state
                                ),
                            })
                    del st
                else:
                    assert isinstance(lw, AttnDecoderLayerWeights)
                    req_max = max(max_seq, plen + decode_steps + 8)
                    kc = torch.zeros(
                        (req_max, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16
                    )
                    vc = torch.zeros_like(kc)
                    h_pre, kc, vc = attn_decoder_layer_prefill(
                        h_pre_map[seq_name], lw, cfg, kc, vc, seq_pos=0, compute_dtype=attn_dt
                    )
                    h_pre_map[seq_name] = h_pre
                    for mode_name in modes:
                        b = bundles.get(mode_name, {}).get(seq_name)
                        if b is None:
                            continue
                        cpu_vs_npu[seq_name][mode_name][ref_tag]["prefill"].append({
                            "layer": l_idx,
                            "type": lt,
                            "hidden_last": _compare_tensor_brief(
                                b["prefill_layers_tail"][l_idx][-1:], h_pre[-1:]
                            ),
                            "k_cache": _compare_tensor_brief(
                                b["prefill_state"]["k_caches"][l_idx][:plen], kc[:plen]
                            ),
                            "v_cache": _compare_tensor_brief(
                                b["prefill_state"]["v_caches"][l_idx][:plen], vc[:plen]
                            ),
                        })
                    for step in range(decode_steps):
                        h_d, kc, vc = attn_decoder_layer_decode_step(
                            h_dec_map[seq_name][step],
                            lw,
                            cfg,
                            kc,
                            vc,
                            seq_pos=plen + step,
                            compute_dtype=attn_dt,
                        )
                        h_dec_map[seq_name][step] = h_d
                        kv_end = plen + step + 1
                        for mode_name in modes:
                            b = bundles.get(mode_name, {}).get(seq_name)
                            if b is None or step >= len(b["decode"]):
                                continue
                            bd = b["decode"][step]
                            cpu_vs_npu[seq_name][mode_name][ref_tag]["decode"][step].append({
                                "layer": l_idx,
                                "type": lt,
                                "hidden": _compare_tensor_brief(bd["layers"][l_idx], h_d),
                                "k_cache": _compare_tensor_brief(
                                    bd["state"]["k_caches"][l_idx][:kv_end], kc[:kv_end]
                                ),
                                "v_cache": _compare_tensor_brief(
                                    bd["state"]["v_caches"][l_idx][:kv_end], vc[:kv_end]
                                ),
                            })
                    del kc, vc
        del lw
        release_host_memory()
        if (l_idx + 1) % 16 == 0 or l_idx == 0:
            print(f"[step-b-cpu] processed layer {l_idx}/63")

    # Verify final norm + logits match cached cpu_golden_cache for sanity.
    final_norm_w = loader.load_tensor("model.language_model.norm.weight")
    lm_head_w = loader.load_tensor("lm_head.weight")
    sanity: dict[str, Any] = {}
    for seq_name in seq_names:
        normed = qwen3_rms_norm(
            pre_bf16_h[seq_name][-1:].to(torch.float32),
            final_norm_w.to(torch.float32),
            eps=cfg.rms_norm_eps,
            zero_centered=cfg.zero_centered_rmsnorm,
        ).to(torch.bfloat16)
        logits = torch.matmul(normed, lm_head_w.t())
        m = eval_logits_metrics(logits, goldens[seq_name]["prefill_logits_bf16"])
        sanity[seq_name] = {"prefill_vs_cache_rel_l2": float(m["rel_l2"])}
    del final_norm_w, lm_head_w
    release_host_memory()

    out_report = {
        "direct_mode_diff": direct_mode_diff,
        "cpu_vs_npu": cpu_vs_npu,
        "cpu_cache_sanity": sanity,
    }
    out_path = out_dir / "step_b_layer_comparison.json"
    out_path.write_text(json.dumps(out_report, indent=2), encoding="utf-8")
    print(f"Wrote Step B layer comparison: {out_path}")
    return out_path


def run_cpu_ablation(
    *,
    weights_dir: Path,
    golden_dir: Path,
    out_dir: Path,
    max_seq: int = DEFAULT_P2_MAX_SEQ,
) -> Path:
    """Compare CPU dtype variants layer-by-layer against cpu_fp32 and cpu_bf16 (no NPU)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    all_seqs = build_target_sequences()
    target_steps = {
        "perf_seq_id_134": 11,  # covers steps 0, 1, 3, 10
        "seq_t130": 2,          # covers steps 0, 1
        "seq_t17": 13,          # covers step 12
    }
    goldens = {k: _load_golden_cache(k, all_seqs[k], golden_dir) for k in target_steps}
    oracle_map = {
        k: _oracle_decode_tokens(goldens[k], n_steps) for k, n_steps in target_steps.items()
    }

    variants: tuple[tuple[str, torch.dtype, torch.dtype, torch.dtype, torch.dtype], ...] = (
        # (name, pre_gdn_lin_dt, dec_gdn_lin_dt, attn_dt, mlp_dt)
        ("v1_fp32", torch.float32, torch.float32, torch.float32, torch.float32),
        ("v2_bf16", torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.bfloat16),
        ("v3_gdn_lin_fp32", torch.float32, torch.float32, torch.bfloat16, torch.bfloat16),
        ("v4_pre_bf16_dec_fp32", torch.bfloat16, torch.float32, torch.bfloat16, torch.bfloat16),
    )

    cfg = QWEN3_8_27B_FULL_CONFIG
    loader = StreamingCheckpointLoader(weights_dir, cfg)
    embed_w = loader.load_tensor("model.language_model.embed_tokens.weight")

    # h_pre[var][seq], h_dec[var][seq][step]
    h_pre: dict[str, dict[str, torch.Tensor]] = {v[0]: {} for v in variants}
    h_dec: dict[str, dict[str, list[torch.Tensor]]] = {v[0]: {} for v in variants}
    for vname, _, _, attn_dt, _ in variants:
        in_dt = torch.float32 if attn_dt == torch.float32 else torch.bfloat16
        for sname in target_steps:
            ids_t = torch.tensor(all_seqs[sname], dtype=torch.int64)
            h_pre[vname][sname] = embed_w[ids_t].to(in_dt).contiguous()
            h_dec[vname][sname] = [
                embed_w[torch.tensor([t], dtype=torch.int64)].to(in_dt).contiguous()
                for t in oracle_map[sname]
            ]
    del embed_w
    release_host_memory()

    per_layer_diff: dict[str, dict[str, list[dict[str, Any]]]] = {
        sname: {v[0]: [] for v in variants[1:]} for sname in target_steps
    }
    check_steps = {
        "perf_seq_id_134": (0, 1, 3, 10),
        "seq_t130": (0, 1),
        "seq_t17": (0, 12),
    }

    for l_idx, lt in enumerate(cfg.layer_types):
        lw = loader.load_decoder_layer_weights(l_idx)
        for sname, n_steps in target_steps.items():
            plen = len(all_seqs[sname])
            for vname, pre_lin_dt, dec_lin_dt, attn_dt, mlp_dt in variants:
                if lt == "linear_attention":
                    assert isinstance(lw, GdnDecoderLayerWeights)
                    st = GdnRequestState.zeros(cfg.gdn_config)
                    hp, st = gdn_decoder_layer_prefill(
                        h_pre[vname][sname],
                        lw,
                        cfg,
                        st,
                        gdn_compute_dtype=torch.float32,
                        mlp_compute_dtype=mlp_dt,
                        gdn_linear_compute_dtype=pre_lin_dt,
                    )
                    h_pre[vname][sname] = hp
                    for s_idx in range(n_steps):
                        hd, st = gdn_decoder_layer_decode_step(
                            h_dec[vname][sname][s_idx],
                            lw,
                            cfg,
                            st,
                            gdn_compute_dtype=torch.float32,
                            mlp_compute_dtype=mlp_dt,
                            gdn_linear_compute_dtype=dec_lin_dt,
                        )
                        h_dec[vname][sname][s_idx] = hd
                    del st
                else:
                    assert isinstance(lw, AttnDecoderLayerWeights)
                    req_max = max(max_seq, plen + n_steps + 8)
                    kc = torch.zeros(
                        (req_max, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16
                    )
                    vc = torch.zeros_like(kc)
                    hp, kc, vc = attn_decoder_layer_prefill(
                        h_pre[vname][sname], lw, cfg, kc, vc, seq_pos=0, compute_dtype=attn_dt
                    )
                    h_pre[vname][sname] = hp
                    for s_idx in range(n_steps):
                        hd, kc, vc = attn_decoder_layer_decode_step(
                            h_dec[vname][sname][s_idx],
                            lw,
                            cfg,
                            kc,
                            vc,
                            seq_pos=plen + s_idx,
                            compute_dtype=attn_dt,
                        )
                        h_dec[vname][sname][s_idx] = hd
                    del kc, vc

            for vname, _, _, _, _ in variants[1:]:
                entry: dict[str, Any] = {
                    "layer": l_idx,
                    "type": lt,
                    "pre_vs_fp32": _compare_tensor_brief(
                        h_pre[vname][sname][-1:], h_pre["v1_fp32"][sname][-1:]
                    )["rel_l2"],
                    "pre_vs_bf16": _compare_tensor_brief(
                        h_pre[vname][sname][-1:], h_pre["v2_bf16"][sname][-1:]
                    )["rel_l2"],
                }
                for st_i in check_steps[sname]:
                    entry[f"d{st_i}_vs_fp32"] = _compare_tensor_brief(
                        h_dec[vname][sname][st_i], h_dec["v1_fp32"][sname][st_i]
                    )["rel_l2"]
                    entry[f"d{st_i}_vs_bf16"] = _compare_tensor_brief(
                        h_dec[vname][sname][st_i], h_dec["v2_bf16"][sname][st_i]
                    )["rel_l2"]
                per_layer_diff[sname][vname].append(entry)

        del lw
        release_host_memory()
        if (l_idx + 1) % 16 == 0 or l_idx == 0:
            print(f"[cpu-ablation] layer {l_idx}/63", flush=True)

    final_norm_w = loader.load_tensor("model.language_model.norm.weight")
    lm_head_w = loader.load_tensor("lm_head.weight")
    logits_summary: dict[str, dict[str, Any]] = {sname: {} for sname in target_steps}
    for sname in target_steps:
        g = goldens[sname]
        for vname, _, _, attn_dt, mlp_dt in variants:
            out_dt = torch.float32 if mlp_dt == torch.float32 else torch.bfloat16
            fn_w = final_norm_w.to(torch.float32)
            lm_w = lm_head_w.to(out_dt)

            def _to_logits(h: torch.Tensor) -> torch.Tensor:
                n = qwen3_rms_norm(
                    h[-1:].to(torch.float32),
                    fn_w,
                    eps=cfg.rms_norm_eps,
                    zero_centered=cfg.zero_centered_rmsnorm,
                ).to(out_dt)
                return torch.matmul(n, lm_w.t())

            pre_l = _to_logits(h_pre[vname][sname])
            pre_bf = eval_logits_metrics(pre_l, g["prefill_logits_bf16"])
            pre_fp = eval_logits_metrics(pre_l, g["prefill_logits"])
            dec_s: list[dict[str, Any]] = []
            for st_i in check_steps[sname]:
                dl = _to_logits(h_dec[vname][sname][st_i])
                db = eval_logits_metrics(dl, g["decode_logits_bf16"][st_i])
                df = eval_logits_metrics(dl, g["decode_logits"][st_i])
                dec_s.append({
                    "step": st_i,
                    "top1": int(torch.argmax(dl[-1].to(torch.float32)).item()),
                    "vs_bf16_rel": float(db["rel_l2"]),
                    "vs_bf16_cos": float(db["cos_sim"]),
                    "vs_bf16_argmax": bool(db["argmax_match"]),
                    "vs_fp32_rel": float(df["rel_l2"]),
                    "vs_fp32_cos": float(df["cos_sim"]),
                })
            logits_summary[sname][vname] = {
                "prefill_vs_bf16_rel": float(pre_bf["rel_l2"]),
                "prefill_vs_fp32_rel": float(pre_fp["rel_l2"]),
                "decode": dec_s,
            }
            print(f"[cpu-ablation] {sname} {vname}: pre_bf16={pre_bf['rel_l2']:.4f} dec={dec_s}", flush=True)
    del final_norm_w, lm_head_w
    release_host_memory()

    out_path = out_dir / "cpu_ablation_report.json"
    out_path.write_text(
        json.dumps({"logits_summary": logits_summary, "per_layer_diff": per_layer_diff}, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote CPU ablation report: {out_path}", flush=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose AIL P2-PERF numerical regressions")
    parser.add_argument(
        "--task",
        required=True,
        choices=("synth4", "step-a", "step-b-npu", "step-b-cpu", "cpu-ablation"),
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["mode_a_tmr", "mode_b_comp", "mode_c_layer"],
        choices=tuple(MODE_SPECS.keys()),
    )
    parser.add_argument(
        "--seqs",
        nargs="+",
        default=["perf_seq_id_134", "seq_t130", "seq_t17"],
        choices=("perf_seq_id_134", "seq_t130", "seq_t17"),
    )
    parser.add_argument("--device", default="1", choices=("1", "2"))
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--gen-steps", type=int, default=18)
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    parser.add_argument("--golden-dir", type=Path, default=DEFAULT_GOLDEN_CACHE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    parser.add_argument("--no-fp32", action="store_true")
    args = parser.parse_args()

    if args.task == "synth4":
        run_synth4(
            modes=args.modes,
            out_dir=args.out_dir,
            device_id=args.device,
            decode_steps=min(args.decode_steps, 4),
        )
    elif args.task == "step-a":
        run_step_a(
            modes=args.modes,
            seq_names=args.seqs,
            decode_steps=args.decode_steps,
            gen_steps=args.gen_steps,
            weights_dir=args.weights_dir,
            golden_dir=args.golden_dir,
            out_dir=args.out_dir,
            device_id=args.device,
        )
    elif args.task == "step-b-npu":
        run_step_b_npu(
            modes=args.modes,
            seq_names=args.seqs,
            capture_decode_steps=args.decode_steps,
            weights_dir=args.weights_dir,
            golden_dir=args.golden_dir,
            out_dir=args.out_dir,
            device_id=args.device,
        )
    elif args.task == "step-b-cpu":
        run_step_b_cpu(
            modes=args.modes,
            seq_names=args.seqs,
            decode_steps=args.decode_steps,
            weights_dir=args.weights_dir,
            golden_dir=args.golden_dir,
            out_dir=args.out_dir,
            include_fp32=not args.no_fp32,
        )
    elif args.task == "cpu-ablation":
        run_cpu_ablation(
            weights_dir=args.weights_dir,
            golden_dir=args.golden_dir,
            out_dir=args.out_dir,
        )


if __name__ == "__main__":
    main()
