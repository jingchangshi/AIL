"""5-Component T=1 microbenchmarks across TMR, percounter, and host_build_graph."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import traceback
from typing import Any, Callable

import torch

from ail.backends.pypto.attn_block import (
    make_attn_causal_gqa_gate_decode_kernel,
    make_attn_kv_proj_kernel,
    make_attn_o_proj_kernel,
    make_attn_q_proj_kernel,
    make_qk_norm_rope_kv_decode_kernel,
    make_rope_inv_freq_tensor,
)
from ail.backends.pypto.backend import PyPTOBackend
from ail.backends.pypto.gdn_block import (
    make_bf16_linear_kernel,
    make_gated_rmsnorm_kernel,
    make_out_proj_kernel,
)
from ail.backends.pypto.gdn_decode import make_gdn_decode_step_kernel
from ail.backends.pypto.mlp_norm import (
    make_residual_add_kernel,
    make_rmsnorm_kernel,
    make_swiglu_kernel,
)
from ail.backends.pypto.qwen3_8_runner import query_live_npu_hbm_info, resolve_physical_device_id
from ail.contracts.backend import BackendTarget, BufferHandle, BufferSpec, CompiledProgramHandle, ProgramSpec
from ail.models.qwen3_8_gdn.config import QWEN3_8_27B_GDN_CONFIG
from ail.models.qwen3_8_gdn.full_config import QWEN3_8_27B_FULL_CONFIG
from experiments.megakernel.timing import compute_distribution, parse_strace_invocations, parse_strace_rounds
from experiments.p2_perf.bench_baseline import _resolve_evidence_dir
from runners.config import load_runtime_config

REPO_ROOT = Path(__file__).resolve().parents[2]

RUNTIMES: tuple[str, ...] = (
    "tensormap_and_ringbuffer",
    "percounter",
    "host_build_graph",
)

COMPONENTS: tuple[str, ...] = (
    "rmsnorm_1x5120",
    "residual_add_1x5120",
    "gdn_core_fused_1launch",
    "gdn_mixer_7launch",
    "ffn_swiglu_4launch",
    "full_attn_6launch_kv134",
)


@dataclass
class _PreparedComponent:
    launches_per_round: int
    programs: dict[str, CompiledProgramHandle]
    buffers: list[BufferHandle]
    run_round: Callable[[], None]


def _rand_bf16(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.1).to(torch.bfloat16)


def _alloc_bf16(backend: PyPTOBackend, shape: tuple[int, ...], role: str, seed: int) -> BufferHandle:
    return backend.alloc_buffer(
        BufferSpec(shape, "bf16", role, zero_init=False),
        init_data=_rand_bf16(shape, seed),
    )


def _alloc_zero(backend: PyPTOBackend, shape: tuple[int, ...], dtype: str, role: str) -> BufferHandle:
    return backend.alloc_buffer(BufferSpec(shape, dtype, role, zero_init=True))


def _prepare_component(
    component: str,
    backend: PyPTOBackend,
    rt_name: str,
) -> _PreparedComponent:
    cfg = QWEN3_8_27B_FULL_CONFIG
    gdn_cfg = QWEN3_8_27B_GDN_CONFIG
    bufs: list[BufferHandle] = []

    if component == "rmsnorm_1x5120":
        x = _alloc_bf16(backend, (1, cfg.hidden_size), "io", 10)
        w = _alloc_bf16(backend, (cfg.hidden_size,), "weight", 11)
        y = _alloc_zero(backend, (1, cfg.hidden_size), "bf16", "io")
        bufs.extend([x, w, y])
        k = make_rmsnorm_kernel(1, cfg.hidden_size, eps=cfg.rms_norm_eps, zero_centered=True)
        prog = backend.register(
            backend.compile(
                ProgramSpec(f"bench_rms_{rt_name}", "rmsnorm_decode", "bf16", (1, cfg.hidden_size), (rt_name,)),
                k,
                (x, w, y),
            )
        )

        def _run() -> None:
            backend.run(prog, [x, w], [y])

        return _PreparedComponent(1, {"rmsnorm": prog}, bufs, _run)

    if component == "residual_add_1x5120":
        x = _alloc_bf16(backend, (1, cfg.hidden_size), "io", 20)
        y = _alloc_bf16(backend, (1, cfg.hidden_size), "io", 21)
        out = _alloc_zero(backend, (1, cfg.hidden_size), "bf16", "io")
        bufs.extend([x, y, out])
        k = make_residual_add_kernel(cfg.hidden_size)
        prog = backend.register(
            backend.compile(
                ProgramSpec(f"bench_res_{rt_name}", "residual_add", "bf16", (1, cfg.hidden_size), (rt_name,)),
                k,
                (x, y, out),
            )
        )

        def _run() -> None:
            backend.run(prog, [x, y], [out])

        return _PreparedComponent(1, {"res_add": prog}, bufs, _run)

    if component == "gdn_core_fused_1launch":
        qkv = _alloc_bf16(backend, (1, gdn_cfg.qkv_width), "io", 30)
        a_p = _alloc_bf16(backend, (1, gdn_cfg.linear_num_value_heads), "io", 31)
        b_p = _alloc_bf16(backend, (1, gdn_cfg.linear_num_value_heads), "io", 32)
        cw = _alloc_bf16(backend, (gdn_cfg.qkv_width, 1, gdn_cfg.linear_conv_kernel_dim), "weight", 33)
        al = _alloc_bf16(backend, (gdn_cfg.linear_num_value_heads,), "weight", 34)
        db = _alloc_bf16(backend, (gdn_cfg.linear_num_value_heads,), "weight", 35)
        cs = _alloc_zero(backend, (gdn_cfg.conv_state_rows, gdn_cfg.qkv_width), "fp32", "state")
        rs = _alloc_zero(
            backend,
            (gdn_cfg.linear_num_value_heads, gdn_cfg.linear_key_head_dim, gdn_cfg.linear_value_head_dim),
            "fp32",
            "state",
        )
        oo = _alloc_zero(backend, (1, gdn_cfg.value_width), "bf16", "io")
        bufs.extend([qkv, a_p, b_p, cw, al, db, cs, rs, oo])
        k = make_gdn_decode_step_kernel(gdn_cfg, out_dtype="bf16")
        prog = backend.register(
            backend.compile(
                ProgramSpec(f"bench_gdncore_{rt_name}", "gdn_decode_step", "bf16", (1, gdn_cfg.value_width), (rt_name,)),
                k,
                (qkv, a_p, b_p, cw, al, db, cs, rs, oo),
            )
        )

        def _run() -> None:
            backend.run(prog, [qkv, a_p, b_p, cw, al, db, cs, rs], [oo])

        return _PreparedComponent(1, {"gdn_core": prog}, bufs, _run)

    if component == "gdn_mixer_7launch":
        x = _alloc_bf16(backend, (1, cfg.hidden_size), "io", 40)
        w_qkv = _alloc_bf16(backend, (gdn_cfg.qkv_width, cfg.hidden_size), "weight", 41)
        w_z = _alloc_bf16(backend, (gdn_cfg.value_width, cfg.hidden_size), "weight", 42)
        w_a = _alloc_bf16(backend, (gdn_cfg.linear_num_value_heads, cfg.hidden_size), "weight", 43)
        w_b = _alloc_bf16(backend, (gdn_cfg.linear_num_value_heads, cfg.hidden_size), "weight", 44)
        cw = _alloc_bf16(backend, (gdn_cfg.qkv_width, 1, gdn_cfg.linear_conv_kernel_dim), "weight", 45)
        al = _alloc_bf16(backend, (gdn_cfg.linear_num_value_heads,), "weight", 46)
        db = _alloc_bf16(backend, (gdn_cfg.linear_num_value_heads,), "weight", 47)
        nw = _alloc_bf16(backend, (gdn_cfg.linear_value_head_dim,), "weight", 48)
        w_o = _alloc_bf16(backend, (cfg.hidden_size, gdn_cfg.value_width), "weight", 49)

        qkv = _alloc_zero(backend, (1, gdn_cfg.qkv_width), "bf16", "io")
        z = _alloc_zero(backend, (1, gdn_cfg.value_width), "bf16", "io")
        a_p = _alloc_zero(backend, (1, gdn_cfg.linear_num_value_heads), "bf16", "io")
        b_p = _alloc_zero(backend, (1, gdn_cfg.linear_num_value_heads), "bf16", "io")
        cs = _alloc_zero(backend, (gdn_cfg.conv_state_rows, gdn_cfg.qkv_width), "fp32", "state")
        rs = _alloc_zero(
            backend,
            (gdn_cfg.linear_num_value_heads, gdn_cfg.linear_key_head_dim, gdn_cfg.linear_value_head_dim),
            "fp32",
            "state",
        )
        oo = _alloc_zero(backend, (1, gdn_cfg.value_width), "bf16", "io")
        normed_o = _alloc_zero(backend, (1, gdn_cfg.value_width), "bf16", "io")
        out = _alloc_zero(backend, (1, cfg.hidden_size), "bf16", "io")
        bufs.extend([x, w_qkv, w_z, w_a, w_b, cw, al, db, nw, w_o, qkv, z, a_p, b_p, cs, rs, oo, normed_o, out])

        p_qkv = backend.register(
            backend.compile(
                ProgramSpec(f"bench_gdn_qkv_{rt_name}", "in_proj_qkv", "bf16", (1, cfg.hidden_size, gdn_cfg.qkv_width), (rt_name,)),
                make_bf16_linear_kernel(1, cfg.hidden_size, gdn_cfg.qkv_width, name="in_proj_qkv"),
                (x, w_qkv, qkv),
            )
        )
        p_z = backend.register(
            backend.compile(
                ProgramSpec(f"bench_gdn_z_{rt_name}", "in_proj_z", "bf16", (1, cfg.hidden_size, gdn_cfg.value_width), (rt_name,)),
                make_bf16_linear_kernel(1, cfg.hidden_size, gdn_cfg.value_width, name="in_proj_z"),
                (x, w_z, z),
            )
        )
        p_a = backend.register(
            backend.compile(
                ProgramSpec(f"bench_gdn_a_{rt_name}", "in_proj_a", "bf16", (1, cfg.hidden_size, gdn_cfg.linear_num_value_heads), (rt_name,)),
                make_bf16_linear_kernel(1, cfg.hidden_size, gdn_cfg.linear_num_value_heads, name="in_proj_a"),
                (x, w_a, a_p),
            )
        )
        p_b = backend.register(
            backend.compile(
                ProgramSpec(f"bench_gdn_b_{rt_name}", "in_proj_b", "bf16", (1, cfg.hidden_size, gdn_cfg.linear_num_value_heads), (rt_name,)),
                make_bf16_linear_kernel(1, cfg.hidden_size, gdn_cfg.linear_num_value_heads, name="in_proj_b"),
                (x, w_b, b_p),
            )
        )
        p_core = backend.register(
            backend.compile(
                ProgramSpec(f"bench_gdn_core7_{rt_name}", "gdn_decode_step", "bf16", (1, gdn_cfg.value_width), (rt_name,)),
                make_gdn_decode_step_kernel(gdn_cfg, out_dtype="bf16"),
                (qkv, a_p, b_p, cw, al, db, cs, rs, oo),
            )
        )
        p_gn = backend.register(
            backend.compile(
                ProgramSpec(f"bench_gdn_gn_{rt_name}", "gated_rmsnorm", "bf16", (1, gdn_cfg.value_width), (rt_name,)),
                make_gated_rmsnorm_kernel(1, gdn_cfg.linear_num_value_heads, gdn_cfg.linear_value_head_dim, eps=gdn_cfg.rms_norm_eps),
                (oo, z, nw, normed_o),
            )
        )
        p_o = backend.register(
            backend.compile(
                ProgramSpec(f"bench_gdn_o_{rt_name}", "out_proj", "bf16", (1, gdn_cfg.value_width, cfg.hidden_size), (rt_name,)),
                make_out_proj_kernel(1, gdn_cfg),
                (normed_o, w_o, out),
            )
        )

        def _run() -> None:
            backend.run(p_qkv, [x, w_qkv], [qkv])
            backend.run(p_z, [x, w_z], [z])
            backend.run(p_a, [x, w_a], [a_p])
            backend.run(p_b, [x, w_b], [b_p])
            backend.run(p_core, [qkv, a_p, b_p, cw, al, db, cs, rs], [oo])
            backend.run(p_gn, [oo, z, nw], [normed_o])
            backend.run(p_o, [normed_o, w_o], [out])

        return _PreparedComponent(
            7,
            {
                "in_proj_qkv": p_qkv,
                "in_proj_z": p_z,
                "in_proj_a": p_a,
                "in_proj_b": p_b,
                "gdn_core": p_core,
                "gated_rmsnorm": p_gn,
                "out_proj": p_o,
            },
            bufs,
            _run,
        )

    if component == "ffn_swiglu_4launch":
        x = _alloc_bf16(backend, (1, cfg.hidden_size), "io", 50)
        w_gate = _alloc_bf16(backend, (cfg.intermediate_size, cfg.hidden_size), "weight", 51)
        w_up = _alloc_bf16(backend, (cfg.intermediate_size, cfg.hidden_size), "weight", 52)
        w_down = _alloc_bf16(backend, (cfg.hidden_size, cfg.intermediate_size), "weight", 53)
        gate = _alloc_zero(backend, (1, cfg.intermediate_size), "bf16", "io")
        up = _alloc_zero(backend, (1, cfg.intermediate_size), "bf16", "io")
        swig = _alloc_zero(backend, (1, cfg.intermediate_size), "bf16", "io")
        out = _alloc_zero(backend, (1, cfg.hidden_size), "bf16", "io")
        bufs.extend([x, w_gate, w_up, w_down, gate, up, swig, out])

        p_gate = backend.register(
            backend.compile(
                ProgramSpec(f"bench_ffn_gate_{rt_name}", "gate_proj", "bf16", (1, cfg.hidden_size, cfg.intermediate_size), (rt_name,)),
                make_bf16_linear_kernel(1, cfg.hidden_size, cfg.intermediate_size, name="ffn_gate"),
                (x, w_gate, gate),
            )
        )
        p_up = backend.register(
            backend.compile(
                ProgramSpec(f"bench_ffn_up_{rt_name}", "up_proj", "bf16", (1, cfg.hidden_size, cfg.intermediate_size), (rt_name,)),
                make_bf16_linear_kernel(1, cfg.hidden_size, cfg.intermediate_size, name="ffn_up"),
                (x, w_up, up),
            )
        )
        p_sw = backend.register(
            backend.compile(
                ProgramSpec(f"bench_ffn_sw_{rt_name}", "swiglu", "bf16", (1, cfg.intermediate_size), (rt_name,)),
                make_swiglu_kernel(cfg.intermediate_size),
                (gate, up, swig),
            )
        )
        p_down = backend.register(
            backend.compile(
                ProgramSpec(f"bench_ffn_down_{rt_name}", "down_proj", "bf16", (1, cfg.intermediate_size, cfg.hidden_size), (rt_name,)),
                make_bf16_linear_kernel(1, cfg.intermediate_size, cfg.hidden_size, name="ffn_down"),
                (swig, w_down, out),
            )
        )

        def _run() -> None:
            backend.run(p_gate, [x, w_gate], [gate])
            backend.run(p_up, [x, w_up], [up])
            backend.run(p_sw, [gate, up], [swig])
            backend.run(p_down, [swig, w_down], [out])

        return _PreparedComponent(
            4,
            {"gate_proj": p_gate, "up_proj": p_up, "swiglu": p_sw, "down_proj": p_down},
            bufs,
            _run,
        )

    if component == "full_attn_6launch_kv134":
        max_seq = 256
        seq_pos = 133  # kv_len = seq_pos + 1 = 134
        x = _alloc_bf16(backend, (1, cfg.hidden_size), "io", 60)
        w_q = _alloc_bf16(backend, (cfg.q_gate_width, cfg.hidden_size), "weight", 61)
        w_k = _alloc_bf16(backend, (cfg.kv_width, cfg.hidden_size), "weight", 62)
        w_v = _alloc_bf16(backend, (cfg.kv_width, cfg.hidden_size), "weight", 63)
        w_o = _alloc_bf16(backend, (cfg.hidden_size, cfg.q_width), "weight", 64)
        qn_w = _alloc_bf16(backend, (cfg.head_dim,), "weight", 65)
        kn_w = _alloc_bf16(backend, (cfg.head_dim,), "weight", 66)
        inv_freq = backend.alloc_buffer(
            BufferSpec((1, cfg.rotary_dim // 2), "fp32", "weight", zero_init=False),
            init_data=make_rope_inv_freq_tensor(cfg),
        )
        qg = _alloc_zero(backend, (1, cfg.q_gate_width), "bf16", "io")
        k_raw = _alloc_zero(backend, (1, cfg.kv_width), "bf16", "io")
        v_raw = _alloc_zero(backend, (1, cfg.kv_width), "bf16", "io")
        q_rot = _alloc_zero(backend, (1, cfg.q_width), "bf16", "io")
        attn_o = _alloc_zero(backend, (1, cfg.q_width), "bf16", "io")
        out = _alloc_zero(backend, (1, cfg.hidden_size), "bf16", "io")
        kc = _alloc_zero(backend, (max_seq, cfg.num_key_value_heads, cfg.head_dim), "bf16", "state")
        vc = _alloc_zero(backend, (max_seq, cfg.num_key_value_heads, cfg.head_dim), "bf16", "state")
        bufs.extend([x, w_q, w_k, w_v, w_o, qn_w, kn_w, inv_freq, qg, k_raw, v_raw, q_rot, attn_o, out, kc, vc])

        p_q = backend.register(
            backend.compile(
                ProgramSpec(f"bench_attn_q_{rt_name}", "attn_q_proj", "bf16", (1, cfg.hidden_size, cfg.q_gate_width), (rt_name,)),
                make_attn_q_proj_kernel(1, cfg),
                (x, w_q, qg),
            )
        )
        p_k = backend.register(
            backend.compile(
                ProgramSpec(f"bench_attn_k_{rt_name}", "attn_k_proj", "bf16", (1, cfg.hidden_size, cfg.kv_width), (rt_name,)),
                make_attn_kv_proj_kernel(1, cfg),
                (x, w_k, k_raw),
            )
        )
        p_v = backend.register(
            backend.compile(
                ProgramSpec(f"bench_attn_v_{rt_name}", "attn_v_proj", "bf16", (1, cfg.hidden_size, cfg.kv_width), (rt_name,)),
                make_attn_kv_proj_kernel(1, cfg),
                (x, w_v, v_raw),
            )
        )
        p_rope = backend.register(
            backend.compile(
                ProgramSpec(f"bench_attn_rope_{rt_name}", "qk_norm_rope_kv", "bf16", (1, max_seq), (rt_name,)),
                make_qk_norm_rope_kv_decode_kernel(cfg, max_seq=max_seq),
                (qg, k_raw, v_raw, qn_w, kn_w, inv_freq, seq_pos, q_rot, kc, vc),
            )
        )
        p_gqa = backend.register(
            backend.compile(
                ProgramSpec(f"bench_attn_gqa_{rt_name}", "causal_gqa_gate", "bf16", (1, max_seq), (rt_name,)),
                make_attn_causal_gqa_gate_decode_kernel(cfg, max_seq=max_seq),
                (q_rot, qg, kc, vc, seq_pos, attn_o),
            )
        )
        p_o = backend.register(
            backend.compile(
                ProgramSpec(f"bench_attn_o_{rt_name}", "attn_o_proj", "bf16", (1, cfg.q_width, cfg.hidden_size), (rt_name,)),
                make_attn_o_proj_kernel(1, cfg),
                (attn_o, w_o, out),
            )
        )

        def _run() -> None:
            backend.run(p_q, [x, w_q], [qg])
            backend.run(p_k, [x, w_k], [k_raw])
            backend.run(p_v, [x, w_v], [v_raw])
            backend.run(p_rope, [qg, k_raw, v_raw, qn_w, kn_w, inv_freq, seq_pos, q_rot, kc, vc])
            backend.run(p_gqa, [q_rot, qg, kc, vc, seq_pos], [attn_o])
            backend.run(p_o, [attn_o, w_o], [out])

        return _PreparedComponent(
            6,
            {"q_proj": p_q, "k_proj": p_k, "v_proj": p_v, "qk_norm_rope_kv": p_rope, "causal_gqa_gate": p_gqa, "o_proj": p_o},
            bufs,
            _run,
        )

    raise ValueError(f"Unknown component {component!r}")


def benchmark_component_runtime(
    component: str,
    rt_name: str,
    *,
    warmup: int = 5,
    rounds: int = 20,
    evidence_dir: Path,
    device_id: int = 0,
) -> dict[str, Any]:
    """Compile, run warmup+rounds under `[STRACE]`, and parse via `StraceRoundSeries`."""
    strace_log = evidence_dir / f"comp_{component}_{rt_name}_strace.log"
    # Simpler ChipWorker reads log_level() during PyPTOBackend initialization, so
    # enable timing log level before constructing PyPTOBackend.
    try:
        from pypto.runtime import configure_log

        configure_log("timing")
    except Exception:
        pass
    backend = PyPTOBackend(
        target=BackendTarget(
            backend_type="ascend950",
            execution_mode="onboard",
            runtime_kind=rt_name,
            device_id=device_id,
        ),
        compile_root=evidence_dir / "build_output" / f"{component}_{rt_name}",
        save_kernels=False,
    )
    try:
        prep = _prepare_component(component, backend, rt_name)
        pre_stats = dict(backend.stats())
        with backend.strace_session(strace_log):
            for _ in range(warmup + rounds):
                prep.run_round()
        post_stats = dict(backend.stats())
        h2d_delta = int(post_stats.get("h2d_bytes", 0)) - int(pre_stats.get("h2d_bytes", 0))
        d2h_delta = int(post_stats.get("d2h_bytes", 0)) - int(pre_stats.get("d2h_bytes", 0))

        log_text = strace_log.read_text(encoding="utf-8", errors="replace")
        series = parse_strace_rounds(
            log_text,
            warmup=warmup,
            rounds=rounds,
            launches_per_round=prep.launches_per_round,
        )
        invs = parse_strace_invocations(log_text)
        measured_invs = invs[warmup * prep.launches_per_round :]
        bind_rounds: list[float] = []
        stage_rounds: list[float] = []
        prep_rounds: list[float] = []
        for r in range(rounds):
            chunk = measured_invs[r * prep.launches_per_round : (r + 1) * prep.launches_per_round]
            bind_rounds.append(sum(i.bind_us or 0.0 for i in chunk))
            stage_rounds.append(sum(i.stage_inputs_us or 0.0 for i in chunk))
            prep_rounds.append(sum(i.prepare_execution_us or 0.0 for i in chunk))

        stats_summary = series.stats_dict()
        return {
            "component": component,
            "runtime": rt_name,
            "status": "PASS",
            "launches_per_round": prep.launches_per_round,
            "warmup": warmup,
            "rounds": rounds,
            "steady_h2d_bytes": h2d_delta,
            "steady_d2h_bytes": d2h_delta,
            "aicpu_dlopen_count": int(post_stats.get("aicpu_dlopen_count", 0)),
            "host_dlopen_count": int(post_stats.get("host_dlopen_count", 0)),
            "strace_log_path": str(strace_log),
            "timing_us": stats_summary,
            "dispatch_sub_us": {
                "bind_us": compute_distribution(bind_rounds).to_dict(),
                "stage_inputs_us": compute_distribution(stage_rounds).to_dict(),
                "prepare_execution_us": compute_distribution(prep_rounds).to_dict(),
            },
        }
    except Exception as exc:
        return {
            "component": component,
            "runtime": rt_name,
            "status": "FAIL",
            "strace_log_path": str(strace_log) if strace_log.exists() else None,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "traceback_tail": traceback.format_exc().splitlines()[-12:],
        }
    finally:
        backend.close()


def run_component_microbenchmarks(
    *,
    warmup: int = 5,
    rounds: int = 20,
    evidence_dir: Path | None = None,
    components: tuple[str, ...] = COMPONENTS,
    runtimes: tuple[str, ...] = RUNTIMES,
) -> dict[str, Any]:
    """Run all `(component, runtime)` microbenchmarks on solo Ascend950 PR."""
    ev_dir = evidence_dir or _resolve_evidence_dir()
    ev_dir.mkdir(parents=True, exist_ok=True)
    rt_cfg = load_runtime_config(repo_root=REPO_ROOT)
    phys_id = resolve_physical_device_id(rt_cfg.logical_device_id)
    hbm_info = query_live_npu_hbm_info(phys_id)

    try:
        from pypto.runtime import configure_log, log_level

        prior_log_level: int | str | None = log_level()
    except Exception:
        prior_log_level = None

    results: list[dict[str, Any]] = []
    try:
        for comp in components:
            for rt_name in runtimes:
                res = benchmark_component_runtime(
                    comp,
                    rt_name,
                    warmup=warmup,
                    rounds=rounds,
                    evidence_dir=ev_dir,
                    device_id=rt_cfg.logical_device_id,
                )
                results.append(res)
                print(
                    f"COMP_MICROBENCH component={comp} runtime={rt_name} status={res['status']}",
                    flush=True,
                )
    finally:
        if prior_log_level is not None:
            try:
                from pypto.runtime import configure_log

                configure_log(prior_log_level)
            except Exception:
                pass

    tmr_results = [r for r in results if r["runtime"] == "tensormap_and_ringbuffer"]
    tmr_all_passed = bool(tmr_results) and all(r["status"] == "PASS" for r in tmr_results)
    return {
        "status": "PASS" if tmr_all_passed else "FAIL",
        "passed": tmr_all_passed,
        "device_logical_id": rt_cfg.logical_device_id,
        "device_physical_id": phys_id,
        "device_occupancy": hbm_info.occupancy,
        "warmup": warmup,
        "rounds": rounds,
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="5-component T=1 Ascend950 PR microbenchmark matrix")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--evidence-dir", type=str, default=None)
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args(argv)

    ev_dir = _resolve_evidence_dir(args.evidence_dir)
    report = run_component_microbenchmarks(
        warmup=args.warmup,
        rounds=args.rounds,
        evidence_dir=ev_dir,
    )
    out_path = Path(args.json_out) if args.json_out else (ev_dir / "components_microbench_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.json_out:
        mirror = ev_dir / "components_microbench_report.json"
        if mirror.resolve() != out_path.resolve():
            mirror.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
