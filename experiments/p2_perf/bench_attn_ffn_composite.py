"""P2-PERF R2 Ascend950 [STRACE] benchmark for Attention, FFN Step 1 vs Step 2, and Full Decoder Layer composition."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
import traceback
from typing import Any, Callable

import torch

from ail.backends.pypto.attn_block import PyPTOAttnBlock
from ail.backends.pypto.attn_runner import AttnWeightHandles
from ail.backends.pypto.backend import PyPTOBackend
from ail.backends.pypto.decoder_layer import (
    ResidentAttnLayerWeights,
    ResidentDecoderNormWeights,
    ResidentGdnLayerWeights,
    ResidentGdnWeights,
)
from ail.backends.pypto.layer_composite import PyPTOCompositeLayerExecutor
from ail.backends.pypto.mlp_norm import (
    PyPTOMlpNormRunner,
    ResidentMlpWeights,
    pack_ffn_gate_up_weights,
)
from ail.backends.pypto.qwen3_8_runner import query_live_npu_hbm_info, resolve_physical_device_id
from ail.contracts.backend import BackendTarget, BufferHandle, BufferSpec, CompiledProgramHandle
from ail.models.qwen3_8_gdn.full_config import QWEN3_8_27B_FULL_CONFIG
from experiments.megakernel.timing import (
    compute_distribution,
    parse_strace_invocations,
    parse_strace_rounds,
)
from experiments.p2_perf.bench_baseline import _resolve_evidence_dir
from runners.config import load_runtime_config

REPO_ROOT = Path(__file__).resolve().parents[2]

RUNTIMES: tuple[str, ...] = (
    "tensormap_and_ringbuffer",
    "percounter",
    "host_build_graph",
)

BENCH_CASES: tuple[str, ...] = (
    "attn_comp_1launch_t1_kv134",
    "attn_comp_1launch_prefill64",
    "ffn_step1_1launch_t1",
    "ffn_step2_shared_1launch_t1",
    "ffn_step2_packed_1launch_t1",
    "ffn_step2_post_norm_ffn_t1",
    "res_add_rmsnorm_1launch_t1",
    "ffn_step2_shared_prefill64",
    "gdn_decoder_layer_1launch_t1",
    "attn_decoder_layer_1launch_t1_kv134",
    "gdn_decoder_layer_1launch_prefill64",
    "attn_decoder_layer_1launch_prefill64",
)


@dataclass
class _PreparedBench:
    launches_per_round: int
    programs: dict[str, CompiledProgramHandle]
    run_round: Callable[[], None]
    cleanup: Callable[[], None]
    extra_metadata: dict[str, Any]


def _rand_bf16(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.1).to(torch.bfloat16)


def _alloc_bf16(backend: PyPTOBackend, shape: tuple[int, ...], role: str, seed: int) -> BufferHandle:
    return backend.alloc_buffer(
        BufferSpec(shape, "bf16", role, zero_init=False), init_data=_rand_bf16(shape, seed)
    )


def _alloc_zero(backend: PyPTOBackend, shape: tuple[int, ...], dtype: str, role: str) -> BufferHandle:
    return backend.alloc_buffer(BufferSpec(shape, dtype, role, zero_init=True))


def _alloc_attn_weights(backend: PyPTOBackend, seed_base: int) -> AttnWeightHandles:
    c = QWEN3_8_27B_FULL_CONFIG
    return AttnWeightHandles(
        q_proj=_alloc_bf16(backend, (c.q_gate_width, c.hidden_size), "weight", seed_base + 1),
        k_proj=_alloc_bf16(backend, (c.kv_width, c.hidden_size), "weight", seed_base + 2),
        v_proj=_alloc_bf16(backend, (c.kv_width, c.hidden_size), "weight", seed_base + 3),
        o_proj=_alloc_bf16(backend, (c.hidden_size, c.q_width), "weight", seed_base + 4),
        q_norm=_alloc_bf16(backend, (c.head_dim,), "weight", seed_base + 5),
        k_norm=_alloc_bf16(backend, (c.head_dim,), "weight", seed_base + 6),
    )


def _alloc_mlp_weights(backend: PyPTOBackend, seed_base: int) -> ResidentMlpWeights:
    c = QWEN3_8_27B_FULL_CONFIG
    return ResidentMlpWeights(
        gate_proj=_alloc_bf16(backend, (c.intermediate_size, c.hidden_size), "weight", seed_base + 1),
        up_proj=_alloc_bf16(backend, (c.intermediate_size, c.hidden_size), "weight", seed_base + 2),
        down_proj=_alloc_bf16(backend, (c.hidden_size, c.intermediate_size), "weight", seed_base + 3),
    )


def _alloc_gdn_weights(backend: PyPTOBackend, seed_base: int) -> ResidentGdnWeights:
    g = QWEN3_8_27B_FULL_CONFIG.gdn_config
    return ResidentGdnWeights(
        in_proj_qkv=_alloc_bf16(backend, (g.qkv_width, g.hidden_size), "weight", seed_base + 1),
        in_proj_z=_alloc_bf16(backend, (g.value_width, g.hidden_size), "weight", seed_base + 2),
        in_proj_a=_alloc_bf16(backend, (g.linear_num_value_heads, g.hidden_size), "weight", seed_base + 3),
        in_proj_b=_alloc_bf16(backend, (g.linear_num_value_heads, g.hidden_size), "weight", seed_base + 4),
        conv1d_weight=_alloc_bf16(backend, (g.qkv_width, 1, g.linear_conv_kernel_dim), "weight", seed_base + 5),
        a_log=_alloc_bf16(backend, (g.linear_num_value_heads,), "weight", seed_base + 6),
        dt_bias=_alloc_bf16(backend, (g.linear_num_value_heads,), "weight", seed_base + 7),
        norm_weight=_alloc_bf16(backend, (g.linear_value_head_dim,), "weight", seed_base + 8),
        out_proj=_alloc_bf16(backend, (g.hidden_size, g.value_width), "weight", seed_base + 9),
    )


def _prepare_case(case_name: str, backend: PyPTOBackend, rt_name: str) -> _PreparedBench:
    c = QWEN3_8_27B_FULL_CONFIG
    g = c.gdn_config
    bufs: list[BufferHandle] = []
    extra: dict[str, Any] = {}

    if case_name in ("attn_comp_1launch_t1_kv134", "attn_comp_1launch_prefill64"):
        max_seq = 256
        block = PyPTOAttnBlock(backend, c, runtime=rt_name)
        aw = _alloc_attn_weights(backend, 100)
        bufs.extend(aw.all_handles())
        kc = _alloc_zero(backend, (max_seq, c.num_key_value_heads, c.head_dim), "bf16", "state")
        vc = _alloc_zero(backend, (max_seq, c.num_key_value_heads, c.head_dim), "bf16", "state")
        bufs.extend((kc, vc))
        is_dec = case_name == "attn_comp_1launch_t1_kv134"
        tokens = 1 if is_dec else 64
        x = _alloc_bf16(backend, (tokens, c.hidden_size), "io", 110)
        out = _alloc_zero(backend, (tokens, c.hidden_size), "bf16", "io")
        bufs.extend((x, out))
        if is_dec:
            block.prepare_composite_decode(max_seq=max_seq)
            run_fn = lambda: block.run_composite_decode_step(
                x=x,
                q_proj_w=aw.q_proj,
                k_proj_w=aw.k_proj,
                v_proj_w=aw.v_proj,
                o_proj_w=aw.o_proj,
                q_norm_w=aw.q_norm,
                k_norm_w=aw.k_norm,
                k_cache=kc,
                v_cache=vc,
                out_buf=out,
                seq_pos=133,
            )
        else:
            block.prepare_composite_prefill(chunk_tokens=64, max_seq=max_seq)
            run_fn = lambda: block.run_composite_prefill_chunk(
                x=x,
                q_proj_w=aw.q_proj,
                k_proj_w=aw.k_proj,
                v_proj_w=aw.v_proj,
                o_proj_w=aw.o_proj,
                q_norm_w=aw.q_norm,
                k_norm_w=aw.k_norm,
                k_cache=kc,
                v_cache=vc,
                out_buf=out,
                seq_pos=0,
                valid_t=64,
            )
        progs = block.registered_programs()

        def _cleanup_attn() -> None:
            for b in bufs:
                if b.is_valid:
                    backend.free_buffer(b)

        return _PreparedBench(1, progs, run_fn, _cleanup_attn, extra)

    if case_name in (
        "ffn_step1_1launch_t1",
        "ffn_step2_shared_1launch_t1",
        "ffn_step2_packed_1launch_t1",
        "ffn_step2_post_norm_ffn_t1",
        "res_add_rmsnorm_1launch_t1",
        "ffn_step2_shared_prefill64",
    ):
        mlp_r = PyPTOMlpNormRunner(backend, c, runtime=rt_name, prefill_chunk_tokens=64, use_composite=True)
        tokens = 64 if case_name == "ffn_step2_shared_prefill64" else 1
        mw = _alloc_mlp_weights(backend, 200)
        bufs.extend(mw.all_handles())
        x = _alloc_bf16(backend, (tokens, c.hidden_size), "io", 210)
        res = _alloc_bf16(backend, (tokens, c.hidden_size), "io", 211)
        out = _alloc_zero(backend, (tokens, c.hidden_size), "bf16", "io")
        bufs.extend((x, res, out))

        if case_name == "ffn_step1_1launch_t1":
            mlp_r._ensure_composite_mlp_program(tokens, variant="step1", with_residual=True)
            run_fn = lambda: mlp_r.run_swiglu_mlp_composite(x, mw, out, residual=res, variant="step1")
        elif case_name in ("ffn_step2_shared_1launch_t1", "ffn_step2_shared_prefill64"):
            mlp_r._ensure_composite_mlp_program(tokens, variant="shared_input", with_residual=True)
            run_fn = lambda: mlp_r.run_swiglu_mlp_composite(
                x, mw, out, residual=res, variant="shared_input"
            )
        elif case_name == "ffn_step2_packed_1launch_t1":
            wg_h = _rand_bf16((c.intermediate_size, c.hidden_size), 221)
            wu_h = _rand_bf16((c.intermediate_size, c.hidden_size), 222)
            t_pk = time.perf_counter()
            packed_h = pack_ffn_gate_up_weights(wg_h, wu_h)
            pack_ms = (time.perf_counter() - t_pk) * 1000.0
            packed_b = backend.alloc_buffer(
                BufferSpec(tuple(packed_h.shape), "bf16", "weight"), init_data=packed_h
            )
            bufs.append(packed_b)
            packed_bytes = int(packed_h.numel() * packed_h.element_size())
            extra = {
                "weight_packing_disclosure": {
                    "layout": "[inter // n_tile, 2, n_tile, hidden] -> [2*inter, hidden] (n_tile=128)",
                    "packed_tensor_bytes": packed_bytes,
                    "net_extra_hbm_bytes_if_replacing": 0,
                    "extra_hbm_bytes_if_coexisting": packed_bytes,
                    "host_pack_time_ms": pack_ms,
                }
            }
            mlp_r._ensure_composite_mlp_program(tokens, variant="packed", with_residual=True)
            run_fn = lambda: mlp_r.run_swiglu_mlp_composite(
                x, mw, out, residual=res, packed_gate_up=packed_b, variant="packed"
            )
        elif case_name == "ffn_step2_post_norm_ffn_t1":
            nw = _alloc_bf16(backend, (c.hidden_size,), "weight", 230)
            bufs.append(nw)
            mlp_r._ensure_composite_mlp_program(tokens, variant="post_norm_ffn", with_residual=True)
            run_fn = lambda: mlp_r.run_post_norm_ffn(x, nw, mw, out, with_residual=True)
        else:
            nw = _alloc_bf16(backend, (c.hidden_size,), "weight", 231)
            nrm_out = _alloc_zero(backend, (tokens, c.hidden_size), "bf16", "io")
            bufs.extend((nw, nrm_out))
            mlp_r._ensure_residual_add_rmsnorm_program(tokens, zero_centered=True)
            run_fn = lambda: mlp_r.run_residual_add_rmsnorm(x, res, nw, out, nrm_out, zero_centered=True)

        progs = mlp_r.registered_program_handles()

        def _cleanup_mlp() -> None:
            for b in bufs:
                if b.is_valid:
                    backend.free_buffer(b)
            mlp_r.close()

        return _PreparedBench(1, progs, run_fn, _cleanup_mlp, extra)

    # Full Decoder Layer cases
    max_seq = 256
    layer_exec = PyPTOCompositeLayerExecutor(
        backend, c, max_seq=max_seq, chunk_tokens=64, runtime=rt_name
    )
    norms = ResidentDecoderNormWeights(
        input_layernorm=_alloc_bf16(backend, (c.hidden_size,), "weight", 301),
        post_attention_layernorm=_alloc_bf16(backend, (c.hidden_size,), "weight", 302),
    )
    mlp_w = _alloc_mlp_weights(backend, 310)
    bufs.extend((norms.input_layernorm, norms.post_attention_layernorm, *mlp_w.all_handles()))
    is_dec = case_name.endswith("_t1") or case_name.endswith("_t1_kv134")
    tokens = 1 if is_dec else 64
    x = _alloc_bf16(backend, (tokens, c.hidden_size), "io", 320)
    out = _alloc_zero(backend, (tokens, c.hidden_size), "bf16", "io")
    bufs.extend((x, out))

    if case_name.startswith("gdn_decoder_layer"):
        gdn_w = _alloc_gdn_weights(backend, 330)
        bufs.extend(gdn_w.all_handles())
        lw_g = ResidentGdnLayerWeights(norms=norms, linear_attn=gdn_w, mlp=mlp_w)
        cs = _alloc_zero(backend, (g.linear_conv_kernel_dim - 1, g.qkv_width), "fp32", "state")
        rs = _alloc_zero(
            backend,
            (g.linear_num_value_heads, g.linear_key_head_dim, g.linear_value_head_dim),
            "fp32",
            "state",
        )
        bufs.extend((cs, rs))
        if is_dec:
            layer_exec.prepare_decode()
            run_fn = lambda: layer_exec.run_gdn_layer_decode_step(
                x, lw_g, conv_state=cs, recurrent_state=rs, out_buf=out, return_device_buffer=True
            )
        else:
            layer_exec.prepare_prefill()
            run_fn = lambda: layer_exec.run_gdn_layer_prefill_chunk(
                x, lw_g, conv_state=cs, recurrent_state=rs, valid_t=64, out_buf=out, return_device_buffer=True
            )
    else:
        attn_w = _alloc_attn_weights(backend, 340)
        bufs.extend(attn_w.all_handles())
        lw_a = ResidentAttnLayerWeights(norms=norms, self_attn=attn_w, mlp=mlp_w)
        kc = _alloc_zero(backend, (max_seq, c.num_key_value_heads, c.head_dim), "bf16", "state")
        vc = _alloc_zero(backend, (max_seq, c.num_key_value_heads, c.head_dim), "bf16", "state")
        bufs.extend((kc, vc))
        if is_dec:
            layer_exec.prepare_decode()
            run_fn = lambda: layer_exec.run_attn_layer_decode_step(
                x, lw_a, k_cache=kc, v_cache=vc, seq_pos=133, out_buf=out, return_device_buffer=True
            )
        else:
            layer_exec.prepare_prefill()
            run_fn = lambda: layer_exec.run_attn_layer_prefill_chunk(
                x, lw_a, k_cache=kc, v_cache=vc, seq_pos=0, valid_t=64, out_buf=out, return_device_buffer=True
            )

    progs = layer_exec.registered_programs()
    is_gdn_prefill = (not is_dec) and case_name.startswith("gdn_decoder_layer")
    launches_per_round = (
        2 if (is_gdn_prefill and rt_name == "tensormap_and_ringbuffer") else 1
    )
    if is_gdn_prefill:
        extra["gdn_prefill_granularity"] = (
            "2-launch split (TMR single-scope race mitigation)"
            if rt_name == "tensormap_and_ringbuffer"
            else "1-launch single program"
        )

    def _cleanup_layer() -> None:
        for b in bufs:
            if b.is_valid:
                backend.free_buffer(b)
        layer_exec.close()

    return _PreparedBench(launches_per_round, progs, run_fn, _cleanup_layer, extra)


def benchmark_case_runtime(
    case_name: str,
    rt_name: str,
    *,
    warmup: int,
    rounds: int,
    evidence_dir: Path,
    device_id: int,
) -> dict[str, Any]:
    strace_dir = evidence_dir / "strace"
    strace_dir.mkdir(parents=True, exist_ok=True)
    strace_log = strace_dir / f"{case_name}__{rt_name}.log"

    backend = PyPTOBackend(
        target=BackendTarget(
            backend_type="ascend950",
            execution_mode="onboard",
            runtime_kind=rt_name,
            device_id=device_id,
        ),
        compile_root=evidence_dir / "build_output" / f"{case_name}_{rt_name}",
        save_kernels=False,
    )
    prep: _PreparedBench | None = None
    try:
        prep = _prepare_case(case_name, backend, rt_name)
        pre_stats = dict(backend.stats())
        with backend.strace_session(strace_log):
            for _ in range(warmup + rounds):
                prep.run_round()
        post_stats = dict(backend.stats())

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
        host_med = float(stats_summary["host_wall_us"]["median"])
        dev_stats = stats_summary.get("device_wall_us")
        dev_med = float(dev_stats["median"]) if isinstance(dev_stats, dict) else None
        aicore_stats = stats_summary.get("aicore_wall_us")
        aicore_med = float(aicore_stats["median"]) if isinstance(aicore_stats, dict) else None
        aicore_util_pct = (
            round(100.0 * aicore_med / dev_med, 2)
            if (aicore_med is not None and dev_med and dev_med > 0.0)
            else None
        )

        out: dict[str, Any] = {
            "case": case_name,
            "runtime": rt_name,
            "status": "PASS",
            "launches_per_round": prep.launches_per_round,
            "registered_program_count": len(prep.programs),
            "program_ids": sorted(prep.programs.keys()),
            "warmup": warmup,
            "rounds": rounds,
            "steady_h2d_bytes": int(post_stats.get("h2d_bytes", 0)) - int(pre_stats.get("h2d_bytes", 0)),
            "steady_d2h_bytes": int(post_stats.get("d2h_bytes", 0)) - int(pre_stats.get("d2h_bytes", 0)),
            "aicore_over_dev_pct": aicore_util_pct,
            "dispatch_overhead_us_median": (
                round(host_med - dev_med, 2) if dev_med is not None else None
            ),
            "strace_log_path": str(strace_log),
            "timing_us": stats_summary,
            "dispatch_sub_us": {
                "bind_us": compute_distribution(bind_rounds).to_dict(),
                "stage_inputs_us": compute_distribution(stage_rounds).to_dict(),
                "prepare_execution_us": compute_distribution(prep_rounds).to_dict(),
            },
        }
        out.update(prep.extra_metadata)
        return out
    except Exception as exc:
        return {
            "case": case_name,
            "runtime": rt_name,
            "status": "FAIL",
            "strace_log_path": str(strace_log) if strace_log.exists() else None,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "traceback_tail": traceback.format_exc().splitlines()[-12:],
        }
    finally:
        if prep is not None:
            try:
                prep.cleanup()
            except Exception:
                pass
        backend.close()


def run_composite_benchmarks(
    *,
    warmup: int = 5,
    rounds: int = 20,
    evidence_dir: Path | None = None,
    cases: tuple[str, ...] = BENCH_CASES,
    runtimes: tuple[str, ...] = RUNTIMES,
) -> dict[str, Any]:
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
        for case_name in cases:
            for rt_name in runtimes:
                res = benchmark_case_runtime(
                    case_name,
                    rt_name,
                    warmup=warmup,
                    rounds=rounds,
                    evidence_dir=ev_dir,
                    device_id=rt_cfg.logical_device_id,
                )
                results.append(res)
                t_info = res.get("timing_us", {})
                hw_v = t_info.get("host_wall_us") if isinstance(t_info, dict) else None
                dw_v = t_info.get("device_wall_us") if isinstance(t_info, dict) else None
                aw_v = t_info.get("aicore_wall_us") if isinstance(t_info, dict) else None
                hw = hw_v.get("median") if isinstance(hw_v, dict) else None
                dw = dw_v.get("median") if isinstance(dw_v, dict) else None
                aw = aw_v.get("median") if isinstance(aw_v, dict) else None
                print(
                    f"R2_BENCH case={case_name} runtime={rt_name} status={res['status']} "
                    f"host_us={hw} dev_us={dw} aicore_us={aw}",
                    flush=True,
                )
    finally:
        if prior_log_level is not None:
            try:
                from pypto.runtime import configure_log

                configure_log(prior_log_level)
            except Exception:
                pass

    all_passed = bool(results) and all(r["status"] == "PASS" for r in results)
    return {
        "status": "PASS" if all_passed else "FAIL",
        "passed": all_passed,
        "device_logical_id": rt_cfg.logical_device_id,
        "device_physical_id": phys_id,
        "device_occupancy": hbm_info.occupancy,
        "warmup": warmup,
        "rounds": rounds,
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P2-PERF R2 Ascend950 composite benchmarks")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--evidence-dir", type=str, default=None)
    parser.add_argument("--json-out", type=str, default=None)
    parser.add_argument("--cases", type=str, nargs="*", default=None)
    parser.add_argument("--runtimes", type=str, nargs="*", default=None)
    args = parser.parse_args(argv)

    ev_dir = _resolve_evidence_dir(args.evidence_dir)
    report = run_composite_benchmarks(
        warmup=args.warmup,
        rounds=args.rounds,
        evidence_dir=ev_dir,
        cases=tuple(args.cases) if args.cases else BENCH_CASES,
        runtimes=tuple(args.runtimes) if args.runtimes else RUNTIMES,
    )
    out_path = Path(args.json_out) if args.json_out else (ev_dir / "p2_perf_r2_composite_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
