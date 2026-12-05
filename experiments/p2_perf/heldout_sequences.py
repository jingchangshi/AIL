"""Frozen held-out validation sequences and dual-reference helpers for P2-PERF."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from ail.backends.pypto.checkpoint import StreamingCheckpointLoader, release_host_memory
from ail.backends.pypto.p2_contracts import (
    P21_FULL_64L_DUAL_REF_CONTRACT,
    P21FullModelDualReferenceContract,
)
from ail.backends.pypto.qwen3_8_runner import PyPTOQwen38Runner
from ail.models.qwen3_8_gdn.full_config import QWEN3_8_27B_FULL_CONFIG, Qwen38FullConfig
from ail.models.qwen3_8_gdn.full_golden import (
    attn_decoder_layer_decode_step,
    attn_decoder_layer_prefill,
    eval_logits_metrics,
    gdn_decoder_layer_decode_step,
    gdn_decoder_layer_prefill,
    qwen3_rms_norm,
)
from ail.models.qwen3_8_gdn.full_state import DEFAULT_P2_MAX_SEQ
from ail.models.qwen3_8_gdn.full_weights import (
    AttnDecoderLayerWeights,
    GdnDecoderLayerWeights,
)
from ail.models.qwen3_8_gdn.state import GdnRequestState
from ail.models.qwen3_8_gdn.tokenizer import (
    ENDOFTEXT_TOKEN_ID,
    IM_END_TOKEN_ID,
    IM_START_TOKEN_ID,
    Qwen38Tokenizer,
    format_chat_prompt,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def token_ids_sha256_16(token_ids: Sequence[int]) -> str:
    """Return 16-hex-char SHA-256 checksum of canonical JSON token ID list."""
    payload = json.dumps([int(t) for t in token_ids], separators=(", ", ": ")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


@dataclass(frozen=True)
class HeldoutSequenceSpec:
    """Immutable held-out prompt/token sequence frozen before PERF-R1..R6."""

    name: str
    description: str
    prompt_text: str | None
    token_ids: tuple[int, ...]
    sha256_16: str
    decode_steps: int = 32


_IDS_134 = tuple(
    [IM_START_TOKEN_ID] + [4000 + ((i * 73 + 19) % 40000) for i in range(132)] + [IM_END_TOKEN_ID]
)
_PROMPT_EN_ARCH = format_chat_prompt(
    "Compare static graph orchestration versus dynamic scheduling on TTFT and TPOT for "
    "hybrid linear-attention LLM inference, and list two engineering optimizations.",
    enable_thinking=False,
)
_IDS_EN_ARCH = (
    248045, 846, 198, 26487, 1064, 4618, 67518, 2096, 18468, 8476, 36602, 383, 31659, 3860,
    321, 28121, 1730, 364, 24197, 13094, 12, 51319, 436, 10673, 42903, 11, 321, 1103, 1330,
    14246, 78379, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271,
)
_PROMPT_ZH_SCHED = format_chat_prompt(
    "请对比静态图编排与动态调度在混合线性注意力大模型推理首字延迟（TTFT）和每 token 延迟（TPOT）上的核心差异，并给出两条工程优化建议。",
    enable_thinking=False,
)
_IDS_ZH_SCHED = (
    248045, 846, 198, 96220, 108573, 111133, 96198, 121640, 95999, 99142, 110057, 95772,
    101742, 105094, 110321, 95779, 103725, 111892, 96435, 96356, 111667, 9616, 14472, 3860,
    7313, 95793, 96282, 3817, 220, 111667, 9616, 4100, 1730, 7313, 97015, 98144, 100721,
    3709, 96172, 110334, 111628, 96521, 99945, 97493, 1710, 248046, 198, 248045, 74455,
    198, 248068, 271, 248069, 271,
)
_PROMPT_CODE_BIT = format_chat_prompt(
    "Implement a 0-indexed Fenwick tree (Binary Indexed Tree) class in Python with "
    "update(idx, delta) and prefix_sum(idx) methods.",
    enable_thinking=False,
)
_IDS_CODE_BIT = (
    248045, 846, 198, 60856, 264, 220, 15, 20834, 290, 42835, 20538, 4757, 318, 20682,
    81491, 8672, 8, 523, 303, 12654, 440, 2560, 19175, 11, 9197, 8, 321, 8978, 9858,
    19175, 8, 5245, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271,
)

PERF_SEQ_ID_134 = HeldoutSequenceSpec(
    name="perf_seq_id_134",
    description="Deterministic T=134 (2*64+6) non-64-aligned synthetic token sequence",
    prompt_text=None,
    token_ids=_IDS_134,
    sha256_16=token_ids_sha256_16(_IDS_134),
    decode_steps=32,
)
PERF_SEQ_EN_ARCH = HeldoutSequenceSpec(
    name="perf_seq_en_arch",
    description="Frozen English architecture comparison prompt (T=41 < 64)",
    prompt_text=_PROMPT_EN_ARCH,
    token_ids=_IDS_EN_ARCH,
    sha256_16="19178a67c7b7dc10",
    decode_steps=32,
)
PERF_SEQ_ZH_SCHED = HeldoutSequenceSpec(
    name="perf_seq_zh_sched",
    description="Frozen Chinese hybrid attention scheduling prompt (T=54 < 64)",
    prompt_text=_PROMPT_ZH_SCHED,
    token_ids=_IDS_ZH_SCHED,
    sha256_16="c1424f04f4486907",
    decode_steps=32,
)
PERF_SEQ_CODE_BIT = HeldoutSequenceSpec(
    name="perf_seq_code_bit",
    description="Optional Fenwick tree coding prompt (T=42 < 64)",
    prompt_text=_PROMPT_CODE_BIT,
    token_ids=_IDS_CODE_BIT,
    sha256_16="39bb71fdeaf125ab",
    decode_steps=32,
)

FROZEN_HELDOUT_SEQUENCES: tuple[HeldoutSequenceSpec, ...] = (
    PERF_SEQ_ID_134,
    PERF_SEQ_EN_ARCH,
    PERF_SEQ_ZH_SCHED,
)
ALL_HELDOUT_SEQUENCES: tuple[HeldoutSequenceSpec, ...] = (
    PERF_SEQ_ID_134,
    PERF_SEQ_EN_ARCH,
    PERF_SEQ_ZH_SCHED,
    PERF_SEQ_CODE_BIT,
)


def verify_heldout_checksums(weights_dir: Path | None = None) -> dict[str, dict[str, object]]:
    """Verify frozen checksums and optionally cross-check `Qwen38Tokenizer.encode()`."""
    tokenizer: Qwen38Tokenizer | None = None
    if weights_dir is not None and (weights_dir / "tokenizer.json").is_file():
        tc = weights_dir / "tokenizer_config.json"
        tokenizer = Qwen38Tokenizer.from_files(
            weights_dir / "tokenizer.json",
            tc if tc.is_file() else None,
        )

    out: dict[str, dict[str, object]] = {}
    for seq in ALL_HELDOUT_SEQUENCES:
        actual_sha = token_ids_sha256_16(seq.token_ids)
        if actual_sha != seq.sha256_16:
            raise AssertionError(
                f"Checksum mismatch for {seq.name}: expected {seq.sha256_16}, got {actual_sha}"
            )
        if tokenizer is not None and seq.prompt_text is not None:
            encoded = tuple(tokenizer.encode(seq.prompt_text))
            if encoded != seq.token_ids:
                raise AssertionError(
                    f"Tokenizer mismatch for {seq.name}: len {len(encoded)} != {len(seq.token_ids)}"
                )
        out[seq.name] = {
            "length": len(seq.token_ids),
            "sha256_16": actual_sha,
            "decode_steps": seq.decode_steps,
            "tokenizer_verified": bool(tokenizer is not None and seq.prompt_text is not None),
        }
    return out


def _chunked_lm_head(
    hidden: torch.Tensor,
    lm_head_w: torch.Tensor,
    *,
    dtype: torch.dtype,
    chunk_rows: int = 16384,
) -> torch.Tensor:
    h_cast = hidden.to(dtype)
    parts = [
        torch.nn.functional.linear(h_cast, lm_head_w[off : off + chunk_rows].to(dtype))
        for off in range(0, int(lm_head_w.shape[0]), chunk_rows)
    ]
    return torch.cat(parts, dim=-1).to(torch.bfloat16)


def stream_cpu_golden_for_sequences(
    weights_dir: Path,
    cfg: Qwen38FullConfig,
    requests: dict[str, dict[str, Any]],
    *,
    include_bf16: bool = True,
    max_seq: int = DEFAULT_P2_MAX_SEQ,
) -> dict[str, dict[str, Any]]:
    """Run layer-by-layer streaming 64L CPU golden (FP32 + matched BF16) under <12 GiB RSS."""
    loader = StreamingCheckpointLoader(weights_dir, cfg, verify_cached_sha256=False)
    embed_w = loader.load_tensor("model.language_model.embed_tokens.weight")

    pre_h: dict[str, torch.Tensor] = {}
    dec_h: dict[str, list[torch.Tensor]] = {}
    pre_h_bf16: dict[str, torch.Tensor] = {}
    dec_h_bf16: dict[str, list[torch.Tensor]] = {}

    for tag, spec in requests.items():
        pre_ids = torch.tensor(list(spec["prefill_ids"]), dtype=torch.long)
        emb_pre = torch.nn.functional.embedding(pre_ids, embed_w).clone()
        pre_h[tag] = emb_pre
        dec_list: list[torch.Tensor] = []
        dec_list_bf16: list[torch.Tensor] = []
        for tid in spec.get("decode_ids", ()):
            tid_t = torch.tensor([int(tid)], dtype=torch.long)
            emb_tok = torch.nn.functional.embedding(tid_t, embed_w).clone()
            dec_list.append(emb_tok)
            if include_bf16:
                dec_list_bf16.append(emb_tok.clone())
        dec_h[tag] = dec_list
        if include_bf16:
            pre_h_bf16[tag] = emb_pre.clone()
            dec_h_bf16[tag] = dec_list_bf16
    del embed_w
    release_host_memory()

    # Stream strictly 1 decoder layer at a time (`0..num_hidden_layers-1`).
    for layer_idx in range(cfg.num_hidden_layers):
        ltype = cfg.layer_types[layer_idx]
        lw = loader.load_decoder_layer_weights(layer_idx)
        for tag, spec in requests.items():
            pre_len = len(spec["prefill_ids"])
            dec_list = dec_h[tag]
            req_max = int(spec.get("max_seq", max(max_seq, pre_len + len(dec_list))))
            if ltype == "linear_attention":
                assert isinstance(lw, GdnDecoderLayerWeights)
                st_gdn = GdnRequestState.zeros(cfg.gdn_config)
                h_pre, st_gdn = gdn_decoder_layer_prefill(
                    pre_h[tag],
                    lw,
                    cfg,
                    st_gdn,
                    gdn_compute_dtype=torch.float32,
                    mlp_compute_dtype=torch.float32,
                )
                pre_h[tag] = h_pre
                for s_idx, h_step in enumerate(dec_list):
                    h_next, st_gdn = gdn_decoder_layer_decode_step(
                        h_step,
                        lw,
                        cfg,
                        st_gdn,
                        gdn_compute_dtype=torch.float32,
                        mlp_compute_dtype=torch.float32,
                    )
                    dec_list[s_idx] = h_next
                del st_gdn

                if include_bf16:
                    st_gdn_16 = GdnRequestState.zeros(cfg.gdn_config)
                    h_pre_16, st_gdn_16 = gdn_decoder_layer_prefill(
                        pre_h_bf16[tag],
                        lw,
                        cfg,
                        st_gdn_16,
                        gdn_compute_dtype=torch.float32,
                        mlp_compute_dtype=torch.bfloat16,
                        gdn_linear_compute_dtype=torch.bfloat16,
                    )
                    pre_h_bf16[tag] = h_pre_16
                    dec_list_16 = dec_h_bf16[tag]
                    for s_idx, h_step_16 in enumerate(dec_list_16):
                        h_next_16, st_gdn_16 = gdn_decoder_layer_decode_step(
                            h_step_16,
                            lw,
                            cfg,
                            st_gdn_16,
                            gdn_compute_dtype=torch.float32,
                            mlp_compute_dtype=torch.bfloat16,
                            gdn_linear_compute_dtype=torch.bfloat16,
                        )
                        dec_list_16[s_idx] = h_next_16
                    del st_gdn_16
            else:
                assert isinstance(lw, AttnDecoderLayerWeights)
                kc = torch.zeros(
                    (req_max, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16
                )
                vc = torch.zeros_like(kc)
                h_pre, kc, vc = attn_decoder_layer_prefill(
                    pre_h[tag],
                    lw,
                    cfg,
                    kc,
                    vc,
                    seq_pos=0,
                    compute_dtype=torch.float32,
                )
                pre_h[tag] = h_pre
                for s_idx, h_step in enumerate(dec_list):
                    h_next, kc, vc = attn_decoder_layer_decode_step(
                        h_step,
                        lw,
                        cfg,
                        kc,
                        vc,
                        seq_pos=pre_len + s_idx,
                        compute_dtype=torch.float32,
                    )
                    dec_list[s_idx] = h_next
                del kc, vc

                if include_bf16:
                    kc16 = torch.zeros(
                        (req_max, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16
                    )
                    vc16 = torch.zeros_like(kc16)
                    h_pre_16, kc16, vc16 = attn_decoder_layer_prefill(
                        pre_h_bf16[tag],
                        lw,
                        cfg,
                        kc16,
                        vc16,
                        seq_pos=0,
                        compute_dtype=torch.bfloat16,
                    )
                    pre_h_bf16[tag] = h_pre_16
                    dec_list_16 = dec_h_bf16[tag]
                    for s_idx, h_step_16 in enumerate(dec_list_16):
                        h_next_16, kc16, vc16 = attn_decoder_layer_decode_step(
                            h_step_16,
                            lw,
                            cfg,
                            kc16,
                            vc16,
                            seq_pos=pre_len + s_idx,
                            compute_dtype=torch.bfloat16,
                        )
                        dec_list_16[s_idx] = h_next_16
                    del kc16, vc16
        del lw
        release_host_memory()

    final_norm_w = loader.load_tensor("model.language_model.norm.weight")
    normed_pre: dict[str, torch.Tensor] = {}
    normed_dec: dict[str, list[torch.Tensor]] = {}
    normed_pre_bf16: dict[str, torch.Tensor] = {}
    normed_dec_bf16: dict[str, list[torch.Tensor]] = {}
    for tag in requests:
        normed_pre[tag] = qwen3_rms_norm(
            pre_h[tag][-1:],
            final_norm_w,
            eps=cfg.rms_norm_eps,
            zero_centered=cfg.zero_centered_rmsnorm,
        )
        normed_dec[tag] = [
            qwen3_rms_norm(
                d_x,
                final_norm_w,
                eps=cfg.rms_norm_eps,
                zero_centered=cfg.zero_centered_rmsnorm,
            )
            for d_x in dec_h[tag]
        ]
        if include_bf16:
            normed_pre_bf16[tag] = qwen3_rms_norm(
                pre_h_bf16[tag][-1:],
                final_norm_w,
                eps=cfg.rms_norm_eps,
                zero_centered=cfg.zero_centered_rmsnorm,
            )
            normed_dec_bf16[tag] = [
                qwen3_rms_norm(
                    d_xb,
                    final_norm_w,
                    eps=cfg.rms_norm_eps,
                    zero_centered=cfg.zero_centered_rmsnorm,
                )
                for d_xb in dec_h_bf16[tag]
            ]
    del final_norm_w, pre_h, dec_h, pre_h_bf16, dec_h_bf16
    release_host_memory()

    lm_head_w = loader.load_tensor("lm_head.weight")
    results: dict[str, dict[str, Any]] = {}
    for tag in requests:
        pre_logits_fp32 = _chunked_lm_head(normed_pre[tag], lm_head_w, dtype=torch.float32)
        dec_logits_fp32 = [
            _chunked_lm_head(d_n, lm_head_w, dtype=torch.float32)
            for d_n in normed_dec[tag]
        ]

        entry: dict[str, Any] = {
            "prefill_logits": pre_logits_fp32,
            "decode_logits": dec_logits_fp32,
        }
        if include_bf16:
            pre_logits_bf16 = _chunked_lm_head(normed_pre_bf16[tag], lm_head_w, dtype=torch.bfloat16)
            dec_logits_bf16 = [
                _chunked_lm_head(d_nb, lm_head_w, dtype=torch.bfloat16)
                for d_nb in normed_dec_bf16[tag]
            ]
            entry["prefill_logits_bf16"] = pre_logits_bf16
            entry["decode_logits_bf16"] = dec_logits_bf16
        results[tag] = entry

    del lm_head_w, normed_pre, normed_dec, normed_pre_bf16, normed_dec_bf16
    release_host_memory()
    return results


def evaluate_heldout_dual_ref(
    runner: PyPTOQwen38Runner,
    weights_dir: Path,
    sequences: Sequence[HeldoutSequenceSpec] = FROZEN_HELDOUT_SEQUENCES,
    *,
    cfg: Qwen38FullConfig = QWEN3_8_27B_FULL_CONFIG,
    contract: P21FullModelDualReferenceContract = P21_FULL_64L_DUAL_REF_CONTRACT,
    tokenizer: Qwen38Tokenizer | None = None,
) -> dict[str, Any]:
    """Run Teacher-Forced 32-step decode AND real Greedy Generation (`runner.generate`) parity."""
    npu_teacher: dict[str, dict[str, Any]] = {}
    greedy_outputs: dict[str, dict[str, Any]] = {}
    golden_requests: dict[str, dict[str, Any]] = {}

    for seq in sequences:
        runner.reset()
        prefill_logits = runner.prefill(seq.token_ids)
        assert isinstance(prefill_logits, torch.Tensor)
        dec_inputs: list[int] = []
        dec_logits: list[torch.Tensor] = []
        next_tok = int(torch.argmax(prefill_logits[-1]).item())
        for _ in range(seq.decode_steps):
            dec_inputs.append(next_tok)
            step_logits = runner.decode_step(next_tok)
            assert isinstance(step_logits, torch.Tensor)
            dec_logits.append(step_logits)
            next_tok = int(torch.argmax(step_logits[-1]).item())
        npu_teacher[seq.name] = {
            "prefill_logits": prefill_logits,
            "decode_inputs": dec_inputs,
            "decode_logits": dec_logits,
        }
        golden_requests[seq.name] = {
            "prefill_ids": list(seq.token_ids),
            "decode_ids": dec_inputs,
            "max_seq": runner.max_seq,
        }

        runner.reset()
        gen_ids = runner.generate(
            seq.token_ids,
            max_new_tokens=seq.decode_steps,
            eos_token_ids=(),
        )
        decoded_text = (
            tokenizer.decode(gen_ids, skip_special_tokens=False)
            if tokenizer is not None
            else None
        )
        greedy_outputs[seq.name] = {
            "generated_ids": gen_ids,
            "matches_teacher_forced_tokens": gen_ids == dec_inputs,
            "decoded_text": decoded_text,
        }

    golden_res = stream_cpu_golden_for_sequences(
        weights_dir,
        cfg,
        golden_requests,
        include_bf16=True,
        max_seq=runner.max_seq,
    )

    per_seq_reports: dict[str, Any] = {}
    all_passed = True
    for seq in sequences:
        g = golden_res[seq.name]
        n = npu_teacher[seq.name]
        pre_bf16 = eval_logits_metrics(n["prefill_logits"], g["prefill_logits_bf16"])
        pre_fp32 = eval_logits_metrics(n["prefill_logits"], g["prefill_logits"])
        pre_dual = contract.evaluate_dual_logits(pre_bf16, pre_fp32, is_decode=False)

        dec_reports: list[dict[str, Any]] = []
        dec_all_passed = True
        for step in range(seq.decode_steps):
            d_bf16 = eval_logits_metrics(n["decode_logits"][step], g["decode_logits_bf16"][step])
            d_fp32 = eval_logits_metrics(n["decode_logits"][step], g["decode_logits"][step])
            d_dual = contract.evaluate_dual_logits(d_bf16, d_fp32, is_decode=True)
            if not bool(d_dual["passed"]):
                dec_all_passed = False
            dec_reports.append({
                "step": step,
                "token_id": n["decode_inputs"][step],
                "passed": bool(d_dual["passed"]),
                "vs_cpu_bf16": d_bf16,
                "vs_cpu_fp32": d_fp32,
            })

        seq_ok = bool(pre_dual["passed"]) and dec_all_passed and greedy_outputs[seq.name]["matches_teacher_forced_tokens"]
        if not seq_ok:
            all_passed = False
        per_seq_reports[seq.name] = {
            "length": len(seq.token_ids),
            "sha256_16": seq.sha256_16,
            "prefill_dual": pre_dual,
            "decode_steps_passed": sum(1 for r in dec_reports if r["passed"]),
            "decode_steps_total": seq.decode_steps,
            "decode_max_rel_l2_vs_bf16": max(float(r["vs_cpu_bf16"]["rel_l2"]) for r in dec_reports),
            "decode_min_cos_vs_bf16": min(float(r["vs_cpu_bf16"]["cos_sim"]) for r in dec_reports),
            "decode_max_rel_l2_vs_fp32": max(float(r["vs_cpu_fp32"]["rel_l2"]) for r in dec_reports),
            "decode_min_cos_vs_fp32": min(float(r["vs_cpu_fp32"]["cos_sim"]) for r in dec_reports),
            "decode_steps": dec_reports,
            "greedy_generation": greedy_outputs[seq.name],
            "passed": seq_ok,
        }

    return {
        "passed": all_passed,
        "sequences": per_seq_reports,
        "eos_tokens": (IM_END_TOKEN_ID, ENDOFTEXT_TOKEN_ID),
    }


__all__ = [
    "ALL_HELDOUT_SEQUENCES",
    "FROZEN_HELDOUT_SEQUENCES",
    "HeldoutSequenceSpec",
    "PERF_SEQ_CODE_BIT",
    "PERF_SEQ_EN_ARCH",
    "PERF_SEQ_ID_134",
    "PERF_SEQ_ZH_SCHED",
    "evaluate_heldout_dual_ref",
    "stream_cpu_golden_for_sequences",
    "token_ids_sha256_16",
    "verify_heldout_checksums",
]
