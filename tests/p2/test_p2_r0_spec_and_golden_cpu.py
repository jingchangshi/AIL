"""Comprehensive CPU tests for Milestone M0 (P2.0-R0) spec freeze, golden, state, weights, tokenizer, and contracts."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import struct
import subprocess
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch

from ail.backends.pypto.backend import PyPTOBackend
from ail.backends.pypto.gdn_decode import PyPTOGdnDecode
from ail.backends.pypto.p2_contracts import (
    ASCEND950_PR_HBM_BYTES,
    MAX_REGISTERED_CALLABLE_IDS,
    TARGET_P2_CALLABLE_BUDGET,
    CallableBudgetEntry,
    CallableBudgetLedger,
    Qwen38DeviceStateSpec,
    SharedActivationWorkspaceSpec,
    build_default_p2_callable_ledger,
    compute_hbm_residency_budget,
)
from ail.contracts.backend import BufferHandle, BufferSpec, CompiledProgramHandle, ExecutionResult
from ail.models.qwen3_8_gdn.config import make_test_gdn_config
from ail.models.qwen3_8_gdn.full_config import (
    FROZEN_P2_THRESHOLDS,
    QWEN3_8_27B_FULL_CONFIG,
    QWEN3_8_27B_LAYER_TYPES,
    P2NumericalThresholds,
    Qwen38FullConfig,
    make_test_full_config,
)
from ail.models.qwen3_8_gdn.full_golden import (
    apply_partial_rope,
    attn_decoder_layer_decode_step,
    attn_decoder_layer_prefill,
    eval_logits_metrics,
    eval_tensor_metrics,
    full_attn_decode_step,
    full_attn_prefill,
    gdn_decoder_layer_decode_step,
    gdn_decoder_layer_prefill,
    qwen3_8_forward_decode_step,
    qwen3_8_forward_prefill,
    qwen3_rms_norm,
    swiglu_mlp,
)
from ail.models.qwen3_8_gdn.full_state import (
    DEFAULT_P2_MAX_SEQ,
    MIN_P2_MAX_SEQ,
    Qwen38RequestState,
    Qwen38StateSpec,
)
from ail.models.qwen3_8_gdn.full_weights import (
    FULL_MODEL_TEXT_TENSOR_COUNT,
    SPLIT_SHARD_LAYERS,
    check_disk_space_preflight,
    compute_p2_weight_budgets,
    expected_group_tensor_specs,
    fetch_hf_group_range_slice,
    inspect_hf_group_range_plan,
    make_synthetic_full_attn_weights,
    make_synthetic_mlp_weights,
    make_synthetic_model_weights,
    plan_range_from_headers,
)
from ail.models.qwen3_8_gdn.tokenizer import (
    ENDOFTEXT_TOKEN_ID,
    IM_END_TOKEN_ID,
    IM_START_TOKEN_ID,
    THINK_END_TOKEN_ID,
    THINK_START_TOKEN_ID,
    Qwen38Tokenizer,
    bytes_to_unicode,
    format_chat_prompt,
    qwen2_pretokenize,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MXH_PYTHON = Path(os.environ.get("AIL_TRANSFORMERS_PYTHON", "/data/miniconda3/envs/mxh/bin/python"))
SURVEY_2_DIR = Path(
    os.environ.get(
        "AIL_P2_SURVEY_2_DIR",
        str(
            Path.home()
            / ".gemini"
            / "antigravity-cli"
            / "brain"
            / "58200787-a31a-458c-ad5e-a93f88c5ed22"
            / "scratch"
            / ".agents"
            / "teamwork"
            / "teamwork_spec_miner_survey_2"
        ),
    )
)


@pytest.mark.cpu
def test_p2_r0_model_spec_matches_verified_config_json() -> None:
    cfg = QWEN3_8_27B_FULL_CONFIG
    assert cfg.hidden_size == 5120
    assert cfg.intermediate_size == 17408
    assert cfg.num_hidden_layers == 64
    assert cfg.layer_types == QWEN3_8_27B_LAYER_TYPES
    assert cfg.num_linear_layers == 48
    assert cfg.num_full_attention_layers == 16
    assert cfg.full_attention_layer_indices == tuple(range(3, 64, 4))
    assert cfg.num_attention_heads == 24
    assert cfg.num_key_value_heads == 4
    assert cfg.gqa_groups == 6
    assert cfg.head_dim == 256
    assert cfg.partial_rotary_factor == 0.25
    assert cfg.rotary_dim == 64
    assert cfg.rope_theta == 10_000_000.0
    assert cfg.rms_norm_eps == 1e-6
    assert cfg.vocab_size == 248320
    assert cfg.tie_word_embeddings is False
    assert cfg.attn_output_gate is True
    assert cfg.zero_centered_rmsnorm is True
    assert cfg.q_width == 6144
    assert cfg.q_gate_width == 12288
    assert cfg.kv_width == 1024

    if (SURVEY_2_DIR / "config.json").is_file():
        raw_cfg = json.loads((SURVEY_2_DIR / "config.json").read_text(encoding="utf-8"))
        parsed = Qwen38FullConfig.from_hf_config_dict(raw_cfg)
        assert parsed == cfg

    with pytest.raises(ValueError, match="num_attention_heads"):
        make_test_full_config(num_attention_heads=5, num_key_value_heads=2)
    with pytest.raises(ValueError, match="layer_types"):
        make_test_full_config(layer_types=("linear_attention", "bad_type"))  # type: ignore[arg-type]


@pytest.mark.cpu
def test_p2_r0_models_package_ast_boundary_clean() -> None:
    forbidden_roots = {
        "pypto",
        "pypto_pro",
        "simpler",
        "simpler_setup",
        "transformers",
        "tokenizers",
        "torch_npu",
        "acl",
        "tla",
        "triton",
        "ail.backends",
    }
    models_pkg = REPO_ROOT / "ail" / "models" / "qwen3_8_gdn"
    py_files = sorted(models_pkg.glob("*.py"))
    assert len(py_files) >= 6
    for path in py_files:
        src = path.read_text(encoding="utf-8")
        assert "type: ignore" not in src, f"Found type: ignore in {path}"
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_roots
                    assert not alias.name.startswith("ail.backends")
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_roots
                assert not node.module.startswith("ail.backends")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "cast"


@pytest.mark.cpu
def test_p2_r0_frozen_thresholds_and_logits_metrics() -> None:
    t = FROZEN_P2_THRESHOLDS
    assert t.rtol == 3e-2
    assert t.atol == 3e-2
    assert t.prefill_max_rel_l2 == 3e-2
    assert t.prefill_min_cos == 0.995
    assert t.core_prefill_min_cos == 0.998
    assert t.decode_step_max_rel_l2 == 2e-2
    assert t.decode_step_min_cos == 0.999
    assert t.max_mismatch_ratio == 0.0
    assert t.real_bf16_max_mismatch_ratio == 1e-3

    with pytest.raises(ValueError, match="max_mismatch_ratio"):
        P2NumericalThresholds(max_mismatch_ratio=-0.01)
    with pytest.raises(ValueError, match="max_mismatch_ratio"):
        P2NumericalThresholds(max_mismatch_ratio=1.01)
    with pytest.raises(ValueError, match="real_bf16_max_mismatch_ratio"):
        P2NumericalThresholds(real_bf16_max_mismatch_ratio=1.5)

    gold = torch.tensor([[10.0, 8.0, 5.0, 2.0, 1.0, 0.0]], dtype=torch.float32)
    actual_good = torch.tensor([[10.02, 7.98, 5.01, 2.0, 1.01, 0.0]], dtype=torch.float32)
    m_good = eval_logits_metrics(actual_good, gold)
    assert m_good["passed"] is True
    assert m_good["argmax_match"] is True
    assert m_good["top_k_overlap"] == 1.0
    assert m_good["low_margin"] is False

    # High-margin argmax flip must fail.
    actual_flip = torch.tensor([[8.0, 10.0, 5.0, 2.0, 1.0, 0.0]], dtype=torch.float32)
    m_flip = eval_logits_metrics(actual_flip, gold)
    assert m_flip["argmax_match"] is False
    assert m_flip["passed"] is False

    # Low-margin near-tie within top-k passes with explicit low_margin flag.
    gold_tie = torch.tensor([[10.01, 10.00, 5.0, 2.0, 1.0, 0.0]], dtype=torch.float32)
    actual_tie = torch.tensor([[10.00, 10.01, 5.0, 2.0, 1.0, 0.0]], dtype=torch.float32)
    m_tie = eval_logits_metrics(actual_tie, gold_tie)
    assert m_tie["low_margin"] is True
    assert m_tie["argmax_match"] is False
    assert m_tie["top_k_overlap"] == 1.0
    assert m_tie["passed"] is True

    # NaN fails immediately.
    bad_nan = actual_good.clone()
    bad_nan[0, 0] = float("nan")
    m_nan = eval_logits_metrics(bad_nan, gold)
    assert m_nan["nan_inf_count"] == 1
    assert m_nan["passed"] is False


@pytest.mark.cpu
def test_p2_r0_callable_budget_hbm_and_gdn_decode_standalone_flag() -> None:
    ledger = build_default_p2_callable_ledger(QWEN3_8_27B_FULL_CONFIG)
    assert ledger.total_callables <= TARGET_P2_CALLABLE_BUDGET
    assert ledger.total_callables < MAX_REGISTERED_CALLABLE_IDS
    assert ledger.remaining_headroom == MAX_REGISTERED_CALLABLE_IDS - ledger.total_callables
    assert ledger.prefill_chunk_tokens == 128

    # Exhausting 64 cids raises explicitly.
    capped = CallableBudgetLedger()
    for idx in range(MAX_REGISTERED_CALLABLE_IDS):
        capped.register_callable(
            CallableBudgetEntry(f"prog_{idx}", "shared", "norm", "test", 1)
        )
    with pytest.raises(RuntimeError, match="MAX_REGISTERED_CALLABLE_IDS=64"):
        capped.register_callable(CallableBudgetEntry("prog_64", "shared", "norm", "overflow", 1))

    # Shared workspace & device state & HBM audit.
    ws_spec = SharedActivationWorkspaceSpec.from_config(QWEN3_8_27B_FULL_CONFIG)
    assert len(ws_spec.to_buffer_specs()) == 16
    dev_state_spec = Qwen38DeviceStateSpec.from_config(QWEN3_8_27B_FULL_CONFIG, max_seq=512)
    assert len(dev_state_spec.to_buffer_specs()) == 48 * 2 + 16 * 2
    hbm = compute_hbm_residency_budget(QWEN3_8_27B_FULL_CONFIG, max_seq=512)
    assert hbm.device_hbm_bytes == ASCEND950_PR_HBM_BYTES
    assert hbm.fits_single_card is True
    assert hbm.free_headroom_bytes > 50 * (1024 ** 3)

    # Verify compile_standalone_units=False compiles/registers only 1 program instead of 3.
    class _FakeProgram:
        def __init__(self, program_id: str) -> None:
            self.program_id = program_id
            self.compile_dir = f"/tmp/{program_id}"
            self.execution_path = "fake:simpler"
            self.is_registered = False

    class _FakeBackend(PyPTOBackend):
        def __init__(self) -> None:
            self.target = SimpleNamespace(runtime_kind="tensormap_and_ringbuffer")
            self.compiled: list[str] = []
            self.registered: list[str] = []

        def compile(self, spec: Any, callable_fn: Any, sample_args: Any, **kwargs: Any) -> _FakeProgram:
            self.compiled.append(spec.program_id)
            return _FakeProgram(spec.program_id)

        def register(self, program: _FakeProgram) -> _FakeProgram:
            program.is_registered = True
            self.registered.append(program.program_id)
            return program

    cfg_small = make_test_gdn_config()
    b_false = _FakeBackend()
    dec_false = PyPTOGdnDecode(b_false, cfg_small)
    dec_false.prepare(compile_standalone_units=False)
    assert len(b_false.compiled) == 1
    assert len(b_false.registered) == 1
    assert "gdn_decode_step" in b_false.registered[0]

    b_true = _FakeBackend()
    dec_true = PyPTOGdnDecode(b_true, cfg_small)
    dec_true.prepare()
    assert len(b_true.compiled) == 3
    assert len(b_true.registered) == 3


@pytest.mark.cpu
def test_p2_r0_full_state_capacity_reset_clone_and_invalidation() -> None:
    with pytest.raises(ValueError, match=str(MIN_P2_MAX_SEQ)):
        Qwen38StateSpec.from_config(QWEN3_8_27B_FULL_CONFIG, max_seq=128)

    # 27B state memory breakdown check.
    spec_27b = Qwen38StateSpec.from_config(QWEN3_8_27B_FULL_CONFIG, max_seq=DEFAULT_P2_MAX_SEQ)
    buf_specs = spec_27b.to_buffer_specs()
    assert len(buf_specs) == 48 * 2 + 16 * 2
    assert buf_specs["layer_3.k_cache"].shape == (512, 4, 256)
    assert buf_specs["layer_3.k_cache"].dtype == "bf16"

    cfg = make_test_full_config()
    state = Qwen38RequestState.zeros(cfg, max_seq=160, slot_id=2)
    state.check_capacity(128)
    state.seq_pos = 128
    state.check_capacity(32)
    with pytest.raises(ValueError, match="overflow"):
        state.check_capacity(33)

    # Mutate tensors, clone, and reset.
    state.conv_states[0].fill_(1.5)
    state.recurrent_states[1].fill_(2.5)
    state.k_caches[3].fill_(0.5)
    state.v_caches[3].fill_(-0.5)
    cloned = state.clone(slot_id=5)
    assert cloned.slot_id == 5
    assert cloned.seq_pos == 128

    state.reset()
    assert state.seq_pos == 0
    assert state.is_valid is True
    assert float(state.conv_states[0].abs().max()) == 0.0
    assert float(state.k_caches[3].abs().max()) == 0.0
    assert float(cloned.k_caches[3].abs().max()) == 0.5

    breakdown = state.memory_bytes_breakdown()
    assert breakdown["total_state_bytes"] == (
        breakdown["total_gdn_state_bytes"] + breakdown["kv_caches_bytes"]
    )

    state.invalidate("injected device error")
    assert state.is_valid is False
    with pytest.raises(RuntimeError, match="invalidated"):
        state.check_capacity(1)


@pytest.mark.cpu
def test_p2_r0_weight_budgets_and_http_range_planner(tmp_path: Path) -> None:
    budgets = compute_p2_weight_budgets(QWEN3_8_27B_FULL_CONFIG, cached_layer0_gdn=True)
    assert budgets["text_only_tensor_count"] == FULL_MODEL_TEXT_TENSOR_COUNT == 851
    assert budgets["text_only_total_bytes"] == 53_791_996_928
    assert budgets["cached_layer0_gdn_bytes"] == 231_752_128
    assert budgets["p2_1_net_new_bytes"] == 53_560_244_800
    assert budgets["p2_0_option_a_tensors"] == 16
    assert budgets["p2_0_option_a_bytes"] == 1_279_304_704
    assert budgets["p2_0_option_b_tensors"] == 44
    assert budgets["p2_0_option_b_bytes"] == 2_812_397_440
    assert budgets["split_shard_layers"] == SPLIT_SHARD_LAYERS

    # Verify against real safetensors_headers_summary.json & model.safetensors.index.json if present.
    if (SURVEY_2_DIR / "model.safetensors.index.json").is_file() and (
        SURVEY_2_DIR / "safetensors_headers_summary.json"
    ).is_file():
        wmap = json.loads((SURVEY_2_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))[
            "weight_map"
        ]
        summary = json.loads(
            (SURVEY_2_DIR / "safetensors_headers_summary.json").read_text(encoding="utf-8")
        )
        headers = summary["headers"]
        hlens = {s: info["header_len"] for s, info in summary["shard_sizes"].items()}

        text_plan = plan_range_from_headers(
            weight_map=wmap, shard_headers=headers, shard_header_lens=hlens, group="text_only"
        )
        assert len(text_plan.tensor_names) == 851
        assert text_plan.total_tensor_bytes == 53_791_996_928

        # Check split-shard layer 4 spans two shards.
        l4_plan = plan_range_from_headers(
            weight_map=wmap, shard_headers=headers, shard_header_lens=hlens, group="full_layer", layer=4
        )
        assert len(l4_plan.shards) == 2

        # Check expected specs match real headers 1-to-1.
        expected_specs = expected_group_tensor_specs(QWEN3_8_27B_FULL_CONFIG, "text_only")
        assert [(s.name, s.shape, s.expected_bytes) for s in expected_specs] == [
            (s.name, s.shape, s.expected_bytes) for s in text_plan.tensor_specs
        ]

    # Mocked HTTP Range slice fetch + strict 206 + max_bytes + disk space preflight.
    t_a = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    t_b = torch.ones((4,), dtype=torch.bfloat16)
    raw_a = bytes(t_a.untyped_storage())
    raw_b = bytes(t_b.untyped_storage())
    header_obj = {
        "model.language_model.layers.3.self_attn.q_norm.weight": {
            "dtype": "BF16",
            "shape": [4],
            "data_offsets": [0, len(raw_b)],
        },
        "model.language_model.layers.3.self_attn.k_norm.weight": {
            "dtype": "BF16",
            "shape": [4, 4],
            "data_offsets": [len(raw_b), len(raw_b) + len(raw_a)],
        },
    }
    header_bytes = json.dumps(header_obj).encode("utf-8")
    shard_blob = struct.pack("<Q", len(header_bytes)) + header_bytes + raw_b + raw_a
    fake_index = json.dumps({
        "weight_map": {
            "model.language_model.layers.3.self_attn.q_norm.weight": "shard-1.safetensors",
            "model.language_model.layers.3.self_attn.k_norm.weight": "shard-1.safetensors",
        }
    }).encode("utf-8")

    def fake_http_get(url: str, byte_range: tuple[int, int] | None = None) -> bytes:
        if url.endswith("model.safetensors.index.json"):
            return fake_index
        assert byte_range is not None
        lo, hi = byte_range
        return shard_blob[lo : hi + 1]

    plan = inspect_hf_group_range_plan(group="self_attn", layer=3, http_get=fake_http_get)
    assert plan.total_tensor_bytes == len(raw_a) + len(raw_b)

    out_pt = tmp_path / "l3_attn.pt"
    manifest_p = tmp_path / "l3_attn.manifest.json"
    manifest = fetch_hf_group_range_slice(
        out_pt,
        group="self_attn",
        layer=3,
        http_get=fake_http_get,
        manifest_path=manifest_p,
        min_free_margin_bytes=0,
        strip_prefix="model.language_model.layers.3.self_attn.",
    )
    loaded = torch.load(out_pt, map_location="cpu", weights_only=True)
    assert torch.equal(loaded["q_norm.weight"], t_b)
    assert torch.equal(loaded["k_norm.weight"], t_a)
    assert manifest["totalRangeBytes"] == len(raw_a) + len(raw_b)
    assert manifest_p.is_file()

    # Over-budget refusal.
    with pytest.raises(RuntimeError, match="exceeds approved limit"):
        inspect_hf_group_range_plan(group="self_attn", layer=3, max_bytes=8, http_get=fake_http_get)

    # Insufficient disk preflight refusal.
    fake_usage = SimpleNamespace(total=1000, used=900, free=100)
    with patch("ail.models.qwen3_8_gdn.full_weights.shutil.disk_usage", return_value=fake_usage):
        with pytest.raises(RuntimeError, match="Insufficient disk space"):
            check_disk_space_preflight(tmp_path, 50, min_free_margin_bytes=100)


@pytest.mark.cpu
def test_p2_r0_pure_python_bpe_tokenizer(tmp_path: Path) -> None:
    b2u = bytes_to_unicode()
    assert len(b2u) == 256
    assert len(set(b2u.values())) == 256

    pre = qwen2_pretokenize("Hello, world! I'm testing 123.\n  end")
    assert pre == ["Hello", ",", " world", "!", " I", "'m", " testing", " ", "1", "2", "3", ".\n", " ", " end"]

    # Build a synthetic byte-level vocab + merges + added tokens.
    vocab: dict[str, int] = {}
    for idx, ch in enumerate(b2u.values()):
        vocab[ch] = idx
    next_id = len(vocab)
    merges = ["h e", "he l", "hel l", "hell o", "Ġ w", "Ġw o", "Ġwo r", "Ġwor l", "Ġworl d"]
    for m in merges:
        merged = m.replace(" ", "")
        vocab[merged] = next_id
        next_id += 1
    added = {
        "<|endoftext|>": ENDOFTEXT_TOKEN_ID,
        "<|im_start|>": IM_START_TOKEN_ID,
        "<|im_end|>": IM_END_TOKEN_ID,
        "<think>": THINK_START_TOKEN_ID,
        "</think>": THINK_END_TOKEN_ID,
    }
    tok = Qwen38Tokenizer.from_vocab_merges(
        vocab,
        merges,
        added_tokens=added,
        special_tokens=("<|endoftext|>", "<|im_start|>", "<|im_end|>"),
    )
    sample = "<|im_start|>hello world!<|im_end|> 你好"
    ids = tok.encode(sample)
    assert ids[0] == IM_START_TOKEN_ID
    assert IM_END_TOKEN_ID in ids
    assert tok.decode(ids, skip_special_tokens=False) == sample
    assert tok.decode(ids, skip_special_tokens=True) == "hello world! 你好"

    # Also test loading via tokenizer.json + tokenizer_config.json files.
    tj_path = tmp_path / "tokenizer.json"
    tc_path = tmp_path / "tokenizer_config.json"
    tj_path.write_text(
        json.dumps({
            "model": {"vocab": vocab, "merges": merges},
            "added_tokens": [
                {"id": tid, "content": content, "special": content.startswith("<|")}
                for content, tid in added.items()
            ],
        }),
        encoding="utf-8",
    )
    tc_path.write_text(
        json.dumps({
            "eos_token": "<|im_end|>",
            "pad_token": "<|endoftext|>",
            "bos_token": None,
            "added_tokens_decoder": {
                str(tid): {"content": content, "special": content.startswith("<|")}
                for content, tid in added.items()
            },
        }),
        encoding="utf-8",
    )
    tok_from_files = Qwen38Tokenizer.from_files(tj_path, tc_path)
    assert tok_from_files.encode(sample) == ids
    prompt = format_chat_prompt("Hi", enable_thinking=False)
    assert "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" == prompt


@pytest.mark.cpu
def test_p2_r0_full_golden_prefill_vs_decode_equivalence() -> None:
    cfg = make_test_full_config()
    weights = make_synthetic_model_weights(cfg, seed=777)

    # 1. Partial RoPE preserves dims [rotary_dim:].
    x_rope = torch.randn((5, cfg.num_attention_heads, cfg.head_dim), dtype=torch.bfloat16)
    pos = torch.arange(10, 15, dtype=torch.long)
    y_rope = apply_partial_rope(x_rope, pos, rotary_dim=cfg.rotary_dim, theta=cfg.rope_theta)
    assert torch.equal(y_rope[..., cfg.rotary_dim :], x_rope[..., cfg.rotary_dim :])
    assert not torch.equal(y_rope[..., : cfg.rotary_dim], x_rope[..., : cfg.rotary_dim])

    # 2. Full Attention standalone prefill vs prefill + decode equivalence.
    attn_w = make_synthetic_full_attn_weights(cfg, seed=11)
    t_p, t_d = 17, 5
    x_attn = (torch.randn((t_p + t_d, cfg.hidden_size), dtype=torch.float32) * 0.2).to(torch.bfloat16)
    kc_full = torch.zeros((64, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
    vc_full = torch.zeros_like(kc_full)
    out_full, kc_full, vc_full = full_attn_prefill(
        x_attn, attn_w, cfg, kc_full, vc_full, seq_pos=0, compute_dtype=torch.float64
    )

    kc_st = torch.zeros_like(kc_full)
    vc_st = torch.zeros_like(vc_full)
    out_p, kc_st, vc_st = full_attn_prefill(
        x_attn[:t_p], attn_w, cfg, kc_st, vc_st, seq_pos=0, compute_dtype=torch.float64
    )
    out_ds = []
    for step in range(t_d):
        od, kc_st, vc_st = full_attn_decode_step(
            x_attn[t_p + step : t_p + step + 1],
            attn_w,
            cfg,
            kc_st,
            vc_st,
            seq_pos=t_p + step,
            compute_dtype=torch.float64,
        )
        out_ds.append(od)
    stitched_attn = torch.cat([out_p, *out_ds], dim=0)
    assert (out_full - stitched_attn).abs().max().item() <= 2e-2
    assert (kc_full - kc_st).abs().max().item() == 0.0
    assert (vc_full - vc_st).abs().max().item() == 0.0

    # 3. Full 4-layer LLLA model prefill(T=17+5) vs prefill(T=17) + 5 decode steps.
    token_ids = [10, 25, 3, 44, 51, 6, 77, 88, 9, 100, 12, 34, 56, 78, 90, 11, 22, 33, 44, 55, 66, 77]
    state_full = Qwen38RequestState.zeros(cfg, max_seq=160, slot_id=0)
    logits_all, state_full = qwen3_8_forward_prefill(
        token_ids,
        weights,
        cfg,
        state_full,
        return_all_logits=True,
        gdn_compute_dtype=torch.float64,
        attn_mlp_compute_dtype=torch.float64,
    )

    state_stitched = Qwen38RequestState.zeros(cfg, max_seq=160, slot_id=1)
    logits_p, state_stitched = qwen3_8_forward_prefill(
        token_ids[:t_p],
        weights,
        cfg,
        state_stitched,
        return_all_logits=True,
        gdn_compute_dtype=torch.float64,
        attn_mlp_compute_dtype=torch.float64,
    )
    dec_logits = []
    for tok in token_ids[t_p:]:
        ld, state_stitched = qwen3_8_forward_decode_step(
            tok,
            weights,
            cfg,
            state_stitched,
            gdn_compute_dtype=torch.float64,
            attn_mlp_compute_dtype=torch.float64,
        )
        dec_logits.append(ld)
    stitched_logits = torch.cat([logits_p, *dec_logits], dim=0)

    assert state_full.seq_pos == t_p + t_d
    assert state_stitched.seq_pos == t_p + t_d
    lm = eval_logits_metrics(stitched_logits, logits_all)
    assert lm["passed"] is True
    assert lm["max_abs"] == 0.0

    # Reset & rerun exactness + overflow invalidation.
    state_stitched.reset()
    logits_rerun, state_rerun = qwen3_8_forward_prefill(
        token_ids[:t_p],
        weights,
        cfg,
        state_stitched,
        return_all_logits=True,
        gdn_compute_dtype=torch.float64,
        attn_mlp_compute_dtype=torch.float64,
    )
    assert torch.equal(logits_rerun, logits_p)
    assert state_rerun.seq_pos == t_p


@pytest.mark.cpu
def test_p2_r0_parity_against_transformers_5_17_0(tmp_path: Path) -> None:
    if not MXH_PYTHON.is_file():
        pytest.skip(f"transformers 5.17.0 reference python not found at {MXH_PYTHON}")

    from ail.models.qwen3_8_gdn.full_weights import (
        AttnDecoderLayerWeights,
        DecoderLayerNormWeights,
        GdnDecoderLayerWeights,
    )
    from ail.models.qwen3_8_gdn.state import GdnRequestState
    from ail.models.qwen3_8_gdn.weights import make_synthetic_gdn_weights

    torch.manual_seed(20261203)
    cfg = make_test_full_config(
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        partial_rotary_factor=0.25,
        linear_num_value_heads=6,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
    )
    t_p = 11
    x_norm = (torch.randn(7, cfg.hidden_size) * 0.5).to(torch.bfloat16)
    norm_w = (torch.randn(cfg.hidden_size) * 0.1).to(torch.bfloat16)
    q_in = (torch.randn(1, 9, cfg.num_attention_heads, cfg.head_dim) * 0.5).to(torch.bfloat16)
    k_in = (torch.randn(1, 9, cfg.num_key_value_heads, cfg.head_dim) * 0.5).to(torch.bfloat16)
    pos_1d = torch.arange(13, 22, dtype=torch.long)
    x_seq = (torch.randn(t_p + 1, cfg.hidden_size) * 0.3).to(torch.bfloat16)

    mlp_w = make_synthetic_mlp_weights(cfg, seed=19)
    attn_w = make_synthetic_full_attn_weights(cfg, seed=29)
    gdn_w = make_synthetic_gdn_weights(cfg.gdn_config, seed=37)
    norms_w = DecoderLayerNormWeights(
        input_layernorm=(torch.randn(cfg.hidden_size) * 0.1).to(torch.bfloat16),
        post_attention_layernorm=(torch.randn(cfg.hidden_size) * 0.1).to(torch.bfloat16),
    )

    ail_norm = qwen3_rms_norm(x_norm, norm_w, cfg.rms_norm_eps, zero_centered=True)
    ail_q_rot = apply_partial_rope(q_in[0], pos_1d, rotary_dim=cfg.rotary_dim, theta=cfg.rope_theta)
    ail_k_rot = apply_partial_rope(k_in[0], pos_1d, rotary_dim=cfg.rotary_dim, theta=cfg.rope_theta)
    ail_mlp = swiglu_mlp(x_norm, mlp_w)

    kc = torch.zeros((64, cfg.num_key_value_heads, cfg.head_dim), dtype=torch.bfloat16)
    vc = torch.zeros_like(kc)
    ail_attn_p, kc, vc = full_attn_prefill(x_seq[:t_p], attn_w, cfg, kc, vc, seq_pos=0)
    ail_attn_d, kc, vc = full_attn_decode_step(x_seq[t_p : t_p + 1], attn_w, cfg, kc, vc, seq_pos=t_p)

    attn_dec_w = AttnDecoderLayerWeights(norms=norms_w, self_attn=attn_w, mlp=mlp_w)
    kc2 = torch.zeros_like(kc)
    vc2 = torch.zeros_like(vc)
    ail_layer_p, kc2, vc2 = attn_decoder_layer_prefill(x_seq[:t_p], attn_dec_w, cfg, kc2, vc2, seq_pos=0)
    ail_layer_d, kc2, vc2 = attn_decoder_layer_decode_step(
        x_seq[t_p : t_p + 1], attn_dec_w, cfg, kc2, vc2, seq_pos=t_p
    )

    gdn_dec_w = GdnDecoderLayerWeights(norms=norms_w, linear_attn=gdn_w, mlp=mlp_w)
    ail_gdn_p, _ = gdn_decoder_layer_prefill(
        x_seq[:t_p],
        gdn_dec_w,
        cfg,
        GdnRequestState.zeros(cfg.gdn_config),
        gdn_compute_dtype=torch.float64,
    )

    pretok_samples = [
        "Hello, world! I'm testing 12345.\n  Next line   end",
        "你好，Qwen3.8-27B！测试\r\n\r\n多行  空格",
        "can't won't I'VE they'll   ...?!\n",
        "   leading spaces and trailing   ",
    ]
    ail_pretok = [qwen2_pretokenize(s) for s in pretok_samples]

    in_path = tmp_path / "parity_inputs.pt"
    out_path = tmp_path / "parity_refs.pt"
    torch.save(
        {
            "t_p": t_p,
            "cfg": {
                "vocab_size": cfg.vocab_size,
                "hidden_size": cfg.hidden_size,
                "intermediate_size": cfg.intermediate_size,
                "num_hidden_layers": cfg.num_hidden_layers,
                "layer_types": list(cfg.layer_types),
                "num_attention_heads": cfg.num_attention_heads,
                "num_key_value_heads": cfg.num_key_value_heads,
                "head_dim": cfg.head_dim,
                "partial_rotary_factor": cfg.partial_rotary_factor,
                "rope_theta": cfg.rope_theta,
                "rms_norm_eps": cfg.rms_norm_eps,
                "linear_num_value_heads": cfg.gdn_config.linear_num_value_heads,
                "linear_num_key_heads": cfg.gdn_config.linear_num_key_heads,
                "linear_key_head_dim": cfg.gdn_config.linear_key_head_dim,
                "linear_value_head_dim": cfg.gdn_config.linear_value_head_dim,
                "linear_conv_kernel_dim": cfg.gdn_config.linear_conv_kernel_dim,
            },
            "x_norm": x_norm,
            "norm_w": norm_w,
            "q_in": q_in,
            "k_in": k_in,
            "pos_1d": pos_1d,
            "x_seq": x_seq,
            "mlp_w": mlp_w.as_dict(),
            "attn_w": attn_w.as_dict(),
            "gdn_w": gdn_w.as_dict(),
            "input_layernorm": norms_w.input_layernorm,
            "post_attention_layernorm": norms_w.post_attention_layernorm,
            "pretok_samples": pretok_samples,
            "ail_pretok": ail_pretok,
        },
        in_path,
    )

    script = r"""
import sys
sys.modules["torch_npu"] = None

import regex as re
import torch
import transformers
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5Attention,
    Qwen3_5DecoderLayer,
    Qwen3_5MLP,
    Qwen3_5RMSNorm,
    Qwen3_5TextRotaryEmbedding,
    apply_rotary_pos_emb,
)

assert transformers.__version__.startswith("5.17"), transformers.__version__
payload = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
c = payload["cfg"]
t_p = int(payload["t_p"])

pretok_pat = re.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
for sample, ail_toks in zip(payload["pretok_samples"], payload["ail_pretok"]):
    ref_toks = pretok_pat.findall(sample)
    assert ail_toks == ref_toks, f"pretok mismatch on {sample!r}: {ail_toks} != {ref_toks}"

hf_cfg = Qwen3_5TextConfig(
    vocab_size=c["vocab_size"],
    hidden_size=c["hidden_size"],
    intermediate_size=c["intermediate_size"],
    num_hidden_layers=c["num_hidden_layers"],
    layer_types=c["layer_types"],
    num_attention_heads=c["num_attention_heads"],
    num_key_value_heads=c["num_key_value_heads"],
    head_dim=c["head_dim"],
    partial_rotary_factor=c["partial_rotary_factor"],
    rope_parameters={
        "rope_type": "default",
        "rope_theta": c["rope_theta"],
        "partial_rotary_factor": c["partial_rotary_factor"],
        "mrope_interleaved": True,
        "mrope_section": [1, 1, 2],
    },
    rms_norm_eps=c["rms_norm_eps"],
    attention_bias=False,
    attn_output_gate=True,
    linear_num_value_heads=c["linear_num_value_heads"],
    linear_num_key_heads=c["linear_num_key_heads"],
    linear_key_head_dim=c["linear_key_head_dim"],
    linear_value_head_dim=c["linear_value_head_dim"],
    linear_conv_kernel_dim=c["linear_conv_kernel_dim"],
    dtype="bfloat16",
)

with torch.no_grad():
    hf_norm = Qwen3_5RMSNorm(c["hidden_size"], eps=c["rms_norm_eps"]).to(torch.bfloat16)
    hf_norm.weight.data.copy_(payload["norm_w"])
    ref_norm = hf_norm(payload["x_norm"])

    rotary = Qwen3_5TextRotaryEmbedding(hf_cfg)
    pos_3d = payload["pos_1d"].view(1, 1, -1).expand(3, 1, -1)
    cos, sin = rotary(payload["q_in"], pos_3d)
    ref_q_rot, ref_k_rot = apply_rotary_pos_emb(
        payload["q_in"].transpose(1, 2), payload["k_in"].transpose(1, 2), cos, sin
    )

    hf_mlp = Qwen3_5MLP(hf_cfg, c["intermediate_size"]).to(torch.bfloat16)
    hf_mlp.gate_proj.weight.data.copy_(payload["mlp_w"]["gate_proj.weight"])
    hf_mlp.up_proj.weight.data.copy_(payload["mlp_w"]["up_proj.weight"])
    hf_mlp.down_proj.weight.data.copy_(payload["mlp_w"]["down_proj.weight"])
    ref_mlp = hf_mlp(payload["x_norm"])

    hf_attn = Qwen3_5Attention(hf_cfg, layer_idx=3).to(torch.bfloat16)
    hf_attn.eval()
    aw = payload["attn_w"]
    hf_attn.q_proj.weight.data.copy_(aw["q_proj.weight"])
    hf_attn.k_proj.weight.data.copy_(aw["k_proj.weight"])
    hf_attn.v_proj.weight.data.copy_(aw["v_proj.weight"])
    hf_attn.o_proj.weight.data.copy_(aw["o_proj.weight"])
    hf_attn.q_norm.weight.data.copy_(aw["q_norm.weight"])
    hf_attn.k_norm.weight.data.copy_(aw["k_norm.weight"])

    x_seq = payload["x_seq"]
    cache_hf = DynamicCache(config=hf_cfg)
    pos_p = torch.arange(0, t_p, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
    cos_p, sin_p = rotary(x_seq[:t_p].unsqueeze(0), pos_p)
    causal_p = torch.triu(
        torch.full((1, 1, t_p, t_p), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16),
        diagonal=1,
    )
    ref_attn_p, _ = hf_attn(
        x_seq[:t_p].unsqueeze(0),
        position_embeddings=(cos_p, sin_p),
        attention_mask=causal_p,
        past_key_values=cache_hf,
    )
    pos_d = torch.tensor([t_p], dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
    cos_d, sin_d = rotary(x_seq[t_p : t_p + 1].unsqueeze(0), pos_d)
    ref_attn_d, _ = hf_attn(
        x_seq[t_p : t_p + 1].unsqueeze(0),
        position_embeddings=(cos_d, sin_d),
        attention_mask=None,
        past_key_values=cache_hf,
    )

    hf_attn_layer = Qwen3_5DecoderLayer(hf_cfg, layer_idx=3).to(torch.bfloat16)
    hf_attn_layer.eval()
    hf_attn_layer.input_layernorm.weight.data.copy_(payload["input_layernorm"])
    hf_attn_layer.post_attention_layernorm.weight.data.copy_(payload["post_attention_layernorm"])
    hf_attn_layer.self_attn.q_proj.weight.data.copy_(aw["q_proj.weight"])
    hf_attn_layer.self_attn.k_proj.weight.data.copy_(aw["k_proj.weight"])
    hf_attn_layer.self_attn.v_proj.weight.data.copy_(aw["v_proj.weight"])
    hf_attn_layer.self_attn.o_proj.weight.data.copy_(aw["o_proj.weight"])
    hf_attn_layer.self_attn.q_norm.weight.data.copy_(aw["q_norm.weight"])
    hf_attn_layer.self_attn.k_norm.weight.data.copy_(aw["k_norm.weight"])
    hf_attn_layer.mlp.gate_proj.weight.data.copy_(payload["mlp_w"]["gate_proj.weight"])
    hf_attn_layer.mlp.up_proj.weight.data.copy_(payload["mlp_w"]["up_proj.weight"])
    hf_attn_layer.mlp.down_proj.weight.data.copy_(payload["mlp_w"]["down_proj.weight"])

    layer_cache = DynamicCache(config=hf_cfg)
    ref_layer_p = hf_attn_layer(
        x_seq[:t_p].unsqueeze(0),
        position_embeddings=(cos_p, sin_p),
        attention_mask=causal_p,
        past_key_values=layer_cache,
    )
    ref_layer_d = hf_attn_layer(
        x_seq[t_p : t_p + 1].unsqueeze(0),
        position_embeddings=(cos_d, sin_d),
        attention_mask=None,
        past_key_values=layer_cache,
    )

    hf_gdn_layer = Qwen3_5DecoderLayer(hf_cfg, layer_idx=0).to(torch.bfloat16)
    hf_gdn_layer.eval()
    gw = payload["gdn_w"]
    hf_gdn_layer.input_layernorm.weight.data.copy_(payload["input_layernorm"])
    hf_gdn_layer.post_attention_layernorm.weight.data.copy_(payload["post_attention_layernorm"])
    hf_gdn_layer.linear_attn.in_proj_qkv.weight.data.copy_(gw["in_proj_qkv.weight"])
    hf_gdn_layer.linear_attn.in_proj_z.weight.data.copy_(gw["in_proj_z.weight"])
    hf_gdn_layer.linear_attn.in_proj_a.weight.data.copy_(gw["in_proj_a.weight"])
    hf_gdn_layer.linear_attn.in_proj_b.weight.data.copy_(gw["in_proj_b.weight"])
    hf_gdn_layer.linear_attn.conv1d.weight.data.copy_(gw["conv1d.weight"])
    hf_gdn_layer.linear_attn.A_log.data.copy_(gw["A_log"])
    hf_gdn_layer.linear_attn.dt_bias.data.copy_(gw["dt_bias"])
    hf_gdn_layer.linear_attn.norm.weight.data.copy_(gw["norm.weight"])
    hf_gdn_layer.linear_attn.out_proj.weight.data.copy_(gw["out_proj.weight"])
    hf_gdn_layer.mlp.gate_proj.weight.data.copy_(payload["mlp_w"]["gate_proj.weight"])
    hf_gdn_layer.mlp.up_proj.weight.data.copy_(payload["mlp_w"]["up_proj.weight"])
    hf_gdn_layer.mlp.down_proj.weight.data.copy_(payload["mlp_w"]["down_proj.weight"])
    ref_gdn_p = hf_gdn_layer(
        x_seq[:t_p].unsqueeze(0),
        position_embeddings=(cos_p, sin_p),
        attention_mask=None,
    )

torch.save(
    {
        "ref_norm": ref_norm,
        "ref_q_rot": ref_q_rot[0].transpose(0, 1),
        "ref_k_rot": ref_k_rot[0].transpose(0, 1),
        "ref_mlp": ref_mlp,
        "ref_attn_p": ref_attn_p[0],
        "ref_attn_d": ref_attn_d[0],
        "ref_layer_p": ref_layer_p[0],
        "ref_layer_d": ref_layer_d[0],
        "ref_gdn_p": ref_gdn_p[0],
    },
    sys.argv[2],
)
print("TRANSFORMERS_ORACLE_OK")
"""
    env = dict(os.environ)
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env["PYTHONNOUSERSITE"] = "1"
    proc = subprocess.run(
        [str(MXH_PYTHON), "-c", script, str(in_path), str(out_path)],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "TRANSFORMERS_ORACLE_OK" in proc.stdout

    refs = torch.load(out_path, map_location="cpu", weights_only=True)
    assert (refs["ref_norm"] - ail_norm).abs().max().item() == 0.0
    assert (refs["ref_q_rot"] - ail_q_rot).abs().max().item() == 0.0
    assert (refs["ref_k_rot"] - ail_k_rot).abs().max().item() == 0.0
    assert (refs["ref_mlp"] - ail_mlp).abs().max().item() == 0.0
    assert (refs["ref_attn_p"] - ail_attn_p).abs().max().item() == 0.0
    assert (refs["ref_attn_d"] - ail_attn_d).abs().max().item() == 0.0
    assert (refs["ref_layer_p"] - ail_layer_p).abs().max().item() == 0.0
    assert (refs["ref_layer_d"] - ail_layer_d).abs().max().item() == 0.0

    gdn_metrics = eval_tensor_metrics(ail_gdn_p, refs["ref_gdn_p"])
    assert gdn_metrics["passed"] is True, gdn_metrics
    assert gdn_metrics["cos_sim"] >= 0.9999, gdn_metrics


@pytest.mark.cpu
def test_p2_r0_eval_tensor_metrics_max_mismatch_ratio() -> None:
    gold = torch.ones((1000,), dtype=torch.float32)

    # 1. Default max_mismatch_ratio=0.0 strictly rejects even 1 mismatched element.
    one_err = gold.clone()
    one_err[0] = 1.07  # diff=0.07 > tol=0.03+0.03=0.06, while rel_l2 ~ 0.0022 << 0.03
    m_strict = eval_tensor_metrics(one_err, gold)
    assert m_strict["numel"] == 1000
    assert m_strict["mismatch_count"] == 1
    assert m_strict["mismatch_ratio"] == pytest.approx(1e-3)
    assert m_strict["max_mismatch_ratio"] == 0.0
    assert m_strict["rel_l2"] <= FROZEN_P2_THRESHOLDS.prefill_max_rel_l2
    assert m_strict["cos_sim"] >= FROZEN_P2_THRESHOLDS.prefill_min_cos
    assert m_strict["passed"] is False

    # 2. Explicit real_bf16_max_mismatch_ratio=1e-3 passes at boundary 1/1000 and fails at 2/1000.
    real_ratio = FROZEN_P2_THRESHOLDS.real_bf16_max_mismatch_ratio
    assert real_ratio == 1e-3
    m_pass_boundary = eval_tensor_metrics(one_err, gold, max_mismatch_ratio=real_ratio)
    assert m_pass_boundary["mismatch_count"] == 1
    assert m_pass_boundary["mismatch_ratio"] == pytest.approx(1e-3)
    assert m_pass_boundary["max_mismatch_ratio"] == 1e-3
    assert m_pass_boundary["passed"] is True

    two_err = gold.clone()
    two_err[0] = 1.07
    two_err[1] = 1.07  # 2/1000 = 2e-3 > 1e-3, still within rel_l2 (~0.0031) and cos_sim
    m_fail_boundary = eval_tensor_metrics(two_err, gold, max_mismatch_ratio=real_ratio)
    assert m_fail_boundary["mismatch_count"] == 2
    assert m_fail_boundary["mismatch_ratio"] == pytest.approx(2e-3)
    assert m_fail_boundary["rel_l2"] <= FROZEN_P2_THRESHOLDS.prefill_max_rel_l2
    assert m_fail_boundary["cos_sim"] >= FROZEN_P2_THRESHOLDS.prefill_min_cos
    assert m_fail_boundary["passed"] is False

    # 3. rel_l2, cos_sim, nan_count==0, inf_count==0 remain strictly enforced with max_mismatch_ratio=1e-3.
    big_uniform_err = torch.full((1000,), 1.04, dtype=torch.float32)  # within element tol 0.06, rel_l2=0.04 > 0.03
    m_rel = eval_tensor_metrics(big_uniform_err, gold, max_mismatch_ratio=real_ratio)
    assert m_rel["mismatch_count"] == 0
    assert m_rel["rel_l2"] > FROZEN_P2_THRESHOLDS.prefill_max_rel_l2
    assert m_rel["passed"] is False

    ortho_gold = torch.zeros((2000,), dtype=torch.float32)
    ortho_gold[0] = 0.02
    ortho_act = torch.zeros((2000,), dtype=torch.float32)
    ortho_act[1] = 0.02  # within atol=0.03 -> mismatch_count=0; isolate cos_sim < min_cos_sim
    m_cos = eval_tensor_metrics(
        ortho_act,
        ortho_gold,
        max_rel_l2=2.0,
        max_mismatch_ratio=real_ratio,
    )
    assert m_cos["mismatch_count"] == 0
    assert m_cos["rel_l2"] <= 2.0
    assert m_cos["cos_sim"] < FROZEN_P2_THRESHOLDS.prefill_min_cos
    assert m_cos["passed"] is False

    nan_tensor = gold.clone()
    nan_tensor[0] = float("nan")
    m_nan = eval_tensor_metrics(nan_tensor, gold, max_mismatch_ratio=real_ratio)
    assert m_nan["nan_count"] == 1
    assert m_nan["passed"] is False

    inf_tensor = gold.clone()
    inf_tensor[0] = float("inf")
    m_inf = eval_tensor_metrics(inf_tensor, gold, max_mismatch_ratio=real_ratio)
    assert m_inf["inf_count"] == 1
    assert m_inf["passed"] is False

    # 4. Invalid max_mismatch_ratio values raise ValueError.
    bad_ratios: tuple[Any, ...] = (-0.001, 1.001, True, float("nan"))
    for bad in bad_ratios:
        with pytest.raises(ValueError, match="max_mismatch_ratio"):
            eval_tensor_metrics(gold, gold, max_mismatch_ratio=bad)

    # 5. Empty tensor edge case avoids ZeroDivisionError.
    empty = torch.empty((0,), dtype=torch.bfloat16)
    m_empty = eval_tensor_metrics(empty, empty)
    assert m_empty["numel"] == 0
    assert m_empty["mismatch_ratio"] == 0.0
    assert m_empty["passed"] is True
