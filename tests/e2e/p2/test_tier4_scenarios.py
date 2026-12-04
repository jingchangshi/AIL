"""Tier 4: Real-World Application Scenarios (6 end-to-end 64-layer scenarios)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from ail.backends.pypto.p2_contracts import MAX_REGISTERED_CALLABLE_IDS
from ail.contracts import DeviceBackend
from ail.models.qwen3_8_gdn.full_config import QWEN3_8_27B_FULL_CONFIG, Qwen38FullConfig
from ail.models.qwen3_8_gdn.full_state import DEFAULT_P2_MAX_SEQ
from ail.models.qwen3_8_gdn.tokenizer import (
    ENDOFTEXT_TOKEN_ID,
    IM_END_TOKEN_ID,
    THINK_START_TOKEN_ID,
    Qwen38Tokenizer,
    format_chat_prompt,
)

from .conftest import (
    assert_p2_64l_dual_logits_close,
    assert_p2_logits_close,
    stream_cpu_golden_requests,
    to_torch_tensor,
)


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier4
@pytest.mark.npu
@pytest.mark.p2_m4
@pytest.mark.requires_full_weights
def test_t4_01_multiturn_chat_generation_and_eos_handling(full_64l_e2e_session: dict[str, Any]) -> None:
    runner = full_64l_e2e_session["runner"]
    tokenizer: Qwen38Tokenizer = full_64l_e2e_session["tokenizer"]
    runner.reset()

    turn1 = format_chat_prompt("What is 2 + 2?", system_prompt="Answer concisely.", enable_thinking=False)
    prompt = (
        f"{turn1}4<|im_end|>\n"
        "<|im_start|>user\nMultiply that result by 3.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    prompt_ids = tokenizer.encode(prompt)
    assert IM_END_TOKEN_ID in prompt_ids

    out_ids = list(runner.generate(prompt_ids, max_new_tokens=32, eos_token_ids=(IM_END_TOKEN_ID, ENDOFTEXT_TOKEN_ID)))
    assert len(out_ids) >= 1
    assert all(0 <= tid < QWEN3_8_27B_FULL_CONFIG.vocab_size for tid in out_ids)
    # No tokens should be emitted after the first EOS token.
    for idx, tid in enumerate(out_ids):
        if tid in (IM_END_TOKEN_ID, ENDOFTEXT_TOKEN_ID):
            assert idx == len(out_ids) - 1
            break
    decoded = tokenizer.decode(out_ids, skip_special_tokens=True)
    assert isinstance(decoded, str) and len(decoded.strip()) > 0


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier4
@pytest.mark.npu
@pytest.mark.p2_m4
@pytest.mark.requires_full_weights
def test_t4_02_python_coding_generation_32_greedy_steps(full_64l_e2e_session: dict[str, Any]) -> None:
    cfg: Qwen38FullConfig = full_64l_e2e_session["cfg"]
    runner = full_64l_e2e_session["runner"]
    tokenizer: Qwen38Tokenizer = full_64l_e2e_session["tokenizer"]
    weights_dir: Path = full_64l_e2e_session["weights_dir"]
    runner.reset()

    prompt = format_chat_prompt(
        "Write a clean Python function `binary_search(nums, target)` with type annotations.",
        system_prompt="You are a concise Python programmer.",
        enable_thinking=False,
    )
    prompt_ids = tokenizer.encode(prompt)
    prefill_logits = to_torch_tensor(runner.prefill(prompt_ids))
    assert torch.isfinite(prefill_logits).all()

    generated: list[int] = []
    dec_logits: list[torch.Tensor] = []
    next_tok = int(torch.argmax(prefill_logits[-1]).item())
    for _ in range(32):
        generated.append(next_tok)
        logits = to_torch_tensor(runner.decode_step(next_tok))
        assert torch.isfinite(logits).all()
        dec_logits.append(logits)
        next_tok = int(torch.argmax(logits[-1]).item())

    golden_res, _ = stream_cpu_golden_requests(
        weights_dir,
        cfg,
        {"t4_02": {"prefill_ids": prompt_ids, "decode_ids": generated, "max_seq": DEFAULT_P2_MAX_SEQ}},
        verify_sha256=False,
        include_bf16=True,
    )
    assert_p2_64l_dual_logits_close(
        prefill_logits,
        golden_res["t4_02"]["prefill_logits_bf16"],
        golden_res["t4_02"]["prefill_logits"],
        is_decode=False,
        label="T4-02 64L prefill",
    )
    for step in range(32):
        assert_p2_64l_dual_logits_close(
            dec_logits[step],
            golden_res["t4_02"]["decode_logits_bf16"][step],
            golden_res["t4_02"]["decode_logits"][step],
            is_decode=True,
            label=f"T4-02 64L decode step={step}",
        )

    text = tokenizer.decode(generated, skip_special_tokens=True)
    assert len(generated) == 32
    assert isinstance(text, str) and len(text.strip()) > 0


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier4
@pytest.mark.npu
@pytest.mark.p2_m4
@pytest.mark.requires_full_weights
def test_t4_03_thinking_reasoning_mode_with_think_tokens(full_64l_e2e_session: dict[str, Any]) -> None:
    runner = full_64l_e2e_session["runner"]
    tokenizer: Qwen38Tokenizer = full_64l_e2e_session["tokenizer"]
    runner.reset()

    prompt = format_chat_prompt(
        "Explain step by step why 17 is a prime number.",
        enable_thinking=True,
    )
    prompt_ids = tokenizer.encode(prompt)
    assert prompt_ids[-2] == THINK_START_TOKEN_ID or THINK_START_TOKEN_ID in prompt_ids

    logits = to_torch_tensor(runner.prefill(prompt_ids))
    assert torch.isfinite(logits).all()
    generated: list[int] = []
    next_tok = int(torch.argmax(logits[-1]).item())
    for _ in range(32):
        generated.append(next_tok)
        logits = to_torch_tensor(runner.decode_step(next_tok))
        assert torch.isfinite(logits).all()
        next_tok = int(torch.argmax(logits[-1]).item())

    text = tokenizer.decode(generated, skip_special_tokens=False)
    assert len(generated) == 32
    assert isinstance(text, str) and len(text) > 0


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier4
@pytest.mark.npu
@pytest.mark.p2_m4
@pytest.mark.requires_full_weights
def test_t4_04_long_prefill_above_128_plus_32_continuous_decode_steps(
    full_64l_e2e_session: dict[str, Any],
) -> None:
    backend: DeviceBackend = full_64l_e2e_session["backend"]
    runner = full_64l_e2e_session["runner"]
    tokenizer: Qwen38Tokenizer = full_64l_e2e_session["tokenizer"]
    runner.reset()

    long_user = " ".join(f"item_{i}: value_{i * 3 + 1}." for i in range(18))
    prompt = format_chat_prompt(f"Summarize the following numbered items:\n{long_user}", enable_thinking=False)
    prompt_ids = tokenizer.encode(prompt)
    assert 128 <= len(prompt_ids) <= 480
    assert len(prompt_ids) >= 132
    assert len(prompt_ids) + 32 <= DEFAULT_P2_MAX_SEQ

    logits = to_torch_tensor(runner.prefill(prompt_ids))
    assert torch.isfinite(logits).all()
    stats_before = dict(backend.stats())

    next_tok = int(torch.argmax(logits[-1]).item())
    for _ in range(32):
        logits = to_torch_tensor(runner.decode_step(next_tok))
        assert torch.isfinite(logits).all()
        next_tok = int(torch.argmax(logits[-1]).item())

    stats_after = dict(backend.stats())
    summary = runner.profile_summary()
    assert summary["seq_pos"] >= len(prompt_ids) + 32 >= 164
    assert int(summary["registered_callable_count"]) < MAX_REGISTERED_CALLABLE_IDS
    # Resident weights must not be re-transferred during decode.
    delta_h2d = int(stats_after.get("h2d_bytes", 0)) - int(stats_before.get("h2d_bytes", 0))
    assert delta_h2d < 1024 * 1024


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier4
@pytest.mark.npu
@pytest.mark.p2_m4
@pytest.mark.requires_full_weights
def test_t4_05_two_request_isolation_in_single_session(full_64l_e2e_session: dict[str, Any]) -> None:
    runner = full_64l_e2e_session["runner"]
    tokenizer: Qwen38Tokenizer = full_64l_e2e_session["tokenizer"]
    runner.reset()

    req1_ids = tokenizer.encode(format_chat_prompt("Name three primary colors.", enable_thinking=False))
    req2_ids = tokenizer.encode(format_chat_prompt("Define kinetic energy in one sentence.", enable_thinking=False))

    # Run Request 1
    l1_a = to_torch_tensor(runner.prefill(req1_ids))
    toks1_a: list[int] = [int(torch.argmax(l1_a[-1]).item())]
    for _ in range(31):
        ld = to_torch_tensor(runner.decode_step(toks1_a[-1]))
        toks1_a.append(int(torch.argmax(ld[-1]).item()))

    # Reset and run Request 2
    runner.reset()
    l2 = to_torch_tensor(runner.prefill(req2_ids))
    toks2: list[int] = [int(torch.argmax(l2[-1]).item())]
    for _ in range(31):
        ld = to_torch_tensor(runner.decode_step(toks2[-1]))
        toks2.append(int(torch.argmax(ld[-1]).item()))
    assert len(toks2) == 32

    # Reset and repeat Request 1 — must match Request 1 identically without bleed from Request 2.
    runner.reset()
    l1_b = to_torch_tensor(runner.prefill(req1_ids))
    toks1_b: list[int] = [int(torch.argmax(l1_b[-1]).item())]
    for _ in range(31):
        ld = to_torch_tensor(runner.decode_step(toks1_b[-1]))
        toks1_b.append(int(torch.argmax(ld[-1]).item()))

    assert toks1_a == toks1_b
    assert_p2_logits_close(l1_b, l1_a, label="T4-05 repeat Request 1 logits")


@pytest.mark.e2e
@pytest.mark.p2_e2e_tier4
@pytest.mark.npu
@pytest.mark.p2_m4
@pytest.mark.requires_full_weights
def test_t4_06_deterministic_greedy_reproducibility_and_profile_audit(
    full_64l_e2e_session: dict[str, Any],
) -> None:
    runner = full_64l_e2e_session["runner"]
    tokenizer: Qwen38Tokenizer = full_64l_e2e_session["tokenizer"]
    runner.reset()

    prompt_ids = tokenizer.encode(
        format_chat_prompt("List the first 5 prime numbers.", enable_thinking=False)
    )

    run1 = list(runner.generate(prompt_ids, max_new_tokens=32))
    runner.reset()
    run2 = list(runner.generate(prompt_ids, max_new_tokens=32))
    assert run1 == run2
    assert len(run1) >= 1

    summary = runner.profile_summary()
    cid_count = int(summary["registered_callable_count"])
    assert 31 <= cid_count <= 35
    assert cid_count < MAX_REGISTERED_CALLABLE_IDS
    assert float(summary["prefill_latency_ms"]) > 0.0
    assert float(summary["decode_latency_ms"]) > 0.0
    assert float(summary["tokens_per_sec"]) > 0.0
    assert int(summary["resident_weights_bytes"]) == 53_791_996_928
