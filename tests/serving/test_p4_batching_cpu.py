"""CPU unit, equivalence, interleaving, Hybrid Cache, and concurrency tests for P4."""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import http.client
import json
from pathlib import Path
import re
import socket
import threading
import time

import pytest
import torch

from ail.contracts.cache import BatchPlan, BatchStepOutput, HybridCacheConfig
from ail.contracts.errors import DevicePoisonedError, QueueFullError, RequestRejectedError
from ail.contracts.runtime import (
    FinishReason,
    IncrementalDecoder,
    RequestStatus,
    RunnerHealthSnapshot,
    SamplingParams,
)
from ail.models.qwen3_8_gdn.tokenizer import (
    ENDOFTEXT_TOKEN_ID,
    IM_END_TOKEN_ID,
    IncrementalTokenDecoder,
    Qwen38Tokenizer,
    bytes_to_unicode,
    format_chat_messages,
)
from ail.runtime.batch_engine import ContinuousBatchingEngine
from ail.runtime.hybrid_cache import HybridCacheManager
from ail.serving.server import AILHttpServer

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_byte_vocab() -> tuple[dict[str, int], dict[int, str]]:
    b2u = bytes_to_unicode()
    vocab: dict[str, int] = {b2u[b]: b for b in range(256)}
    vocab["<|endoftext|>"] = ENDOFTEXT_TOKEN_ID
    vocab["<|im_start|>"] = 248045
    vocab["<|im_end|>"] = IM_END_TOKEN_ID
    return vocab, {v: k for k, v in vocab.items()}


@dataclass
class _FakeSlotState:
    history: list[int] = field(default_factory=list)
    step_count: int = 0
    is_valid: bool = True


class _FakeBatchedTextModelRunner:
    """Deterministic multi-slot fake `BatchedTextModelRunner` detecting any state bleed."""

    def __init__(
        self,
        *,
        max_slots: int = 6,
        max_seq: int = 512,
        prefill_chunk_tokens: int = 64,
        max_output_bytes: int = 6,
        step_delay_s: float = 0.0,
        nan_on_token: int | None = None,
        poison_on_step: int | None = None,
    ) -> None:
        vocab, _ = _make_byte_vocab()
        self._tok = Qwen38Tokenizer.from_vocab_merges(
            vocab=vocab,
            merges=(),
            added_tokens={
                "<|endoftext|>": ENDOFTEXT_TOKEN_ID,
                "<|im_start|>": 248045,
                "<|im_end|>": IM_END_TOKEN_ID,
            },
        )
        self._max_slots = max_slots
        self._max_seq = max_seq
        self._chunk_tokens = prefill_chunk_tokens
        self._max_output_bytes = max_output_bytes
        self._step_delay_s = step_delay_s
        self._nan_on_token = nan_on_token
        self._poison_on_step = poison_on_step
        self._slots: dict[int, _FakeSlotState] = {}
        self._poisoned = False
        self._poison_reason: str | None = None
        self._closed = False
        self.plan_history: list[tuple[str, tuple[str, ...]]] = []
        self.executed_steps = 0

    @property
    def model_id(self) -> str:
        return "Qwen/Qwen3.8-27B"

    @property
    def model_revision(self) -> str:
        return "rev-p4-test"

    @property
    def dtype(self) -> str:
        return "bf16"

    @property
    def max_seq(self) -> int:
        return self._max_seq

    @property
    def vocab_size(self) -> int:
        return 248320

    @property
    def eos_token_ids(self) -> tuple[int, ...]:
        return tuple(self._tok.eos_token_ids)

    @property
    def max_slots(self) -> int:
        return self._max_slots

    @property
    def prefill_chunk_tokens(self) -> int:
        return self._chunk_tokens

    def encode_text(self, text: str) -> list[int]:
        return [int(b) for b in text.encode("utf-8")]

    def encode_chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        enable_thinking: bool = False,
    ) -> list[int]:
        prompt = format_chat_messages(messages, enable_thinking=enable_thinking)
        return self.encode_text(prompt)

    def new_incremental_decoder(self) -> IncrementalDecoder:
        return IncrementalTokenDecoder(self._tok, skip_special_tokens=True)

    def alloc_slot(self, slot_id: int) -> None:
        if slot_id < 0 or slot_id >= self._max_slots:
            raise ValueError(f"slot_id {slot_id} out of range")
        if slot_id not in self._slots:
            self._slots[slot_id] = _FakeSlotState()

    def reset_slot(self, slot_id: int) -> None:
        st = self._slots[slot_id]
        st.history.clear()
        st.step_count = 0
        st.is_valid = True

    def free_slot(self, slot_id: int) -> None:
        self._slots.pop(slot_id, None)

    def copy_slot_state(self, src_slot_id: int, dst_slot_id: int) -> None:
        src = self._slots[src_slot_id]
        self._slots[dst_slot_id] = _FakeSlotState(
            history=list(src.history),
            step_count=src.step_count,
            is_valid=src.is_valid,
        )

    def _compute_logits_from_history(self, st: _FakeSlotState, prompt_len: int) -> torch.Tensor:
        logits = torch.full((1, self.vocab_size), -20.0, dtype=torch.bfloat16)
        if self._nan_on_token is not None and self._nan_on_token in st.history:
            logits[0, 0] = float("nan")
            return logits
        generated_so_far = st.step_count
        if generated_so_far >= self._max_output_bytes:
            logits[0, IM_END_TOKEN_ID] = 15.0
            return logits
        acc = sum((i + 1) * tok for i, tok in enumerate(st.history))
        out_byte = ord("A") + ((acc + prompt_len + generated_so_far) % 26)
        logits[0, out_byte] = 15.0
        logits[0, ord("a") + ((acc + 1) % 26)] = 10.0
        st.step_count += 1
        return logits

    def execute_batch_plan(self, plan: BatchPlan) -> BatchStepOutput:
        if self._step_delay_s > 0.0:
            time.sleep(self._step_delay_s)
        if self._poison_on_step is not None and self.executed_steps == self._poison_on_step:
            self._poisoned = True
            self._poison_reason = "simulated batch device poison"
            raise DevicePoisonedError(self._poison_reason)
        if self._poisoned:
            raise DevicePoisonedError(self._poison_reason or "poisoned")
        self.executed_steps += 1

        logits_by_req: dict[str, torch.Tensor] = {}
        committed: dict[str, int] = {}
        if plan.step_kind == "prefill_chunk":
            rids = tuple(item.request_id for item in plan.prefill_items)
            self.plan_history.append(("prefill_chunk", rids))
            for item in plan.prefill_items:
                st = self._slots[item.slot_id]
                assert len(st.history) == item.start_pos, (
                    f"start_pos mismatch: slot len={len(st.history)} != {item.start_pos}"
                )
                st.history.extend(item.token_ids)
                committed[item.request_id] = len(item.token_ids)
                if item.compute_logits:
                    logits_by_req[item.request_id] = self._compute_logits_from_history(
                        st, len(st.history)
                    )
        else:
            rids = tuple(item.request_id for item in plan.decode_items)
            self.plan_history.append(("decode_batch", rids))
            for d_item in plan.decode_items:
                st = self._slots[d_item.slot_id]
                assert len(st.history) == d_item.seq_pos, (
                    f"seq_pos mismatch: slot len={len(st.history)} != {d_item.seq_pos}"
                )
                st.history.append(d_item.token_id)
                committed[d_item.request_id] = 1
                logits_by_req[d_item.request_id] = self._compute_logits_from_history(
                    st, len(st.history)
                )
        return BatchStepOutput(logits_by_request=logits_by_req, committed_tokens=committed)

    def health_snapshot(self) -> RunnerHealthSnapshot:
        return RunnerHealthSnapshot(
            is_ready=not self._closed and not self._poisoned,
            is_poisoned=self._poisoned,
            model_id=self.model_id,
            max_seq=self._max_seq,
            runtime_name="percounter",
            worker_occupied_cids=9,
            max_registered_cids=64,
            hbm_used_bytes=59_000_000_000,
            hbm_total_bytes=137_438_953_472,
            poison_reason=self._poison_reason,
        )

    def close(self) -> None:
        self._closed = True
        self._slots.clear()


def test_p4_ast_dependency_boundaries_and_hygiene() -> None:
    p4_files = (
        "ail/contracts/cache.py",
        "ail/contracts/runtime.py",
        "ail/contracts/__init__.py",
        "ail/runtime/__init__.py",
        "ail/runtime/hybrid_cache.py",
        "ail/runtime/batch_engine.py",
        "ail/backends/pypto/batched_adapter.py",
        "ail/serving/server.py",
        "ail/serving/app.py",
        "tests/serving/test_p4_batching_cpu.py",
        "tests/serving/test_p4_batching_real_a5.py",
    )
    home_re = re.compile(r"/" + r"home" + r"/")
    ti_token = "#" + " type:" + " ignore"
    forbidden_contracts = {"pypto", "simpler", "torch", "http", "agent_gates", "ail.runtime", "ail.serving"}
    forbidden_runtime = {"pypto", "simpler", "ail.backends", "ail.serving", "http", "agent_gates"}
    forbidden_serving = {"pypto", "simpler", "torch", "agent_gates"}

    for rel in p4_files:
        path = REPO_ROOT / rel
        src = path.read_text(encoding="utf-8")
        assert not home_re.search(src), f"Personal home path in {rel}"
        assert ti_token not in src, f"Forbidden type-ignore comment in {rel}"
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.module == "typing":
                    imported = {a.name for a in node.names}
                    assert "Any" not in imported, f"Forbidden typing.Any in {rel}"
                    assert "cast" not in imported, f"Forbidden typing.cast in {rel}"
                if rel.startswith("ail/contracts/"):
                    for fmod in forbidden_contracts:
                        assert not mod.startswith(fmod), f"Forbidden import {mod} in {rel}"
                elif rel.startswith("ail/runtime/"):
                    for fmod in forbidden_runtime:
                        assert not mod.startswith(fmod), f"Forbidden import {mod} in {rel}"
                elif rel.startswith("ail/serving/") and rel != "ail/serving/app.py":
                    top = mod.split(".", 1)[0]
                    assert top not in forbidden_serving, f"Forbidden import {mod} in {rel}"
                    assert not mod.startswith("ail.backends"), f"Reverse import {mod} in {rel}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("agent_gates"), f"AgentGates import in {rel}"
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "cast", f"Forbidden cast() in {rel}"


def test_p4_hybrid_cache_pages_slots_prefix_pinning_and_isolation() -> None:
    cfg = HybridCacheConfig(
        model_id="Qwen/Qwen3.8-27B",
        model_revision="rev1",
        dtype="bf16",
        page_size=64,
        num_kv_pages=10,
        max_active_slots=3,
        max_prefix_snapshots=2,
    )
    cache = HybridCacheManager(cfg)
    p130 = list(range(10, 140))

    h1, m1, s1 = cache.match_and_allocate("req-1", p130)
    assert m1 == 0 and s1 is None
    assert h1.gdn_slot == h1.conv_slot == 0
    assert len(h1.kv_pages) == 3  # 130 tokens -> 3 * 64 pages
    cache.commit("req-1", 128)
    snap_pair = cache.register_prefix_snapshot("req-1", p130[:128])
    assert snap_pair == (0, 3)  # snapshot slot starts at max_active_slots=3

    # Prefix hit on matching model_id/revision/dtype sharing first 2 pages, isolated slot 1
    p150 = list(range(10, 138)) + [999] * 22
    h2, m2, s2 = cache.match_and_allocate("req-2", p150)
    assert m2 == 128 and s2 == 3
    assert h2.gdn_slot != h1.gdn_slot
    assert h2.kv_pages[:2] == h1.kv_pages[:2]
    assert cache.stats().shared_kv_pages == 2
    assert cache.stats().prefix_hits == 1

    # In-flight pinning defers physical slot/page release until clear_in_flight
    cache.mark_in_flight(["req-1"])
    assert cache.release("req-1") is None
    assert cache.stats().active_slots == 2
    freed = cache.clear_in_flight(["req-1"])
    assert freed == [0]
    assert cache.stats().active_slots == 1

    # Isolated invalidation of req-2 leaves future slots intact and does not affect sibling
    h3, m3, _ = cache.match_and_allocate("req-3", [1, 2, 3])
    assert m3 == 0 and h3.is_valid
    inv = cache.invalidate("req-2")
    assert inv is not None and not inv.is_valid
    assert cache.get_handle("req-3").is_valid
    with pytest.raises(RequestRejectedError):
        cache.commit("req-2", 1)

    cache.release("req-2")
    cache.release("req-3")
    assert cache.stats().active_slots == 0
    assert cache.stats().shared_kv_pages == 0
    assert cache.stats().used_kv_pages == 2


def test_p4_hybrid_cache_capacity_rollback_and_cross_revision_key() -> None:
    cfg = HybridCacheConfig(
        model_id="Qwen/Qwen3.8-27B",
        model_revision="rev1",
        dtype="bf16",
        page_size=64,
        num_kv_pages=3,
        max_active_slots=3,
        max_prefix_snapshots=1,
    )
    cache = HybridCacheManager(cfg)
    cache.match_and_allocate("r1", list(range(120)))  # uses 2 pages
    # Next request needs 2 pages but only 1 page left -> atomic rollback keeps slot & pages free!
    with pytest.raises(QueueFullError):
        cache.match_and_allocate("r2", list(range(120)))
    st = cache.stats()
    assert st.active_slots == 1 and st.free_slots == 2 and st.used_kv_pages == 2

    # Register snapshot on rev1 key and ensure rev2 manager key lookup diverges
    cache.commit("r1", 64)
    snap = cache.register_prefix_snapshot("r1", list(range(64)))
    assert snap == (0, 3)
    rev1_key = cache._prefix_key(list(range(64)))
    cfg2 = HybridCacheConfig(
        model_id="Qwen/Qwen3.8-27B",
        model_revision="rev2",
        dtype="bf16",
        page_size=64,
        num_kv_pages=3,
        max_active_slots=3,
        max_prefix_snapshots=1,
    )
    cache2 = HybridCacheManager(cfg2)
    assert cache2._prefix_key(list(range(64))) != rev1_key
    cache.release("r1")
    cache.clear_snapshots()
    assert cache.stats().used_kv_pages == 0 and cache.stats().active_slots == 0


def test_p4_continuous_batching_packed_vs_independent_equivalence_and_boundaries() -> None:
    boundary_lengths = (1, 17, 63, 64, 65, 127, 128, 129, 255, 256, 257)
    prompts = {
        L: [((L * 13 + i * 7) % 120) + 10 for i in range(L)]
        for L in boundary_lengths
    }

    # 1. Independent sequential single-request baseline
    indep_runner = _FakeBatchedTextModelRunner(max_slots=4, max_seq=512, prefill_chunk_tokens=64)
    indep_engine = ContinuousBatchingEngine(
        runner=indep_runner,
        max_queue_size=16,
        max_batch_size=1,
    )
    baseline: dict[int, tuple[tuple[int, ...], str]] = {}
    try:
        for L in boundary_lengths:
            st = indep_engine.submit(
                prompts[L],
                sampling=SamplingParams(max_tokens=16),
                request_id=f"indep-{L}",
            )
            res = st.result(timeout=5.0)
            assert res.status == RequestStatus.COMPLETED
            baseline[L] = (res.generated_token_ids, res.text)
    finally:
        indep_engine.close()

    # 2. Concurrent mixed-length waves with chunked prefill & continuous batching
    batched_runner = _FakeBatchedTextModelRunner(
        max_slots=6,
        max_seq=512,
        prefill_chunk_tokens=64,
        step_delay_s=0.002,
    )
    batched_engine = ContinuousBatchingEngine(
        runner=batched_runner,
        max_queue_size=32,
        max_batch_size=4,
        max_prefill_chunks_per_turn=1,
    )
    try:
        waves = [
            (1, 134 if 134 in prompts else 129, 257),
            (17, 63, 64, 65),
            (127, 128, 129, 255),
            (1, 256, 257),
        ]
        for w_idx, wave in enumerate(waves):
            streams = [
                batched_engine.submit(
                    prompts[L],
                    sampling=SamplingParams(max_tokens=16),
                    request_id=f"batch-w{w_idx}-{L}",
                )
                for L in wave
            ]
            for L, stream in zip(wave, streams):
                res = stream.result(timeout=10.0)
                assert res.status == RequestStatus.COMPLETED
                assert (res.generated_token_ids, res.text) == baseline[L], (
                    f"Equivalence mismatch at boundary L={L}"
                )
        cs = batched_engine.cache_stats()
        assert cs.active_slots == 0 and cs.used_kv_pages == 0 and cs.shared_kv_pages == 0
    finally:
        batched_engine.close()


def test_p4_chunked_prefill_interleaving_prefix_cancel_fault_and_poison() -> None:
    # 1. Verify chunked prefill interleaves with active decode steps
    runner = _FakeBatchedTextModelRunner(
        max_slots=6,
        max_seq=512,
        prefill_chunk_tokens=64,
        max_output_bytes=10,
        step_delay_s=0.015,
    )
    engine = ContinuousBatchingEngine(
        runner=runner,
        max_queue_size=16,
        max_batch_size=3,
        max_prefill_chunks_per_turn=1,
        enable_prefix_caching=True,
    )
    try:
        short_prompt = [20 + i for i in range(12)]
        long_prompt = [40 + (i % 60) for i in range(256)]  # 4 chunks of 64
        s_short = engine.submit(short_prompt, sampling=SamplingParams(max_tokens=16), request_id="dec")
        # Wait until short request enters decoding before submitting long 4-chunk prefill
        ev_iter = s_short.events()
        first_ev = next(ev_iter)
        assert first_ev.token_id is not None
        s_long = engine.submit(long_prompt, sampling=SamplingParams(max_tokens=16), request_id="long")
        list(ev_iter)
        r_short = s_short.result(timeout=5.0)
        r_long = s_long.result(timeout=5.0)
        assert r_short.status == RequestStatus.COMPLETED and r_long.status == RequestStatus.COMPLETED

        # Inspect plan_history: at least one decode_batch occurred after long prefill started
        # and before long prefill's final chunk!
        long_prefill_indices = [
            i
            for i, (kind, rids) in enumerate(runner.plan_history)
            if kind == "prefill_chunk" and "long" in rids
        ]
        assert len(long_prefill_indices) == 4
        interleaved_decodes = [
            i
            for i, (kind, rids) in enumerate(runner.plan_history)
            if kind == "decode_batch"
            and "dec" in rids
            and long_prefill_indices[0] < i < long_prefill_indices[-1]
        ]
        assert interleaved_decodes, f"Expected decode_batch interleaved between prefill chunks: {runner.plan_history}"

        # Prefix reuse check: submit prompt sharing 128-token prefix with `long`
        prefix_child = long_prompt[:128] + [77, 78, 79]
        s_pref = engine.submit(prefix_child, sampling=SamplingParams(max_tokens=16), request_id="pref")
        r_pref = s_pref.result(timeout=5.0)
        assert r_pref.status == RequestStatus.COMPLETED
        assert engine.cache_stats().prefix_hits >= 1

        # Verify prefix-reused output matches zero-prefix independent execution 100%
        ref_runner = _FakeBatchedTextModelRunner(
            max_slots=2, max_seq=512, prefill_chunk_tokens=64, max_output_bytes=10
        )
        ref_engine = ContinuousBatchingEngine(runner=ref_runner, max_batch_size=1)
        try:
            ref_res = ref_engine.submit(
                prefix_child, sampling=SamplingParams(max_tokens=16), request_id="ref"
            ).result(timeout=5.0)
            assert (r_pref.generated_token_ids, r_pref.text) == (
                ref_res.generated_token_ids,
                ref_res.text,
            )
        finally:
            ref_engine.close()

        # 2. Concurrent cancellation + per-request NaN fault isolation alongside healthy request
        nan_runner = _FakeBatchedTextModelRunner(
            max_slots=4,
            max_seq=512,
            prefill_chunk_tokens=64,
            max_output_bytes=8,
            step_delay_s=0.01,
            nan_on_token=199,
        )
        eng_iso = ContinuousBatchingEngine(runner=nan_runner, max_queue_size=8, max_batch_size=3)
        try:
            s_ok = eng_iso.submit([30, 31, 32], sampling=SamplingParams(max_tokens=16), request_id="ok")
            s_can = eng_iso.submit([50, 51, 52], sampling=SamplingParams(max_tokens=16), request_id="cancel")
            s_bad = eng_iso.submit([60, 199, 62], sampling=SamplingParams(max_tokens=16), request_id="nan")
            for ev in s_can.events():
                s_can.cancel()
                break
            r_ok = s_ok.result(timeout=5.0)
            r_can = s_can.result(timeout=5.0)
            r_bad = s_bad.result(timeout=5.0)
            assert r_ok.status == RequestStatus.COMPLETED
            assert r_can.status == RequestStatus.CANCELLED
            assert r_bad.status == RequestStatus.FAILED
            assert eng_iso.metrics_snapshot().runner_health.is_ready is True
            assert eng_iso.metrics_snapshot().runner_health.is_poisoned is False
            cs_iso = eng_iso.cache_stats()
            assert cs_iso.active_slots == 0 and cs_iso.used_kv_pages == 0
            assert cs_iso.invalidated_handles == 1
        finally:
            eng_iso.close()
    finally:
        engine.close()

    # 3. DevicePoisonedError cleanly transitions engine & HTTP /healthz -> 503
    p_runner = _FakeBatchedTextModelRunner(max_slots=3, poison_on_step=1)
    p_engine = ContinuousBatchingEngine(runner=p_runner, max_queue_size=4, max_batch_size=2)
    try:
        sp = p_engine.submit([20, 21, 22], sampling=SamplingParams(max_tokens=8), request_id="boom")
        rp = sp.result(timeout=5.0)
        assert rp.status == RequestStatus.FAILED
        assert p_engine.metrics_snapshot().runner_health.is_poisoned is True
        with pytest.raises(DevicePoisonedError):
            p_engine.submit([20, 21], sampling=SamplingParams(max_tokens=4))
    finally:
        p_engine.close()


def _post_json(port: int, path: str, payload: dict[str, object]) -> tuple[int, dict[str, object]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15.0)
    try:
        conn.request(
            "POST",
            path,
            body=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read().decode("utf-8"))
    finally:
        conn.close()


def test_p4_http_sse_concurrent_4client_stress() -> None:
    runner = _FakeBatchedTextModelRunner(
        max_slots=6,
        max_seq=512,
        prefill_chunk_tokens=64,
        max_output_bytes=8,
        step_delay_s=0.002,
    )
    engine = ContinuousBatchingEngine(
        runner=runner,
        max_queue_size=64,
        max_batch_size=4,
        max_prefill_chunks_per_turn=1,
    )
    srv = AILHttpServer(engine, host="127.0.0.1", port=0)
    srv.start(wait_ready_timeout=10.0)
    try:
        # Build single-request baseline for 4 distinct prompts
        test_prompts = [
            "Alpha short prompt",
            "Beta " + ("token " * 30),  # > 64 bytes -> multi-chunk prefill
            "Gamma medium prompt 12345",
            "Delta 中文多字节 concurrent",
        ]
        expected_chat: dict[str, str] = {}
        expected_comp: dict[str, str] = {}
        for p in test_prompts:
            st, body = _post_json(
                srv.port,
                "/v1/chat/completions",
                {
                    "model": "Qwen/Qwen3.8-27B",
                    "messages": [{"role": "user", "content": p}],
                    "temperature": 0.0,
                    "max_tokens": 16,
                    "stream": False,
                },
            )
            assert st == 200
            expected_chat[p] = str(body["choices"][0]["message"]["content"])

            st_c, body_c = _post_json(
                srv.port,
                "/v1/completions",
                {
                    "model": "Qwen/Qwen3.8-27B",
                    "prompt": p,
                    "temperature": 0.0,
                    "max_tokens": 16,
                    "stream": False,
                },
            )
            assert st_c == 200
            expected_comp[p] = str(body_c["choices"][0]["text"])

        # 4 concurrent clients x 12 waves = 48 mixed /v1/chat/completions + /v1/completions
        errors: list[str] = []

        def _worker(client_id: int) -> None:
            for wave in range(12):
                p = test_prompts[(client_id + wave) % len(test_prompts)]
                if (client_id + wave) % 2 == 0:
                    st_r, body_r = _post_json(
                        srv.port,
                        "/v1/chat/completions",
                        {
                            "model": "Qwen/Qwen3.8-27B",
                            "messages": [{"role": "user", "content": p}],
                            "temperature": 0.0,
                            "max_tokens": 16,
                            "stream": False,
                        },
                    )
                    if st_r != 200:
                        errors.append(f"client {client_id} wave {wave}: status {st_r}")
                        return
                    got = str(body_r["choices"][0]["message"]["content"])
                    if got != expected_chat[p]:
                        errors.append(f"client {client_id} wave {wave}: {got!r} != {expected_chat[p]!r}")
                        return
                else:
                    st_r, body_r = _post_json(
                        srv.port,
                        "/v1/completions",
                        {
                            "model": "Qwen/Qwen3.8-27B",
                            "prompt": p,
                            "temperature": 0.0,
                            "max_tokens": 16,
                            "stream": False,
                        },
                    )
                    if st_r != 200:
                        errors.append(f"client {client_id} wave {wave}: status {st_r}")
                        return
                    got = str(body_r["choices"][0]["text"])
                    if got != expected_comp[p]:
                        errors.append(f"client {client_id} wave {wave}: {got!r} != {expected_comp[p]!r}")
                        return

        threads = [threading.Thread(target=_worker, args=(cid,)) for cid in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30.0)
        assert not errors, errors

        # Also test abrupt SSE disconnect cancel while another request completes
        sock = socket.create_connection(("127.0.0.1", srv.port), timeout=5.0)
        req_b = json.dumps(
            {
                "model": "Qwen/Qwen3.8-27B",
                "messages": [{"role": "user", "content": test_prompts[1]}],
                "stream": True,
                "max_tokens": 16,
            }
        ).encode("utf-8")
        sock.sendall(
            (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{srv.port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(req_b)}\r\n\r\n"
            ).encode("utf-8")
            + req_b
        )
        buf = b""
        while buf.count(b"data: ") < 2:
            chunk = sock.recv(4096)
            assert chunk
            buf += chunk
        sock.close()

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            snap = engine.metrics_snapshot()
            if snap.cancelled_requests >= 1 and snap.active_requests == 0:
                break
            time.sleep(0.01)

        snap_end = engine.metrics_snapshot()
        assert snap_end.queued_requests == 0
        assert snap_end.active_requests == 0
        assert snap_end.failed_requests == 0
        assert snap_end.cancelled_requests >= 1
        assert snap_end.completed_requests == 56
        cs = engine.cache_stats()
        assert cs.active_slots == 0 and cs.used_kv_pages == 0 and cs.shared_kv_pages == 0
    finally:
        srv.close()


def test_batch_engine_closes_factory_runner_on_init_worker_thread() -> None:
    class _ThreadAffineFakeBatchedRunner(_FakeBatchedTextModelRunner):
        def __init__(self) -> None:
            super().__init__(max_slots=4, max_seq=256, prefill_chunk_tokens=64)
            self.init_tid = threading.get_ident()
            self.close_tid: int | None = None
            self.closed = False

        def close(self) -> None:
            cur_tid = threading.get_ident()
            if cur_tid != self.init_tid:
                raise RuntimeError("close() called from non-init thread")
            self.close_tid = cur_tid
            self.closed = True
            super().close()

    # 1. Normal shutdown closes factory-created runner on worker init thread
    created_ok: list[_ThreadAffineFakeBatchedRunner] = []

    def _factory_ok() -> _ThreadAffineFakeBatchedRunner:
        r = _ThreadAffineFakeBatchedRunner()
        created_ok.append(r)
        return r

    eng_ok = ContinuousBatchingEngine(
        runner_factory=_factory_ok,
        max_queue_size=4,
        max_batch_size=2,
        owns_runner=True,
    )
    try:
        eng_ok.wait_ready(timeout=5.0)
        assert {0, 1}.issubset(created_ok[0]._slots.keys())
        st = eng_ok.submit([20, 21, 22], sampling=SamplingParams(max_tokens=4))
        assert st.result(timeout=5.0).status == RequestStatus.COMPLETED
    finally:
        eng_ok.close(timeout=5.0)

    assert len(created_ok) == 1
    assert created_ok[0].closed is True
    assert created_ok[0].close_tid == created_ok[0].init_tid

    # 2. Startup failure after factory succeeds also closes runner on worker init thread
    created_fail: list[_ThreadAffineFakeBatchedRunner] = []

    def _factory_fail() -> _ThreadAffineFakeBatchedRunner:
        r = _ThreadAffineFakeBatchedRunner()
        created_fail.append(r)
        return r

    bad_cache_cfg = HybridCacheConfig(
        model_id="Qwen/Qwen3.8-27B",
        model_revision="test",
        dtype="bf16",
        page_size=64,
        num_kv_pages=8,
        max_active_slots=99,
    )
    eng_fail = ContinuousBatchingEngine(
        runner_factory=_factory_fail,
        cache_config=bad_cache_cfg,
        max_queue_size=4,
        max_batch_size=2,
        owns_runner=True,
    )
    try:
        with pytest.raises(ValueError, match="exceeding runner.max_slots"):
            eng_fail.wait_ready(timeout=5.0)
    finally:
        eng_fail.close(timeout=5.0)

    assert len(created_fail) == 1
    assert created_fail[0].closed is True
    assert created_fail[0].close_tid == created_fail[0].init_tid


def test_p4_review_r1_fault_isolation_and_threadsafe_stats() -> None:
    from ail.backends.pypto.batched_adapter import PyPTOQwen38BatchedServingAdapter
    from ail.backends.pypto.decoder_layer import HybridDeviceState
    from ail.backends.pypto.qwen3_8_runner import PyPTOQwen38Runner
    from ail.contracts.backend import BufferSpec
    from ail.models.qwen3_8_gdn.full_config import QWEN3_8_27B_FULL_CONFIG

    # 1. Important-1: reset_slot failure in _release_slot_safe drains queued requests without spin
    class _ResetFailRunner(_FakeBatchedTextModelRunner):
        def __init__(self) -> None:
            super().__init__(max_slots=2, max_seq=256, prefill_chunk_tokens=64, max_output_bytes=2)
            self.fail_on_reset = False

        def execute_batch_plan(self, plan: BatchPlan) -> BatchStepOutput:
            self.fail_on_reset = True
            return super().execute_batch_plan(plan)

        def reset_slot(self, slot_id: int) -> None:
            if self.fail_on_reset:
                raise RuntimeError("reset hardware fault")
            super().reset_slot(slot_id)

    r1_runner = _ResetFailRunner()
    eng1 = ContinuousBatchingEngine(
        runner=r1_runner,
        max_queue_size=8,
        max_batch_size=1,
        owns_runner=True,
    )
    try:
        eng1.wait_ready(timeout=5.0)
        s1 = eng1.submit([20, 21], sampling=SamplingParams(max_tokens=1), request_id="active-1")
        s2 = eng1.submit([22, 23], sampling=SamplingParams(max_tokens=1), request_id="queued-2")
        assert s1.result(timeout=5.0).status == RequestStatus.COMPLETED
        res2 = s2.result(timeout=5.0)
        assert res2.status == RequestStatus.FAILED
        assert eng1.metrics_snapshot().runner_health.is_poisoned is True
        assert eng1.metrics_snapshot().queued_requests == 0
    finally:
        eng1.close(timeout=5.0)

    # 2. Important-2: deferred reset_slot failure after clear_in_flight must NOT trigger KeyError in commit
    class _DeferredResetFailRunner(_FakeBatchedTextModelRunner):
        def __init__(self) -> None:
            super().__init__(max_slots=4, max_seq=256, prefill_chunk_tokens=64, max_output_bytes=10)
            self.entered_step = threading.Event()
            self.allow_finish = threading.Event()
            self.fail_next_reset = False

        def execute_batch_plan(self, plan: BatchPlan) -> BatchStepOutput:
            self.entered_step.set()
            assert self.allow_finish.wait(timeout=5.0)
            return super().execute_batch_plan(plan)

        def reset_slot(self, slot_id: int) -> None:
            if self.fail_next_reset:
                raise RuntimeError("deferred reset fault")
            super().reset_slot(slot_id)

    r2_runner = _DeferredResetFailRunner()
    eng2 = ContinuousBatchingEngine(
        runner=r2_runner,
        max_queue_size=8,
        max_batch_size=2,
        owns_runner=True,
    )
    try:
        eng2.wait_ready(timeout=5.0)
        sa = eng2.submit([30, 31], sampling=SamplingParams(max_tokens=4), request_id="cancel-in-flight")
        sb = eng2.submit([32, 33], sampling=SamplingParams(max_tokens=4), request_id="sibling")
        assert r2_runner.entered_step.wait(timeout=5.0)
        assert sa.cancel() is True
        r2_runner.fail_next_reset = True
        r2_runner.allow_finish.set()
        res_a = sa.result(timeout=5.0)
        res_b = sb.result(timeout=5.0)
        assert res_a.status in (RequestStatus.CANCELLED, RequestStatus.FAILED)
        assert res_b.status == RequestStatus.FAILED
        assert eng2.metrics_snapshot().runner_health.is_poisoned is True
        assert eng2._worker.is_alive() is True
    finally:
        r2_runner.allow_finish.set()
        eng2.close(timeout=5.0)

    # 3. Important-3: copy_slot_state failure on prefix snapshot rolls back snapshot and poisons cleanly
    class _CopyFailRunner(_FakeBatchedTextModelRunner):
        def copy_slot_state(self, src_slot_id: int, dst_slot_id: int) -> None:
            raise RuntimeError("prefix snapshot H2D copy failed")

    r3_runner = _CopyFailRunner(max_slots=6, max_seq=512, prefill_chunk_tokens=64)
    eng3 = ContinuousBatchingEngine(
        runner=r3_runner,
        max_queue_size=8,
        max_batch_size=2,
        enable_prefix_caching=True,
        owns_runner=True,
    )
    try:
        eng3.wait_ready(timeout=5.0)
        long_p = [40 + (i % 50) for i in range(130)]
        res3 = eng3.submit(long_p, sampling=SamplingParams(max_tokens=4), request_id="snap-fail").result(
            timeout=5.0
        )
        assert res3.status == RequestStatus.FAILED
        assert eng3.metrics_snapshot().runner_health.is_poisoned is True
        assert eng3.cache_stats().prefix_snapshots == 0
        assert eng3.cache_stats().active_slots == 0
        assert eng3.cache_stats().used_kv_pages == 0
    finally:
        eng3.close(timeout=5.0)

    # 4. Important-4: multi-thread HybridCacheManager.stats() stress during concurrent mutations
    cfg4 = HybridCacheConfig(
        model_id="Qwen/Qwen3.8-27B",
        model_revision="test",
        dtype="bf16",
        page_size=64,
        num_kv_pages=64,
        max_active_slots=8,
        max_prefix_snapshots=4,
    )
    mgr4 = HybridCacheManager(cfg4)
    race_errors: list[str] = []
    stop_readers = threading.Event()

    def _stats_reader() -> None:
        while not stop_readers.is_set():
            try:
                _ = mgr4.stats()
            except Exception as exc:
                race_errors.append(f"{type(exc).__name__}: {exc}")
                return

    readers = [threading.Thread(target=_stats_reader) for _ in range(4)]
    for t in readers:
        t.start()
    try:
        for step in range(200):
            rid = f"r-{step}"
            mgr4.match_and_allocate(rid, [10 + (i % 20) for i in range(65)])
            mgr4.commit(rid, 64)
            if step % 3 == 0:
                mgr4.register_prefix_snapshot(rid, [10 + (i % 20) for i in range(64)])
            mgr4.release(rid)
    finally:
        stop_readers.set()
        for t in readers:
            t.join(timeout=5.0)
    assert not race_errors, race_errors

    # 5. Minor-1 & Minor-2: alloc_slot frees invalid old state; copy_state marks dst invalid on error
    class _FakeStateRunner:
        def __init__(self) -> None:
            self._max_seq = 512
            self._config = QWEN3_8_27B_FULL_CONFIG
            self._chunk_tokens = 64
            self.freed: list[HybridDeviceState] = []
            self.alloc_calls = 0

        def alloc_state(self, *, max_seq: int | None = None) -> HybridDeviceState:
            self.alloc_calls += 1
            return HybridDeviceState(
                config=self._config,
                layer_types=self._config.layer_types,
                max_seq=512 if max_seq is None else max_seq,
            )

        def free_state(self, state: HybridDeviceState) -> None:
            self.freed.append(state)

    @dataclass
    class _DummyBuf:
        spec: BufferSpec
        is_valid: bool = True

    class _FakeDummyBackend:
        _runtime_name = "percounter"
        _poisoned = False

        def copy_d2h(self, handle: _DummyBuf) -> torch.Tensor:
            return torch.zeros(handle.spec.shape, dtype=torch.float32)

        def copy_h2d(self, handle: _DummyBuf, tensor: torch.Tensor) -> None:
            raise RuntimeError("H2D transfer failed mid-copy")

    vocab_m, _ = _make_byte_vocab()
    tok_m = Qwen38Tokenizer.from_vocab_merges(vocab=vocab_m, merges=())
    fake_sr = _FakeStateRunner()
    fake_be = _FakeDummyBackend()
    adapter_m = object.__new__(PyPTOQwen38BatchedServingAdapter)
    adapter_m._backend = fake_be
    adapter_m._runner = fake_sr
    adapter_m._tokenizer = tok_m
    adapter_m._max_slots = 2
    adapter_m._closed = False
    adapter_m._slots = {}
    adapter_m.alloc_slot(0)
    old_st = adapter_m._slots[0]
    old_st.is_valid = False
    adapter_m.alloc_slot(0)
    assert fake_sr.freed == [old_st]
    assert adapter_m._slots[0] is not old_st and adapter_m._slots[0].is_valid is True

    # Verify PyPTOQwen38Runner.copy_state sets dst_state.is_valid = False when copy fails mid-way
    class _FailCopyRunner(PyPTOQwen38Runner):
        def _require_open(self) -> None:
            return

    fc_runner = object.__new__(_FailCopyRunner)
    fc_runner._backend = fake_be
    fc_runner._default_state = None
    fc_runner._config = QWEN3_8_27B_FULL_CONFIG
    buf_a = _DummyBuf(spec=BufferSpec((1, 4), "fp32", "state"))
    buf_b = _DummyBuf(spec=BufferSpec((1, 4), "fp32", "state"))
    src_hs = HybridDeviceState(
        config=QWEN3_8_27B_FULL_CONFIG,
        layer_types=QWEN3_8_27B_FULL_CONFIG.layer_types,
        max_seq=512,
        gdn_conv_states={0: buf_a},
        seq_pos=17,
        is_valid=True,
    )
    dst_hs = HybridDeviceState(
        config=QWEN3_8_27B_FULL_CONFIG,
        layer_types=QWEN3_8_27B_FULL_CONFIG.layer_types,
        max_seq=512,
        gdn_conv_states={0: buf_b},
        seq_pos=0,
        is_valid=True,
    )
    with pytest.raises(RuntimeError, match="H2D transfer failed"):
        fc_runner.copy_state(src_hs, dst_hs)
    assert dst_hs.is_valid is False
    assert dst_hs.invalid_reason is not None and "copy_state failed" in dst_hs.invalid_reason
