"""CPU unit, concurrency, protocol, cancellation, and hygiene tests for P3 serving."""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
import http.client
import json
import os
from pathlib import Path
import re
import socket
import threading
import time

import pytest
import torch

from ail.backends.pypto.qwen3_8_runner import LiveHbmInfo
from ail.backends.pypto.serving_adapter import PyPTOQwen38ServingAdapter
from ail.contracts.backend import BackendTarget
from ail.contracts.errors import BackendError, DevicePoisonedError, QueueFullError
from ail.contracts.runtime import FinishReason, IncrementalDecoder, RequestStatus, RunnerHealthSnapshot, SamplingParams
from ail.models.qwen3_8_gdn.tokenizer import (
    ENDOFTEXT_TOKEN_ID,
    IM_END_TOKEN_ID,
    IncrementalTokenDecoder,
    Qwen38Tokenizer,
    bytes_to_unicode,
    format_chat_messages,
)
from ail.runtime.engine import S0RequestEngine
from ail.runtime.sampling import sample_next_token
from ail.serving.server import AILHttpServer, _InternalHTTPServer

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_byte_level_vocab() -> tuple[dict[str, int], dict[int, str], dict[int, list[int]]]:
    """Build a small byte-level tokenizer vocab plus special tokens for CPU tests."""
    b2u = bytes_to_unicode()
    vocab: dict[str, int] = {}
    for b in range(256):
        vocab[b2u[b]] = b
    vocab["<|endoftext|>"] = ENDOFTEXT_TOKEN_ID
    vocab["<|im_start|>"] = 248045
    vocab["<|im_end|>"] = IM_END_TOKEN_ID
    vocab["<think>"] = 248068
    vocab["</think>"] = 248069
    id_to_token = {v: k for k, v in vocab.items()}
    return vocab, id_to_token, {}


class _MiniByteTokenizer:
    """Minimal byte-level tokenizer matching Qwen38Tokenizer decode contract."""

    def __init__(self) -> None:
        self._b2u = bytes_to_unicode()
        vocab, id_to_token, _ = _make_byte_level_vocab()
        self._real = Qwen38Tokenizer.from_vocab_merges(
            vocab=vocab,
            merges=(),
            added_tokens={
                "<|endoftext|>": ENDOFTEXT_TOKEN_ID,
                "<|im_start|>": 248045,
                "<|im_end|>": IM_END_TOKEN_ID,
                "<think>": 248068,
                "</think>": 248069,
            },
        )
        assert len(id_to_token) == 261

    @property
    def real(self) -> Qwen38Tokenizer:
        return self._real

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        pattern = re.compile(r"(<\|endoftext\|>|<\|im_start\|>|<\|im_end\|>|<think>|</think>)")
        for part in pattern.split(text):
            if not part:
                continue
            if part in self._real.added_tokens:
                out.append(self._real.added_tokens[part])
            else:
                for b in part.encode("utf-8"):
                    out.append(int(b))
        return out


class _FakeTextModelRunner:
    """Deterministic fake `TextModelRunner` simulating NPU prefill, decode, cancel & poison."""

    def __init__(
        self,
        *,
        scripted_bytes: bytes = b"Hello \xe4\xb8\x96\xe7\x95\x8c! Done.",
        max_seq: int = 512,
        step_delay_s: float = 0.0,
        emit_nan_on_step: int | None = None,
        poison_on_step: int | None = None,
        repeat_payload: bool = False,
    ) -> None:
        self._tok = _MiniByteTokenizer()
        self._scripted = [int(b) for b in scripted_bytes]
        self._max_seq = max_seq
        self._step_delay_s = step_delay_s
        self._emit_nan_on_step = emit_nan_on_step
        self._poison_on_step = poison_on_step
        self._repeat_payload = repeat_payload
        self._poisoned = False
        self._poison_reason: str | None = None
        self._closed = False
        self._pos = 0
        self._step_idx = 0
        self.reset_count = 0
        self.active_dirty = False
        self.last_prompt_tokens: tuple[int, ...] = ()

    @property
    def model_id(self) -> str:
        return "Qwen/Qwen3.8-27B"

    @property
    def max_seq(self) -> int:
        return self._max_seq

    @property
    def vocab_size(self) -> int:
        return 248320

    @property
    def eos_token_ids(self) -> tuple[int, ...]:
        return (ENDOFTEXT_TOKEN_ID, IM_END_TOKEN_ID)

    def encode_text(self, text: str) -> list[int]:
        return self._tok.encode(text)

    def encode_chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        enable_thinking: bool = False,
    ) -> list[int]:
        prompt = format_chat_messages(messages, enable_thinking=enable_thinking)
        return self._tok.encode(prompt)

    def new_incremental_decoder(self) -> IncrementalDecoder:
        return IncrementalTokenDecoder(self._tok.real, skip_special_tokens=True)

    def _logits_for_next(self) -> torch.Tensor:
        if self._step_delay_s > 0.0:
            time.sleep(self._step_delay_s)
        if self._poison_on_step is not None and self._step_idx == self._poison_on_step:
            self._poisoned = True
            self._poison_reason = "simulated device fault"
            raise DevicePoisonedError(self._poison_reason)
        logits = torch.full((1, self.vocab_size), -20.0, dtype=torch.bfloat16)
        if self._emit_nan_on_step is not None and self._step_idx == self._emit_nan_on_step:
            logits[0, 0] = float("nan")
            return logits
        if self._step_idx < len(self._scripted):
            tok_id = self._scripted[self._step_idx]
        elif self._repeat_payload and self._scripted:
            tok_id = self._scripted[self._step_idx % len(self._scripted)]
        else:
            tok_id = IM_END_TOKEN_ID
        logits[0, tok_id] = 15.0
        logits[0, (tok_id + 1) % 256] = 10.0
        return logits

    def prefill(self, token_ids: Sequence[int]) -> torch.Tensor:
        if self._poisoned:
            raise DevicePoisonedError(self._poison_reason or "poisoned")
        self.active_dirty = True
        self.last_prompt_tokens = tuple(token_ids)
        self._pos = len(token_ids)
        self._step_idx = 0
        return self._logits_for_next()

    def decode_step(self, token_id: int) -> torch.Tensor:
        if self._poisoned:
            raise DevicePoisonedError(self._poison_reason or "poisoned")
        self._pos += 1
        self._step_idx += 1
        return self._logits_for_next()

    def reset(self) -> None:
        self._pos = 0
        self._step_idx = 0
        self.active_dirty = False
        self.reset_count += 1

    def health_snapshot(self) -> RunnerHealthSnapshot:
        return RunnerHealthSnapshot(
            is_ready=not self._closed and not self._poisoned,
            is_poisoned=self._poisoned,
            model_id=self.model_id,
            max_seq=self.max_seq,
            runtime_name="percounter",
            worker_occupied_cids=9,
            max_registered_cids=64,
            hbm_used_bytes=53_791_996_928,
            hbm_total_bytes=137_438_953_472,
            poison_reason=self._poison_reason,
        )

    def close(self) -> None:
        self._closed = True


def test_p3_ast_dependency_boundaries_and_hygiene() -> None:
    p3_files = (
        "ail/contracts/errors.py",
        "ail/contracts/runtime.py",
        "ail/contracts/__init__.py",
        "ail/models/qwen3_8_gdn/tokenizer.py",
        "ail/backends/pypto/serving_adapter.py",
        "ail/runtime/__init__.py",
        "ail/runtime/sampling.py",
        "ail/runtime/engine.py",
        "ail/serving/__init__.py",
        "ail/serving/openai_protocol.py",
        "ail/serving/server.py",
        "ail/serving/app.py",
        "tests/serving/test_p3_serving_cpu.py",
        "tests/serving/test_p3_serving_real_a5.py",
    )
    home_re = re.compile(r"/" + r"home" + r"/")
    ti_token = "#" + " type:" + " ignore"
    forbidden_serving_mods = {"pypto", "simpler", "torch", "agent_gates"}
    forbidden_runtime_mods = {"pypto", "simpler", "ail.backends", "ail.serving", "agent_gates"}

    for rel in p3_files:
        path = REPO_ROOT / rel
        src = path.read_text(encoding="utf-8")
        assert not home_re.search(src), f"Personal home path leaked in {rel}"
        assert ti_token not in src, f"Forbidden type-ignore comment in {rel}"
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.module == "typing":
                    imported = {a.name for a in node.names}
                    assert "Any" not in imported, f"Forbidden typing.Any in {rel}"
                    assert "cast" not in imported, f"Forbidden typing.cast in {rel}"
                if rel.startswith("ail/serving/") and rel != "ail/serving/app.py":
                    top = mod.split(".", 1)[0]
                    assert top not in forbidden_serving_mods, f"Forbidden import {mod} in {rel}"
                    assert not mod.startswith("ail.backends"), f"Reverse import {mod} in {rel}"
                if rel.startswith("ail/runtime/"):
                    for fmod in forbidden_runtime_mods:
                        assert not mod.startswith(fmod), f"Forbidden import {mod} in {rel}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("agent_gates"), f"AgentGates import in {rel}"
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "cast", f"Forbidden cast() in {rel}"


def test_p3_incremental_utf8_decoder_and_multiturn_chat_format() -> None:
    tok = _MiniByteTokenizer()
    dec = IncrementalTokenDecoder(tok.real, skip_special_tokens=True)
    text = "你好世界🚀P3!"
    ids = tok.encode(text)
    pieces = [dec.push_token(tid) for tid in ids]
    tail = dec.flush()
    joined = "".join(pieces) + tail
    assert joined == text
    assert "\ufffd" not in joined

    chat = format_chat_messages(
        [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "Next"},
        ],
        enable_thinking=False,
    )
    assert chat.startswith("<|im_start|>system\nBe concise.<|im_end|>\n")
    assert chat.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_p3_sampling_validation_greedy_seeded_and_nan_guard() -> None:
    with pytest.raises(ValueError):
        SamplingParams(max_tokens=0)
    with pytest.raises(ValueError):
        SamplingParams(temperature=-0.1)
    with pytest.raises(ValueError):
        SamplingParams(top_p=0.0)
    with pytest.raises(ValueError):
        SamplingParams(stop=("",))

    logits = torch.tensor([[1.0, 4.0, 2.0, 3.0]], dtype=torch.bfloat16)
    assert sample_next_token(logits, SamplingParams(temperature=0.0)) == 1

    g1 = torch.Generator(device="cpu").manual_seed(1234)
    g2 = torch.Generator(device="cpu").manual_seed(1234)
    p = SamplingParams(temperature=0.8, top_k=2, top_p=0.95, seed=1234)
    assert sample_next_token(logits, p, generator=g1) == sample_next_token(logits, p, generator=g2)

    bad = torch.tensor([[1.0, float("nan"), 2.0]], dtype=torch.bfloat16)
    with pytest.raises(BackendError):
        sample_next_token(bad, SamplingParams(temperature=0.0))


def test_p3_s0_engine_stop_holdback_cancel_reset_queue_and_poison() -> None:
    # 1. Stop sequence holdback prevents emitting "STOP" or partial prefix "ST"
    runner = _FakeTextModelRunner(scripted_bytes=b"abcSTOPdef")
    engine = S0RequestEngine(runner=runner, max_queue_size=4)
    try:
        prompt = runner.encode_text("go")
        st = engine.submit(prompt, sampling=SamplingParams(max_tokens=32, stop=("STOP",)))
        events = list(st.events())
        res = st.result()
        assert res.status == RequestStatus.COMPLETED
        assert res.finish_reason == FinishReason.STOP
        assert res.text == "abc"
        assert "".join(ev.text_delta for ev in events) == "abc"
        assert runner.active_dirty is False
        assert runner.reset_count >= 2
    finally:
        engine.close()

    # 2. Active mid-decode cancellation triggers clean reset before next request
    slow_runner = _FakeTextModelRunner(
        scripted_bytes=b"0123456789ABCDEF",
        step_delay_s=0.015,
        repeat_payload=True,
    )
    engine2 = S0RequestEngine(runner=slow_runner, max_queue_size=2)
    try:
        p1 = slow_runner.encode_text("req1")
        s1 = engine2.submit(p1, sampling=SamplingParams(max_tokens=32))
        seen = 0
        for _ev in s1.events():
            seen += 1
            if seen == 2:
                s1.cancel()
        r1 = s1.result(timeout=5.0)
        assert r1.status == RequestStatus.CANCELLED
        assert r1.finish_reason == FinishReason.CANCELLED
        assert r1.completion_tokens < 32
        assert slow_runner.active_dirty is False

        # Subsequent normal request starts from completely clean state
        s2 = engine2.submit(p1, sampling=SamplingParams(max_tokens=4, ignore_eos=True))
        r2 = s2.result(timeout=5.0)
        assert r2.status == RequestStatus.COMPLETED
        assert r2.finish_reason == FinishReason.LENGTH
        assert r2.text == "0123"
    finally:
        engine2.close()

    # 3. QueueFullError enforcement
    blocked_runner = _FakeTextModelRunner(step_delay_s=0.08, repeat_payload=True)
    engine3 = S0RequestEngine(runner=blocked_runner, max_queue_size=1)
    try:
        p = blocked_runner.encode_text("q")
        sa = engine3.submit(p, sampling=SamplingParams(max_tokens=4))
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and engine3.metrics_snapshot().active_requests == 0:
            time.sleep(0.005)
        assert engine3.metrics_snapshot().active_requests == 1
        sb = engine3.submit(p, sampling=SamplingParams(max_tokens=4))
        try:
            with pytest.raises(QueueFullError):
                engine3.submit(p, sampling=SamplingParams(max_tokens=4))
        finally:
            sb.cancel()
            sa.cancel()
            sa.result(timeout=5.0)
            sb.result(timeout=5.0)
    finally:
        engine3.close()

    # 4. Poisoned device isolation refuses subsequent submissions
    poison_runner = _FakeTextModelRunner(scripted_bytes=b"ab", poison_on_step=1)
    engine4 = S0RequestEngine(runner=poison_runner, max_queue_size=2)
    try:
        sp = engine4.submit(poison_runner.encode_text("boom"), sampling=SamplingParams(max_tokens=8))
        rp = sp.result(timeout=5.0)
        assert rp.status == RequestStatus.FAILED
        assert rp.finish_reason == FinishReason.ERROR
        assert engine4.metrics_snapshot().runner_health.is_poisoned is True
        with pytest.raises(DevicePoisonedError):
            engine4.submit(poison_runner.encode_text("after"))
    finally:
        engine4.close()


def _http_json(
    port: int,
    method: str,
    path: str,
    payload: dict[str, object] | None = None,
) -> tuple[int, dict[str, object]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
    try:
        body = json.dumps(payload).encode("utf-8") if payload is not None else b""
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        return resp.status, json.loads(raw)
    finally:
        conn.close()


def test_p3_http_openai_endpoints_sse_disconnect_cancel_and_200_req_stress() -> None:
    runner = _FakeTextModelRunner(
        scripted_bytes=b"Alpha \xe4\xb8\xad\xe6\x96\x87 Omega",
        step_delay_s=0.002,
    )
    engine = S0RequestEngine(runner=runner, max_queue_size=16)
    srv = AILHttpServer(engine, host="127.0.0.1", port=0)
    srv.start(wait_ready_timeout=10.0)
    try:
        # 1. Health & Models & Validation errors
        st_h, body_h = _http_json(srv.port, "GET", "/healthz")
        assert st_h == 200 and body_h["status"] == "ok" and body_h["worker_occupied_cids"] == 9
        st_m, body_m = _http_json(srv.port, "GET", "/v1/models")
        assert st_m == 200 and body_m["data"][0]["id"] == "Qwen/Qwen3.8-27B"
        st_bad, _ = _http_json(
            srv.port,
            "POST",
            "/v1/chat/completions",
            {"model": "wrong-model", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert st_bad == 400
        st_404, _ = _http_json(srv.port, "GET", "/v1/nonexistent")
        assert st_404 == 404

        # 2. Non-stream chat + completions
        st_c, body_c = _http_json(
            srv.port,
            "POST",
            "/v1/chat/completions",
            {"model": "Qwen/Qwen3.8-27B", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert st_c == 200
        expected_text = "Alpha 中文 Omega"
        assert body_c["choices"][0]["message"]["content"] == expected_text
        assert body_c["choices"][0]["finish_reason"] == "stop"

        st_t, body_t = _http_json(
            srv.port,
            "POST",
            "/v1/completions",
            {"model": "Qwen/Qwen3.8-27B", "prompt": "hi", "max_tokens": 5},
        )
        assert st_t == 200
        assert body_t["choices"][0]["text"] == "Alpha"
        assert body_t["choices"][0]["finish_reason"] == "length"

        # 3. Streaming SSE chat completion
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=10.0)
        req_b = json.dumps(
            {
                "model": "Qwen/Qwen3.8-27B",
                "messages": [{"role": "user", "content": "stream"}],
                "stream": True,
            }
        ).encode("utf-8")
        conn.request("POST", "/v1/chat/completions", body=req_b, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        assert resp.status == 200
        raw_sse = resp.read().decode("utf-8")
        conn.close()
        frames = [ln[6:] for ln in raw_sse.splitlines() if ln.startswith("data: ")]
        assert frames[-1] == "[DONE]"
        chunks = [json.loads(f) for f in frames[:-1]]
        sse_text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        assert sse_text == expected_text
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"

        # 4. Abrupt socket disconnect cancels active stream and leaves clean state
        long_runner = _FakeTextModelRunner(
            scripted_bytes=b"0123456789ABCDEF",
            step_delay_s=0.02,
            repeat_payload=True,
        )
        eng_disc = S0RequestEngine(runner=long_runner, max_queue_size=4)
        srv_disc = AILHttpServer(eng_disc, host="127.0.0.1", port=0)
        srv_disc.start(wait_ready_timeout=10.0)
        try:
            sock = socket.create_connection(("127.0.0.1", srv_disc.port), timeout=5.0)
            payload_b = json.dumps(
                {
                    "model": "Qwen/Qwen3.8-27B",
                    "messages": [{"role": "user", "content": "disconnect me"}],
                    "stream": True,
                    "max_tokens": 64,
                }
            ).encode("utf-8")
            http_req = (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{srv_disc.port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(payload_b)}\r\n\r\n"
            ).encode("utf-8") + payload_b
            sock.sendall(http_req)
            buf = b""
            while buf.count(b"data: ") < 2:
                chunk = sock.recv(4096)
                assert chunk
                buf += chunk
            sock.close()

            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                snap = eng_disc.metrics_snapshot()
                if snap.cancelled_requests >= 1 and snap.active_requests == 0:
                    break
                time.sleep(0.02)
            snap = eng_disc.metrics_snapshot()
            assert snap.cancelled_requests == 1
            assert snap.active_requests == 0
            assert long_runner.active_dirty is False

            # Next request runs cleanly from reset state
            st_after, body_after = _http_json(
                srv_disc.port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "Qwen/Qwen3.8-27B",
                    "messages": [{"role": "user", "content": "clean after cancel"}],
                    "max_tokens": 6,
                },
            )
            assert st_after == 200
            assert body_after["choices"][0]["message"]["content"] == "012345"
        finally:
            srv_disc.close()

        # 5. 200-request sustained stress loop (no queue leak, zero failures)
        for idx in range(200):
            st_l, body_l = _http_json(
                srv.port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "Qwen/Qwen3.8-27B",
                    "messages": [{"role": "user", "content": f"req {idx}"}],
                    "max_tokens": 32,
                },
            )
            assert st_l == 200 and body_l["choices"][0]["message"]["content"] == expected_text

        st_met, met = _http_json(srv.port, "GET", "/metrics?format=json")
        assert st_met == 200
        assert met["queued_requests"] == 0
        assert met["active_requests"] == 0
        assert met["failed_requests"] == 0
        assert met["completed_requests"] >= 203
    finally:
        srv.close()


def _http_raw(
    port: int,
    method: str,
    path: str,
    body: bytes | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    try:
        headers: dict[str, str] = {}
        if body is not None:
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, resp.read()
    finally:
        conn.close()


def test_p3_review_regressions_hbm_405_poison_and_eos_flush(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. PyPTOQwen38ServingAdapter.health_snapshot maps LiveHbmInfo.used_bytes/total_bytes
    #    and eos_token_ids delegates to tokenizer.eos_token_ids
    vocab, _, _ = _make_byte_level_vocab()
    custom_eos = (ENDOFTEXT_TOKEN_ID, IM_END_TOKEN_ID, 248069)
    custom_tok = Qwen38Tokenizer.from_vocab_merges(
        vocab=vocab,
        merges=(),
        added_tokens={
            "<|endoftext|>": ENDOFTEXT_TOKEN_ID,
            "<|im_start|>": 248045,
            "<|im_end|>": IM_END_TOKEN_ID,
            "<think>": 248068,
            "</think>": 248069,
        },
        eos_token_ids=custom_eos,
    )

    class _StubBackend:
        _poisoned = False
        _poison_reason = None
        _target = BackendTarget("ascend950", "onboard", "percounter", 0)
        _runtime_name = "percounter"

        def callable_resource_status(self) -> dict[str, int]:
            return {"worker_occupied_cids": 9, "max_registered_callable_ids": 64}

    class _StubRunner:
        _max_seq = 512
        _weights = object()
        _runtime = "percounter"

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "2")
    monkeypatch.setattr(
        "ail.backends.pypto.serving_adapter.query_live_npu_hbm_info",
        lambda phys: LiveHbmInfo(
            physical_device_id=phys,
            device_model="Ascend950PR",
            health="OK",
            total_bytes=137_438_953_472,
            used_bytes=56_000_000_000,
            free_bytes=81_438_953_472,
            occupancy="idle",
            process_count=1,
            process_memory_bytes=56_000_000_000,
        ),
    )

    adapter = PyPTOQwen38ServingAdapter.__new__(PyPTOQwen38ServingAdapter)
    object.__setattr__(adapter, "_backend", _StubBackend())
    object.__setattr__(adapter, "_runner", _StubRunner())
    adapter._tokenizer = custom_tok
    adapter._model_id = "Qwen/Qwen3.8-27B"
    adapter._owns_backend = False
    adapter._closed = False

    snap_h = adapter.health_snapshot()
    assert snap_h.is_ready is True
    assert snap_h.hbm_used_bytes == 56_000_000_000
    assert snap_h.hbm_total_bytes == 137_438_953_472
    assert snap_h.worker_occupied_cids == 9
    assert adapter.eos_token_ids == custom_eos

    # 2. HTTP 405 + Allow + OpenAI JSON errors, HEAD empty body, 404 unknown route, and ?format=json parsing
    runner = _FakeTextModelRunner(scripted_bytes=b"ok")
    engine = S0RequestEngine(runner=runner, max_queue_size=4)
    srv = AILHttpServer(engine, host="127.0.0.1", port=0)
    srv.start(wait_ready_timeout=10.0)
    try:
        st, hdrs, raw = _http_raw(srv.port, "GET", "/v1/chat/completions")
        assert st == 405 and hdrs.get("allow") == "POST"
        assert json.loads(raw.decode("utf-8"))["error"]["code"] == "method_not_allowed"

        st, hdrs, raw = _http_raw(srv.port, "POST", "/healthz", b"{}")
        assert st == 405 and hdrs.get("allow") == "GET"
        assert json.loads(raw.decode("utf-8"))["error"]["code"] == "method_not_allowed"

        st, hdrs, raw = _http_raw(srv.port, "PUT", "/v1/models", b"{}")
        assert st == 405 and hdrs.get("allow") == "GET"

        st, hdrs, raw = _http_raw(srv.port, "DELETE", "/v1/completions")
        assert st == 405 and hdrs.get("allow") == "POST"

        st, hdrs, raw = _http_raw(srv.port, "HEAD", "/v1/chat/completions")
        assert st == 405 and hdrs.get("allow") == "POST" and raw == b""

        st, hdrs, raw = _http_raw(srv.port, "PUT", "/v1/unknown", b"{}")
        assert st == 404
        assert json.loads(raw.decode("utf-8"))["error"]["code"] == "route_not_found"

        st, hdrs, raw = _http_raw(srv.port, "GET", "/metrics?xformat=json")
        assert st == 200 and hdrs.get("content-type", "").startswith("text/plain")
        assert b"ail_requests_completed_total" in raw
    finally:
        srv.close()

    # 3. Engine-level poison on runner.reset() failure updates /healthz -> 503 and /v1/models -> 503
    class _ResetFailRunner(_FakeTextModelRunner):
        def reset(self) -> None:
            if self.active_dirty:
                raise RuntimeError("reset hardware fault")
            super().reset()

    poison_reset_runner = _ResetFailRunner(scripted_bytes=b"hi")
    eng_rp = S0RequestEngine(runner=poison_reset_runner, max_queue_size=4)
    srv_rp = AILHttpServer(eng_rp, host="127.0.0.1", port=0)
    srv_rp.start(wait_ready_timeout=10.0)
    try:
        st1, body1 = _http_json(
            srv_rp.port,
            "POST",
            "/v1/chat/completions",
            {"model": "Qwen/Qwen3.8-27B", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
        )
        assert st1 == 200 and body1["choices"][0]["message"]["content"] == "hi"

        st_hz, body_hz = _http_json(srv_rp.port, "GET", "/healthz")
        assert st_hz == 503
        assert body_hz["ready"] is False and body_hz["poisoned"] is True

        st_mod, body_mod = _http_json(srv_rp.port, "GET", "/v1/models")
        assert st_mod == 503 and body_mod["error"]["code"] == "device_poisoned"

        st2, _ = _http_json(
            srv_rp.port,
            "POST",
            "/v1/chat/completions",
            {"model": "Qwen/Qwen3.8-27B", "messages": [{"role": "user", "content": "next"}], "max_tokens": 4},
        )
        assert st2 == 503
    finally:
        srv_rp.close()

    # 4. Startup runner_factory failure returns clean 503 JSON on /healthz, /v1/models, POST & 200 /metrics
    def _failing_factory() -> _FakeTextModelRunner:
        raise RuntimeError("npu init exploded")

    eng_fail = S0RequestEngine(runner_factory=_failing_factory, max_queue_size=2)
    with pytest.raises(RuntimeError, match="npu init exploded"):
        eng_fail.wait_ready(timeout=5.0)
    httpd_fail = _InternalHTTPServer(("127.0.0.1", 0), eng_fail)
    t_fail = threading.Thread(target=httpd_fail.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t_fail.start()
    try:
        fail_port = int(httpd_fail.server_address[1])
        st_fh, body_fh = _http_json(fail_port, "GET", "/healthz")
        assert st_fh == 503 and body_fh["ready"] is False and body_fh["poisoned"] is True

        st_fm, body_fm = _http_json(fail_port, "GET", "/metrics?format=json")
        assert st_fm == 200 and body_fm["is_poisoned"] is True

        st_fmod, _ = _http_json(fail_port, "GET", "/v1/models")
        assert st_fmod == 503

        st_fp, _ = _http_json(
            fail_port,
            "POST",
            "/v1/chat/completions",
            {"model": "Qwen/Qwen3.8-27B", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert st_fp == 503
    finally:
        httpd_fail.shutdown()
        httpd_fail.server_close()
        t_fail.join(timeout=5.0)
        eng_fail.close()

    # 5. is_eos branch flushes decoder trailing text through stop_buf in proper order
    class _SplitStopFlushDecoder:
        def push_token(self, token_id: int) -> str:
            return chr(token_id)

        def flush(self) -> str:
            return "OP"

    class _FlushOrderRunner(_FakeTextModelRunner):
        def new_incremental_decoder(self) -> IncrementalDecoder:
            return _SplitStopFlushDecoder()

    eos_runner = _FlushOrderRunner(scripted_bytes=b"abST")
    eng_eos = S0RequestEngine(runner=eos_runner, max_queue_size=2)
    try:
        st_eos = eng_eos.submit(
            eos_runner.encode_text("go"),
            sampling=SamplingParams(max_tokens=16, stop=("STOP",)),
        )
        res_eos = st_eos.result(timeout=5.0)
        assert res_eos.status == RequestStatus.COMPLETED
        assert res_eos.finish_reason == FinishReason.STOP
        assert res_eos.text == "ab"
    finally:
        eng_eos.close()


def test_s0_engine_closes_factory_runner_on_init_worker_thread() -> None:
    class _ThreadAffineFakeRunner(_FakeTextModelRunner):
        def __init__(self) -> None:
            super().__init__(scripted_bytes=b"ok")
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

    created: list[_ThreadAffineFakeRunner] = []

    def _factory() -> _ThreadAffineFakeRunner:
        r = _ThreadAffineFakeRunner()
        created.append(r)
        return r

    eng = S0RequestEngine(runner_factory=_factory, max_queue_size=2, owns_runner=True)
    try:
        eng.wait_ready(timeout=5.0)
        res = eng.submit(created[0].encode_text("hi"), sampling=SamplingParams(max_tokens=4)).result(
            timeout=5.0
        )
        assert res.status == RequestStatus.COMPLETED
    finally:
        eng.close(timeout=5.0)

    assert len(created) == 1
    assert created[0].closed is True
    assert created[0].close_tid == created[0].init_tid

    # Pre-built runner initialized on caller thread must still close on caller thread
    prebuilt = _ThreadAffineFakeRunner()
    eng_prebuilt = S0RequestEngine(runner=prebuilt, max_queue_size=2, owns_runner=True)
    eng_prebuilt.wait_ready(timeout=5.0)
    eng_prebuilt.close(timeout=5.0)
    assert prebuilt.closed is True
    assert prebuilt.close_tid == prebuilt.init_tid
