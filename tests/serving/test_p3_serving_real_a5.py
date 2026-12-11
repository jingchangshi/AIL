"""Real Ascend950 PR Card 2 HTTP/SSE Serving E2E verification for P3."""

from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import socket
import time

import pytest

from ail.serving.app import create_qwen38_serving_server
from runners.config import load_runtime_config

REPO_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_WEIGHTS_SENTINEL = "p2_1_text_inventory_manifest.json"


def _resolve_weights_dir() -> Path:
    for env_key in ("AIL_FULL_WEIGHTS_DIR", "AIL_GDN_WEIGHTS_DIR", "AIL_WEIGHTS_DIR"):
        raw = os.environ.get(env_key, "").strip()
        if raw and (Path(raw) / REQUIRED_WEIGHTS_SENTINEL).is_file():
            return Path(raw)
    default_dir = REPO_ROOT.parent.parent / ".ail_weights" / "qwen3_8_27b"
    if (default_dir / REQUIRED_WEIGHTS_SENTINEL).is_file():
        return default_dir
    pytest.skip("Real Qwen3.8-27B weights directory unavailable")


def _http_get(port: int, path: str) -> tuple[int, dict[str, object]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30.0)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read().decode("utf-8"))
    finally:
        conn.close()


def _http_post_json(
    port: int,
    path: str,
    payload: dict[str, object],
) -> tuple[int, dict[str, object]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180.0)
    try:
        body = json.dumps(payload).encode("utf-8")
        conn.request(
            "POST",
            path,
            body=body,
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read().decode("utf-8"))
    finally:
        conn.close()


def _http_post_sse(
    port: int,
    path: str,
    payload: dict[str, object],
) -> tuple[int, str, str | None, int]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180.0)
    try:
        body = json.dumps(payload).encode("utf-8")
        conn.request(
            "POST",
            path,
            body=body,
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        frames = [ln[6:] for ln in raw.splitlines() if ln.startswith("data: ")]
        assert frames and frames[-1] == "[DONE]", f"Missing SSE [DONE] in {frames[-3:]!r}"
        chunks = [json.loads(f) for f in frames[:-1]]
        text_parts: list[str] = []
        finish_reason: str | None = None
        for ch in chunks:
            choice = ch["choices"][0]
            text_parts.append(choice["delta"].get("content", ""))
            if choice["finish_reason"] is not None:
                finish_reason = choice["finish_reason"]
        return resp.status, "".join(text_parts), finish_reason, len(chunks)
    finally:
        conn.close()


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (CPU isolation)",
)
def test_npu_p3_openai_http_sse_cancel_reset_and_sustained_leak_free(tmp_path: Path) -> None:
    rt_cfg = load_runtime_config(repo_root=REPO_ROOT)
    assert rt_cfg.logical_device_id == 0
    weights_dir = _resolve_weights_dir()

    srv = create_qwen38_serving_server(
        weights_dir=weights_dir,
        host="127.0.0.1",
        port=0,
        max_seq=512,
        max_queue_size=8,
        compile_root=tmp_path / "p3_build_output",
        validate_full_inventory=False,
        verify_live_hbm=True,
    )
    srv.start(wait_ready_timeout=600.0)
    try:
        st_h, health = _http_get(srv.port, "/healthz")
        assert st_h == 200
        assert health["ready"] is True
        assert health["poisoned"] is False
        assert health["runtime"] == "percounter"
        assert health["worker_occupied_cids"] == 11

        st_m, models = _http_get(srv.port, "/v1/models")
        assert st_m == 200 and models["data"][0]["id"] == "Qwen/Qwen3.8-27B"

        en_prompt = (
            "What is 17 * 23? Answer briefly with the final integer in one sentence."
        )
        zh_prompt = "请用简短中文一句话说明静态图编排相比逐算子动态派发的核心优势。"

        # 1. Non-stream vs SSE stream exact parity (English)
        st_ns, res_ns = _http_post_json(
            srv.port,
            "/v1/chat/completions",
            {
                "model": "Qwen/Qwen3.8-27B",
                "messages": [{"role": "user", "content": en_prompt}],
                "temperature": 0.0,
                "max_tokens": 24,
                "stream": False,
            },
        )
        assert st_ns == 200
        en_text_ns = res_ns["choices"][0]["message"]["content"]
        assert isinstance(en_text_ns, str) and len(en_text_ns.strip()) > 0
        assert "391" in en_text_ns

        st_ss, en_text_ss, fin_ss, n_chunks_en = _http_post_sse(
            srv.port,
            "/v1/chat/completions",
            {
                "model": "Qwen/Qwen3.8-27B",
                "messages": [{"role": "user", "content": en_prompt}],
                "temperature": 0.0,
                "max_tokens": 24,
                "stream": True,
            },
        )
        assert st_ss == 200
        assert en_text_ss == en_text_ns
        assert n_chunks_en == res_ns["usage"]["completion_tokens"]
        assert fin_ss == res_ns["choices"][0]["finish_reason"]

        # 2. Chinese non-aligned multi-byte UTF-8 SSE parity
        st_zh, zh_text, fin_zh, _ = _http_post_sse(
            srv.port,
            "/v1/chat/completions",
            {
                "model": "Qwen/Qwen3.8-27B",
                "messages": [{"role": "user", "content": zh_prompt}],
                "temperature": 0.0,
                "max_tokens": 28,
                "stream": True,
            },
        )
        assert st_zh == 200
        assert len(zh_text.strip()) > 0
        assert "\ufffd" not in zh_text
        assert fin_zh in ("stop", "length")

        # 3. Mid-stream abrupt disconnect cancel + clean reset isolation
        sock = socket.create_connection(("127.0.0.1", srv.port), timeout=30.0)
        cancel_body = json.dumps(
            {
                "model": "Qwen/Qwen3.8-27B",
                "messages": [{"role": "user", "content": zh_prompt}],
                "temperature": 0.0,
                "max_tokens": 48,
                "stream": True,
            }
        ).encode("utf-8")
        raw_http = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{srv.port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(cancel_body)}\r\n\r\n"
        ).encode("utf-8") + cancel_body
        sock.sendall(raw_http)
        buf = b""
        while buf.count(b"data: ") < 4:
            chunk = sock.recv(4096)
            assert chunk
            buf += chunk
        sock.close()

        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            _, met_now = _http_get(srv.port, "/metrics?format=json")
            if met_now["cancelled_requests"] >= 1 and met_now["active_requests"] == 0:
                break
            time.sleep(0.05)

        # Immediately repeat EN prompt after disconnect cancellation -> must match 100%
        st_after, res_after = _http_post_json(
            srv.port,
            "/v1/chat/completions",
            {
                "model": "Qwen/Qwen3.8-27B",
                "messages": [{"role": "user", "content": en_prompt}],
                "temperature": 0.0,
                "max_tokens": 24,
                "stream": False,
            },
        )
        assert st_after == 200
        assert res_after["choices"][0]["message"]["content"] == en_text_ns

        _, met_base = _http_get(srv.port, "/metrics?format=json")
        base_cids = met_base["worker_occupied_cids"]
        base_hbm = met_base["hbm_used_bytes"]
        assert isinstance(base_hbm, int) and base_hbm > 0

        # 4. Sustained 12-request mixed /v1/chat/completions + /v1/completions loop
        hbm_samples: list[int] = []
        for idx in range(12):
            if idx % 2 == 0:
                st_r, res_r = _http_post_json(
                    srv.port,
                    "/v1/chat/completions",
                    {
                        "model": "Qwen/Qwen3.8-27B",
                        "messages": [{"role": "user", "content": f"[{idx}] {en_prompt}"}],
                        "temperature": 0.0,
                        "max_tokens": 12,
                        "stream": False,
                    },
                )
                assert st_r == 200
                assert len(res_r["choices"][0]["message"]["content"].strip()) > 0
            else:
                st_r, res_r = _http_post_json(
                    srv.port,
                    "/v1/completions",
                    {
                        "model": "Qwen/Qwen3.8-27B",
                        "prompt": f"Count from {idx}: {idx}, {idx + 1},",
                        "temperature": 0.0,
                        "max_tokens": 8,
                        "stream": False,
                    },
                )
                assert st_r == 200
                assert len(res_r["choices"][0]["text"]) > 0
            _, met_step = _http_get(srv.port, "/metrics?format=json")
            step_hbm = met_step["hbm_used_bytes"]
            assert isinstance(step_hbm, int) and step_hbm > 0
            hbm_samples.append(step_hbm)

        _, met_end = _http_get(srv.port, "/metrics?format=json")
        assert met_end["queued_requests"] == 0
        assert met_end["active_requests"] == 0
        assert met_end["failed_requests"] == 0
        assert met_end["cancelled_requests"] >= 1
        assert met_end["is_poisoned"] is False
        assert met_end["worker_occupied_cids"] == base_cids == 11
        assert int(met_end["vm_hwm_bytes"]) < 12 * 1024 * 1024 * 1024
        end_hbm = met_end["hbm_used_bytes"]
        assert isinstance(end_hbm, int) and end_hbm > 0
        mib = 1024 * 1024
        print(
            f"\n[P3_CARD2_TELEMETRY] base_hbm_mb={base_hbm / mib:.1f} "
            f"end_hbm_mb={end_hbm / mib:.1f} "
            f"hbm_samples_mb={[round(v / mib, 1) for v in hbm_samples]} "
            f"vm_hwm_mb={int(met_end['vm_hwm_bytes']) / mib:.1f} "
            f"cids={met_end['worker_occupied_cids']}"
        )
        assert end_hbm - base_hbm <= 64 * mib
        mid_idx = len(hbm_samples) // 2
        assert hbm_samples[-1] - hbm_samples[mid_idx] <= 64 * mib
    finally:
        srv.close()
