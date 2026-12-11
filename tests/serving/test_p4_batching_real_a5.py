"""Real Ascend950 PR Card HTTP/SSE Continuous Batching E2E verification for P4."""

from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import socket
import threading
import time

import pytest

from ail.serving.app import create_qwen38_batched_serving_server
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
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=240.0)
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


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (CPU isolation)",
)
def test_npu_p4_batched_concurrent_equivalence_cancel_and_hbm(tmp_path: Path) -> None:
    rt_cfg = load_runtime_config(repo_root=REPO_ROOT)
    assert rt_cfg.logical_device_id == 0
    weights_dir = _resolve_weights_dir()

    srv = create_qwen38_batched_serving_server(
        weights_dir=weights_dir,
        host="127.0.0.1",
        port=0,
        max_seq=512,
        max_batch_size=3,
        max_queue_size=16,
        max_prefill_chunks_per_turn=1,
        enable_prefix_caching=True,
        compile_root=tmp_path / "p4_build_output",
        validate_full_inventory=False,
        verify_live_hbm=True,
    )
    srv.start(wait_ready_timeout=600.0)
    try:
        st_h, health = _http_get(srv.port, "/healthz")
        assert st_h == 200 and health["ready"] is True and health["worker_occupied_cids"] == 13

        prompts = [
            "What is 17 * 23? Answer briefly with the final integer in one sentence.",
            "请用简短中文说明 Hybrid Cache 与连续批处理如何在不跨请求污染的前提下提高推理并发能力。",
            (
                "Please carefully summarize step by step why separating chunked prefill turns from "
                "continuous decode batches prevents head-of-line blocking for interactive clients. "
                + ("Context padding analysis sentence for chunk boundary testing. " * 14)
            ),
        ]

        # 1. Single-request baseline per prompt
        expected_texts: list[str] = []
        for idx, prompt in enumerate(prompts):
            st_r, body_r = _http_post_json(
                srv.port,
                "/v1/chat/completions",
                {
                    "model": "Qwen/Qwen3.8-27B",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": 16,
                    "stream": False,
                },
            )
            assert st_r == 200, f"Baseline request {idx} failed with {st_r}"
            expected_texts.append(str(body_r["choices"][0]["message"]["content"]))

        _, met_base = _http_get(srv.port, "/metrics?format=json")
        base_hbm = met_base["hbm_used_bytes"]
        assert isinstance(base_hbm, int) and base_hbm > 0

        # 2. 3-way concurrent execution must match single-request outputs 100%
        concurrent_results: dict[int, str] = {}
        concurrent_errors: list[str] = []

        def _run_one(i: int) -> None:
            st_c, body_c = _http_post_json(
                srv.port,
                "/v1/chat/completions",
                {
                    "model": "Qwen/Qwen3.8-27B",
                    "messages": [{"role": "user", "content": prompts[i]}],
                    "temperature": 0.0,
                    "max_tokens": 16,
                    "stream": False,
                },
            )
            if st_c != 200:
                concurrent_errors.append(f"idx={i} status={st_c}")
                return
            concurrent_results[i] = str(body_c["choices"][0]["message"]["content"])

        threads = [threading.Thread(target=_run_one, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=300.0)
        assert not concurrent_errors, concurrent_errors
        for i in range(3):
            assert concurrent_results[i] == expected_texts[i]
        cs_after_batch = srv._engine.cache_stats()
        assert cs_after_batch.prefix_hits >= 1, (
            f"Expected real-NPU prefix snapshot hit, got {cs_after_batch}"
        )

        # 3. Mid-stream cancel of one client alongside healthy concurrent client
        sock = socket.create_connection(("127.0.0.1", srv.port), timeout=30.0)
        cancel_body = json.dumps(
            {
                "model": "Qwen/Qwen3.8-27B",
                "messages": [{"role": "user", "content": prompts[1]}],
                "temperature": 0.0,
                "max_tokens": 32,
                "stream": True,
            }
        ).encode("utf-8")
        sock.sendall(
            (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{srv.port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(cancel_body)}\r\n\r\n"
            ).encode("utf-8")
            + cancel_body
        )
        healthy_res: list[str] = []
        t_healthy = threading.Thread(
            target=lambda: healthy_res.append(
                str(
                    _http_post_json(
                        srv.port,
                        "/v1/chat/completions",
                        {
                            "model": "Qwen/Qwen3.8-27B",
                            "messages": [{"role": "user", "content": prompts[0]}],
                            "temperature": 0.0,
                            "max_tokens": 16,
                            "stream": False,
                        },
                    )[1]["choices"][0]["message"]["content"]
                )
            )
        )
        t_healthy.start()
        buf = b""
        while buf.count(b"data: ") < 3:
            chunk = sock.recv(4096)
            assert chunk
            buf += chunk
        sock.close()
        t_healthy.join(timeout=240.0)
        assert healthy_res == [expected_texts[0]]

        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            _, met_now = _http_get(srv.port, "/metrics?format=json")
            if met_now["cancelled_requests"] >= 1 and met_now["active_requests"] == 0:
                break
            time.sleep(0.05)

        _, met_end = _http_get(srv.port, "/metrics?format=json")
        assert met_end["queued_requests"] == 0
        assert met_end["active_requests"] == 0
        assert met_end["failed_requests"] == 0
        assert met_end["cancelled_requests"] >= 1
        assert met_end["worker_occupied_cids"] == 13
        assert int(met_end["vm_hwm_bytes"]) < 12 * 1024 * 1024 * 1024
        end_hbm = met_end["hbm_used_bytes"]
        assert isinstance(end_hbm, int) and end_hbm > 0
        mib = 1024 * 1024
        print(
            f"\n[P4_CARD_TELEMETRY] base_hbm_mb={base_hbm / mib:.1f} "
            f"end_hbm_mb={end_hbm / mib:.1f} "
            f"vm_hwm_mb={int(met_end['vm_hwm_bytes']) / mib:.1f} "
            f"cids={met_end['worker_occupied_cids']} "
            f"prefix_hits={cs_after_batch.prefix_hits}"
        )
        assert end_hbm - base_hbm <= 64 * mib
    finally:
        srv.close()
