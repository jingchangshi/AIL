"""Pure-stdlib HTTP/1.1 & SSE serving server for AIL (P3)."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time
from urllib.parse import urlparse

from ail.contracts.errors import (
    BackendError,
    DevicePoisonedError,
    QueueFullError,
    RequestRejectedError,
)
from ail.contracts.runtime import FinishReason, RequestStatus
from ail.runtime.engine import S0RequestEngine
from ail.serving.openai_protocol import (
    SSE_DONE_BYTES,
    format_chat_completion_response,
    format_health_response,
    format_metrics_json,
    format_metrics_text,
    format_models_response,
    format_openai_error,
    format_sse_chunk,
    format_text_completion_response,
    parse_completion_request,
)

MAX_REQUEST_BODY_BYTES = 8 * 1024 * 1024


class _InternalHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        engine: S0RequestEngine,
    ) -> None:
        self.engine = engine
        self.started_at = int(time.time())
        super().__init__(server_address, _AILRequestHandler)


class _AILRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _InternalHTTPServer

    def log_message(self, format: str, *args: object) -> None:
        return

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        body: bytes,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def _send_error_json(
        self,
        status: int,
        message: str,
        *,
        error_type: str,
        code: str | None = None,
    ) -> None:
        body = format_openai_error(message, error_type=error_type, code=code)
        self._send_bytes(status, "application/json; charset=utf-8", body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        engine = self.server.engine
        if parsed.path == "/healthz":
            snap = engine.metrics_snapshot()
            code = HTTPStatus.OK if snap.runner_health.is_ready else HTTPStatus.SERVICE_UNAVAILABLE
            self._send_bytes(
                int(code),
                "application/json; charset=utf-8",
                format_health_response(snap),
            )
            return
        if parsed.path == "/metrics":
            snap = engine.metrics_snapshot()
            if "format=json" in (parsed.query or ""):
                self._send_bytes(
                    int(HTTPStatus.OK),
                    "application/json; charset=utf-8",
                    format_metrics_json(snap),
                )
            else:
                self._send_bytes(
                    int(HTTPStatus.OK),
                    "text/plain; version=0.0.4; charset=utf-8",
                    format_metrics_text(snap),
                )
            return
        if parsed.path == "/v1/models":
            runner = engine.runner
            self._send_bytes(
                int(HTTPStatus.OK),
                "application/json; charset=utf-8",
                format_models_response(
                    runner.model_id,
                    runner.max_seq,
                    created=self.server.started_at,
                ),
            )
            return
        self._send_error_json(
            int(HTTPStatus.NOT_FOUND),
            f"Unknown route {parsed.path!r}",
            error_type="invalid_request_error",
            code="route_not_found",
        )

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path not in ("/v1/chat/completions", "/v1/completions"):
            self._send_error_json(
                int(HTTPStatus.NOT_FOUND),
                f"Unknown route {parsed.path!r}",
                error_type="invalid_request_error",
                code="route_not_found",
            )
            return

        is_chat = parsed.path == "/v1/chat/completions"
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            self._send_error_json(
                int(HTTPStatus.BAD_REQUEST),
                "Missing Content-Length header",
                error_type="invalid_request_error",
            )
            return
        try:
            content_len = int(raw_len)
        except ValueError:
            self._send_error_json(
                int(HTTPStatus.BAD_REQUEST),
                f"Invalid Content-Length header {raw_len!r}",
                error_type="invalid_request_error",
            )
            return
        if content_len <= 0 or content_len > MAX_REQUEST_BODY_BYTES:
            self._send_error_json(
                int(HTTPStatus.BAD_REQUEST),
                f"Request Content-Length out of range: {content_len}",
                error_type="invalid_request_error",
            )
            return

        body = self.rfile.read(content_len)
        engine = self.server.engine
        try:
            runner = engine.runner
            req = parse_completion_request(body, is_chat=is_chat, runner=runner)
            stream = engine.submit(
                req.prompt_token_ids,
                sampling=req.sampling,
                request_id=req.request_id,
            )
        except QueueFullError as exc:
            self._send_error_json(
                int(HTTPStatus.TOO_MANY_REQUESTS),
                str(exc),
                error_type="rate_limit_error",
                code="queue_full",
            )
            return
        except DevicePoisonedError as exc:
            self._send_error_json(
                int(HTTPStatus.SERVICE_UNAVAILABLE),
                str(exc),
                error_type="server_error",
                code="device_poisoned",
            )
            return
        except RequestRejectedError as exc:
            self._send_error_json(
                int(HTTPStatus.BAD_REQUEST),
                str(exc),
                error_type="invalid_request_error",
                code="invalid_request",
            )
            return
        except Exception as exc:
            self._send_error_json(
                int(HTTPStatus.INTERNAL_SERVER_ERROR),
                f"{type(exc).__name__}: {exc}",
                error_type="server_error",
            )
            return

        created = int(time.time())
        if not req.stream:
            res = stream.result()
            if res.status == RequestStatus.FAILED:
                code = (
                    int(HTTPStatus.SERVICE_UNAVAILABLE)
                    if engine.metrics_snapshot().runner_health.is_poisoned
                    else int(HTTPStatus.INTERNAL_SERVER_ERROR)
                )
                self._send_error_json(
                    code,
                    res.error_message or "Execution failed",
                    error_type="server_error",
                )
                return
            if res.status == RequestStatus.CANCELLED:
                self._send_error_json(
                    499,
                    res.error_message or "Request cancelled",
                    error_type="request_cancelled",
                    code="cancelled",
                )
                return
            payload = (
                format_chat_completion_response(res, model_id=runner.model_id, created=created)
                if is_chat
                else format_text_completion_response(res, model_id=runner.model_id, created=created)
            )
            self._send_bytes(int(HTTPStatus.OK), "application/json; charset=utf-8", payload)
            return

        # Streaming SSE path
        try:
            self.send_response(int(HTTPStatus.OK))
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.flush()

            first_chunk = True
            for ev in stream.events():
                if ev.finish_reason == FinishReason.ERROR:
                    res = stream.result()
                    err_frame = (
                        b"data: "
                        + format_openai_error(
                            res.error_message or "Execution error",
                            error_type="server_error",
                        )
                        + b"\n\n"
                    )
                    self.wfile.write(err_frame)
                    self.wfile.flush()
                    break
                frame = format_sse_chunk(
                    ev,
                    is_chat=is_chat,
                    model_id=runner.model_id,
                    created=created,
                    include_role=first_chunk,
                )
                first_chunk = False
                self.wfile.write(frame)
                self.wfile.flush()
            else:
                self.wfile.write(SSE_DONE_BYTES)
                self.wfile.flush()
                return
            # Emit [DONE] even after non-error early exit; skip if broken socket.
            if stream.result().finish_reason != FinishReason.ERROR:
                self.wfile.write(SSE_DONE_BYTES)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            stream.cancel()
            try:
                stream.result(timeout=30.0)
            except Exception:
                pass
        except BackendError:
            stream.cancel()


class AILHttpServer:
    """Lifecycle wrapper around `_InternalHTTPServer` and `S0RequestEngine`."""

    def __init__(
        self,
        engine: S0RequestEngine,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self._engine = engine
        self._httpd = _InternalHTTPServer((host, port), engine)
        self._thread: threading.Thread | None = None
        self._closed = False

    @property
    def engine(self) -> S0RequestEngine:
        return self._engine

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        host = str(self._httpd.server_address[0])
        return f"http://{host}:{self.port}"

    def start(self, *, wait_ready_timeout: float | None = 300.0) -> None:
        """Wait for runner readiness and start background HTTP serving thread."""
        self._engine.wait_ready(timeout=wait_ready_timeout)
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="ail-http-server",
            daemon=True,
        )
        self._thread.start()

    def serve_forever(self, *, wait_ready_timeout: float | None = 300.0) -> None:
        """Wait for readiness and serve in the calling thread until shutdown."""
        self._engine.wait_ready(timeout=wait_ready_timeout)
        self._httpd.serve_forever(poll_interval=0.1)

    def close(self, *, timeout: float | None = 30.0) -> None:
        """Shut down HTTP listener and drain S0 runtime cleanly."""
        if self._closed:
            return
        self._closed = True
        try:
            self._httpd.shutdown()
            self._httpd.server_close()
        finally:
            if self._thread is not None:
                self._thread.join(timeout=timeout)
            self._engine.close(timeout=timeout)


__all__ = ["AILHttpServer", "MAX_REQUEST_BODY_BYTES"]
