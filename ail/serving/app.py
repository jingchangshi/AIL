"""Production CLI and server composition entrypoint for AIL P3 OpenAI HTTP/SSE Serving."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import signal
import sys

from ail.backends.pypto.batched_adapter import PyPTOQwen38BatchedServingAdapter
from ail.backends.pypto.serving_adapter import PyPTOQwen38ServingAdapter
from ail.models.qwen3_8_gdn.full_config import QWEN3_8_27B_FULL_CONFIG
from ail.runtime.batch_engine import ContinuousBatchingEngine
from ail.runtime.engine import S0RequestEngine
from ail.serving.server import AILHttpServer


def create_qwen38_serving_server(
    *,
    weights_dir: str | Path,
    host: str = "127.0.0.1",
    port: int = 0,
    max_seq: int = 1024,
    max_queue_size: int = 32,
    model_id: str = "Qwen/Qwen3.8-27B",
    compile_root: str | Path | None = None,
    validate_full_inventory: bool = False,
    verify_live_hbm: bool = True,
    use_llla_block_decode: bool = True,
) -> AILHttpServer:
    """Create `S0RequestEngine` + `AILHttpServer` initializing `PyPTOBackend` on worker thread."""

    def _build_runner() -> PyPTOQwen38ServingAdapter:
        return PyPTOQwen38ServingAdapter.from_weights_dir(
            weights_dir,
            config=QWEN3_8_27B_FULL_CONFIG,
            max_seq=max_seq,
            model_id=model_id,
            compile_root=compile_root,
            validate_full_inventory=validate_full_inventory,
            verify_live_hbm=verify_live_hbm,
            use_llla_block_decode=use_llla_block_decode,
        )

    engine = S0RequestEngine(
        runner_factory=_build_runner,
        max_queue_size=max_queue_size,
        owns_runner=True,
    )
    return AILHttpServer(engine, host=host, port=port)


def create_qwen38_batched_serving_server(
    *,
    weights_dir: str | Path,
    host: str = "127.0.0.1",
    port: int = 0,
    max_seq: int = 512,
    max_batch_size: int = 3,
    max_queue_size: int = 32,
    max_prefill_chunks_per_turn: int = 1,
    enable_prefix_caching: bool = False,
    model_id: str = "Qwen/Qwen3.8-27B",
    compile_root: str | Path | None = None,
    validate_full_inventory: bool = False,
    verify_live_hbm: bool = True,
    use_llla_block_decode: bool = True,
    use_batched_llla_decode: bool = True,
) -> AILHttpServer:
    """Create `ContinuousBatchingEngine` + `AILHttpServer` wiring multi-slot PyPTO execution."""
    extra_slots = 2 if enable_prefix_caching else 0

    def _build_runner() -> PyPTOQwen38BatchedServingAdapter:
        return PyPTOQwen38BatchedServingAdapter.from_weights_dir(
            weights_dir,
            config=QWEN3_8_27B_FULL_CONFIG,
            max_seq=max_seq,
            max_slots=max_batch_size + extra_slots,
            model_id=model_id,
            compile_root=compile_root,
            validate_full_inventory=validate_full_inventory,
            verify_live_hbm=verify_live_hbm,
            use_llla_block_decode=use_llla_block_decode,
            use_batched_llla_decode=use_batched_llla_decode,
        )

    engine = ContinuousBatchingEngine(
        runner_factory=_build_runner,
        max_queue_size=max_queue_size,
        max_batch_size=max_batch_size,
        max_prefill_chunks_per_turn=max_prefill_chunks_per_turn,
        enable_prefix_caching=enable_prefix_caching,
        owns_runner=True,
    )
    return AILHttpServer(engine, host=host, port=port)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AIL P3 OpenAI-compatible HTTP/SSE server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--weights-dir",
        default=os.environ.get("AIL_FULL_WEIGHTS_DIR") or os.environ.get("AIL_WEIGHTS_DIR") or "",
    )
    parser.add_argument("--max-seq", type=int, default=1024)
    parser.add_argument("--max-queue-size", type=int, default=32)
    parser.add_argument("--model-id", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--compile-root", default=None)
    parser.add_argument(
        "--use-llla-block-decode",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not str(args.weights_dir).strip():
        print("--weights-dir (or AIL_FULL_WEIGHTS_DIR) is required", file=sys.stderr)
        return 2

    srv = create_qwen38_serving_server(
        weights_dir=args.weights_dir,
        host=args.host,
        port=args.port,
        max_seq=args.max_seq,
        max_queue_size=args.max_queue_size,
        model_id=args.model_id,
        compile_root=args.compile_root,
        use_llla_block_decode=bool(args.use_llla_block_decode),
    )

    def _handle_signal(_signum: int, _frame: object) -> None:
        srv.close()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    try:
        srv.serve_forever()
    finally:
        srv.close()
    return 0


__all__ = ["create_qwen38_batched_serving_server", "create_qwen38_serving_server", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
