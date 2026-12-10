"""PyPTO Qwen3.8-27B serving runner adapter implementing `TextModelRunner` (P3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from ail.backends.pypto.backend import PyPTOBackend
from ail.backends.pypto.checkpoint import release_host_memory
from ail.backends.pypto.qwen3_8_runner import (
    PyPTOQwen38Runner,
    query_live_npu_hbm_info,
    resolve_physical_device_id,
)
from ail.contracts.backend import BackendTarget, HostArray
from ail.contracts.errors import BackendError, DevicePoisonedError
from ail.contracts.runtime import IncrementalDecoder, RunnerHealthSnapshot
from ail.models.qwen3_8_gdn.full_config import QWEN3_8_27B_FULL_CONFIG, Qwen38FullConfig
from ail.models.qwen3_8_gdn.tokenizer import (
    IncrementalTokenDecoder,
    Qwen38Tokenizer,
    format_chat_messages,
)


class PyPTOQwen38ServingAdapter:
    """Thin adapter exposing `PyPTOQwen38Runner` as a `TextModelRunner`."""

    def __init__(
        self,
        backend: PyPTOBackend,
        runner: PyPTOQwen38Runner,
        tokenizer: Qwen38Tokenizer,
        *,
        model_id: str = "Qwen/Qwen3.8-27B",
        owns_backend: bool = True,
    ) -> None:
        self._backend = backend
        self._runner = runner
        self._tokenizer = tokenizer
        self._model_id = model_id
        self._owns_backend = bool(owns_backend)
        self._closed = False

    @classmethod
    def from_weights_dir(
        cls,
        weights_dir: str | Path,
        *,
        config: Qwen38FullConfig = QWEN3_8_27B_FULL_CONFIG,
        max_seq: int = 1024,
        model_id: str = "Qwen/Qwen3.8-27B",
        compile_root: str | Path | None = None,
        validate_full_inventory: bool = False,
        verify_live_hbm: bool = True,
        use_llla_block_decode: bool = False,
    ) -> PyPTOQwen38ServingAdapter:
        """Construct default production backend + runner on the caller thread and load weights."""
        wdir = Path(weights_dir)
        tok_json = wdir / "tokenizer.json"
        tok_cfg = wdir / "tokenizer_config.json"
        if not tok_json.is_file():
            raise FileNotFoundError(f"Missing tokenizer.json in {wdir}")
        tokenizer = Qwen38Tokenizer.from_files(
            tok_json,
            tok_cfg if tok_cfg.is_file() else None,
        )

        backend = PyPTOBackend(
            target=BackendTarget(
                backend_type="ascend950",
                execution_mode="onboard",
                runtime_kind=PyPTOQwen38Runner.DEFAULT_PRODUCTION_RUNTIME,
                device_id=0,
            ),
            compile_root=compile_root,
            save_kernels=False,
        )
        try:
            runner = PyPTOQwen38Runner(
                backend,
                config,
                max_seq=max_seq,
                verify_live_hbm=verify_live_hbm,
                use_llla_block_decode=use_llla_block_decode,
                owns_backend=False,
            )
            runner.prepare()
            runner.load_weights(wdir, validate_full_inventory=validate_full_inventory)
            release_host_memory()
        except Exception:
            backend.close()
            raise
        return cls(
            backend,
            runner,
            tokenizer,
            model_id=model_id,
            owns_backend=True,
        )

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def max_seq(self) -> int:
        return int(self._runner._max_seq)

    @property
    def vocab_size(self) -> int:
        return int(self._runner._config.vocab_size)

    @property
    def eos_token_ids(self) -> tuple[int, ...]:
        return tuple(self._tokenizer.eos_token_ids)

    @property
    def raw_runner(self) -> PyPTOQwen38Runner:
        """Expose underlying runner for diagnostic parity comparisons."""
        return self._runner

    def encode_text(self, text: str) -> list[int]:
        return self._tokenizer.encode(text, allow_special_tokens=True)

    def encode_chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        enable_thinking: bool = False,
    ) -> list[int]:
        prompt = format_chat_messages(messages, enable_thinking=enable_thinking)
        return self._tokenizer.encode(prompt, allow_special_tokens=True)

    def new_incremental_decoder(self) -> IncrementalDecoder:
        return IncrementalTokenDecoder(self._tokenizer, skip_special_tokens=True)

    def prefill(self, token_ids: Sequence[int]) -> HostArray:
        if self._closed:
            raise BackendError("Serving adapter is closed")
        out = self._runner.prefill(token_ids)
        if not isinstance(out, torch.Tensor):
            raise BackendError(f"Expected Tensor logits from prefill, got {type(out).__name__}")
        return out

    def decode_step(self, token_id: int) -> HostArray:
        if self._closed:
            raise BackendError("Serving adapter is closed")
        out = self._runner.decode_step(token_id)
        if not isinstance(out, torch.Tensor):
            raise BackendError(f"Expected Tensor logits from decode_step, got {type(out).__name__}")
        return out

    def reset(self) -> None:
        if self._closed:
            return
        self._runner.reset()

    def health_snapshot(self) -> RunnerHealthSnapshot:
        poisoned = bool(getattr(self._backend, "_poisoned", False))
        poison_reason = getattr(self._backend, "_poison_reason", None)
        if not isinstance(poison_reason, str):
            poison_reason = None

        cids_used: int | None = None
        max_cids: int | None = None
        try:
            cid_info = self._backend.callable_resource_status()
            raw_occ = cid_info.get("worker_occupied_cids")
            raw_max = cid_info.get("max_registered_callable_ids")
            cids_used = int(raw_occ) if isinstance(raw_occ, int) else None
            max_cids = int(raw_max) if isinstance(raw_max, int) else None
        except Exception:
            pass

        hbm_used: int | None = None
        hbm_total: int | None = None
        try:
            phys = resolve_physical_device_id(self._backend._target.device_id)
            hbm = query_live_npu_hbm_info(phys)
            hbm_used = int(hbm.used_bytes)
            hbm_total = int(hbm.total_bytes)
        except Exception:
            pass

        ready = (
            not self._closed
            and not poisoned
            and getattr(self._runner, "_weights", None) is not None
        )
        return RunnerHealthSnapshot(
            is_ready=ready,
            is_poisoned=poisoned,
            model_id=self._model_id,
            max_seq=self.max_seq,
            runtime_name=str(getattr(self._runner, "_runtime", self._backend._runtime_name)),
            worker_occupied_cids=cids_used,
            max_registered_cids=max_cids,
            hbm_used_bytes=hbm_used,
            hbm_total_bytes=hbm_total,
            poison_reason=poison_reason if poisoned else None,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._runner.close()
        finally:
            if self._owns_backend:
                try:
                    self._backend.close()
                except DevicePoisonedError:
                    pass
            release_host_memory()


__all__ = ["PyPTOQwen38ServingAdapter"]
