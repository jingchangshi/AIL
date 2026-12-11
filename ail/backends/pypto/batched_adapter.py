"""PyPTO Qwen3.8-27B multi-slot batched serving adapter implementing `BatchedTextModelRunner` (P4)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from ail.backends.pypto.backend import PyPTOBackend
from ail.backends.pypto.checkpoint import release_host_memory
from ail.backends.pypto.decoder_layer import HybridDeviceState
from ail.backends.pypto.p5_batched_decode import ContiguousSlotStatePool
from ail.backends.pypto.qwen3_8_runner import (
    PyPTOQwen38Runner,
    query_live_npu_hbm_info,
    resolve_physical_device_id,
)
from ail.contracts.backend import BackendTarget, HostArray
from ail.contracts.cache import BatchPlan, BatchStepOutput
from ail.contracts.errors import BackendError, DevicePoisonedError
from ail.contracts.runtime import IncrementalDecoder, RunnerHealthSnapshot
from ail.models.qwen3_8_gdn.full_config import QWEN3_8_27B_FULL_CONFIG, Qwen38FullConfig
from ail.models.qwen3_8_gdn.tokenizer import (
    IncrementalTokenDecoder,
    Qwen38Tokenizer,
    format_chat_messages,
)
from ail.models.qwen3_8_gdn.weights import QWEN3_8_27B_BF16_REVISION


class PyPTOQwen38BatchedServingAdapter:
    """Multi-slot batched runner exposing `PyPTOQwen38Runner` as a `BatchedTextModelRunner`."""

    _slot_pool: ContiguousSlotStatePool | None = None
    _use_batched_llla_decode: bool = True

    def __init__(
        self,
        backend: PyPTOBackend,
        runner: PyPTOQwen38Runner,
        tokenizer: Qwen38Tokenizer,
        *,
        max_slots: int = 4,
        model_id: str = "Qwen/Qwen3.8-27B",
        model_revision: str = QWEN3_8_27B_BF16_REVISION,
        dtype: str = "bf16",
        use_batched_llla_decode: bool = True,
        owns_backend: bool = True,
    ) -> None:
        if max_slots <= 0:
            raise ValueError(f"max_slots must be > 0, got {max_slots}")
        self._backend = backend
        self._runner = runner
        self._tokenizer = tokenizer
        self._max_slots = int(max_slots)
        self._model_id = model_id
        self._model_revision = model_revision
        self._dtype = dtype
        self._use_batched_llla_decode = bool(use_batched_llla_decode)
        self._owns_backend = bool(owns_backend)
        self._closed = False
        self._slots: dict[int, HybridDeviceState] = {}
        self._slot_pool: ContiguousSlotStatePool | None = None
        if self._use_batched_llla_decode:
            self._runner.prepare_batched_decode(max_slots=self._max_slots, max_seq=self.max_seq)
            self._slot_pool = self._runner.alloc_slot_state_pool(
                self._max_slots, max_seq=self.max_seq
            )

    @classmethod
    def from_weights_dir(
        cls,
        weights_dir: str | Path,
        *,
        config: Qwen38FullConfig = QWEN3_8_27B_FULL_CONFIG,
        max_seq: int = 512,
        max_slots: int = 4,
        model_id: str = "Qwen/Qwen3.8-27B",
        model_revision: str = QWEN3_8_27B_BF16_REVISION,
        compile_root: str | Path | None = None,
        validate_full_inventory: bool = False,
        verify_live_hbm: bool = True,
        use_llla_block_decode: bool = True,
        use_batched_llla_decode: bool = True,
    ) -> PyPTOQwen38BatchedServingAdapter:
        """Initialize percounter backend, runner, and BF16 weights on caller thread."""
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
            if use_batched_llla_decode:
                runner.prepare_batched_decode(max_slots=max_slots, max_seq=max_seq)
            runner.load_weights(wdir, validate_full_inventory=validate_full_inventory)
            release_host_memory()
            return cls(
                backend,
                runner,
                tokenizer,
                max_slots=max_slots,
                model_id=model_id,
                model_revision=model_revision,
                dtype="bf16",
                use_batched_llla_decode=use_batched_llla_decode,
                owns_backend=True,
            )
        except Exception:
            backend.close()
            raise

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def model_revision(self) -> str:
        return self._model_revision

    @property
    def dtype(self) -> str:
        return self._dtype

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
    def max_slots(self) -> int:
        return self._max_slots

    @property
    def prefill_chunk_tokens(self) -> int:
        return int(self._runner._chunk_tokens)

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

    def _require_slot(self, slot_id: int) -> HybridDeviceState:
        if self._closed:
            raise BackendError("Batched serving adapter is closed")
        if slot_id < 0 or slot_id >= self._max_slots:
            raise ValueError(f"slot_id {slot_id} out of range [0, {self._max_slots})")
        state = self._slots.get(slot_id)
        if state is None:
            raise KeyError(f"Slot {slot_id} is not allocated")
        return state

    def alloc_slot(self, slot_id: int) -> None:
        if self._closed:
            raise BackendError("Batched serving adapter is closed")
        if slot_id < 0 or slot_id >= self._max_slots:
            raise ValueError(f"slot_id {slot_id} out of range [0, {self._max_slots})")
        existing = self._slots.get(slot_id)
        if existing is not None:
            if existing.is_valid:
                return
            self._slots.pop(slot_id, None)
            if self._slot_pool is not None:
                self._slot_pool.release_slot_state(slot_id)
            else:
                self._runner.free_state(existing)
        if self._slot_pool is not None:
            self._slots[slot_id] = self._slot_pool.borrow_slot_state(slot_id)
        else:
            self._slots[slot_id] = self._runner.alloc_state(max_seq=self.max_seq)

    def reset_slot(self, slot_id: int) -> None:
        state = self._require_slot(slot_id)
        self._runner.reset(state=state)
        if self._slot_pool is not None:
            self._slot_pool.mark_slot_dirty(slot_id)

    def free_slot(self, slot_id: int) -> None:
        state = self._slots.pop(slot_id, None)
        if state is not None:
            if self._slot_pool is not None:
                self._slot_pool.release_slot_state(slot_id)
            else:
                self._runner.free_state(state)

    def copy_slot_state(self, src_slot_id: int, dst_slot_id: int) -> None:
        src_state = self._require_slot(src_slot_id)
        dst_state = self._require_slot(dst_slot_id)
        self._runner.copy_state(src_state, dst_state)
        if self._slot_pool is not None:
            self._slot_pool.mark_slot_dirty(dst_slot_id)

    def execute_batch_plan(self, plan: BatchPlan) -> BatchStepOutput:
        if self._closed:
            raise BackendError("Batched serving adapter is closed")
        logits_by_req: dict[str, HostArray] = {}
        committed: dict[str, int] = {}

        if plan.step_kind == "prefill_chunk":
            for item in plan.prefill_items:
                state = self._require_slot(item.slot_id)
                if state.seq_pos != item.start_pos:
                    raise BackendError(
                        f"Prefill slot {item.slot_id} seq_pos={state.seq_pos} != start_pos={item.start_pos}"
                    )
                out = self._runner.prefill_chunk(
                    item.token_ids,
                    state=state,
                    compute_logits=item.compute_logits,
                )
                committed[item.request_id] = len(item.token_ids)
                if item.compute_logits:
                    if not isinstance(out, torch.Tensor):
                        raise BackendError(
                            f"Expected Tensor logits from prefill_chunk, got {type(out).__name__}"
                        )
                    logits_by_req[item.request_id] = out
        elif self._slot_pool is not None and plan.decode_items:
            tok_ids: list[int] = []
            slot_ids: list[int] = []
            seq_positions: list[int] = []
            states: list[HybridDeviceState] = []
            for d_item in plan.decode_items:
                state = self._require_slot(d_item.slot_id)
                if state.seq_pos != d_item.seq_pos:
                    raise BackendError(
                        f"Decode slot {d_item.slot_id} seq_pos={state.seq_pos} != seq_pos={d_item.seq_pos}"
                    )
                tok_ids.append(int(d_item.token_id))
                slot_ids.append(int(d_item.slot_id))
                seq_positions.append(int(d_item.seq_pos))
                states.append(state)
            logits_batch = self._runner.decode_batch_step(
                tok_ids,
                slot_ids,
                seq_positions,
                pool=self._slot_pool,
            )
            for idx, d_item in enumerate(plan.decode_items):
                states[idx].seq_pos += 1
                committed[d_item.request_id] = 1
                logits_by_req[d_item.request_id] = logits_batch[idx : idx + 1]
        else:
            for d_item in plan.decode_items:
                state = self._require_slot(d_item.slot_id)
                if state.seq_pos != d_item.seq_pos:
                    raise BackendError(
                        f"Decode slot {d_item.slot_id} seq_pos={state.seq_pos} != seq_pos={d_item.seq_pos}"
                    )
                out = self._runner.decode_step(d_item.token_id, state=state)
                if not isinstance(out, torch.Tensor):
                    raise BackendError(
                        f"Expected Tensor logits from decode_step, got {type(out).__name__}"
                    )
                committed[d_item.request_id] = 1
                logits_by_req[d_item.request_id] = out

        return BatchStepOutput(
            logits_by_request=logits_by_req,
            committed_tokens=committed,
        )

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
            for slot_id in list(self._slots.keys()):
                try:
                    self.free_slot(slot_id)
                except Exception:
                    pass
            if self._slot_pool is not None:
                try:
                    self._slot_pool.close()
                except Exception:
                    pass
            self._runner.close()
        finally:
            if self._owns_backend:
                try:
                    self._backend.close()
                except DevicePoisonedError:
                    pass
            release_host_memory()


__all__ = ["PyPTOQwen38BatchedServingAdapter"]
