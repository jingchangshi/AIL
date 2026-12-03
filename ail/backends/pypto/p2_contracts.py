"""Shared Program, Callable Budget, Workspace, and HBM Residency Contracts for P2 (M0)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from ail.contracts.backend import BufferSpec
from ail.models.qwen3_8_gdn.full_config import QWEN3_8_27B_FULL_CONFIG, Qwen38FullConfig
from ail.models.qwen3_8_gdn.full_state import DEFAULT_P2_MAX_SEQ, Qwen38StateSpec
from ail.models.qwen3_8_gdn.full_weights import compute_p2_weight_budgets

# Hard limit from Simpler `callable_protocol.h:31` (`MAX_REGISTERED_CALLABLE_IDS = 64`).
# Note: `pypto.runtime.worker.RegistrationHandle.unregister()` does NOT free Simpler cids.
MAX_REGISTERED_CALLABLE_IDS = 64
TARGET_P2_CALLABLE_BUDGET = 25
DEFAULT_PREFILL_CHUNK_TOKENS = 128
ASCEND950_PR_HBM_BYTES = 128 * (1024 ** 3)


@dataclass(frozen=True)
class CallableBudgetEntry:
    """Single compiled+registered program slot in the shared P2 execution plan."""

    callable_key: str
    mode: Literal["prefill", "decode", "shared"]
    component: Literal["embed", "norm", "gdn", "attn", "ffn", "lm_head"]
    description: str
    shared_across_layers: int
    reused_by: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.callable_key.strip():
            raise ValueError("callable_key must be non-empty")
        if self.shared_across_layers <= 0:
            raise ValueError(
                f"shared_across_layers must be > 0, got {self.shared_across_layers}"
            )


@dataclass
class CallableBudgetLedger:
    """Tracks Simpler registered callable IDs against the 25-target and 64-hard cap.

    Dynamic / arbitrary-length Prefill strategy:
      All Prefill lengths (`T = 17, 19, 128, 130, ...`) execute via a single
      fixed-capacity chunked Prefill callable set (`T_chunk = 128`) driven by
      scalar `valid_t <= 128` and `seq_pos` arguments. Each chunk processes up to
      128 tokens sequentially while threading GDN `conv_state` / `recurrent_state`
      and Full-Attention KV Cache `[0 : seq_pos + valid_t]` across chunks,
      yielding zero per-length recompilation and zero callable ID growth.
    """

    prefill_chunk_tokens: int = DEFAULT_PREFILL_CHUNK_TOKENS
    target_budget: int = TARGET_P2_CALLABLE_BUDGET
    hard_cap: int = MAX_REGISTERED_CALLABLE_IDS
    entries: dict[str, CallableBudgetEntry] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.prefill_chunk_tokens <= 0:
            raise ValueError("prefill_chunk_tokens must be > 0")
        if self.target_budget > self.hard_cap:
            raise ValueError(
                f"target_budget ({self.target_budget}) cannot exceed hard_cap ({self.hard_cap})"
            )

    def register_callable(self, entry: CallableBudgetEntry) -> None:
        existing = self.entries.get(entry.callable_key)
        if existing is not None:
            if existing != entry:
                raise ValueError(
                    f"Conflicting registration for callable_key={entry.callable_key!r}"
                )
            return
        if len(self.entries) + 1 > self.hard_cap:
            raise RuntimeError(
                f"Simpler callable budget exhausted: adding {entry.callable_key!r} "
                f"exceeds MAX_REGISTERED_CALLABLE_IDS={self.hard_cap}"
            )
        self.entries[entry.callable_key] = entry

    @property
    def total_callables(self) -> int:
        return len(self.entries)

    @property
    def remaining_headroom(self) -> int:
        return self.hard_cap - self.total_callables

    def counts_by_component(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for entry in self.entries.values():
            counts[entry.component] = counts.get(entry.component, 0) + 1
        return counts

    def counts_by_mode(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for entry in self.entries.values():
            counts[entry.mode] = counts.get(entry.mode, 0) + 1
        return counts

    def assert_within_budget(self, *, enforce_target: bool = True) -> None:
        if self.total_callables >= self.hard_cap:
            raise RuntimeError(
                f"Callable count {self.total_callables} violates hard cap < {self.hard_cap}"
            )
        if enforce_target and self.total_callables > self.target_budget:
            raise RuntimeError(
                f"Callable count {self.total_callables} exceeds target <= {self.target_budget}"
            )


def build_default_p2_callable_ledger(
    cfg: Qwen38FullConfig = QWEN3_8_27B_FULL_CONFIG,
    *,
    prefill_chunk_tokens: int = DEFAULT_PREFILL_CHUNK_TOKENS,
) -> CallableBudgetLedger:
    """Build the frozen P2 shared-program callable ledger (`23` callables <= `25` target, << `64` cap)."""
    n_layers = cfg.num_hidden_layers
    n_gdn = cfg.num_linear_layers
    n_attn = cfg.num_full_attention_layers

    ledger = CallableBudgetLedger(prefill_chunk_tokens=prefill_chunk_tokens)
    planned = (
        # 1. Token embedding (1 shared callable parameterized by valid_t <= prefill_chunk_tokens)
        CallableBudgetEntry(
            "embed_tokens_lookup",
            "shared",
            "embed",
            "BF16 token row gather [valid_t, 5120] supporting Prefill chunk & T=1 Decode",
            1,
            ("prefill", "decode"),
        ),
        # 2. Zero-centered RMSNorm (+ optional fused residual add) (2 callables: Prefill + Decode)
        CallableBudgetEntry(
            "rmsnorm_zero_centered_prefill",
            "prefill",
            "norm",
            "Chunked Prefill zero-centered (1+w) RMSNorm (+ optional residual add)",
            n_layers * 2 + 1,
            ("input_layernorm", "post_attention_layernorm", "final_norm"),
        ),
        CallableBudgetEntry(
            "rmsnorm_zero_centered_decode",
            "decode",
            "norm",
            "T=1 Decode zero-centered (1+w) RMSNorm (+ optional residual add)",
            n_layers * 2 + 1,
            ("input_layernorm", "post_attention_layernorm", "final_norm"),
        ),
        # 3. GDN Block (9 callables total; reuses out_proj shape with FullAttn o_proj)
        CallableBudgetEntry(
            "gdn_in_proj_4_prefill",
            "prefill",
            "gdn",
            "Fused GDN input projections (qkv, z, a, b) from shared x_norm [T_chunk, 5120]",
            n_gdn,
            ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"),
        ),
        CallableBudgetEntry(
            "gdn_in_proj_4_decode",
            "decode",
            "gdn",
            "Fused GDN T=1 input projections (qkv, z, a, b) from x_norm [1, 5120]",
            n_gdn,
            ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"),
        ),
        CallableBudgetEntry(
            "gdn_conv_norm_gate_prefill",
            "prefill",
            "gdn",
            "GDN short_conv + QK L2 norm + gates (chunked T_chunk=128)",
            n_gdn,
        ),
        CallableBudgetEntry(
            "gdn_delta_rule_prefill",
            "prefill",
            "gdn",
            "GDN WY chunked delta_rule recurrence (CHUNK_TILE=128)",
            n_gdn,
        ),
        CallableBudgetEntry(
            "gdn_decode_step_t1",
            "decode",
            "gdn",
            "GDN T=1 vector recurrence (PyPTOGdnDecode.prepare(compile_standalone_units=False))",
            n_gdn,
        ),
        CallableBudgetEntry(
            "gdn_gated_rmsnorm_prefill",
            "prefill",
            "gdn",
            "1-centered Gated RMSNorm [T_chunk, 48, 128] * silu(z)",
            n_gdn,
        ),
        CallableBudgetEntry(
            "gdn_gated_rmsnorm_decode",
            "decode",
            "gdn",
            "1-centered Gated RMSNorm [1, 48, 128] * silu(z)",
            n_gdn,
        ),
        CallableBudgetEntry(
            "proj_6144_to_5120_res_prefill",
            "prefill",
            "gdn",
            "Shared [T_chunk, 6144] @ [5120, 6144]^T + residual_add (GDN out_proj & Attn o_proj)",
            n_layers,
            ("gdn.out_proj", "self_attn.o_proj"),
        ),
        CallableBudgetEntry(
            "proj_6144_to_5120_res_decode",
            "decode",
            "gdn",
            "Shared [1, 6144] @ [5120, 6144]^T + residual_add (GDN out_proj & Attn o_proj)",
            n_layers,
            ("gdn.out_proj", "self_attn.o_proj"),
        ),
        # 4. Gated Full Attention (6 callables; o_proj shares proj_6144_to_5120_res)
        CallableBudgetEntry(
            "attn_qkv_proj_prefill",
            "prefill",
            "attn",
            "Fused FullAttn Q+Gate [12288,5120], K [1024,5120], V [1024,5120] projections",
            n_attn,
            ("q_proj", "k_proj", "v_proj"),
        ),
        CallableBudgetEntry(
            "attn_qkv_proj_decode",
            "decode",
            "attn",
            "T=1 FullAttn Q+Gate, K, V projections",
            n_attn,
            ("q_proj", "k_proj", "v_proj"),
        ),
        CallableBudgetEntry(
            "attn_qk_norm_rope_kv_prefill",
            "prefill",
            "attn",
            "Zero-centered Q/K norm + partial half-split RoPE (abs pos) + KV cache write",
            n_attn,
        ),
        CallableBudgetEntry(
            "attn_qk_norm_rope_kv_decode",
            "decode",
            "attn",
            "T=1 Zero-centered Q/K norm + partial half-split RoPE (abs seq_pos) + KV append",
            n_attn,
        ),
        CallableBudgetEntry(
            "attn_causal_gqa_gate_prefill",
            "prefill",
            "attn",
            "24:4 GQA causal online-softmax attention over [0..kv_len) * sigmoid(gate)",
            n_attn,
        ),
        CallableBudgetEntry(
            "attn_causal_gqa_gate_decode",
            "decode",
            "attn",
            "T=1 24:4 GQA causal online-softmax attention over [0..kv_len) * sigmoid(gate)",
            n_attn,
        ),
        # 5. FFN SwiGLU (4 callables across all 64 layers; gate_proj & up_proj fused/shared)
        CallableBudgetEntry(
            "ffn_gate_up_swiglu_prefill",
            "prefill",
            "ffn",
            "Shared/fused gate_proj + up_proj [17408, 5120] + silu(gate)*up [T_chunk, 17408]",
            n_layers,
            ("mlp.gate_proj", "mlp.up_proj", "swiglu"),
        ),
        CallableBudgetEntry(
            "ffn_gate_up_swiglu_decode",
            "decode",
            "ffn",
            "T=1 gate_proj + up_proj [17408, 5120] + silu(gate)*up [1, 17408]",
            n_layers,
            ("mlp.gate_proj", "mlp.up_proj", "swiglu"),
        ),
        CallableBudgetEntry(
            "ffn_down_proj_res_prefill",
            "prefill",
            "ffn",
            "mlp.down_proj [5120, 17408] + residual_add [T_chunk, 5120]",
            n_layers,
        ),
        CallableBudgetEntry(
            "ffn_down_proj_res_decode",
            "decode",
            "ffn",
            "T=1 mlp.down_proj [5120, 17408] + residual_add [1, 5120]",
            n_layers,
        ),
        # 6. LM Head (1 callable for T=1; Prefill slices final token hidden state [1, 5120])
        CallableBudgetEntry(
            "lm_head_t1",
            "shared",
            "lm_head",
            "Untied LM Head [1, 5120] @ [248320, 5120]^T (shared for Decode & Prefill last-token)",
            1,
            ("prefill_last_token", "decode"),
        ),
    )
    for entry in planned:
        ledger.register_callable(entry)
    ledger.assert_within_budget(enforce_target=True)
    return ledger


@dataclass(frozen=True)
class SharedActivationWorkspaceSpec:
    """Single shared activation workspace reused across all 64 layers sequentially."""

    max_tokens: int
    hidden_size: int
    intermediate_size: int
    qkv_width: int
    value_width: int
    q_gate_width: int
    q_width: int
    kv_width: int
    num_gdn_value_heads: int
    vocab_size: int

    @classmethod
    def from_config(
        cls,
        cfg: Qwen38FullConfig = QWEN3_8_27B_FULL_CONFIG,
        *,
        max_tokens: int = DEFAULT_PREFILL_CHUNK_TOKENS,
    ) -> SharedActivationWorkspaceSpec:
        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be > 0, got {max_tokens}")
        return cls(
            max_tokens=max_tokens,
            hidden_size=cfg.hidden_size,
            intermediate_size=cfg.intermediate_size,
            qkv_width=cfg.gdn_config.qkv_width,
            value_width=cfg.gdn_config.value_width,
            q_gate_width=cfg.q_gate_width,
            q_width=cfg.q_width,
            kv_width=cfg.kv_width,
            num_gdn_value_heads=cfg.gdn_config.linear_num_value_heads,
            vocab_size=cfg.vocab_size,
        )

    def to_buffer_specs(self) -> dict[str, BufferSpec]:
        t = self.max_tokens
        return {
            "hidden": BufferSpec((t, self.hidden_size), "bf16", "io", zero_init=True),
            "residual": BufferSpec((t, self.hidden_size), "bf16", "io", zero_init=True),
            "normed": BufferSpec((t, self.hidden_size), "bf16", "io", zero_init=True),
            "mixer_out": BufferSpec((t, self.hidden_size), "bf16", "io", zero_init=True),
            "gdn_qkv": BufferSpec((t, self.qkv_width), "bf16", "io", zero_init=True),
            "gdn_z": BufferSpec((t, self.value_width), "bf16", "io", zero_init=True),
            "gdn_a": BufferSpec((t, self.num_gdn_value_heads), "bf16", "io", zero_init=True),
            "gdn_b": BufferSpec((t, self.num_gdn_value_heads), "bf16", "io", zero_init=True),
            "gdn_o": BufferSpec((t, self.value_width), "bf16", "io", zero_init=True),
            "attn_q_gate": BufferSpec((t, self.q_gate_width), "bf16", "io", zero_init=True),
            "attn_k": BufferSpec((t, self.kv_width), "bf16", "io", zero_init=True),
            "attn_v": BufferSpec((t, self.kv_width), "bf16", "io", zero_init=True),
            "attn_o": BufferSpec((t, self.q_width), "bf16", "io", zero_init=True),
            "ffn_gate": BufferSpec((t, self.intermediate_size), "bf16", "io", zero_init=True),
            "ffn_up": BufferSpec((t, self.intermediate_size), "bf16", "io", zero_init=True),
            "logits_t1": BufferSpec((1, self.vocab_size), "bf16", "io", zero_init=True),
        }

    def total_bytes(self) -> int:
        dtype_sizes = {"bf16": 2, "fp16": 2, "fp32": 4, "int32": 4}
        total = 0
        for spec in self.to_buffer_specs().values():
            numel = 1
            for d in spec.shape:
                numel *= d
            total += numel * dtype_sizes[spec.dtype]
        return total


@dataclass(frozen=True)
class Qwen38DeviceStateSpec:
    """Device-side resident state contract derived from `Qwen38StateSpec`."""

    state_spec: Qwen38StateSpec

    @classmethod
    def from_config(
        cls,
        cfg: Qwen38FullConfig = QWEN3_8_27B_FULL_CONFIG,
        *,
        max_seq: int = DEFAULT_P2_MAX_SEQ,
    ) -> Qwen38DeviceStateSpec:
        return cls(state_spec=Qwen38StateSpec.from_config(cfg, max_seq=max_seq))

    def to_buffer_specs(self) -> dict[str, BufferSpec]:
        return self.state_spec.to_buffer_specs()

    def total_bytes(self) -> int:
        dtype_sizes = {"bf16": 2, "fp16": 2, "fp32": 4, "fp64": 8}
        total = 0
        for spec in self.to_buffer_specs().values():
            numel = 1
            for d in spec.shape:
                numel *= d
            total += numel * dtype_sizes[spec.dtype]
        return total


@dataclass(frozen=True)
class HBMResidencyBudget:
    """Single-card 128 GiB Ascend950PR HBM residency capacity audit for Qwen3.8-27B."""

    device_hbm_bytes: int
    system_baseline_bytes: int
    resident_weights_bytes: int
    resident_gdn_state_bytes: int
    resident_kv_cache_bytes: int
    shared_workspace_bytes: int
    runtime_overhead_reserve_bytes: int
    max_seq: int
    prefill_chunk_tokens: int

    @property
    def total_model_footprint_bytes(self) -> int:
        return (
            self.resident_weights_bytes
            + self.resident_gdn_state_bytes
            + self.resident_kv_cache_bytes
            + self.shared_workspace_bytes
        )

    @property
    def estimated_peak_hbm_bytes(self) -> int:
        return (
            self.system_baseline_bytes
            + self.total_model_footprint_bytes
            + self.runtime_overhead_reserve_bytes
        )

    @property
    def free_headroom_bytes(self) -> int:
        return self.device_hbm_bytes - self.estimated_peak_hbm_bytes

    @property
    def fits_single_card(self) -> bool:
        return self.free_headroom_bytes > 0


def compute_hbm_residency_budget(
    cfg: Qwen38FullConfig = QWEN3_8_27B_FULL_CONFIG,
    *,
    max_seq: int = DEFAULT_P2_MAX_SEQ,
    prefill_chunk_tokens: int = DEFAULT_PREFILL_CHUNK_TOKENS,
    device_hbm_bytes: int = ASCEND950_PR_HBM_BYTES,
    system_baseline_bytes: int = 7 * (1024 ** 3),
    runtime_overhead_reserve_bytes: int = 4 * (1024 ** 3),
) -> HBMResidencyBudget:
    """Compute theoretical single-card HBM footprint and remaining headroom."""
    weight_budget = compute_p2_weight_budgets(cfg, cached_layer0_gdn=False)
    state_spec = Qwen38StateSpec.from_config(cfg, max_seq=max_seq)
    ws = SharedActivationWorkspaceSpec.from_config(cfg, max_tokens=prefill_chunk_tokens)

    conv_bytes = (
        len(state_spec.gdn_layer_indices)
        * state_spec.gdn_spec.conv_shape[0]
        * state_spec.gdn_spec.conv_shape[1]
        * 4
    )
    rec_bytes = (
        len(state_spec.gdn_layer_indices)
        * state_spec.gdn_spec.recurrent_shape[0]
        * state_spec.gdn_spec.recurrent_shape[1]
        * state_spec.gdn_spec.recurrent_shape[2]
        * 4
    )
    kv_bytes = (
        len(state_spec.attn_layer_indices)
        * 2
        * state_spec.kv_cache_shape[0]
        * state_spec.kv_cache_shape[1]
        * state_spec.kv_cache_shape[2]
        * 2
    )
    return HBMResidencyBudget(
        device_hbm_bytes=device_hbm_bytes,
        system_baseline_bytes=system_baseline_bytes,
        resident_weights_bytes=int(weight_budget["text_only_total_bytes"]),
        resident_gdn_state_bytes=conv_bytes + rec_bytes,
        resident_kv_cache_bytes=kv_bytes,
        shared_workspace_bytes=ws.total_bytes(),
        runtime_overhead_reserve_bytes=runtime_overhead_reserve_bytes,
        max_seq=max_seq,
        prefill_chunk_tokens=prefill_chunk_tokens,
    )


__all__ = [
    "ASCEND950_PR_HBM_BYTES",
    "CallableBudgetEntry",
    "CallableBudgetLedger",
    "DEFAULT_PREFILL_CHUNK_TOKENS",
    "HBMResidencyBudget",
    "MAX_REGISTERED_CALLABLE_IDS",
    "Qwen38DeviceStateSpec",
    "SharedActivationWorkspaceSpec",
    "TARGET_P2_CALLABLE_BUDGET",
    "build_default_p2_callable_ledger",
    "compute_hbm_residency_budget",
]
