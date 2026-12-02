"""MK2-R1: Reviewable Decode GDN Block (T=1) Task DAG and dependency specification.

Models the full Qwen3.8 Gated DeltaNet (GDN) Decode step (`T=1`, `QWEN3_8_27B_GDN_CONFIG`)
without building any generic compiler IR or pass pipeline:
- Exact input/weight/state tensor specs, shapes, dtypes, memory spaces, and lifetimes
- Coarse (9-task) and Fine/Tiled (118-task) decompositions matching `mk2_gdn_programs.py`
- Read/Write `TensorRegion` specs and RAW/WAR/WAW hazard verification via
  `experiments.megakernel.dep_analysis` (read-only reuse)
- Explicit identification of task boundaries that force GM spills (`OUT_OF_ORDER_STORE_BARRIER`)
  versus intra-task on-chip UB/L1 reuse
- Frozen `ail.models.qwen3_8_gdn.golden` T=1 oracle input preparation and accuracy checks
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from ail.backends.pypto.dtypes import compute_numeric_metrics
from ail.models.qwen3_8_gdn.config import QWEN3_8_27B_GDN_CONFIG, Qwen38GdnConfig
from ail.models.qwen3_8_gdn.golden import gdn_block_decode_step
from ail.models.qwen3_8_gdn.state import GdnRequestState, GdnStateSpec
from ail.models.qwen3_8_gdn.weights import GdnLayerWeights, make_synthetic_gdn_weights
from experiments.megakernel.dep_analysis import (
    DagVerificationReport,
    ForwardProgressSpec,
    HazardEdge,
    ScopeModeKind,
    TaskNode,
    TensorAccess,
    TensorRegion,
    compute_required_hazards,
    verify_dag_synchronization,
)

MK2_VARIANT_NAMES: tuple[str, ...] = (
    "standalone",
    "normal_auto_coarse",
    "normal_auto_tiled",
    "manual_coarse",
    "manual_fine",
)

DTYPE_BYTES: dict[str, int] = {
    "bf16": 2,
    "fp16": 2,
    "fp32": 4,
    "int32": 4,
    "int64": 8,
}

# Tiled decomposition constants for QWEN3_8_27B_GDN_CONFIG (all divisible & 32B aligned)
GDN_PROJ_TILE_N = 512
GDN_OUT_PROJ_TILE_N = 512
GDN_CONV_TILE_C = 512
GDN_QKNORM_HEADS_PER_TASK = 8  # 8 key heads => [8, 128] FP32 -> row_sum [8, 1] is 32B aligned
GDN_RMSNORM_HEADS_PER_TASK = 16  # 16 value heads => [16, 128] FP32 -> row_sum [16, 1] is 64B aligned

# Numerical tolerances aligned with PROJECT.md frozen R1/R2 contracts
DECODE_OUT_MAX_REL_L2 = 3e-2
DECODE_OUT_MIN_COS_SIM = 0.995
DECODE_STATE_MAX_REL_L2 = 2e-2
DECODE_STATE_MIN_COS_SIM = 0.999


@dataclass(frozen=True)
class GdnBufferSpec:
    """Tensor allocation, memory space, and lifetime across Decode GDN stages."""

    name: str
    role: str  # "input" | "weight" | "state_inout" | "temp_activation" | "output"
    shape: tuple[int, ...]
    dtype: str
    memory_space: str  # "GM" (resident / heap)
    lifetime_start_stage: str
    lifetime_end_stage: str
    persistent_across_steps: bool

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def nbytes(self) -> int:
        return self.numel * DTYPE_BYTES[self.dtype]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "nbytes": self.nbytes,
            "memory_space": self.memory_space,
            "lifetime_start_stage": self.lifetime_start_stage,
            "lifetime_end_stage": self.lifetime_end_stage,
            "persistent_across_steps": self.persistent_across_steps,
        }


@dataclass(frozen=True)
class GdnDagNode:
    """Single schedulable Simpler task in a Decode GDN Block DAG."""

    task_idx: int
    task_id: str
    stage: str
    core_type: str  # "AIC" | "AIV" | "MIX"
    accesses: tuple[TensorAccess, ...]
    explicit_deps: tuple[str, ...]
    internal_ub_peak_bytes: int
    approx_flops: int
    description: str

    def to_task_node(self, scope_mode: ScopeModeKind) -> TaskNode:
        return TaskNode(
            task_id=self.task_id,
            stage=self.stage,
            tile_idx=self.task_idx,
            scope_mode=scope_mode,
            accesses=self.accesses,
            explicit_deps=self.explicit_deps,
        )

    def to_dict(self) -> dict[str, Any]:
        reads = [
            {
                "buffer": a.region.tensor_name,
                "offset": list(a.region.offsets),
                "shape": list(a.region.view_shape),
                "direction": a.direction,
            }
            for a in self.accesses
            if a.direction in ("Input", "InOut")
        ]
        writes = [
            {
                "buffer": a.region.tensor_name,
                "offset": list(a.region.offsets),
                "shape": list(a.region.view_shape),
                "direction": a.direction,
            }
            for a in self.accesses
            if a.direction in ("OutputExisting", "InOut")
        ]
        return {
            "task_idx": self.task_idx,
            "task_id": self.task_id,
            "stage": self.stage,
            "core_type": self.core_type,
            "reads": reads,
            "writes": writes,
            "explicit_deps": list(self.explicit_deps),
            "internal_ub_peak_bytes": self.internal_ub_peak_bytes,
            "approx_flops": self.approx_flops,
            "description": self.description,
        }


@dataclass(frozen=True)
class GdnEdgeSummary:
    """Classified dependency edge with explicit GM-spill annotation."""

    src_task: str
    dst_task: str
    dep_kind: str  # "RAW" | "WAR" | "WAW"
    buffer: str
    spill_bytes: int
    crosses_task_boundary: bool
    causes_gm_spill: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "src_task": self.src_task,
            "dst_task": self.dst_task,
            "dep_kind": self.dep_kind,
            "buffer": self.buffer,
            "spill_bytes": self.spill_bytes,
            "crosses_task_boundary": self.crosses_task_boundary,
            "causes_gm_spill": self.causes_gm_spill,
        }


@dataclass(frozen=True)
class GdnTaskDag:
    """Complete reviewable Decode GDN Block Task DAG for a chosen variant."""

    variant: str
    granularity: str  # "coarse" | "fine"
    host_launch_count: int
    sync_mode: str  # "multi_program" | "auto" | "manual"
    config: Qwen38GdnConfig
    buffers: tuple[GdnBufferSpec, ...]
    nodes: tuple[GdnDagNode, ...]
    hazards: tuple[HazardEdge, ...]
    classified_edges: tuple[GdnEdgeSummary, ...]
    verification: DagVerificationReport
    forward_progress: dict[str, Any]
    total_temp_gm_bytes: int
    total_persistent_bytes: int
    total_gm_spill_bytes: int

    @property
    def task_count(self) -> int:
        return len(self.nodes)

    @property
    def edge_count(self) -> int:
        """Total pairwise RAW/WAR/WAW hazard edges (alias of `hazard_count`)."""
        return len(self.hazards)

    @property
    def hazard_count(self) -> int:
        return len(self.hazards)

    @property
    def explicit_edge_count(self) -> int:
        return sum(len(n.explicit_deps) for n in self.nodes)

    @property
    def aic_task_count(self) -> int:
        return sum(1 for n in self.nodes if n.core_type == "AIC")

    @property
    def aiv_task_count(self) -> int:
        return sum(1 for n in self.nodes if n.core_type == "AIV")

    @property
    def mix_task_count(self) -> int:
        return sum(1 for n in self.nodes if n.core_type == "MIX")

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "granularity": self.granularity,
            "host_launch_count": self.host_launch_count,
            "sync_mode": self.sync_mode,
            "task_count": self.task_count,
            "aic_task_count": self.aic_task_count,
            "aiv_task_count": self.aiv_task_count,
            "mix_task_count": self.mix_task_count,
            "edge_count": self.edge_count,
            "hazard_count": self.hazard_count,
            "explicit_edge_count": self.explicit_edge_count,
            "total_temp_gm_bytes": self.total_temp_gm_bytes,
            "total_persistent_bytes": self.total_persistent_bytes,
            "total_gm_spill_bytes": self.total_gm_spill_bytes,
            "gm_spill_accounting_note": (
                "total_gm_spill_bytes counts unique temp_activation producer slice writes once "
                "(160512 B = 156.8 KiB); persistent conv_state (120 KiB) & recurrent_state (3.0 MiB) "
                "in-place GM R/W and multi-consumer fan-out read amplification are tracked separately."
            ),
            "verification": self.verification.to_dict(),
            "forward_progress": self.forward_progress,
            "buffers": [b.to_dict() for b in self.buffers],
            "nodes": [n.to_dict() for n in self.nodes],
            "classified_edges": [e.to_dict() for e in self.classified_edges],
        }


def build_gdn_decode_buffers(cfg: Qwen38GdnConfig = QWEN3_8_27B_GDN_CONFIG) -> tuple[GdnBufferSpec, ...]:
    """Enumerate all GM buffers, shapes, dtypes, and lifetimes for T=1 GDN Decode."""
    h = cfg.linear_num_value_heads
    hg = cfg.linear_num_key_heads
    dk = cfg.linear_key_head_dim
    dv = cfg.linear_value_head_dim
    hs = cfg.hidden_size
    qw = cfg.qkv_width
    vw = cfg.value_width
    k_dim = cfg.linear_conv_kernel_dim
    return (
        GdnBufferSpec("x_t", "input", (1, hs), "bf16", "GM", "input", "in_proj", False),
        GdnBufferSpec("w_qkv_t", "weight", (hs, qw), "bf16", "GM", "resident", "in_proj_qkv", True),
        GdnBufferSpec("w_z_t", "weight", (hs, vw), "bf16", "GM", "resident", "in_proj_z", True),
        GdnBufferSpec("w_a_t", "weight", (hs, h), "bf16", "GM", "resident", "in_proj_a", True),
        GdnBufferSpec("w_b_t", "weight", (hs, h), "bf16", "GM", "resident", "in_proj_b", True),
        GdnBufferSpec("conv_w", "weight", (k_dim, qw), "bf16", "GM", "resident", "short_conv", True),
        GdnBufferSpec("a_log", "weight", (1, h), "bf16", "GM", "resident", "qk_norm_gates", True),
        GdnBufferSpec("dt_bias", "weight", (1, h), "bf16", "GM", "resident", "qk_norm_gates", True),
        GdnBufferSpec("norm_w", "weight", (1, dv), "bf16", "GM", "resident", "gated_rmsnorm", True),
        GdnBufferSpec("w_out_t", "weight", (vw, hs), "bf16", "GM", "resident", "out_proj", True),
        GdnBufferSpec(
            "conv_state", "state_inout", (cfg.conv_state_rows, qw), "fp32", "GM", "resident", "short_conv", True
        ),
        GdnBufferSpec(
            "recurrent_state", "state_inout", (h * dk, dv), "fp32", "GM", "resident", "delta_rule", True
        ),
        GdnBufferSpec("qkv_buf", "temp_activation", (1, qw), "fp32", "GM", "in_proj_qkv", "short_conv", False),
        GdnBufferSpec("z_buf", "temp_activation", (1, vw), "fp32", "GM", "in_proj_z", "gated_rmsnorm", False),
        GdnBufferSpec("a_buf", "temp_activation", (1, h), "fp32", "GM", "in_proj_a", "qk_norm_gates", False),
        GdnBufferSpec("b_buf", "temp_activation", (1, h), "fp32", "GM", "in_proj_b", "qk_norm_gates", False),
        GdnBufferSpec("qkv_conv_buf", "temp_activation", (1, qw), "fp32", "GM", "short_conv", "delta_rule", False),
        GdnBufferSpec("q_buf", "temp_activation", (hg, dk), "fp32", "GM", "qk_norm_gates", "delta_rule", False),
        GdnBufferSpec("k_buf", "temp_activation", (hg, dk), "fp32", "GM", "qk_norm_gates", "delta_rule", False),
        GdnBufferSpec("beta_buf", "temp_activation", (1, h), "fp32", "GM", "qk_norm_gates", "delta_rule", False),
        GdnBufferSpec("decay_buf", "temp_activation", (1, h), "fp32", "GM", "qk_norm_gates", "delta_rule", False),
        GdnBufferSpec("o_buf", "temp_activation", (h, dv), "fp32", "GM", "delta_rule", "gated_rmsnorm", False),
        GdnBufferSpec("y_buf", "temp_activation", (1, vw), "bf16", "GM", "gated_rmsnorm", "out_proj", False),
        GdnBufferSpec("out_t", "output", (1, hs), "bf16", "GM", "out_proj", "output", False),
    )


def _reg(name: str, full_shape: tuple[int, ...], offsets: tuple[int, ...], view_shape: tuple[int, ...], bpe: int) -> TensorRegion:
    return TensorRegion.row_major_view(name, full_shape, offsets, view_shape, dtype_bytes=bpe)


def _build_coarse_nodes(cfg: Qwen38GdnConfig, *, manual: bool) -> tuple[GdnDagNode, ...]:
    hs = cfg.hidden_size
    qw = cfg.qkv_width
    vw = cfg.value_width
    h = cfg.linear_num_value_heads
    hg = cfg.linear_num_key_heads
    dk = cfg.linear_key_head_dim
    dv = cfg.linear_value_head_dim
    k_dim = cfg.linear_conv_kernel_dim
    kw = cfg.key_width
    cs = cfg.conv_state_rows

    def d(ids: tuple[str, ...]) -> tuple[str, ...]:
        return ids if manual else ()

    return (
        GdnDagNode(
            0,
            "in_proj_qkv",
            "in_proj",
            "AIC",
            (
                TensorAccess(_reg("x_t", (1, hs), (0, 0), (1, hs), 2), "Input"),
                TensorAccess(_reg("w_qkv_t", (hs, qw), (0, 0), (hs, qw), 2), "Input"),
                TensorAccess(_reg("qkv_buf", (1, qw), (0, 0), (1, qw), 4), "OutputExisting"),
            ),
            (),
            64 * 1024,
            2 * hs * qw,
            "T=1 padded M=16 Cube projection x_t @ W_qkv^T -> qkv[1,10240]",
        ),
        GdnDagNode(
            1,
            "in_proj_z",
            "in_proj",
            "AIC",
            (
                TensorAccess(_reg("x_t", (1, hs), (0, 0), (1, hs), 2), "Input"),
                TensorAccess(_reg("w_z_t", (hs, vw), (0, 0), (hs, vw), 2), "Input"),
                TensorAccess(_reg("z_buf", (1, vw), (0, 0), (1, vw), 4), "OutputExisting"),
            ),
            (),
            64 * 1024,
            2 * hs * vw,
            "T=1 padded M=16 Cube projection x_t @ W_z^T -> z[1,6144]",
        ),
        GdnDagNode(
            2,
            "in_proj_a",
            "in_proj",
            "AIC",
            (
                TensorAccess(_reg("x_t", (1, hs), (0, 0), (1, hs), 2), "Input"),
                TensorAccess(_reg("w_a_t", (hs, h), (0, 0), (hs, h), 2), "Input"),
                TensorAccess(_reg("a_buf", (1, h), (0, 0), (1, h), 4), "OutputExisting"),
            ),
            (),
            48 * 1024,
            2 * hs * h,
            "T=1 padded M=16 Cube projection x_t @ W_a^T -> a[1,48]",
        ),
        GdnDagNode(
            3,
            "in_proj_b",
            "in_proj",
            "AIC",
            (
                TensorAccess(_reg("x_t", (1, hs), (0, 0), (1, hs), 2), "Input"),
                TensorAccess(_reg("w_b_t", (hs, h), (0, 0), (hs, h), 2), "Input"),
                TensorAccess(_reg("b_buf", (1, h), (0, 0), (1, h), 4), "OutputExisting"),
            ),
            (),
            48 * 1024,
            2 * hs * h,
            "T=1 padded M=16 Cube projection x_t @ W_b^T -> b[1,48]",
        ),
        GdnDagNode(
            4,
            "short_conv",
            "short_conv",
            "AIV",
            (
                TensorAccess(_reg("qkv_buf", (1, qw), (0, 0), (1, qw), 4), "Input"),
                TensorAccess(_reg("conv_w", (k_dim, qw), (0, 0), (k_dim, qw), 2), "Input"),
                TensorAccess(_reg("conv_state", (cs, qw), (0, 0), (cs, qw), 4), "InOut"),
                TensorAccess(_reg("qkv_conv_buf", (1, qw), (0, 0), (1, qw), 4), "OutputExisting"),
            ),
            d(("in_proj_qkv",)),
            32 * 1024,
            qw * 12,
            "Depthwise causal short-conv K=4 + SiLU + in-place conv_state shift",
        ),
        GdnDagNode(
            5,
            "qk_norm_and_gates",
            "qk_norm_gates",
            "AIV",
            (
                TensorAccess(_reg("qkv_conv_buf", (1, qw), (0, 0), (1, 2 * kw), 4), "Input"),
                TensorAccess(_reg("a_buf", (1, h), (0, 0), (1, h), 4), "Input"),
                TensorAccess(_reg("b_buf", (1, h), (0, 0), (1, h), 4), "Input"),
                TensorAccess(_reg("a_log", (1, h), (0, 0), (1, h), 2), "Input"),
                TensorAccess(_reg("dt_bias", (1, h), (0, 0), (1, h), 2), "Input"),
                TensorAccess(_reg("q_buf", (hg, dk), (0, 0), (hg, dk), 4), "OutputExisting"),
                TensorAccess(_reg("k_buf", (hg, dk), (0, 0), (hg, dk), 4), "OutputExisting"),
                TensorAccess(_reg("beta_buf", (1, h), (0, 0), (1, h), 4), "OutputExisting"),
                TensorAccess(_reg("decay_buf", (1, h), (0, 0), (1, h), 4), "OutputExisting"),
            ),
            d(("short_conv", "in_proj_a", "in_proj_b")),
            64 * 1024,
            2 * kw * 4 + h * 16,
            "Q/K RMS/L2 norm (Q scaled by Dk^-0.5) + sigmoid(b) + exp(-exp(a_log)*softplus(a+dt_bias))",
        ),
        GdnDagNode(
            6,
            "delta_rule",
            "delta_rule",
            "AIV",
            (
                TensorAccess(_reg("q_buf", (hg, dk), (0, 0), (hg, dk), 4), "Input"),
                TensorAccess(_reg("k_buf", (hg, dk), (0, 0), (hg, dk), 4), "Input"),
                TensorAccess(_reg("qkv_conv_buf", (1, qw), (0, 2 * kw), (1, vw), 4), "Input"),
                TensorAccess(_reg("beta_buf", (1, h), (0, 0), (1, h), 4), "Input"),
                TensorAccess(_reg("decay_buf", (1, h), (0, 0), (1, h), 4), "Input"),
                TensorAccess(_reg("recurrent_state", (h * dk, dv), (0, 0), (h * dk, dv), 4), "InOut"),
                TensorAccess(_reg("o_buf", (h, dv), (0, 0), (h, dv), 4), "OutputExisting"),
            ),
            d(("short_conv", "qk_norm_and_gates")),
            128 * 1024,
            h * dk * dv * 6,
            "48-head Gated Delta Rule recurrence with [32,128] on-chip sub-tiling",
        ),
        GdnDagNode(
            7,
            "gated_rmsnorm",
            "gated_rmsnorm",
            "AIV",
            (
                TensorAccess(_reg("o_buf", (h, dv), (0, 0), (h, dv), 4), "Input"),
                TensorAccess(_reg("z_buf", (1, vw), (0, 0), (1, vw), 4), "Input"),
                TensorAccess(_reg("norm_w", (1, dv), (0, 0), (1, dv), 2), "Input"),
                TensorAccess(_reg("y_buf", (1, vw), (0, 0), (1, vw), 2), "OutputExisting"),
            ),
            d(("in_proj_z", "delta_rule")),
            64 * 1024,
            vw * 10,
            "Headwise RMSNorm(o) * norm_weight * silu(z) -> BF16 y[1,6144]",
        ),
        GdnDagNode(
            8,
            "out_proj",
            "out_proj",
            "MIX",
            (
                TensorAccess(_reg("y_buf", (1, vw), (0, 0), (1, vw), 2), "Input"),
                TensorAccess(_reg("w_out_t", (vw, hs), (0, 0), (vw, hs), 2), "Input"),
                TensorAccess(_reg("out_t", (1, hs), (0, 0), (1, hs), 2), "OutputExisting"),
            ),
            d(("gated_rmsnorm",)),
            64 * 1024,
            2 * vw * hs,
            "T=1 padded M=16 MIX (1:2 AIC->AIV C2V cast) projection y @ W_out^T -> out_t[1,5120]",
        ),
    )


def _build_fine_nodes(cfg: Qwen38GdnConfig, *, manual: bool) -> tuple[GdnDagNode, ...]:
    hs = cfg.hidden_size
    qw = cfg.qkv_width
    vw = cfg.value_width
    h = cfg.linear_num_value_heads
    hg = cfg.linear_num_key_heads
    dk = cfg.linear_key_head_dim
    dv = cfg.linear_value_head_dim
    k_dim = cfg.linear_conv_kernel_dim
    kw = cfg.key_width
    cs = cfg.conv_state_rows

    def d(ids: tuple[str, ...]) -> tuple[str, ...]:
        return ids if manual else ()

    nodes: list[GdnDagNode] = []

    qkv_ids: list[str] = []
    for c0 in range(0, qw, GDN_PROJ_TILE_N):
        tid = f"in_proj_qkv_c{c0}"
        qkv_ids.append(tid)
        nodes.append(
            GdnDagNode(
                len(nodes),
                tid,
                "in_proj",
                "AIC",
                (
                    TensorAccess(_reg("x_t", (1, hs), (0, 0), (1, hs), 2), "Input"),
                    TensorAccess(_reg("w_qkv_t", (hs, qw), (0, c0), (hs, GDN_PROJ_TILE_N), 2), "Input"),
                    TensorAccess(_reg("qkv_buf", (1, qw), (0, c0), (1, GDN_PROJ_TILE_N), 4), "OutputExisting"),
                ),
                (),
                64 * 1024,
                2 * hs * GDN_PROJ_TILE_N,
                f"in_proj_qkv slice [0, {c0}:{c0 + GDN_PROJ_TILE_N}]",
            )
        )

    z_ids: list[str] = []
    for c0 in range(0, vw, GDN_PROJ_TILE_N):
        tid = f"in_proj_z_c{c0}"
        z_ids.append(tid)
        nodes.append(
            GdnDagNode(
                len(nodes),
                tid,
                "in_proj",
                "AIC",
                (
                    TensorAccess(_reg("x_t", (1, hs), (0, 0), (1, hs), 2), "Input"),
                    TensorAccess(_reg("w_z_t", (hs, vw), (0, c0), (hs, GDN_PROJ_TILE_N), 2), "Input"),
                    TensorAccess(_reg("z_buf", (1, vw), (0, c0), (1, GDN_PROJ_TILE_N), 4), "OutputExisting"),
                ),
                (),
                64 * 1024,
                2 * hs * GDN_PROJ_TILE_N,
                f"in_proj_z slice [0, {c0}:{c0 + GDN_PROJ_TILE_N}]",
            )
        )

    a_tid = "in_proj_a"
    nodes.append(
        GdnDagNode(
            len(nodes),
            a_tid,
            "in_proj",
            "AIC",
            (
                TensorAccess(_reg("x_t", (1, hs), (0, 0), (1, hs), 2), "Input"),
                TensorAccess(_reg("w_a_t", (hs, h), (0, 0), (hs, h), 2), "Input"),
                TensorAccess(_reg("a_buf", (1, h), (0, 0), (1, h), 4), "OutputExisting"),
            ),
            (),
            48 * 1024,
            2 * hs * h,
            "in_proj_a [1, 48]",
        )
    )

    b_tid = "in_proj_b"
    nodes.append(
        GdnDagNode(
            len(nodes),
            b_tid,
            "in_proj",
            "AIC",
            (
                TensorAccess(_reg("x_t", (1, hs), (0, 0), (1, hs), 2), "Input"),
                TensorAccess(_reg("w_b_t", (hs, h), (0, 0), (hs, h), 2), "Input"),
                TensorAccess(_reg("b_buf", (1, h), (0, 0), (1, h), 4), "OutputExisting"),
            ),
            (),
            48 * 1024,
            2 * hs * h,
            "in_proj_b [1, 48]",
        )
    )

    conv_ids: list[str] = []
    for idx, c0 in enumerate(range(0, qw, GDN_CONV_TILE_C)):
        tid = f"short_conv_c{c0}"
        conv_ids.append(tid)
        nodes.append(
            GdnDagNode(
                len(nodes),
                tid,
                "short_conv",
                "AIV",
                (
                    TensorAccess(_reg("qkv_buf", (1, qw), (0, c0), (1, GDN_CONV_TILE_C), 4), "Input"),
                    TensorAccess(_reg("conv_w", (k_dim, qw), (0, c0), (k_dim, GDN_CONV_TILE_C), 2), "Input"),
                    TensorAccess(_reg("conv_state", (cs, qw), (0, c0), (cs, GDN_CONV_TILE_C), 4), "InOut"),
                    TensorAccess(_reg("qkv_conv_buf", (1, qw), (0, c0), (1, GDN_CONV_TILE_C), 4), "OutputExisting"),
                ),
                d((qkv_ids[idx],)),
                24 * 1024,
                GDN_CONV_TILE_C * 12,
                f"short_conv slice [0, {c0}:{c0 + GDN_CONV_TILE_C}]",
            )
        )

    qk_ids: list[str] = []
    for h0 in range(0, hg, GDN_QKNORM_HEADS_PER_TASK):
        q_c0 = h0 * dk
        k_c0 = kw + h0 * dk
        span = GDN_QKNORM_HEADS_PER_TASK * dk
        q_conv_deps = [conv_ids[(q_c0 + off) // GDN_CONV_TILE_C] for off in range(0, span, GDN_CONV_TILE_C)]
        k_conv_deps = [conv_ids[(k_c0 + off) // GDN_CONV_TILE_C] for off in range(0, span, GDN_CONV_TILE_C)]
        tid = f"qk_norm_h{h0}"
        qk_ids.append(tid)
        nodes.append(
            GdnDagNode(
                len(nodes),
                tid,
                "qk_norm_gates",
                "AIV",
                (
                    TensorAccess(_reg("qkv_conv_buf", (1, qw), (0, q_c0), (1, span), 4), "Input"),
                    TensorAccess(_reg("qkv_conv_buf", (1, qw), (0, k_c0), (1, span), 4), "Input"),
                    TensorAccess(_reg("q_buf", (hg, dk), (h0, 0), (GDN_QKNORM_HEADS_PER_TASK, dk), 4), "OutputExisting"),
                    TensorAccess(_reg("k_buf", (hg, dk), (h0, 0), (GDN_QKNORM_HEADS_PER_TASK, dk), 4), "OutputExisting"),
                ),
                d(tuple(sorted(set(q_conv_deps + k_conv_deps)))),
                32 * 1024,
                span * 8,
                f"QK L2Norm heads [{h0}:{h0 + GDN_QKNORM_HEADS_PER_TASK}]",
            )
        )

    gates_tid = "gdn_gates"
    nodes.append(
        GdnDagNode(
            len(nodes),
            gates_tid,
            "qk_norm_gates",
            "AIV",
            (
                TensorAccess(_reg("a_buf", (1, h), (0, 0), (1, h), 4), "Input"),
                TensorAccess(_reg("b_buf", (1, h), (0, 0), (1, h), 4), "Input"),
                TensorAccess(_reg("a_log", (1, h), (0, 0), (1, h), 2), "Input"),
                TensorAccess(_reg("dt_bias", (1, h), (0, 0), (1, h), 2), "Input"),
                TensorAccess(_reg("beta_buf", (1, h), (0, 0), (1, h), 4), "OutputExisting"),
                TensorAccess(_reg("decay_buf", (1, h), (0, 0), (1, h), 4), "OutputExisting"),
            ),
            d((a_tid, b_tid)),
            16 * 1024,
            h * 16,
            "GDN beta and exp(g) gates for 48 heads",
        )
    )

    delta_ids: list[str] = []
    for hh in range(h):
        kh = hh // cfg.head_groups
        qk_dep = qk_ids[kh // GDN_QKNORM_HEADS_PER_TASK]
        v_c0 = 2 * kw + hh * dv
        v_conv_dep = conv_ids[v_c0 // GDN_CONV_TILE_C]
        tid = f"delta_rule_h{hh}"
        delta_ids.append(tid)
        nodes.append(
            GdnDagNode(
                len(nodes),
                tid,
                "delta_rule",
                "AIV",
                (
                    TensorAccess(_reg("q_buf", (hg, dk), (kh, 0), (1, dk), 4), "Input"),
                    TensorAccess(_reg("k_buf", (hg, dk), (kh, 0), (1, dk), 4), "Input"),
                    TensorAccess(_reg("qkv_conv_buf", (1, qw), (0, v_c0), (1, dv), 4), "Input"),
                    TensorAccess(_reg("beta_buf", (1, h), (0, hh), (1, 1), 4), "Input"),
                    TensorAccess(_reg("decay_buf", (1, h), (0, hh), (1, 1), 4), "Input"),
                    TensorAccess(_reg("recurrent_state", (h * dk, dv), (hh * dk, 0), (dk, dv), 4), "InOut"),
                    TensorAccess(_reg("o_buf", (h, dv), (hh, 0), (1, dv), 4), "OutputExisting"),
                ),
                d(tuple(sorted({qk_dep, v_conv_dep, gates_tid}))),
                128 * 1024,
                dk * dv * 6,
                f"Delta Rule recurrence head {hh} (key head {kh})",
            )
        )

    rms_ids: list[str] = []
    for blk, h0 in enumerate(range(0, h, GDN_RMSNORM_HEADS_PER_TASK)):
        c0 = h0 * dv
        span = GDN_RMSNORM_HEADS_PER_TASK * dv
        z_deps = [z_ids[(c0 + off) // GDN_PROJ_TILE_N] for off in range(0, span, GDN_PROJ_TILE_N)]
        d_deps = delta_ids[h0 : h0 + GDN_RMSNORM_HEADS_PER_TASK]
        tid = f"gated_rmsnorm_g{blk}"
        rms_ids.append(tid)
        nodes.append(
            GdnDagNode(
                len(nodes),
                tid,
                "gated_rmsnorm",
                "AIV",
                (
                    TensorAccess(_reg("o_buf", (h, dv), (h0, 0), (GDN_RMSNORM_HEADS_PER_TASK, dv), 4), "Input"),
                    TensorAccess(_reg("z_buf", (1, vw), (0, c0), (1, span), 4), "Input"),
                    TensorAccess(_reg("norm_w", (1, dv), (0, 0), (1, dv), 2), "Input"),
                    TensorAccess(_reg("y_buf", (1, vw), (0, c0), (1, span), 2), "OutputExisting"),
                ),
                d(tuple(sorted(set(z_deps + d_deps)))),
                48 * 1024,
                span * 10,
                f"Gated RMSNorm heads [{h0}:{h0 + GDN_RMSNORM_HEADS_PER_TASK}]",
            )
        )

    for c0 in range(0, hs, GDN_OUT_PROJ_TILE_N):
        tid = f"out_proj_c{c0}"
        nodes.append(
            GdnDagNode(
                len(nodes),
                tid,
                "out_proj",
                "MIX",
                (
                    TensorAccess(_reg("y_buf", (1, vw), (0, 0), (1, vw), 2), "Input"),
                    TensorAccess(_reg("w_out_t", (vw, hs), (0, c0), (vw, GDN_OUT_PROJ_TILE_N), 2), "Input"),
                    TensorAccess(_reg("out_t", (1, hs), (0, c0), (1, GDN_OUT_PROJ_TILE_N), 2), "OutputExisting"),
                ),
                d(tuple(rms_ids)),
                64 * 1024,
                2 * vw * GDN_OUT_PROJ_TILE_N,
                f"out_proj slice [0, {c0}:{c0 + GDN_OUT_PROJ_TILE_N}] (MIX 1:2 AIC->AIV C2V cast)",
            )
        )

    return tuple(nodes)


def build_gdn_decode_dag(
    variant: str,
    cfg: Qwen38GdnConfig = QWEN3_8_27B_GDN_CONFIG,
    *,
    drop_explicit_edge: tuple[str, str] | None = None,
) -> GdnTaskDag:
    """Build and verify the reviewable Decode GDN Block (T=1) Task DAG for a variant."""
    if variant not in MK2_VARIANT_NAMES:
        raise ValueError(f"Unsupported MK2 variant {variant!r}; expected {MK2_VARIANT_NAMES}")

    buffers = build_gdn_decode_buffers(cfg)
    manual = variant in ("manual_coarse", "manual_fine")
    scope_mode: ScopeModeKind = "MANUAL" if manual else "AUTO"

    if variant in ("standalone", "normal_auto_coarse", "manual_coarse"):
        granularity = "coarse"
        nodes = _build_coarse_nodes(cfg, manual=manual)
    else:
        granularity = "fine"
        nodes = _build_fine_nodes(cfg, manual=manual)

    if drop_explicit_edge is not None:
        drop_src, drop_dst = drop_explicit_edge
        nodes = tuple(
            GdnDagNode(
                n.task_idx,
                n.task_id,
                n.stage,
                n.core_type,
                n.accesses,
                tuple(e for e in n.explicit_deps if not (n.task_id == drop_dst and e == drop_src)),
                n.internal_ub_peak_bytes,
                n.approx_flops,
                n.description,
            )
            for n in nodes
        )

    host_launch_count = len(nodes) if variant == "standalone" else 1
    sync_mode = (
        "multi_program"
        if variant == "standalone"
        else ("auto" if variant in ("normal_auto_coarse", "normal_auto_tiled") else "manual")
    )

    task_nodes = tuple(n.to_task_node(scope_mode) for n in nodes)
    hazards = tuple(compute_required_hazards(task_nodes))
    verification = verify_dag_synchronization(variant, task_nodes)

    node_by_id = {n.task_id: n for n in nodes}
    classified: list[GdnEdgeSummary] = []
    seen_writes: set[tuple[str, str, tuple[int, ...], tuple[int, ...]]] = set()
    spill_bytes = 0
    for h_edge in hazards:
        prod = node_by_id[h_edge.producer_id]
        prod_acc = next(
            (
                a
                for a in prod.accesses
                if a.direction in ("OutputExisting", "InOut")
                and a.region.tensor_name == h_edge.tensor_name
            ),
            None,
        )
        sb = prod_acc.region.span_bytes if prod_acc is not None else 0
        classified.append(
            GdnEdgeSummary(
                src_task=h_edge.producer_id,
                dst_task=h_edge.consumer_id,
                dep_kind=h_edge.kind,
                buffer=h_edge.tensor_name,
                spill_bytes=sb,
                crosses_task_boundary=True,
                causes_gm_spill=True,
            )
        )
        if prod_acc is not None:
            wkey = (
                h_edge.producer_id,
                h_edge.tensor_name,
                prod_acc.region.offsets,
                prod_acc.region.view_shape,
            )
            if wkey not in seen_writes:
                seen_writes.add(wkey)
                spill_bytes += sb

    fp_checks: dict[str, Any] = {}
    for rt_name in ("tensormap_and_ringbuffer", "percounter", "host_build_graph"):
        fp = ForwardProgressSpec(
            runtime_name=rt_name,
            task_count_in_scope=len(nodes),
            ring_task_window=8192,
            hbg_graph_task_limit=4096,
            percounter_cnt_notify_used=len(nodes) + 1,
            percounter_cnt_notify_limit=1024,
            uses_retained_temp_bump_host_out=False,
            writes_full_output_tiles=True,
        )
        ok, issues = fp.evaluate()
        fp_checks[rt_name] = {"passed": ok, "issues": list(issues)}

    temp_gm = sum(b.nbytes for b in buffers if b.role == "temp_activation")
    persistent_gm = sum(b.nbytes for b in buffers if b.persistent_across_steps)

    return GdnTaskDag(
        variant=variant,
        granularity=granularity,
        host_launch_count=host_launch_count,
        sync_mode=sync_mode,
        config=cfg,
        buffers=buffers,
        nodes=nodes,
        hazards=hazards,
        classified_edges=tuple(classified),
        verification=verification,
        forward_progress=fp_checks,
        total_temp_gm_bytes=temp_gm,
        total_persistent_bytes=persistent_gm,
        total_gm_spill_bytes=spill_bytes,
    )


def analyze_all_gdn_dags(cfg: Qwen38GdnConfig = QWEN3_8_27B_GDN_CONFIG) -> dict[str, Any]:
    """Build and verify Task DAGs for all 5 MK2 variants."""
    return {variant: build_gdn_decode_dag(variant, cfg).to_dict() for variant in MK2_VARIANT_NAMES}


@dataclass(frozen=True)
class GdnDecodePreparedInputs:
    """Identical frozen weights, T=1 activation, and nonzero initial state for A/B/C/D."""

    cfg: Qwen38GdnConfig
    x_t: torch.Tensor  # [1, 5120] bf16
    weights: GdnLayerWeights
    w_qkv_t: torch.Tensor  # [5120, 10240] bf16
    w_z_t: torch.Tensor  # [5120, 6144] bf16
    w_a_t: torch.Tensor  # [5120, 48] bf16
    w_b_t: torch.Tensor  # [5120, 48] bf16
    conv_w_4x: torch.Tensor  # [4, 10240] bf16
    a_log_2d: torch.Tensor  # [1, 48] bf16
    dt_bias_2d: torch.Tensor  # [1, 48] bf16
    norm_w_2d: torch.Tensor  # [1, 128] bf16
    w_out_t: torch.Tensor  # [6144, 5120] bf16
    init_conv_state: torch.Tensor  # [3, 10240] fp32
    init_rec_state: torch.Tensor  # [6144, 128] fp32
    init_rec_state_3d: torch.Tensor  # [48, 128, 128] fp32


def prepare_gdn_decode_inputs(
    cfg: Qwen38GdnConfig = QWEN3_8_27B_GDN_CONFIG,
    *,
    seed: int = 20261202,
) -> GdnDecodePreparedInputs:
    """Create deterministic T=1 activation, synthetic weights, and nonzero initial state."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    weights = make_synthetic_gdn_weights(cfg, seed=seed, dtype=torch.bfloat16)
    x_t = (torch.randn((1, cfg.hidden_size), generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16)
    conv_state = torch.randn(
        (cfg.conv_state_rows, cfg.qkv_width), generator=gen, dtype=torch.float32
    ) * 0.1
    rec_state_3d = torch.randn(
        (cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
        generator=gen,
        dtype=torch.float32,
    ) * 0.05

    return GdnDecodePreparedInputs(
        cfg=cfg,
        x_t=x_t.contiguous(),
        weights=weights,
        w_qkv_t=weights.in_proj_qkv.t().contiguous(),
        w_z_t=weights.in_proj_z.t().contiguous(),
        w_a_t=weights.in_proj_a.t().contiguous(),
        w_b_t=weights.in_proj_b.t().contiguous(),
        conv_w_4x=weights.conv1d_weight.reshape(cfg.qkv_width, cfg.linear_conv_kernel_dim).t().contiguous(),
        a_log_2d=weights.a_log.reshape(1, cfg.linear_num_value_heads).contiguous(),
        dt_bias_2d=weights.dt_bias.reshape(1, cfg.linear_num_value_heads).contiguous(),
        norm_w_2d=weights.norm_weight.reshape(1, cfg.linear_value_head_dim).contiguous(),
        w_out_t=weights.out_proj.t().contiguous(),
        init_conv_state=conv_state.contiguous(),
        init_rec_state=rec_state_3d.reshape(
            cfg.linear_num_value_heads * cfg.linear_key_head_dim,
            cfg.linear_value_head_dim,
        ).contiguous(),
        init_rec_state_3d=rec_state_3d.contiguous(),
    )


def compute_gdn_decode_golden_steps(
    prepared: GdnDecodePreparedInputs,
    *,
    num_steps: int = 1,
    compute_dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run independent `ail.models.qwen3_8_gdn.golden.gdn_block_decode_step` for `num_steps`."""
    if num_steps <= 0:
        raise ValueError(f"num_steps must be > 0, got {num_steps}")
    spec = GdnStateSpec.from_config(prepared.cfg)
    state = GdnRequestState(
        spec=spec,
        conv_state=prepared.init_conv_state.clone(),
        recurrent_state=prepared.init_rec_state_3d.clone(),
        slot_id=0,
        seq_pos=0,
    )
    out = torch.empty((1, prepared.cfg.hidden_size), dtype=torch.bfloat16)
    for _ in range(num_steps):
        out, state = gdn_block_decode_step(
            prepared.x_t,
            prepared.weights,
            prepared.cfg,
            state,
            compute_dtype=compute_dtype,
        )
    return out, state.conv_state, state.recurrent_state


def evaluate_gdn_outputs(
    *,
    out_actual: torch.Tensor,
    conv_actual: torch.Tensor,
    rec_actual_2d: torch.Tensor,
    out_golden: torch.Tensor,
    conv_golden: torch.Tensor,
    rec_golden_3d: torch.Tensor,
) -> dict[str, Any]:
    """Compare device `(out_t, conv_state, recurrent_state)` against independent golden."""
    rec_actual_3d = rec_actual_2d.reshape(rec_golden_3d.shape)

    tensors = {
        "out_t": (out_actual, out_golden, DECODE_OUT_MAX_REL_L2, DECODE_OUT_MIN_COS_SIM),
        "conv_state": (conv_actual, conv_golden, DECODE_STATE_MAX_REL_L2, DECODE_STATE_MIN_COS_SIM),
        "recurrent_state": (
            rec_actual_3d,
            rec_golden_3d,
            DECODE_STATE_MAX_REL_L2,
            DECODE_STATE_MIN_COS_SIM,
        ),
    }
    metrics: dict[str, Any] = {}
    all_passed = True
    for name, (act, gold, max_l2, min_cos) in tensors.items():
        act_f = act.detach().cpu().to(torch.float64)
        nan_inf_count = int((~torch.isfinite(act_f)).sum().item())
        m = compute_numeric_metrics(act_f, gold)
        tensor_ok = (
            nan_inf_count == 0
            and m["rel_l2_err"] <= max_l2
            and m["cosine_sim"] >= min_cos
        )
        all_passed = all_passed and tensor_ok
        metrics[name] = {
            "passed": tensor_ok,
            "nan_inf_count": nan_inf_count,
            "max_abs_err": m["max_abs_err"],
            "rel_l2_err": m["rel_l2_err"],
            "cosine_sim": m["cosine_sim"],
            "tol_rel_l2": max_l2,
            "min_cos_sim": min_cos,
        }
    return {"passed": all_passed, "tensors": metrics}


__all__ = [
    "DECODE_OUT_MAX_REL_L2",
    "DECODE_OUT_MIN_COS_SIM",
    "DECODE_STATE_MAX_REL_L2",
    "DECODE_STATE_MIN_COS_SIM",
    "DTYPE_BYTES",
    "GDN_CONV_TILE_C",
    "GDN_OUT_PROJ_TILE_N",
    "GDN_PROJ_TILE_N",
    "GDN_QKNORM_HEADS_PER_TASK",
    "GDN_RMSNORM_HEADS_PER_TASK",
    "GdnBufferSpec",
    "GdnDagNode",
    "GdnDecodePreparedInputs",
    "GdnEdgeSummary",
    "GdnTaskDag",
    "MK2_VARIANT_NAMES",
    "analyze_all_gdn_dags",
    "build_gdn_decode_buffers",
    "build_gdn_decode_dag",
    "compute_gdn_decode_golden_steps",
    "evaluate_gdn_outputs",
    "prepare_gdn_decode_inputs",
]
