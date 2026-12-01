"""Dependency analysis, Tensor Region overlap, and DAG verification for P0-MK1.

Models the exact Simpler / PyPTO dependency rules verified from:
- runtime/src/a5/runtime/tensormap_and_ringbuffer/runtime/{tensormap.h,dep_compute.h}
- runtime/src/common/host_build_graph/host/tensormap.h
- pypto docs/en/dev/passes/46-derive_call_directions.md
- pypto-lib docs/debug-and-tune/dependency-and-scheduling.md

This module has zero PyPTO/NPU runtime dependencies and runs purely on CPU.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Literal

from experiments.megakernel.spec import DEFAULT_SPEC, MK1ProblemSpec

OverlapResult = Literal["NO_OVERLAP", "COVERED", "OTHER"]
ArgDirectionKind = Literal["Input", "OutputExisting", "InOut", "NoDep"]
ScopeModeKind = Literal["AUTO", "MANUAL"]
HazardKind = Literal["RAW", "WAR", "WAW"]
DagVariantName = Literal[
    "standalone",
    "normal_auto_coarse",
    "normal_auto_tiled",
    "manual_coarse",
    "manual_fine",
]


@dataclass(frozen=True)
class TensorRegion:
    """Row-major tensor view matching Simpler `ChipTensor::view(shapes, offsets)`."""

    tensor_name: str
    full_shape: tuple[int, ...]
    offsets: tuple[int, ...]
    view_shape: tuple[int, ...]
    strides: tuple[int, ...]
    dtype_bytes: int
    version: int = 0
    is_whole_tensor_handle: bool = False

    def __post_init__(self) -> None:
        nd = len(self.full_shape)
        if len(self.offsets) != nd or len(self.view_shape) != nd or len(self.strides) != nd:
            raise ValueError("full_shape, offsets, view_shape, and strides must have equal rank")
        if any(o < 0 or s <= 0 or o + s > f for o, s, f in zip(self.offsets, self.view_shape, self.full_shape)):
            raise ValueError(
                f"View offsets={self.offsets} shape={self.view_shape} exceed full_shape={self.full_shape}"
            )
        if self.dtype_bytes <= 0:
            raise ValueError(f"dtype_bytes must be > 0, got {self.dtype_bytes}")

    @classmethod
    def row_major_view(
        cls,
        tensor_name: str,
        full_shape: tuple[int, ...],
        offsets: tuple[int, ...],
        view_shape: tuple[int, ...],
        *,
        dtype_bytes: int,
        version: int = 0,
        is_whole_tensor_handle: bool = False,
    ) -> TensorRegion:
        strides: list[int] = [1] * len(full_shape)
        running = 1
        for idx in range(len(full_shape) - 1, -1, -1):
            strides[idx] = running
            running *= full_shape[idx]
        return cls(
            tensor_name=tensor_name,
            full_shape=full_shape,
            offsets=offsets,
            view_shape=view_shape,
            strides=tuple(strides),
            dtype_bytes=dtype_bytes,
            version=version,
            is_whole_tensor_handle=is_whole_tensor_handle,
        )

    @property
    def start_byte(self) -> int:
        return sum(o * st for o, st in zip(self.offsets, self.strides)) * self.dtype_bytes

    @property
    def span_bytes(self) -> int:
        if not self.view_shape:
            return self.dtype_bytes
        max_rel_elem = sum((s - 1) * st for s, st in zip(self.view_shape, self.strides))
        return (max_rel_elem + 1) * self.dtype_bytes

    @property
    def end_byte(self) -> int:
        return self.start_byte + self.span_bytes

    def is_l2_eligible(self) -> bool:
        if self.is_whole_tensor_handle:
            return False
        if not self.strides or self.strides[-1] != 1:
            return False
        for idx in range(len(self.strides) - 1):
            if self.strides[idx + 1] <= 0 or self.strides[idx] % self.strides[idx + 1] != 0:
                return False
        return True


def check_tensor_region_overlap(lhs: TensorRegion, rhs: TensorRegion) -> OverlapResult:
    """3-level Simpler `ChipTensorMap::check_overlap` L1/L2/L3 model.

    L1: Linear byte-range `[start_byte, end_byte)` check -> `NO_OVERLAP` if disjoint.
    L2: Hyper-rectangle per-axis interval intersection when row-major contiguous layout
        matches (`dtype_bytes`, rank, `strides`, `version`, non-whole-handle) -> `NO_OVERLAP`
        if any axis is disjoint, `COVERED` if `rhs` covers `lhs`, else `OTHER`.
    L3: Conservative `OTHER` when whole-tensor handles or mismatched layouts collide in L1.
    """
    if lhs.tensor_name != rhs.tensor_name:
        return "NO_OVERLAP"

    # Level 1: linear byte range check
    if lhs.end_byte <= rhs.start_byte or rhs.end_byte <= lhs.start_byte:
        return "NO_OVERLAP"

    # Level 3 fallback if either operand is an unsliced whole-tensor handle,
    # non-row-major, or metadata differs.
    if (
        not lhs.is_l2_eligible()
        or not rhs.is_l2_eligible()
        or lhs.dtype_bytes != rhs.dtype_bytes
        or len(lhs.full_shape) != len(rhs.full_shape)
        or lhs.strides != rhs.strides
        or lhs.version != rhs.version
    ):
        return "OTHER"

    # Level 2: hyper-rectangle per-axis segment intersection
    covered = True
    for o_a, s_a, o_b, s_b in zip(lhs.offsets, lhs.view_shape, rhs.offsets, rhs.view_shape):
        end_a = o_a + s_a
        end_b = o_b + s_b
        if end_a <= o_b or end_b <= o_a:
            return "NO_OVERLAP"
        if not (o_b <= o_a and end_a <= end_b):
            covered = False
    return "COVERED" if covered else "OTHER"


@dataclass(frozen=True)
class TensorAccess:
    """One kernel argument binding with its derived `ArgDirection`."""

    region: TensorRegion
    direction: ArgDirectionKind


@dataclass(frozen=True)
class TaskNode:
    """Single task in an orchestration task graph."""

    task_id: str
    stage: Literal["gemm", "silu", "mul"]
    tile_idx: tuple[int, int] | None
    scope_mode: ScopeModeKind
    accesses: tuple[TensorAccess, ...]
    explicit_deps: tuple[str, ...] = ()
    is_loop_carried_r_seq: bool = False

    @property
    def reads(self) -> tuple[TensorRegion, ...]:
        return tuple(
            acc.region
            for acc in self.accesses
            if acc.direction in ("Input", "InOut")
        )

    @property
    def writes(self) -> tuple[TensorRegion, ...]:
        return tuple(
            acc.region
            for acc in self.accesses
            if acc.direction in ("OutputExisting", "InOut")
        )


@dataclass(frozen=True)
class HazardEdge:
    """True data/storage hazard between two tasks in program order."""

    kind: HazardKind
    producer_id: str
    consumer_id: str
    tensor_name: str
    reason: str


@dataclass(frozen=True)
class ReductionAnalysis:
    """Documents intra-kernel K reduction vs cross-task reduction requirements."""

    mode: Literal["intra_kernel_k_acc", "cross_task_split_k"]
    k_total: int
    k_tile: int
    k_chunks: int
    cross_task_reduction_edges: int
    init_cond_required: bool
    cross_task_sync_rule: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ForwardProgressSpec:
    """Forward-progress and buffer-lifetime rules across Simpler A5 runtimes."""

    runtime_name: str
    task_count_in_scope: int
    ring_task_window: int
    hbg_graph_task_limit: int
    percounter_cnt_notify_used: int
    percounter_cnt_notify_limit: int
    uses_retained_temp_bump_host_out: bool
    writes_full_output_tiles: bool

    def evaluate(self) -> tuple[bool, tuple[str, ...]]:
        issues: list[str] = []
        if self.runtime_name == "tensormap_and_ringbuffer":
            if self.task_count_in_scope >= self.ring_task_window:
                issues.append(
                    f"TMR deadlock risk: task_count_in_scope={self.task_count_in_scope} >= "
                    f"ring_task_window={self.ring_task_window} holds FANOUT_SCOPE_BIT before scope_end()"
                )
        elif self.runtime_name == "host_build_graph":
            if self.task_count_in_scope > self.hbg_graph_task_limit:
                issues.append(
                    f"HBG bump limit exceeded: task_count={self.task_count_in_scope} > "
                    f"CHIP_DEFAULT_GRAPH_TASKS={self.hbg_graph_task_limit}"
                )
        elif self.runtime_name == "percounter":
            if self.percounter_cnt_notify_used > self.percounter_cnt_notify_limit:
                issues.append(
                    f"Percounter CntNotify quota exceeded: used={self.percounter_cnt_notify_used} > "
                    f"limit={self.percounter_cnt_notify_limit}"
                )
        if self.uses_retained_temp_bump_host_out and not self.writes_full_output_tiles:
            issues.append(
                "RetainedTempBump pure-OUT hazard: partial tile writes retain prior-round bytes "
                "because device_memset is not called on pure OUT tensors"
            )
        return (len(issues) == 0, tuple(issues))


@dataclass(frozen=True)
class DagVerificationReport:
    """Verification report for task DAG RAW/WAR/WAW completeness and parallelism."""

    variant: str
    task_count: int
    required_raw_count: int
    required_war_count: int
    required_waw_count: int
    missing_raw: tuple[HazardEdge, ...]
    missing_war: tuple[HazardEdge, ...]
    missing_waw: tuple[HazardEdge, ...]
    has_cycle: bool
    critical_path_len: int
    max_width_approximation: int
    is_valid: bool
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "variant": self.variant,
            "task_count": self.task_count,
            "required_raw_count": self.required_raw_count,
            "required_war_count": self.required_war_count,
            "required_waw_count": self.required_waw_count,
            "missing_raw": [asdict(e) for e in self.missing_raw],
            "missing_war": [asdict(e) for e in self.missing_war],
            "missing_waw": [asdict(e) for e in self.missing_waw],
            "has_cycle": self.has_cycle,
            "critical_path_len": self.critical_path_len,
            "max_width_approximation": self.max_width_approximation,
            "is_valid": self.is_valid,
            "notes": list(self.notes),
        }


def analyze_intra_kernel_reduction(spec: MK1ProblemSpec = DEFAULT_SPEC) -> ReductionAnalysis:
    """Document the intra-kernel K-reduction used by P0-MK1 GEMM tasks."""
    return ReductionAnalysis(
        mode="intra_kernel_k_acc",
        k_total=spec.k,
        k_tile=spec.k_tile,
        k_chunks=spec.num_k_tiles,
        cross_task_reduction_edges=0,
        init_cond_required=True,
        cross_task_sync_rule=(
            "K reduction stays inside a single Cube task via "
            "pl.matmul_acc(acc, a_l0, b_l0, init_cond=(k0 == 0)); "
            "if Split-K across tasks were introduced, partial writes would require "
            "InOut serialization or explicit deps fan-in before downstream SiLU."
        ),
    )


def compute_required_hazards(tasks: tuple[TaskNode, ...] | list[TaskNode]) -> list[HazardEdge]:
    """Enumerate all true RAW, WAR, and WAW hazards in sequential program order."""
    hazards: list[HazardEdge] = []
    for i, earlier in enumerate(tasks):
        for later in tasks[i + 1 :]:
            # RAW: earlier writes region, later reads overlapping region
            for w_reg in earlier.writes:
                for r_reg in later.reads:
                    ov = check_tensor_region_overlap(w_reg, r_reg)
                    if ov != "NO_OVERLAP":
                        hazards.append(
                            HazardEdge(
                                kind="RAW",
                                producer_id=earlier.task_id,
                                consumer_id=later.task_id,
                                tensor_name=w_reg.tensor_name,
                                reason=f"{earlier.task_id} writes {w_reg.view_shape}@{w_reg.offsets}, "
                                f"{later.task_id} reads ({ov})",
                            )
                        )
            # WAR: earlier reads region, later writes overlapping region
            for r_reg in earlier.reads:
                for w_reg in later.writes:
                    ov = check_tensor_region_overlap(r_reg, w_reg)
                    if ov != "NO_OVERLAP":
                        hazards.append(
                            HazardEdge(
                                kind="WAR",
                                producer_id=earlier.task_id,
                                consumer_id=later.task_id,
                                tensor_name=r_reg.tensor_name,
                                reason=f"{earlier.task_id} reads {r_reg.view_shape}@{r_reg.offsets}, "
                                f"{later.task_id} overwrites ({ov})",
                            )
                        )
            # WAW: earlier writes region, later writes overlapping region
            for w1_reg in earlier.writes:
                for w2_reg in later.writes:
                    ov = check_tensor_region_overlap(w1_reg, w2_reg)
                    if ov != "NO_OVERLAP":
                        hazards.append(
                            HazardEdge(
                                kind="WAW",
                                producer_id=earlier.task_id,
                                consumer_id=later.task_id,
                                tensor_name=w1_reg.tensor_name,
                                reason=f"{earlier.task_id} writes {w1_reg.view_shape}@{w1_reg.offsets}, "
                                f"{later.task_id} writes ({ov})",
                            )
                        )
    return hazards


def compute_effective_wait_edges(
    tasks: tuple[TaskNode, ...] | list[TaskNode],
) -> dict[str, set[str]]:
    """Simulate runtime fan-in edges: `auto(TensorMap if AUTO) U explicit(deps=)`.

    Models Simpler `dep_compute.h`:
    - Inside `MANUAL` (`pl.manual_scope()`), creator retention and TensorMap lookup/insert
      are disabled; ONLY `explicit_deps` contribute.
    - Inside `AUTO`, TensorMap tracks:
        * RAW: `Input` / `InOut` wait on prior overlapping writers (`OutputExisting` / `InOut`).
        * WAW: `InOut` waits on prior overlapping writers and updates producer; `OutputExisting`
          registers producer (and R-seq promotes loop outputs to `InOut`).
        * WAR is NOT tracked by TensorMap!
    """
    wait_map: dict[str, set[str]] = {t.task_id: set() for t in tasks}
    # TensorMap table entries: list of (producer_task_id, written_region)
    tensormap_entries: list[tuple[str, TensorRegion]] = []

    for task in tasks:
        deps: set[str] = set(task.explicit_deps)
        if task.scope_mode == "AUTO":
            for acc in task.accesses:
                if acc.direction == "NoDep":
                    continue
                if acc.direction in ("Input", "InOut"):
                    # Lookup overlapping producers in TensorMap (RAW & WAW for InOut)
                    for prod_id, prod_reg in tensormap_entries:
                        if check_tensor_region_overlap(prod_reg, acc.region) != "NO_OVERLAP":
                            deps.add(prod_id)
                if acc.direction in ("OutputExisting", "InOut"):
                    # Note: TensorMap inserts/replaces writer; does NOT check prior pure readers (no WAR).
                    if acc.direction == "InOut":
                        tensormap_entries = [
                            (pid, preg)
                            for pid, preg in tensormap_entries
                            if check_tensor_region_overlap(preg, acc.region) != "COVERED"
                        ]
                    tensormap_entries.append((task.task_id, acc.region))
        wait_map[task.task_id] = deps
    return wait_map


def _reachable_ancestors(wait_map: dict[str, set[str]]) -> tuple[dict[str, set[str]], bool]:
    """Compute transitive predecessors for each node and detect cycles."""
    children: dict[str, list[str]] = {nid: [] for nid in wait_map}
    in_degree: dict[str, int] = {nid: len(preds) for nid, preds in wait_map.items()}
    for nid, preds in wait_map.items():
        for p in preds:
            if p not in children:
                raise ValueError(f"Task {nid!r} depends on unknown task {p!r}")
            children[p].append(nid)

    q: deque[str] = deque(nid for nid, deg in in_degree.items() if deg == 0)
    topo: list[str] = []
    ancestors: dict[str, set[str]] = {nid: set() for nid in wait_map}

    while q:
        cur = q.popleft()
        topo.append(cur)
        for nxt in children[cur]:
            ancestors[nxt].add(cur)
            ancestors[nxt].update(ancestors[cur])
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                q.append(nxt)

    has_cycle = len(topo) != len(wait_map)
    return ancestors, has_cycle


def verify_dag_synchronization(
    variant: str,
    tasks: tuple[TaskNode, ...] | list[TaskNode],
) -> DagVerificationReport:
    """Verify every required RAW/WAR/WAW hazard is covered by `auto U explicit` edges."""
    hazards = compute_required_hazards(tasks)
    wait_map = compute_effective_wait_edges(tasks)
    ancestors, has_cycle = _reachable_ancestors(wait_map)

    raw_hazards = [h for h in hazards if h.kind == "RAW"]
    war_hazards = [h for h in hazards if h.kind == "WAR"]
    waw_hazards = [h for h in hazards if h.kind == "WAW"]

    missing_raw = tuple(
        h for h in raw_hazards if not has_cycle and h.producer_id not in ancestors[h.consumer_id]
    )
    missing_war = tuple(
        h for h in war_hazards if not has_cycle and h.producer_id not in ancestors[h.consumer_id]
    )
    missing_waw = tuple(
        h for h in waw_hazards if not has_cycle and h.producer_id not in ancestors[h.consumer_id]
    )

    # Compute critical path length (longest chain in DAG) and level-width approximation
    depth: dict[str, int] = {}
    if not has_cycle:
        remaining = dict.fromkeys(wait_map, 0)
        for nid, preds in wait_map.items():
            remaining[nid] = len(preds)
        children: dict[str, list[str]] = {nid: [] for nid in wait_map}
        for nid, preds in wait_map.items():
            for p in preds:
                children[p].append(nid)
        q: deque[str] = deque(nid for nid, deg in remaining.items() if deg == 0)
        for nid in q:
            depth[nid] = 1
        while q:
            cur = q.popleft()
            for nxt in children[cur]:
                depth[nxt] = max(depth.get(nxt, 1), depth[cur] + 1)
                remaining[nxt] -= 1
                if remaining[nxt] == 0:
                    q.append(nxt)

    level_counts: dict[int, int] = {}
    for d in depth.values():
        level_counts[d] = level_counts.get(d, 0) + 1

    critical_path = max(depth.values(), default=0)
    max_width = max(level_counts.values(), default=0)

    notes: list[str] = []
    if any(t.scope_mode == "MANUAL" for t in tasks):
        notes.append("pl.manual_scope() disables creator retention and TensorMap; all edges explicit.")
    if missing_war:
        notes.append(
            "TensorMap tracks RAW & WAW only, NOT WAR; buffer overwrite after read requires explicit deps=[...]."
        )

    is_valid = (
        not has_cycle
        and len(missing_raw) == 0
        and len(missing_war) == 0
        and len(missing_waw) == 0
    )

    return DagVerificationReport(
        variant=variant,
        task_count=len(tasks),
        required_raw_count=len(raw_hazards),
        required_war_count=len(war_hazards),
        required_waw_count=len(waw_hazards),
        missing_raw=missing_raw,
        missing_war=missing_war,
        missing_waw=missing_waw,
        has_cycle=has_cycle,
        critical_path_len=critical_path,
        max_width_approximation=max_width,
        is_valid=is_valid,
        notes=tuple(notes),
    )


def build_mk1_dag(
    variant: DagVariantName,
    spec: MK1ProblemSpec = DEFAULT_SPEC,
    *,
    drop_explicit_edge: tuple[str, str] | None = None,
    reuse_z_after_silu: bool = False,
    whole_tensor_auto_tiled: bool = False,
) -> tuple[TaskNode, ...]:
    """Construct the concrete task DAG for a P0-MK1 variant (or hazard fault injection)."""
    m, k, n = spec.m, spec.k, spec.n
    tm, tn = spec.tile_m, spec.tile_n

    def _maybe_drop(target_id: str, deps: tuple[str, ...]) -> tuple[str, ...]:
        if drop_explicit_edge is None:
            return deps
        src, dst = drop_explicit_edge
        if dst == target_id:
            return tuple(d for d in deps if d != src)
        return deps

    if variant in ("normal_auto_coarse", "manual_coarse"):
        scope: ScopeModeKind = "MANUAL" if variant == "manual_coarse" else "AUTO"
        a_reg = TensorRegion.row_major_view("A", (m, k), (0, 0), (m, k), dtype_bytes=2)
        b_reg = TensorRegion.row_major_view("B", (k, n), (0, 0), (k, n), dtype_bytes=2)
        c_reg = TensorRegion.row_major_view("C", (m, n), (0, 0), (m, n), dtype_bytes=2)
        z_reg = TensorRegion.row_major_view("Z", (m, n), (0, 0), (m, n), dtype_bytes=4)
        s_reg = TensorRegion.row_major_view("S", (m, n), (0, 0), (m, n), dtype_bytes=4)
        d_reg = TensorRegion.row_major_view("D", (m, n), (0, 0), (m, n), dtype_bytes=2)

        silu_deps = _maybe_drop("silu_coarse", ("gemm_coarse",)) if scope == "MANUAL" else ()
        mul_deps = _maybe_drop("mul_coarse", ("silu_coarse",)) if scope == "MANUAL" else ()

        return (
            TaskNode(
                task_id="gemm_coarse",
                stage="gemm",
                tile_idx=None,
                scope_mode=scope,
                accesses=(
                    TensorAccess(a_reg, "Input"),
                    TensorAccess(b_reg, "Input"),
                    TensorAccess(z_reg, "OutputExisting"),
                ),
            ),
            TaskNode(
                task_id="silu_coarse",
                stage="silu",
                tile_idx=None,
                scope_mode=scope,
                accesses=(
                    TensorAccess(z_reg, "Input"),
                    TensorAccess(s_reg, "OutputExisting"),
                ),
                explicit_deps=silu_deps,
            ),
            TaskNode(
                task_id="mul_coarse",
                stage="mul",
                tile_idx=None,
                scope_mode=scope,
                accesses=(
                    TensorAccess(s_reg, "Input"),
                    TensorAccess(c_reg, "Input"),
                    TensorAccess(d_reg, "OutputExisting"),
                ),
                explicit_deps=mul_deps,
            ),
        )

    if variant in ("standalone", "normal_auto_tiled", "manual_fine"):
        scope = "MANUAL" if variant == "manual_fine" else "AUTO"
        tasks: list[TaskNode] = []
        for ti in range(spec.num_m_tiles):
            r0 = ti * tm
            for tj in range(spec.num_n_tiles):
                c0 = tj * tn
                whole = whole_tensor_auto_tiled
                a_reg = TensorRegion.row_major_view(
                    "A", (m, k), (r0, 0), (tm, k), dtype_bytes=2, is_whole_tensor_handle=whole
                )
                b_reg = TensorRegion.row_major_view(
                    "B", (k, n), (0, c0), (k, tn), dtype_bytes=2, is_whole_tensor_handle=whole
                )
                c_reg = TensorRegion.row_major_view(
                    "C", (m, n), (r0, c0), (tm, tn), dtype_bytes=2, is_whole_tensor_handle=whole
                )
                z_reg = TensorRegion.row_major_view(
                    "Z", (m, n), (r0, c0), (tm, tn), dtype_bytes=4, is_whole_tensor_handle=whole
                )
                s_reg = TensorRegion.row_major_view(
                    "S", (m, n), (r0, c0), (tm, tn), dtype_bytes=4, is_whole_tensor_handle=whole
                )
                d_reg = TensorRegion.row_major_view(
                    "D",
                    (m, n),
                    (r0, c0),
                    (tm, tn),
                    dtype_bytes=2,
                    is_whole_tensor_handle=whole,
                )

                gid = f"gemm_{ti}_{tj}"
                sid = f"silu_{ti}_{tj}"
                mid = f"mul_{ti}_{tj}"
                s_deps = _maybe_drop(sid, (gid,)) if scope == "MANUAL" else ()
                m_deps = _maybe_drop(mid, (sid,)) if scope == "MANUAL" else ()

                tasks.append(
                    TaskNode(
                        task_id=gid,
                        stage="gemm",
                        tile_idx=(ti, tj),
                        scope_mode=scope,
                        accesses=(
                            TensorAccess(a_reg, "Input"),
                            TensorAccess(b_reg, "Input"),
                            TensorAccess(z_reg, "OutputExisting"),
                        ),
                    )
                )
                tasks.append(
                    TaskNode(
                        task_id=sid,
                        stage="silu",
                        tile_idx=(ti, tj),
                        scope_mode=scope,
                        accesses=(
                            TensorAccess(z_reg, "Input"),
                            TensorAccess(s_reg, "OutputExisting"),
                        ),
                        explicit_deps=s_deps,
                    )
                )
                tasks.append(
                    TaskNode(
                        task_id=mid,
                        stage="mul",
                        tile_idx=(ti, tj),
                        scope_mode=scope,
                        accesses=(
                            TensorAccess(s_reg, "Input"),
                            TensorAccess(c_reg, "Input"),
                            TensorAccess(d_reg, "OutputExisting"),
                        ),
                        explicit_deps=m_deps,
                    )
                )
                if reuse_z_after_silu:
                    # Independent scratch reuse overwriting Z with InOut (tracks WAW from gemm,
                    # but TensorMap does NOT track WAR from silu unless deps=[sid] is explicit).
                    tasks.append(
                        TaskNode(
                            task_id=f"reuse_z_{ti}_{tj}",
                            stage="gemm",
                            tile_idx=(ti, tj),
                            scope_mode=scope,
                            accesses=(
                                TensorAccess(a_reg, "Input"),
                                TensorAccess(b_reg, "Input"),
                                TensorAccess(z_reg, "InOut"),
                            ),
                        )
                    )
        return tuple(tasks)

    raise ValueError(f"Unsupported DAG variant: {variant!r}")


def analyze_all_variants(spec: MK1ProblemSpec = DEFAULT_SPEC) -> dict[str, object]:
    """Run full dependency, Tensor Region, reduction, and forward-progress checks."""
    variant_reports: dict[str, object] = {}
    for variant in (
        "normal_auto_coarse",
        "normal_auto_tiled",
        "manual_coarse",
        "manual_fine",
    ):
        dag = build_mk1_dag(variant, spec)
        variant_reports[variant] = verify_dag_synchronization(variant, dag).to_dict()

    # Demonstrate TensorMap whole-tensor false serialization vs L2 disjoint tiles
    whole_dag = build_mk1_dag("normal_auto_tiled", spec, whole_tensor_auto_tiled=True)
    whole_report = verify_dag_synchronization("normal_auto_tiled_whole_tensor_l3", whole_dag)

    # Demonstrate untracked WAR under buffer reuse in AUTO scope
    war_dag = build_mk1_dag("normal_auto_tiled", spec, reuse_z_after_silu=True)
    war_report = verify_dag_synchronization("auto_tiled_buffer_reuse_war", war_dag)

    # Forward progress checks across all 3 A5 runtimes
    progress_checks: dict[str, object] = {}
    for rt_name in ("tensormap_and_ringbuffer", "percounter", "host_build_graph"):
        fp = ForwardProgressSpec(
            runtime_name=rt_name,
            task_count_in_scope=spec.num_output_tiles * 3,
            ring_task_window=8192,
            hbg_graph_task_limit=4096,
            percounter_cnt_notify_used=spec.num_output_tiles * 3 + 1,
            percounter_cnt_notify_limit=1024,
            uses_retained_temp_bump_host_out=False,
            writes_full_output_tiles=True,
        )
        ok, issues = fp.evaluate()
        progress_checks[rt_name] = {"passed": ok, "issues": list(issues)}

    return {
        "variants": variant_reports,
        "whole_tensor_l3_comparison": whole_report.to_dict(),
        "buffer_reuse_untracked_war_probe": war_report.to_dict(),
        "reduction_analysis": analyze_intra_kernel_reduction(spec).to_dict(),
        "forward_progress": progress_checks,
    }


__all__ = [
    "ArgDirectionKind",
    "DagVariantName",
    "DagVerificationReport",
    "ForwardProgressSpec",
    "HazardEdge",
    "HazardKind",
    "OverlapResult",
    "ReductionAnalysis",
    "ScopeModeKind",
    "TaskNode",
    "TensorAccess",
    "TensorRegion",
    "analyze_all_variants",
    "analyze_intra_kernel_reduction",
    "build_mk1_dag",
    "check_tensor_region_overlap",
    "compute_effective_wait_edges",
    "compute_required_hazards",
    "verify_dag_synchronization",
]
