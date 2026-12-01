"""[STRACE] parser, dispersion statistics, and resident execution timing harness."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import re
import statistics
import time
from typing import Any, Iterator, Sequence

from ail.contracts.backend import ProfileTrace
from experiments.megakernel.mk0_inspect import require_npu_authorized
from experiments.megakernel.programs import CompiledVariant
from experiments.megakernel.spec import DEFAULT_SPEC, MK1Inputs, MK1ProblemSpec

_FALLBACK_STRACE_RE = re.compile(
    r"\[STRACE\]\s+v=(?P<v>\d+)\s+pid=(?P<pid>\d+)\s+tid=(?P<tid>\d+)\s+"
    r"inv=(?P<inv>\d+)\s+hid=(?P<hid>[0-9a-fA-F]+)\s+depth=(?P<depth>\d+)\s+"
    r"name=(?P<name>\S+)\s+ts=(?P<ts>\d+)\s+dur=(?P<dur>\d+)(?P<attrs>[^\r\n]*?)"
    r"(?=\[mono_ns=\d+\]\[T0x[0-9a-fA-F]+\]\[[A-Z]+\]|\[STRACE\]|\r?$)",
    re.MULTILINE,
)

_NON_INVOCATION_PREFIXES = ("node.", "network1.", "network2.", "network3.", "ext.")


@dataclass(frozen=True)
class ParsedSpan:
    """Single parsed `[STRACE]` span."""

    pid: int
    tid: int
    inv: int
    hid: str
    depth: int
    name: str
    ts: int
    dur: int
    attrs: str

    @property
    def dur_us(self) -> float:
        return self.dur / 1000.0


@dataclass(frozen=True)
class StraceInvocationMetrics:
    """Extracted timing spans for one `(pid, inv)` dispatch invocation."""

    pid: int
    inv: int
    hid: str
    host_wall_us: float
    device_wall_us: float | None
    aicore_wall_us: float | None
    effective_us: float | None
    bind_us: float | None
    stage_inputs_us: float | None
    prepare_execution_us: float | None
    spans_present: tuple[str, ...]


@dataclass(frozen=True)
class DistributionStats:
    """Summary distribution statistics over repeated measurements."""

    count: int
    median: float
    iqr: float
    p95: float
    mean: float
    stdev: float
    min: float
    max: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class StraceRoundSeries:
    """Per-round steady-state timing extracted from `[STRACE]` markers."""

    warmup: int
    rounds: int
    launches_per_round: int
    total_dispatch_invocations: int
    host_wall_us: tuple[float, ...]
    device_wall_us: tuple[float, ...] | None
    aicore_wall_us: tuple[float, ...] | None
    effective_us: tuple[float, ...] | None

    def stats_dict(self) -> dict[str, Any]:
        return {
            "warmup": self.warmup,
            "rounds": self.rounds,
            "launches_per_round": self.launches_per_round,
            "host_wall_us": compute_distribution(self.host_wall_us).to_dict(),
            "device_wall_us": (
                compute_distribution(self.device_wall_us).to_dict()
                if self.device_wall_us is not None
                else "NOT_RUN"
            ),
            "aicore_wall_us": (
                compute_distribution(self.aicore_wall_us).to_dict()
                if self.aicore_wall_us is not None
                else "NOT_RUN"
            ),
            "effective_us": (
                compute_distribution(self.effective_us).to_dict()
                if self.effective_us is not None
                else "NOT_RUN"
            ),
        }


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        raise ValueError("Cannot compute percentile of empty sequence")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def compute_distribution(values: Sequence[float]) -> DistributionStats:
    """Compute median, IQR, p95, mean, stdev, min, max for a numeric series."""
    if not values:
        raise ValueError("Cannot compute distribution stats for empty sequence")
    ordered = sorted(float(v) for v in values)
    q1 = _percentile(ordered, 25.0)
    q3 = _percentile(ordered, 75.0)
    return DistributionStats(
        count=len(ordered),
        median=statistics.median(ordered),
        iqr=q3 - q1,
        p95=_percentile(ordered, 95.0),
        mean=statistics.fmean(ordered),
        stdev=statistics.stdev(ordered) if len(ordered) >= 2 else 0.0,
        min=ordered[0],
        max=ordered[-1],
    )


def parse_strace_spans(log_text: str) -> list[ParsedSpan]:
    """Parse `[STRACE]` lines via `simpler_setup.tools.strace_timing` or regex fallback."""
    normalized_lines = log_text.replace("[STRACE]", "\n[STRACE]").splitlines()
    try:
        from simpler_setup.tools import strace_timing as _st

        raw_spans = _st.parse_spans(normalized_lines)
        span_filter = getattr(_st, "invocation_spans", None) or getattr(_st, "legacy_spans", None)
        if span_filter is not None:
            raw_spans = span_filter(raw_spans)
        return [
            ParsedSpan(
                pid=int(s.pid),
                tid=int(s.tid),
                inv=int(s.inv),
                hid=str(s.hid),
                depth=int(s.depth),
                name=str(s.name),
                ts=int(s.ts),
                dur=int(s.dur),
                attrs=str(s.attrs),
            )
            for s in raw_spans
            if not str(s.name).startswith(_NON_INVOCATION_PREFIXES)
        ]
    except ImportError:
        spans: list[ParsedSpan] = []
        for line in normalized_lines:
            for match in _FALLBACK_STRACE_RE.finditer(line):
                name = match.group("name")
                if name.startswith(_NON_INVOCATION_PREFIXES):
                    continue
                spans.append(
                    ParsedSpan(
                        pid=int(match.group("pid")),
                        tid=int(match.group("tid")),
                        inv=int(match.group("inv")),
                        hid=match.group("hid").lower(),
                        depth=int(match.group("depth")),
                        name=name,
                        ts=int(match.group("ts")),
                        dur=int(match.group("dur")),
                        attrs=match.group("attrs").strip(),
                    )
                )
        return spans


def parse_strace_invocations(log_text: str) -> list[StraceInvocationMetrics]:
    """Group parsed `[STRACE]` spans into dispatch invocations ordered by `(pid, inv)`."""
    spans = parse_strace_spans(log_text)
    grouped: dict[tuple[int, int], list[ParsedSpan]] = {}
    for s in spans:
        grouped.setdefault((s.pid, s.inv), []).append(s)

    invocations: list[StraceInvocationMetrics] = []
    for (pid, inv), inv_spans in sorted(grouped.items()):
        by_name: dict[str, ParsedSpan] = {}
        for s in inv_spans:
            prev = by_name.get(s.name)
            if prev is None or s.ts < prev.ts:
                by_name[s.name] = s

        root = by_name.get("chip.run")
        if root is None:
            # Skip non-dispatch groups such as chip.prewarm.build
            continue

        dev_span = by_name.get("chip.run.runner_run.device_wall")
        aicore_span = by_name.get("chip.run.runner_run.aicore_wall")
        orch_span = by_name.get("chip.run.runner_run.device_wall.orch")
        sched_span = by_name.get("chip.run.runner_run.device_wall.sched")
        eff_spans = [s for s in (orch_span, sched_span) if s is not None]
        effective_us = (
            (max(s.ts + s.dur for s in eff_spans) - min(s.ts for s in eff_spans)) / 1000.0
            if eff_spans
            else None
        )

        bind_span = by_name.get("chip.run.bind")
        stage_span = by_name.get("chip.run.stage_inputs")
        prep_span = by_name.get("chip.run.prepare_execution")

        invocations.append(
            StraceInvocationMetrics(
                pid=pid,
                inv=inv,
                hid=root.hid,
                host_wall_us=root.dur_us,
                device_wall_us=dev_span.dur_us if dev_span is not None else None,
                aicore_wall_us=aicore_span.dur_us if aicore_span is not None else None,
                effective_us=effective_us,
                bind_us=bind_span.dur_us if bind_span is not None else None,
                stage_inputs_us=stage_span.dur_us if stage_span is not None else None,
                prepare_execution_us=prep_span.dur_us if prep_span is not None else None,
                spans_present=tuple(sorted(by_name.keys())),
            )
        )
    return invocations


def parse_strace_rounds(
    log_text: str,
    *,
    warmup: int,
    rounds: int,
    launches_per_round: int = 1,
) -> StraceRoundSeries:
    """Align `(warmup + rounds) * launches_per_round` invocations and sum per round."""
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")
    if rounds <= 0:
        raise ValueError(f"rounds must be > 0, got {rounds}")
    if launches_per_round <= 0:
        raise ValueError(f"launches_per_round must be > 0, got {launches_per_round}")

    invocations = parse_strace_invocations(log_text)
    expected = (warmup + rounds) * launches_per_round
    if len(invocations) != expected:
        raise RuntimeError(
            f"Incomplete or unexpected [STRACE] dispatch count: expected {expected} "
            f"(warmup={warmup}, rounds={rounds}, launches_per_round={launches_per_round}), "
            f"found {len(invocations)}"
        )

    measured = invocations[warmup * launches_per_round :]
    host_rounds: list[float] = []
    dev_rounds: list[float] = []
    aicore_rounds: list[float] = []
    eff_rounds: list[float] = []

    has_device = all(inv.device_wall_us is not None for inv in measured)
    has_aicore = all(inv.aicore_wall_us is not None for inv in measured)
    has_eff = all(inv.effective_us is not None for inv in measured)

    for r in range(rounds):
        chunk = measured[r * launches_per_round : (r + 1) * launches_per_round]
        host_rounds.append(sum(inv.host_wall_us for inv in chunk))
        if has_device:
            dev_rounds.append(sum(inv.device_wall_us or 0.0 for inv in chunk))
        if has_aicore:
            aicore_rounds.append(sum(inv.aicore_wall_us or 0.0 for inv in chunk))
        if has_eff:
            eff_rounds.append(sum(inv.effective_us or 0.0 for inv in chunk))

    return StraceRoundSeries(
        warmup=warmup,
        rounds=rounds,
        launches_per_round=launches_per_round,
        total_dispatch_invocations=len(invocations),
        host_wall_us=tuple(host_rounds),
        device_wall_us=tuple(dev_rounds) if has_device else None,
        aicore_wall_us=tuple(aicore_rounds) if has_aicore else None,
        effective_us=tuple(eff_rounds) if has_eff else None,
    )


def build_profile_trace(
    *,
    compile_time_ms: float,
    init_time_ms: float,
    transfer_time_ms: float,
    round_series: StraceRoundSeries,
    task_count: int,
    raw_trace_path: str | None = None,
) -> ProfileTrace:
    """Populate `ail.contracts.backend.ProfileTrace` from separated phase measurements."""
    if round_series.device_wall_us is not None:
        steady_us = compute_distribution(round_series.device_wall_us).median
    else:
        steady_us = compute_distribution(round_series.host_wall_us).median
    return ProfileTrace(
        compile_time_ms=compile_time_ms,
        init_time_ms=init_time_ms,
        transfer_time_ms=transfer_time_ms,
        steady_state_ms=steady_us / 1000.0,
        task_count=task_count,
        raw_trace_path=raw_trace_path,
    )


@contextmanager
def _capture_fd_stderr(log_path: Path) -> Iterator[None]:
    """Redirect C++/Python fd 2 into `log_path` so `[STRACE]` markers are captured."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    saved_fd = os.dup(2)
    restored = False
    try:
        with log_path.open("w", encoding="utf-8") as sink:
            os.dup2(sink.fileno(), 2)
            try:
                yield
            finally:
                try:
                    os.fsync(sink.fileno())
                except OSError:
                    pass
                os.dup2(saved_fd, 2)
                restored = True
    finally:
        if not restored:
            os.dup2(saved_fd, 2)
        os.close(saved_fd)


@dataclass(frozen=True)
class ResidentBenchmarkResult:
    """Complete separated timing and resident execution summary for one variant/runtime."""

    variant: str
    runtime_name: str
    compile_time_ms: float
    init_time_ms: float
    h2d_ms: float
    d2h_ms: float
    steady_state_host_wall_ms: float
    steady_state_device_wall_ms: float | None
    steady_state_aicore_wall_ms: float | None
    aicpu_dlopen_count: int
    host_dlopen_count: int
    steady_state_copy_bytes_h2d: int
    steady_state_copy_bytes_d2h: int
    output_tensor: Any
    profile: ProfileTrace
    strace_summary: dict[str, Any]


def benchmark_resident_variant(
    compiled: CompiledVariant,
    inputs: MK1Inputs,
    *,
    spec: MK1ProblemSpec = DEFAULT_SPEC,
    warmup: int = 5,
    rounds: int = 20,
    device_id: int = 0,
    strace_log_path: Path,
) -> ResidentBenchmarkResult:
    """Run resident `ChipWorker` + `DeviceTensor` timing for a compiled P0-MK1 variant."""
    require_npu_authorized()
    import torch
    from pypto.backend import BackendType
    from pypto.runtime import ChipWorker, ExecutionMode, RunConfig, configure_log, log_level

    rc = RunConfig(
        backend_type=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        device_id=device_id,
    )

    prior_level = log_level()
    configure_log("timing")
    try:
        with _capture_fd_stderr(strace_log_path):
            t_init0 = time.perf_counter()
            with ChipWorker(rc, runtime=compiled.runtime_name) as worker:
                handles = {key: worker.register(prog) for key, prog in compiled.programs.items()}
                init_time_ms = (time.perf_counter() - t_init0) * 1000.0

                t_h2d0 = time.perf_counter()
                dt_a = worker.alloc_tensor((spec.m, spec.k), torch.bfloat16, init=inputs.a)
                dt_b = worker.alloc_tensor((spec.k, spec.n), torch.bfloat16, init=inputs.b)
                dt_c = worker.alloc_tensor((spec.m, spec.n), torch.bfloat16, init=inputs.c)
                dt_z = worker.alloc_tensor(
                    (spec.m, spec.n),
                    torch.float32,
                    init=torch.zeros((spec.m, spec.n), dtype=torch.float32),
                )
                dt_s = worker.alloc_tensor(
                    (spec.m, spec.n),
                    torch.float32,
                    init=torch.zeros((spec.m, spec.n), dtype=torch.float32),
                )
                dt_d = worker.alloc_tensor(
                    (spec.m, spec.n),
                    torch.bfloat16,
                    init=torch.zeros((spec.m, spec.n), dtype=torch.bfloat16),
                )
                h2d_ms = (time.perf_counter() - t_h2d0) * 1000.0

                total_iters = warmup + rounds
                for _ in range(total_iters):
                    if compiled.variant == "standalone":
                        handles["gemm"](dt_a, dt_b, dt_z, config=rc)
                        handles["silu"](dt_z, dt_s, config=rc)
                        handles["mul"](dt_s, dt_c, dt_d, config=rc)
                    else:
                        handles["main"](dt_a, dt_b, dt_c, dt_z, dt_s, dt_d, config=rc)

                t_d2h0 = time.perf_counter()
                host_d = torch.empty((spec.m, spec.n), dtype=torch.bfloat16)
                worker.copy_from(host_d.data_ptr(), dt_d.data_ptr, dt_d.nbytes)
                d2h_ms = (time.perf_counter() - t_d2h0) * 1000.0

                impl = getattr(worker, "_impl", None)
                aicpu_dlopen = int(getattr(impl, "aicpu_dlopen_count", 0) or 0)
                host_dlopen = int(getattr(impl, "host_dlopen_count", 0) or 0)

                for dt in (dt_d, dt_s, dt_z, dt_c, dt_b, dt_a):
                    worker.free_tensor(dt)
    finally:
        configure_log(prior_level)

    log_text = strace_log_path.read_text(encoding="utf-8", errors="replace")
    series = parse_strace_rounds(
        log_text,
        warmup=warmup,
        rounds=rounds,
        launches_per_round=compiled.launch_count,
    )
    profile = build_profile_trace(
        compile_time_ms=compiled.compile_time_ms,
        init_time_ms=init_time_ms,
        transfer_time_ms=h2d_ms + d2h_ms,
        round_series=series,
        task_count=compiled.task_count,
        raw_trace_path=str(strace_log_path),
    )

    stats_summary = series.stats_dict()
    host_med_ms = float(stats_summary["host_wall_us"]["median"]) / 1000.0
    dev_med_ms = (
        float(stats_summary["device_wall_us"]["median"]) / 1000.0
        if series.device_wall_us is not None
        else None
    )
    aicore_med_ms = (
        float(stats_summary["aicore_wall_us"]["median"]) / 1000.0
        if series.aicore_wall_us is not None
        else None
    )

    return ResidentBenchmarkResult(
        variant=compiled.variant,
        runtime_name=compiled.runtime_name,
        compile_time_ms=compiled.compile_time_ms,
        init_time_ms=init_time_ms,
        h2d_ms=h2d_ms,
        d2h_ms=d2h_ms,
        steady_state_host_wall_ms=host_med_ms,
        steady_state_device_wall_ms=dev_med_ms,
        steady_state_aicore_wall_ms=aicore_med_ms,
        aicpu_dlopen_count=aicpu_dlopen,
        host_dlopen_count=host_dlopen,
        steady_state_copy_bytes_h2d=0,
        steady_state_copy_bytes_d2h=0,
        output_tensor=host_d,
        profile=profile,
        strace_summary=stats_summary,
    )


__all__ = [
    "DistributionStats",
    "ParsedSpan",
    "ResidentBenchmarkResult",
    "StraceInvocationMetrics",
    "StraceRoundSeries",
    "benchmark_resident_variant",
    "build_profile_trace",
    "compute_distribution",
    "parse_strace_invocations",
    "parse_strace_rounds",
    "parse_strace_spans",
]
