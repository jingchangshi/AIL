"""Opt-in `[STRACE]` stderr capture and invocation span parser for PyPTOBackend."""

from __future__ import annotations

from dataclasses import dataclass
import io
import os
from pathlib import Path
import re
import sys

_STRACE_RE = re.compile(
    r"\[STRACE\]\s+v=(?P<v>\d+)\s+pid=(?P<pid>\d+)\s+tid=(?P<tid>\d+)\s+"
    r"inv=(?P<inv>\d+)\s+hid=(?P<hid>[0-9a-fA-F]+)\s+depth=(?P<depth>\d+)\s+"
    r"name=(?P<name>\S+)\s+ts=(?P<ts>\d+)\s+dur=(?P<dur>\d+)(?P<attrs>[^\r\n]*?)"
    r"(?=\[mono_ns=\d+\]\[T0x[0-9a-fA-F]+\]\[[A-Z]+\]|\[STRACE\]|\r?$)",
    re.MULTILINE,
)

_PERCENT_ESCAPE_RE = re.compile(r"%([0-9A-Fa-f]{2})")
_KV_INT_RE = re.compile(r"\b(?P<key>tasks|task_count|num_tasks|kernels|kernel_count|num_kernels)=(?P<val>\d+)\b")
_NON_INVOCATION_PREFIXES = ("node.", "network1.", "network2.", "network3.", "ext.", "core.")


def _decode_field(text: str) -> str:
    return _PERCENT_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), text)


@dataclass(frozen=True)
class StraceSpan:
    """Single parsed `[STRACE]` timing span."""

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

    @property
    def dur_ms(self) -> float:
        return self.dur / 1_000_000.0


@dataclass(frozen=True)
class StraceInvocation:
    """Decomposed timing metrics for one `(pid, inv)` `chip.run` dispatch invocation."""

    pid: int
    inv: int
    hid: str
    host_wall_us: float
    bind_us: float | None
    stage_inputs_us: float | None
    prepare_execution_us: float | None
    runner_run_us: float | None
    device_wall_us: float | None
    orch_us: float | None
    sched_us: float | None
    effective_us: float | None
    device_init_teardown_us: float | None
    aicore_wall_us: float | None
    validate_us: float | None
    task_count: int | None
    kernel_count: int | None
    spans_present: tuple[str, ...]

    @property
    def dispatch_overhead_us(self) -> float | None:
        if self.device_wall_us is None:
            return None
        return max(0.0, self.host_wall_us - self.device_wall_us)

    @property
    def sync_wait_us(self) -> float | None:
        if self.runner_run_us is None or self.device_wall_us is None:
            return None
        return max(0.0, self.runner_run_us - self.device_wall_us)


@dataclass(frozen=True)
class StraceAggregate:
    """Additive `[STRACE]` totals across one or more `PyPTOBackend.run()` calls."""

    invocation_count: int = 0
    host_wall_us: float = 0.0
    device_wall_us: float = 0.0
    device_wall_count: int = 0
    aicore_wall_us: float = 0.0
    aicore_wall_count: int = 0
    effective_us: float = 0.0
    effective_count: int = 0
    bind_us: float = 0.0
    stage_inputs_us: float = 0.0
    prepare_execution_us: float = 0.0
    runner_run_us: float = 0.0
    orch_us: float = 0.0
    orch_count: int = 0
    sched_us: float = 0.0
    sched_count: int = 0
    device_init_teardown_us: float = 0.0
    validate_us: float = 0.0
    dispatch_overhead_us: float = 0.0
    sync_wait_us: float = 0.0
    task_count: int = 0
    task_count_samples: int = 0
    kernel_count: int = 0
    kernel_count_samples: int = 0

    def add_invocation(self, inv: StraceInvocation) -> StraceAggregate:
        has_dev = inv.device_wall_us is not None
        dev_us = inv.device_wall_us if inv.device_wall_us is not None else 0.0
        has_core = inv.aicore_wall_us is not None
        core_us = inv.aicore_wall_us if inv.aicore_wall_us is not None else 0.0
        has_eff = inv.effective_us is not None
        eff_us = inv.effective_us if inv.effective_us is not None else 0.0
        has_orch = inv.orch_us is not None
        orch_us = inv.orch_us if inv.orch_us is not None else 0.0
        has_sched = inv.sched_us is not None
        sched_us = inv.sched_us if inv.sched_us is not None else 0.0
        init_td_us = (
            inv.device_init_teardown_us if inv.device_init_teardown_us is not None else 0.0
        )
        disp_ov_us = inv.dispatch_overhead_us if inv.dispatch_overhead_us is not None else 0.0
        sync_us = inv.sync_wait_us if inv.sync_wait_us is not None else 0.0
        has_tasks = inv.task_count is not None
        tasks_v = inv.task_count if inv.task_count is not None else 0
        has_kernels = inv.kernel_count is not None
        kernels_v = inv.kernel_count if inv.kernel_count is not None else 0

        return StraceAggregate(
            invocation_count=self.invocation_count + 1,
            host_wall_us=self.host_wall_us + inv.host_wall_us,
            device_wall_us=self.device_wall_us + dev_us,
            device_wall_count=self.device_wall_count + (1 if has_dev else 0),
            aicore_wall_us=self.aicore_wall_us + core_us,
            aicore_wall_count=self.aicore_wall_count + (1 if has_core else 0),
            effective_us=self.effective_us + eff_us,
            effective_count=self.effective_count + (1 if has_eff else 0),
            bind_us=self.bind_us + (inv.bind_us or 0.0),
            stage_inputs_us=self.stage_inputs_us + (inv.stage_inputs_us or 0.0),
            prepare_execution_us=self.prepare_execution_us + (inv.prepare_execution_us or 0.0),
            runner_run_us=self.runner_run_us + (inv.runner_run_us or 0.0),
            orch_us=self.orch_us + orch_us,
            orch_count=self.orch_count + (1 if has_orch else 0),
            sched_us=self.sched_us + sched_us,
            sched_count=self.sched_count + (1 if has_sched else 0),
            device_init_teardown_us=self.device_init_teardown_us + init_td_us,
            validate_us=self.validate_us + (inv.validate_us or 0.0),
            dispatch_overhead_us=self.dispatch_overhead_us + disp_ov_us,
            sync_wait_us=self.sync_wait_us + sync_us,
            task_count=self.task_count + tasks_v,
            task_count_samples=self.task_count_samples + (1 if has_tasks else 0),
            kernel_count=self.kernel_count + kernels_v,
            kernel_count_samples=self.kernel_count_samples + (1 if has_kernels else 0),
        )

    def diff(self, baseline: StraceAggregate) -> StraceAggregate:
        return StraceAggregate(
            invocation_count=self.invocation_count - baseline.invocation_count,
            host_wall_us=self.host_wall_us - baseline.host_wall_us,
            device_wall_us=self.device_wall_us - baseline.device_wall_us,
            device_wall_count=self.device_wall_count - baseline.device_wall_count,
            aicore_wall_us=self.aicore_wall_us - baseline.aicore_wall_us,
            aicore_wall_count=self.aicore_wall_count - baseline.aicore_wall_count,
            effective_us=self.effective_us - baseline.effective_us,
            effective_count=self.effective_count - baseline.effective_count,
            bind_us=self.bind_us - baseline.bind_us,
            stage_inputs_us=self.stage_inputs_us - baseline.stage_inputs_us,
            prepare_execution_us=self.prepare_execution_us - baseline.prepare_execution_us,
            runner_run_us=self.runner_run_us - baseline.runner_run_us,
            orch_us=self.orch_us - baseline.orch_us,
            orch_count=self.orch_count - baseline.orch_count,
            sched_us=self.sched_us - baseline.sched_us,
            sched_count=self.sched_count - baseline.sched_count,
            device_init_teardown_us=self.device_init_teardown_us - baseline.device_init_teardown_us,
            validate_us=self.validate_us - baseline.validate_us,
            dispatch_overhead_us=self.dispatch_overhead_us - baseline.dispatch_overhead_us,
            sync_wait_us=self.sync_wait_us - baseline.sync_wait_us,
            task_count=self.task_count - baseline.task_count,
            task_count_samples=self.task_count_samples - baseline.task_count_samples,
            kernel_count=self.kernel_count - baseline.kernel_count,
            kernel_count_samples=self.kernel_count_samples - baseline.kernel_count_samples,
        )


def parse_strace_spans(log_text: str, *, include_non_invocation: bool = True) -> list[StraceSpan]:
    """Parse `[STRACE]` lines from captured runtime output."""
    if not log_text or "[STRACE]" not in log_text:
        return []
    normalized = log_text.replace("[STRACE]", "\n[STRACE]").splitlines()
    spans: list[StraceSpan] = []
    for line in normalized:
        for match in _STRACE_RE.finditer(line):
            name = _decode_field(match.group("name"))
            if not include_non_invocation and name.startswith(_NON_INVOCATION_PREFIXES):
                continue
            spans.append(
                StraceSpan(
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


def _extract_counts(spans: list[StraceSpan]) -> tuple[int | None, int | None]:
    attr_tasks: int | None = None
    attr_kernels: int | None = None
    node_spans = 0
    core_spans = 0
    for s in spans:
        if s.name.startswith(("node.", "network1.", "network2.", "network3.")):
            node_spans += 1
        elif s.name.startswith("core."):
            core_spans += 1
        if s.attrs:
            for m in _KV_INT_RE.finditer(s.attrs):
                key = m.group("key")
                val = int(m.group("val"))
                if key in ("tasks", "task_count", "num_tasks"):
                    attr_tasks = val if attr_tasks is None else max(attr_tasks, val)
                elif key in ("kernels", "kernel_count", "num_kernels"):
                    attr_kernels = val if attr_kernels is None else max(attr_kernels, val)
    task_count = attr_tasks if attr_tasks is not None else (node_spans if node_spans > 0 else None)
    kernel_count = (
        attr_kernels if attr_kernels is not None else (core_spans if core_spans > 0 else None)
    )
    return task_count, kernel_count


def _build_invocation_from_spans(
    pid: int,
    inv: int,
    inv_spans: list[StraceSpan],
    non_inv_spans: list[StraceSpan],
    *,
    allow_all_non_inv: bool = False,
) -> StraceInvocation | None:
    by_name: dict[str, StraceSpan] = {}
    for s in inv_spans:
        prev = by_name.get(s.name)
        if prev is None or s.ts < prev.ts:
            by_name[s.name] = s

    root = by_name.get("chip.run")
    if root is None:
        return None

    bind_s = by_name.get("chip.run.bind")
    stage_s = by_name.get("chip.run.stage_inputs")
    prep_s = by_name.get("chip.run.prepare_execution")
    runner_s = by_name.get("chip.run.runner_run")
    dev_s = by_name.get("chip.run.runner_run.device_wall")
    orch_s = by_name.get("chip.run.runner_run.device_wall.orch")
    sched_s = by_name.get("chip.run.runner_run.device_wall.sched")
    aicore_s = by_name.get("chip.run.runner_run.aicore_wall")
    val_s = by_name.get("chip.run.validate")

    eff_spans = [s for s in (orch_s, sched_s) if s is not None]
    effective_us: float | None = None
    if eff_spans:
        effective_us = (
            max(s.ts + s.dur for s in eff_spans) - min(s.ts for s in eff_spans)
        ) / 1000.0

    device_init_teardown_us: float | None = None
    if dev_s is not None:
        if effective_us is not None:
            device_init_teardown_us = max(0.0, dev_s.dur_us - effective_us)
        elif aicore_s is not None:
            device_init_teardown_us = max(0.0, dev_s.dur_us - aicore_s.dur_us)

    slice_spans = list(inv_spans)
    if allow_all_non_inv and non_inv_spans:
        slice_spans.extend(non_inv_spans)
    else:
        slice_spans.extend(
            s for s in non_inv_spans if s.pid == pid and s.inv == inv and inv != 0
        )
    task_count, kernel_count = _extract_counts(slice_spans)

    return StraceInvocation(
        pid=pid,
        inv=inv,
        hid=root.hid,
        host_wall_us=root.dur_us,
        bind_us=bind_s.dur_us if bind_s is not None else None,
        stage_inputs_us=stage_s.dur_us if stage_s is not None else None,
        prepare_execution_us=prep_s.dur_us if prep_s is not None else None,
        runner_run_us=runner_s.dur_us if runner_s is not None else None,
        device_wall_us=dev_s.dur_us if dev_s is not None else None,
        orch_us=orch_s.dur_us if orch_s is not None else None,
        sched_us=sched_s.dur_us if sched_s is not None else None,
        effective_us=effective_us,
        device_init_teardown_us=device_init_teardown_us,
        aicore_wall_us=aicore_s.dur_us if aicore_s is not None else None,
        validate_us=val_s.dur_us if val_s is not None else None,
        task_count=task_count,
        kernel_count=kernel_count,
        spans_present=tuple(sorted(by_name.keys())),
    )


def parse_strace_invocations(log_text: str) -> list[StraceInvocation]:
    """Group parsed `[STRACE]` spans into ordered `(pid, inv)` dispatch invocations."""
    all_spans = parse_strace_spans(log_text, include_non_invocation=True)
    if not all_spans:
        return []

    grouped: dict[tuple[int, int], list[StraceSpan]] = {}
    non_inv_spans: list[StraceSpan] = []
    for span in all_spans:
        if span.name.startswith(_NON_INVOCATION_PREFIXES) or (
            span.inv == 0 and span.name != "chip.run"
        ):
            non_inv_spans.append(span)
        else:
            grouped.setdefault((span.pid, span.inv), []).append(span)

    invocations: list[StraceInvocation] = []
    sorted_groups = sorted(grouped.items())
    allow_all = len(sorted_groups) == 1
    for (pid, inv), inv_spans in sorted_groups:
        built = _build_invocation_from_spans(
            pid,
            inv,
            inv_spans,
            non_inv_spans,
            allow_all_non_inv=allow_all,
        )
        if built is not None:
            invocations.append(built)
    return invocations


def _flush_c_stderr() -> None:
    try:
        sys.stderr.flush()
    except OSError:
        pass
    try:
        import ctypes

        libc = ctypes.CDLL(None)
        fflush = getattr(libc, "fflush", None)
        if fflush is not None:
            fflush(None)
    except OSError:
        pass


class StraceSession:
    """Manages fd 2 stderr capture and `pypto.runtime.configure_log('timing')`."""

    def __init__(self, log_path: Path) -> None:
        self._log_path = log_path
        self._saved_fd: int | None = None
        self._sink: io.TextIOWrapper | None = None
        self._read_handle: io.BufferedReader | None = None
        self._read_offset = 0
        self._prior_log_level: int | str | None = None
        self._active = False
        self._text_buffer = ""
        self._pending_by_inv: dict[tuple[int, int], list[StraceSpan]] = {}
        self._pending_non_inv: list[StraceSpan] = []

    @property
    def log_path(self) -> Path:
        return self._log_path

    @property
    def is_active(self) -> bool:
        return self._active

    def start(self) -> Path:
        if self._active:
            return self._log_path
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            from pypto.runtime import configure_log, log_level

            self._prior_log_level = log_level()
            configure_log("timing")
        except Exception:
            self._prior_log_level = None

        _flush_c_stderr()
        saved_fd = os.dup(2)
        try:
            sink = self._log_path.open("w", encoding="utf-8", buffering=1)
            os.dup2(sink.fileno(), 2)
            reader = self._log_path.open("rb")
        except Exception:
            os.close(saved_fd)
            raise

        self._saved_fd = saved_fd
        self._sink = sink
        self._read_handle = reader
        self._read_offset = 0
        self._text_buffer = ""
        self._pending_by_inv.clear()
        self._pending_non_inv.clear()
        self._active = True
        return self._log_path

    def consume_delta(self) -> str:
        if not self._active or self._read_handle is None:
            return ""
        _flush_c_stderr()
        if self._sink is not None:
            try:
                self._sink.flush()
            except OSError:
                pass
        self._read_handle.seek(self._read_offset)
        raw = self._read_handle.read()
        self._read_offset += len(raw)
        if not raw:
            return ""
        return raw.decode("utf-8", errors="replace")

    def consume_invocations(self, *, flush_eof: bool = False) -> list[StraceInvocation]:
        """Incrementally parse completed `(pid, inv)` invocations across partial writes."""
        chunk = self.consume_delta()
        if chunk:
            self._text_buffer += chunk
        if not self._text_buffer and not self._pending_by_inv:
            return []

        if flush_eof:
            ready_text = self._text_buffer
            self._text_buffer = ""
        else:
            head, sep, tail = self._text_buffer.rpartition("\n")
            if not sep:
                ready_text = ""
            else:
                ready_text = head + sep
                self._text_buffer = tail

        if ready_text:
            for span in parse_strace_spans(ready_text, include_non_invocation=True):
                if span.name.startswith(_NON_INVOCATION_PREFIXES) or (
                    span.inv == 0 and span.name != "chip.run"
                ):
                    if _KV_INT_RE.search(span.attrs):
                        self._pending_non_inv.append(span)
                else:
                    self._pending_by_inv.setdefault((span.pid, span.inv), []).append(span)

        completed: list[StraceInvocation] = []
        ready_keys: list[tuple[int, int]] = []
        for key, spans in sorted(self._pending_by_inv.items()):
            if any(s.name == "chip.run" for s in spans):
                ready_keys.append(key)

        allow_all = len(ready_keys) == 1 and len(self._pending_by_inv) == 1
        for key in ready_keys:
            inv_spans = self._pending_by_inv.pop(key)
            built = _build_invocation_from_spans(
                key[0],
                key[1],
                inv_spans,
                self._pending_non_inv,
                allow_all_non_inv=allow_all,
            )
            if built is not None:
                completed.append(built)
        if ready_keys and self._pending_non_inv:
            self._pending_non_inv.clear()
        return completed

    def stop(self) -> Path:
        if not self._active:
            return self._log_path
        try:
            _flush_c_stderr()
            if self._sink is not None:
                try:
                    self._sink.flush()
                    os.fsync(self._sink.fileno())
                except OSError:
                    pass
            if self._saved_fd is not None:
                os.dup2(self._saved_fd, 2)
        finally:
            if self._read_handle is not None:
                try:
                    self._read_handle.close()
                except OSError:
                    pass
                self._read_handle = None
            if self._sink is not None:
                try:
                    self._sink.close()
                except OSError:
                    pass
                self._sink = None
            if self._saved_fd is not None:
                try:
                    os.close(self._saved_fd)
                except OSError:
                    pass
                self._saved_fd = None
            if self._prior_log_level is not None:
                try:
                    from pypto.runtime import configure_log

                    configure_log(self._prior_log_level)
                except Exception:
                    pass
                self._prior_log_level = None
            self._active = False
        return self._log_path


__all__ = [
    "StraceAggregate",
    "StraceInvocation",
    "StraceSession",
    "StraceSpan",
    "parse_strace_invocations",
    "parse_strace_spans",
]
