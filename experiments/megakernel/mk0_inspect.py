"""P0-MK0 source, runtime mapping, build artifact, and DFX/device path inspector.

Inspects:
- Pinned revisions & dirty state from `upstream.lock` and `AIL_DEPS_DIR` git checkouts
- PyPTO `runtime_implementation_name(kind, "a5")` & `is_host_build_graph(kind)` mappings
- Simpler A5 onboard & dispatcher built libraries and `simpler_profiling_build_config.h` macros
- Compiled program directories (`kernel_config.py` `RUNTIME_CONFIG["runtime"]`,
  `orchestration/*.cpp` `SIMPLER_SCOPE` / `ScopeMode::MANUAL` / `set_dependencies` / `rt_submit_*`)
- Card 2 NPU runtime & DFX collection (strictly gated behind explicit NPU guard)
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import re
import shutil
import subprocess
import tomllib
from typing import Any

from runners.config import RuntimeConfig, load_runtime_config


def _clean_cpu_git_env() -> dict[str, str]:
    env = dict(os.environ)
    env["ASCEND_RT_VISIBLE_DEVICES"] = ""
    return env


def _run_git(repo_dir: Path, args: list[str]) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), *args],
            capture_output=True,
            text=True,
            timeout=10,
            env=_clean_cpu_git_env(),
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, str(exc)
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    return proc.returncode, out if out else err


def load_upstream_lock(lock_path: Path | None = None) -> dict[str, Any]:
    """Load `upstream.lock` TOML table."""
    if lock_path is None:
        lock_path = load_runtime_config().upstream_lock_path
    with lock_path.open("rb") as handle:
        data = tomllib.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected TOML root table in {lock_path}")
    return data


def inspect_git_revisions(deps_dir: Path | None, lock_data: dict[str, Any]) -> dict[str, Any]:
    """Inspect pinned revisions and dirty status for upstream dependency checkouts."""
    components = lock_data.get("components", {})
    if not isinstance(components, dict):
        components = {}

    if deps_dir is None or not deps_dir.exists():
        return {
            "deps_dir_available": False,
            "components": {
                name: {
                    "pinned_commit": comp.get("commit") if isinstance(comp, dict) else None,
                    "pinned_dirty": comp.get("dirty") if isinstance(comp, dict) else None,
                    "status": "ABSENT",
                }
                for name, comp in components.items()
            },
        }

    repo_paths = {
        "pypto": deps_dir / "pypto",
        "simpler": deps_dir / "pypto" / "runtime",
        "pto_isa": deps_dir / "pypto" / "runtime" / "build" / "pto-isa",
        "pypto_lib": deps_dir / "pypto-lib",
    }
    report: dict[str, Any] = {}
    for name, repo_dir in repo_paths.items():
        comp = components.get(name, {})
        pinned_commit = comp.get("commit") if isinstance(comp, dict) else None
        pinned_dirty = comp.get("dirty") if isinstance(comp, dict) else None
        if not repo_dir.exists():
            report[name] = {
                "pinned_commit": pinned_commit,
                "pinned_dirty": pinned_dirty,
                "status": "ABSENT",
            }
            continue
        rc_head, head = _run_git(repo_dir, ["rev-parse", "HEAD"])
        rc_stat, dirty_lines = _run_git(repo_dir, ["status", "--short", "--untracked-files=no"])
        actual_dirty = bool(dirty_lines.strip()) if rc_stat == 0 else None
        commit_match = (head == pinned_commit) if (rc_head == 0 and isinstance(pinned_commit, str)) else None
        report[name] = {
            "pinned_commit": pinned_commit,
            "actual_commit": head if rc_head == 0 else None,
            "commit_match": commit_match,
            "pinned_dirty": pinned_dirty,
            "actual_dirty": actual_dirty,
            "dirty_files": dirty_lines.splitlines() if rc_stat == 0 and dirty_lines else [],
            "status": "OK" if commit_match is not False else "MISMATCH",
        }
    return {"deps_dir_available": True, "components": report}


def query_pypto_runtime_mapping(platform: str = "a5") -> dict[str, dict[str, Any]]:
    """Query PyPTO `RuntimeKind` -> implementation name mapping for A5."""
    try:
        from pypto._target import runtime_implementation_name
        from pypto.pypto_core import passes
    except ImportError as exc:
        return {"error": {"detail": f"pypto not importable: {exc}"}}

    mapping: dict[str, dict[str, Any]] = {}
    for kind_name in (
        "TENSORMAP_AND_RINGBUFFER",
        "HOST_BUILD_GRAPH",
        "HOST_BUILD_GRAPH_EXPERIMENTAL",
    ):
        kind = getattr(passes.RuntimeKind, kind_name)
        impl_name = runtime_implementation_name(kind, platform)
        mapping[kind_name] = {
            "platform": platform,
            "implementation_name": impl_name,
            "is_host_build_graph": bool(passes.is_host_build_graph(kind)),
        }
    return mapping


def _parse_c_macros(header_text: str) -> dict[str, int]:
    macros: dict[str, int] = {}
    pattern = re.compile(r"^\s*#define\s+(SIMPLER_[A-Z0-9_]+)\s+(\d+)\s*$", re.MULTILINE)
    for match in pattern.finditer(header_text):
        macros[match.group(1)] = int(match.group(2))
    return macros


def inspect_simpler_build_artifacts(deps_dir: Path | None) -> dict[str, Any]:
    """Inspect built Simpler A5 onboard/sim artifacts and compiled DFX/STRACE macros."""
    if deps_dir is None:
        return {"available": False, "reason": "AIL_DEPS_DIR not configured"}
    runtime_root = deps_dir / "pypto" / "runtime"
    build_lib = runtime_root / "build" / "lib"
    if not runtime_root.exists():
        return {"available": False, "reason": "pypto/runtime directory absent"}

    expected_runtimes = ("tensormap_and_ringbuffer", "percounter", "host_build_graph")
    onboard_artifacts: dict[str, dict[str, Any]] = {}
    for rt_name in expected_runtimes:
        rt_dir = build_lib / "a5" / "onboard" / rt_name
        files = {}
        for fname in (
            "aicore_kernel.o",
            "libaicpu_kernel.so",
            "libhost_runtime.so",
            "ccu_event_trigger.o",
            "aicpu_cpu_topo_fallback.json",
        ):
            fpath = rt_dir / fname
            files[fname] = {
                "exists": fpath.is_file(),
                "size_bytes": fpath.stat().st_size if fpath.is_file() else 0,
            }

        cfg_h = runtime_root / "build" / "cache" / "a5" / "onboard" / rt_name / "host" / "generated" / "simpler_profiling_build_config.h"
        macros = _parse_c_macros(cfg_h.read_text(encoding="utf-8")) if cfg_h.is_file() else {}
        onboard_artifacts[rt_name] = {
            "dir_exists": rt_dir.is_dir(),
            "files": files,
            "build_config_header_exists": cfg_h.is_file(),
            "profiling_macros": macros,
        }

    prof_cfg_h = runtime_root / "src" / "common" / "task_interface" / "profiling_config.h"
    default_macros = _parse_c_macros(prof_cfg_h.read_text(encoding="utf-8")) if prof_cfg_h.is_file() else {}

    dispatcher_so = build_lib / "a5" / "dispatcher" / "libsimpler_aicpu_dispatcher.so"
    a5_sim_dir = build_lib / "a5" / "sim"
    pto_isa_json = build_lib / "pto_isa_build.json"

    return {
        "available": True,
        "dispatcher_so": {
            "exists": dispatcher_so.is_file(),
            "size_bytes": dispatcher_so.stat().st_size if dispatcher_so.is_file() else 0,
        },
        "a5_sim_built": a5_sim_dir.is_dir() and any(a5_sim_dir.iterdir()),
        "pto_isa_build_json_exists": pto_isa_json.is_file(),
        "default_profiling_macros": default_macros,
        "onboard_runtimes": onboard_artifacts,
        "runtime_capabilities": {
            "tensormap_and_ringbuffer": {
                "orchestration_site": "aicpu",
                "scheduler": "aicpu_dynamic_tensormap",
                "emits_aicore_wall": False,
                "supports_pmu": True,
                "supports_swimlane": True,
                "supports_dep_gen": True,
            },
            "percounter": {
                "orchestration_site": "host",
                "scheduler": "host_planned_aicore_calendar_cntnotify",
                "emits_aicore_wall": True,
                "supports_pmu": False,
                "supports_swimlane": True,
                "supports_dep_gen": True,
            },
            "host_build_graph": {
                "orchestration_site": "host",
                "scheduler": "aicore_dynamic_ready_queue_resident",
                "emits_aicore_wall": True,
                "supports_pmu": True,
                "supports_swimlane": True,
                "supports_dep_gen": True,
            },
        },
    }


def _extract_runtime_config_from_file(kernel_config_path: Path) -> dict[str, Any]:
    """Parse `RUNTIME_CONFIG` literal dict from generated `kernel_config.py` safely."""
    source = kernel_config_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(kernel_config_path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "RUNTIME_CONFIG":
                    val = ast.literal_eval(node.value)
                    if isinstance(val, dict):
                        return val
    return {}


def inspect_compiled_program_dir(program_dir: Path | str) -> dict[str, Any]:
    """Inspect a compiled PyPTO output directory (`kernel_config.py` + `orchestration/*.cpp`)."""
    root = Path(program_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Compiled program directory does not exist: {root}")

    kernel_config_path = root / "kernel_config.py"
    runtime_config: dict[str, Any] = {}
    if kernel_config_path.is_file():
        runtime_config = _extract_runtime_config_from_file(kernel_config_path)

    orch_files = sorted((root / "orchestration").glob("*.cpp")) if (root / "orchestration").is_dir() else []
    orch_summary: dict[str, Any] = {}
    for cpp_path in orch_files:
        text = cpp_path.read_text(encoding="utf-8", errors="replace")
        orch_summary[cpp_path.name] = {
            "has_auto_scope": "SIMPLER_SCOPE()" in text,
            "has_manual_scope": "SIMPLER_SCOPE(ScopeMode::MANUAL)" in text,
            "set_dependencies_count": text.count(".set_dependencies("),
            "rt_submit_aic_count": text.count("rt_submit_aic_task("),
            "rt_submit_aiv_count": text.count("rt_submit_aiv_task("),
            "rt_submit_mixed_count": text.count("rt_submit_task("),
            "rt_submit_dummy_count": text.count("rt_submit_dummy_task("),
            "alloc_tensors_count": text.count("alloc_tensors("),
        }

    pto_files = sorted(str(p.relative_to(root)) for p in root.glob("kernels/**/*.pto"))
    cpp_kernel_files = sorted(str(p.relative_to(root)) for p in root.glob("kernels/**/*.cpp"))

    return {
        "program_dir": str(root),
        "kernel_config_exists": kernel_config_path.is_file(),
        "runtime_config": runtime_config,
        "selected_runtime": runtime_config.get("runtime"),
        "orchestration": orch_summary,
        "pto_files": pto_files,
        "cpp_kernel_files": cpp_kernel_files,
    }


@dataclass(frozen=True)
class NpuDfxEvidence:
    """Captured NPU DFX artifact summary for a single runtime/variant run."""

    runtime_name: str
    aicpu_dlopen_count: int
    host_dlopen_count: int
    deps_json_path: str | None
    swimlane_paths: tuple[str, ...]
    pmu_csv_path: str | None
    pmu_status: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def require_npu_authorized(cfg: RuntimeConfig | None = None) -> str:
    """Fail fast unless `ASCEND_RT_VISIBLE_DEVICES` explicitly authorizes an NPU."""
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    if not visible and cfg is not None and cfg.visible_devices:
        visible = cfg.visible_devices.strip()
    if not visible:
        raise RuntimeError(
            "NPU execution refused: ASCEND_RT_VISIBLE_DEVICES is empty or unset. "
            "Use --cpu-only in CPU phase or acquire a single-owner device lease first."
        )
    return visible


def collect_npu_dfx_evidence(
    compiled: Any,
    host_args: tuple[Any, ...],
    *,
    runtime_name: str,
    dfx_output_dir: Path,
    device_id: int = 0,
    enable_pmu: int = 2,
    enable_chip_swimlane: int = 4,
) -> NpuDfxEvidence:
    """Execute one DFX-instrumented run on authorized NPU and record evidence paths."""
    require_npu_authorized()
    from pypto.backend import BackendType
    from pypto.runtime import ChipWorker, ExecutionMode, RunConfig
    from pypto.runtime._artifact_runtime import runtime_output_directory

    dfx_output_dir.mkdir(parents=True, exist_ok=True)
    # percounter does not wire pmu_aicore_* on A5
    pmu_supported = runtime_name in ("tensormap_and_ringbuffer", "host_build_graph")
    effective_pmu = enable_pmu if pmu_supported else 0

    rc = RunConfig(
        backend_type=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        device_id=device_id,
        enable_dep_gen=True,
        enable_chip_swimlane=enable_chip_swimlane,
        enable_pmu=effective_pmu,
    )

    with ChipWorker(rc, runtime=runtime_name) as worker:
        handle = worker.register(compiled)
        handle(*host_args, config=rc)
        aicpu_dlopen = int(getattr(worker, "aicpu_dlopen_count", 0) or 0)
        host_dlopen = int(getattr(worker, "host_dlopen_count", 0) or 0)

    src_dfx_dir = runtime_output_directory(compiled) / "dfx_outputs"
    if src_dfx_dir.is_dir() and src_dfx_dir.resolve() != dfx_output_dir.resolve():
        for src_file in sorted(src_dfx_dir.rglob("*")):
            if src_file.is_file():
                rel = src_file.relative_to(src_dfx_dir)
                dst_file = dfx_output_dir / rel
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dst_file)

    deps_candidates = sorted(dfx_output_dir.rglob("deps.json"))
    swimlane_candidates = sorted(
        str(p)
        for p in (
            list(dfx_output_dir.rglob("chip_swimlane_records.json"))
            + list(dfx_output_dir.rglob("merged_swimlane_*.json"))
        )
    )
    pmu_candidates = sorted(dfx_output_dir.rglob("pmu.csv"))

    if not pmu_supported:
        pmu_status = "NOT_RUN"
    elif pmu_candidates:
        pmu_status = "PASS"
    else:
        pmu_status = "MISSING"

    return NpuDfxEvidence(
        runtime_name=runtime_name,
        aicpu_dlopen_count=aicpu_dlopen,
        host_dlopen_count=host_dlopen,
        deps_json_path=str(deps_candidates[0]) if deps_candidates else None,
        swimlane_paths=tuple(swimlane_candidates),
        pmu_csv_path=str(pmu_candidates[0]) if pmu_candidates else None,
        pmu_status=pmu_status,
    )


def run_mk0_static_inspection(cfg: RuntimeConfig | None = None) -> dict[str, Any]:
    """Run complete CPU-safe P0-MK0 static inspection."""
    resolved_cfg = cfg if cfg is not None else load_runtime_config()
    lock_data = load_upstream_lock(resolved_cfg.upstream_lock_path)
    git_report = inspect_git_revisions(resolved_cfg.deps_dir, lock_data)
    runtime_mapping = query_pypto_runtime_mapping("a5")
    simpler_artifacts = inspect_simpler_build_artifacts(resolved_cfg.deps_dir)
    return {
        "config": resolved_cfg.to_sanitized_dict(),
        "upstream_lock_schema": lock_data.get("schema_version"),
        "git_revisions": git_report,
        "pypto_runtime_mapping_a5": runtime_mapping,
        "simpler_build_artifacts": simpler_artifacts,
    }


__all__ = [
    "NpuDfxEvidence",
    "collect_npu_dfx_evidence",
    "inspect_compiled_program_dir",
    "inspect_git_revisions",
    "inspect_simpler_build_artifacts",
    "load_upstream_lock",
    "query_pypto_runtime_mapping",
    "require_npu_authorized",
    "run_mk0_static_inspection",
]
