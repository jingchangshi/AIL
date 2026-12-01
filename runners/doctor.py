"""Environment, anti-shadowing, authorized NPU, and P0-DT doctor checks."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tomllib
from typing import Literal

from runners.config import RuntimeConfig, load_runtime_config

type CheckStatus = Literal["PASS", "FAIL", "WARN", "BLOCKED", "NOT_RUN"]


@dataclass(frozen=True)
class CheckResult:
    """Single structured diagnostic check outcome."""

    name: str
    status: CheckStatus
    detail: str
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class NpuDeviceInfo:
    """Parsed physical NPU row from `npu-smi info`."""

    npu_id: int
    name: str
    health: str
    raw_line: str


@dataclass(frozen=True)
class DtEvaluation:
    """Result of evaluating Ascend950DT availability from NPU inventory."""

    dt_count: int
    pr_count: int
    outcome: Literal["AVAILABLE", "NOT_RUN"]
    availability: Literal["READY", "BLOCKED"]
    reason: str


def is_shadowed_by_cann(module_file: str | None, ascend_home_path: str | None) -> bool:
    """Return True if a Python module path resolves inside CANN site-packages."""
    if not module_file:
        return False
    resolved_mod = Path(module_file).resolve()
    if ascend_home_path:
        cann_site = (Path(ascend_home_path) / "python" / "site-packages").resolve()
        if resolved_mod == cann_site or cann_site in resolved_mod.parents:
            return True
    norm = str(resolved_mod).replace("\\", "/")
    return "cann-" in norm and "/python/site-packages/" in norm


def parse_npu_inventory(npu_smi_output: str) -> list[NpuDeviceInfo]:
    """Parse physical NPU rows from `npu-smi info` table output."""
    devices: list[NpuDeviceInfo] = []
    row_re = re.compile(
        r"^\|\s*(\d+)\s*(?:\|\s*)?(Ascend\S+)\s*\|\s*([^|]+?)\s*\|"
    )
    for line in npu_smi_output.splitlines():
        match = row_re.match(line.strip())
        if match:
            devices.append(
                NpuDeviceInfo(
                    npu_id=int(match.group(1)),
                    name=match.group(2).strip(),
                    health=match.group(3).strip(),
                    raw_line=line.rstrip(),
                )
            )
    return devices


def evaluate_dt_availability(devices: list[NpuDeviceInfo]) -> DtEvaluation:
    """Evaluate P0-DT availability without substituting PR for DT."""
    dt_count = sum(1 for dev in devices if "950DT" in dev.name.upper())
    pr_count = sum(1 for dev in devices if "950PR" in dev.name.upper())
    if dt_count > 0:
        return DtEvaluation(
            dt_count=dt_count,
            pr_count=pr_count,
            outcome="AVAILABLE",
            availability="READY",
            reason=f"Detected {dt_count} Ascend950DT device(s).",
        )
    return DtEvaluation(
        dt_count=0,
        pr_count=pr_count,
        outcome="NOT_RUN",
        availability="BLOCKED",
        reason=(
            f"Host has {pr_count} Ascend950PR and 0 Ascend950DT devices; "
            "no Ascend950DT target available. Ascend950PR is never substituted for Ascend950DT."
        ),
    )


def _run_cmd(cmd: list[str], *, env: dict[str, str] | None = None) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=15,
            env=env,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, str(exc)
    combined = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode, combined.strip()


def _check_python_isolation(cfg: RuntimeConfig) -> CheckResult:
    issues: list[str] = []
    if sys.version_info < (3, 12):
        issues.append(f"Python >= 3.12 required, found {sys.version.split()[0]}")
    no_usersite = os.environ.get("PYTHONNOUSERSITE")
    if cfg.require_no_usersite and no_usersite != "1":
        issues.append(f"PYTHONNOUSERSITE={no_usersite!r} (expected '1')")
    user_site_hits = [p for p in sys.path if "/.local/lib/python" in p.replace("\\", "/")]
    if user_site_hits:
        issues.append(f"User site-packages leaked into sys.path: {user_site_hits}")
    try:
        import pytest  # noqa: F401
    except ImportError:
        issues.append("pytest is not importable in current environment")

    status: CheckStatus = "FAIL" if issues else "PASS"
    detail = "; ".join(issues) if issues else (
        f"Python {sys.version.split()[0]}, PYTHONNOUSERSITE={no_usersite}, isolated sys.path"
    )
    return CheckResult(
        name="python_isolation",
        status=status,
        detail=detail,
        metadata={
            "python_version": sys.version.split()[0],
            "executable": sys.executable,
            "pythonnousersite": no_usersite,
        },
    )


def _find_ptoas_exe(ptoas_root: Path | None) -> Path | None:
    if ptoas_root is not None:
        for candidate in ("ptoas", "ptoas.sh", "bin/ptoas"):
            path = ptoas_root / candidate
            if path.is_file():
                return path
        return None
    found = shutil.which("ptoas")
    return Path(found) if found else None


def _parse_ptoas_version(version_text: str) -> tuple[int, int] | None:
    match = re.search(r"v?(\d+)\.(\d+)", version_text)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def _read_cgroup_memory_limit_gib() -> float | None:
    for path in (
        Path("/sys/fs/cgroup/memory.max"),
        Path(f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/memory.max"),
    ):
        if path.is_file():
            raw = path.read_text(encoding="utf-8").strip()
            if raw.isdigit():
                return round(int(raw) / (1024**3), 2)
    return None


def _check_cann_toolchain(cfg: RuntimeConfig, *, strict_npu: bool = False) -> CheckResult:
    ascend_home = os.environ.get("ASCEND_HOME_PATH")
    issues: list[str] = []
    warnings: list[str] = []
    meta: dict[str, object] = {}

    if cfg.cann_setup is not None and not Path(cfg.cann_setup).is_file():
        msg = f"AIL_CANN_SETUP file does not exist: {cfg.cann_setup}"
        if strict_npu:
            issues.append(msg)
        else:
            warnings.append(msg)

    if not ascend_home:
        msg = "ASCEND_HOME_PATH is not set (CANN set_env.sh not sourced)"
        if strict_npu:
            issues.append(msg)
        else:
            warnings.append(msg)
    else:
        ascend_path = Path(ascend_home)
        meta["ascend_home_path"] = str(ascend_path)
        ccec = ascend_path / "bin" / "ccec"
        hcc = ascend_path / "tools" / "hcc" / "bin" / "aarch64-target-linux-gnu-g++"
        hccl_hdr = ascend_path / "include" / "hccl" / "hccl_channel.h"
        if not os.access(ccec, os.X_OK):
            issues.append(f"Missing executable {ccec}")
        if not os.access(hcc, os.X_OK):
            issues.append(f"Missing executable {hcc}")
        if not hccl_hdr.is_file() or "HcclChannelAcquireWithConfig" not in hccl_hdr.read_text(
            encoding="utf-8", errors="ignore"
        ):
            issues.append(f"Missing HcclChannelAcquireWithConfig in {hccl_hdr}")

    cmake_path = shutil.which("cmake") or cfg.cmake_bin
    rc, cmake_out = _run_cmd([cmake_path, "--version"])
    if rc == 0:
        meta["cmake_version"] = cmake_out.splitlines()[0]
    else:
        msg = f"cmake check failed ({cmake_path}): {cmake_out}"
        if strict_npu:
            issues.append(msg)
        else:
            warnings.append(msg)

    ptoas_exe = _find_ptoas_exe(cfg.ptoas_root)
    if ptoas_exe is None:
        msg = (
            f"PTOAS executable not found under PTOAS_ROOT={cfg.ptoas_root}"
            if cfg.ptoas_root is not None
            else "PTOAS executable not found (set PTOAS_ROOT)"
        )
        if strict_npu:
            issues.append(msg)
        else:
            warnings.append(msg)
    else:
        rc, ptoas_out = _run_cmd([str(ptoas_exe), "--version"])
        meta["ptoas_exe"] = str(ptoas_exe)
        meta["ptoas_version_output"] = ptoas_out
        parsed = _parse_ptoas_version(ptoas_out)
        if rc != 0 or parsed is None:
            issues.append(f"Failed to query PTOAS version from {ptoas_exe}: {ptoas_out}")
        elif parsed < (0, 79):
            issues.append(f"PTOAS version {parsed[0]}.{parsed[1]} < 0.79 ({ptoas_exe})")

    mem_gib = _read_cgroup_memory_limit_gib()
    if mem_gib is not None:
        meta["cgroup_memory_max_gib"] = mem_gib

    if issues or (strict_npu and warnings):
        status: CheckStatus = "FAIL"
        detail = "; ".join(issues + warnings)
    elif warnings:
        status = "WARN"
        detail = "; ".join(warnings)
    else:
        status = "PASS"
        detail = "CANN A5 toolchain, cmake, and PTOAS >= v0.79 verified"
    return CheckResult(name="cann_toolchain", status=status, detail=detail, metadata=meta)


def _check_hw_native_stack(cfg: RuntimeConfig, *, strict_npu: bool) -> CheckResult:
    ascend_home = os.environ.get("ASCEND_HOME_PATH")
    issues: list[str] = []
    warnings: list[str] = []
    meta: dict[str, object] = {}

    for mod_name in ("pypto", "simpler", "ptoas"):
        try:
            mod = importlib.import_module(mod_name)
            mod_file = getattr(mod, "__file__", None)
            if mod_file is None:
                mod_path = getattr(mod, "__path__", None)
                if mod_path:
                    mod_file = next(iter(mod_path), None)
            meta[f"{mod_name}_file"] = mod_file
            if is_shadowed_by_cann(mod_file, ascend_home):
                issues.append(
                    f"{mod_name} is shadowed by CANN site-packages ({mod_file}); "
                    "re-prepend venv purelib to PYTHONPATH after sourcing set_env.sh"
                )
        except OSError as exc:
            issues.append(f"{mod_name} load failed (OSError): {exc}")
        except ImportError as exc:
            msg = f"{mod_name} import failed: {exc}"
            if strict_npu:
                issues.append(msg)
            else:
                warnings.append(msg)

    if cfg.deps_dir is not None and cfg.upstream_lock_path.is_file():
        with cfg.upstream_lock_path.open("rb") as handle:
            lock_data = tomllib.load(handle)
        components = lock_data.get("components", {})
        if isinstance(components, dict):
            repo_map = {
                "pypto": cfg.deps_dir / "pypto",
                "simpler": cfg.deps_dir / "pypto" / "runtime",
                "pto_isa": cfg.deps_dir / "pypto" / "runtime" / "build" / "pto-isa",
                "pypto_lib": cfg.deps_dir / "pypto-lib",
            }
            observed_shas: dict[str, str] = {}
            for key, repo_path in repo_map.items():
                comp = components.get(key)
                if isinstance(comp, dict) and repo_path.exists():
                    rc, head = _run_cmd(["git", "-C", str(repo_path), "rev-parse", "HEAD"])
                    if rc == 0:
                        observed_shas[key] = head
                        expected = comp.get("commit")
                        if isinstance(expected, str) and expected != head:
                            issues.append(
                                f"{key} commit mismatch: expected {expected}, found {head}"
                            )
            meta["repo_commits"] = observed_shas

    if issues:
        status: CheckStatus = "FAIL"
        detail = "; ".join(issues + warnings)
    elif warnings:
        status = "WARN"
        detail = "; ".join(warnings)
    else:
        status = "PASS"
        detail = "hw-native-sys pypto, simpler & ptoas resolved without CANN shadowing"
    return CheckResult(name="hw_native_stack", status=status, detail=detail, metadata=meta)


def _check_npu_and_dt(
    cfg: RuntimeConfig,
    *,
    strict_npu: bool,
    npu_smi_output: str | None = None,
) -> tuple[CheckResult, DtEvaluation, str]:
    clean_env = dict(os.environ)
    clean_env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
    if npu_smi_output is None:
        rc, smi_out = _run_cmd(["npu-smi", "info"], env=clean_env)
    else:
        rc, smi_out = 0, npu_smi_output

    if rc != 0:
        dt_eval = DtEvaluation(
            dt_count=0,
            pr_count=0,
            outcome="NOT_RUN",
            availability="BLOCKED",
            reason=f"npu-smi info failed (exit {rc}): {smi_out}",
        )
        status: CheckStatus = "FAIL" if strict_npu else "WARN"
        return (
            CheckResult(
                name="npu_and_dt",
                status=status,
                detail=dt_eval.reason,
                metadata={"exit_code": rc},
            ),
            dt_eval,
            smi_out,
        )

    devices = parse_npu_inventory(smi_out)
    dt_eval = evaluate_dt_availability(devices)
    issues: list[str] = []
    warnings: list[str] = []

    visible_raw = cfg.visible_devices
    if cfg.logical_device_id < 0:
        issues.append(f"logical_device_id must be >= 0, got {cfg.logical_device_id}")

    if not visible_raw:
        msg = "ASCEND_RT_VISIBLE_DEVICES is not set"
        if strict_npu:
            issues.append(msg)
        else:
            warnings.append(msg)
    else:
        requested_ids = [item.strip() for item in visible_raw.split(",") if item.strip()]
        if not requested_ids:
            issues.append(
                f"ASCEND_RT_VISIBLE_DEVICES={visible_raw!r} parsed to zero device tokens"
            )
        else:
            if cfg.logical_device_id >= len(requested_ids):
                issues.append(
                    f"logical_device_id={cfg.logical_device_id} out of range for "
                    f"ASCEND_RT_VISIBLE_DEVICES={visible_raw!r} "
                    f"(visible_count={len(requested_ids)})"
                )
            by_id = {str(dev.npu_id): dev for dev in devices}
            for req_id in requested_ids:
                dev = by_id.get(req_id)
                if dev is None:
                    issues.append(f"Visible device ID {req_id} not found in npu-smi info")
                elif dev.health.upper() != "OK":
                    issues.append(
                        f"Visible device ID {req_id} health is {dev.health!r} (expected OK)"
                    )

    unhealthy_others = [
        f"card {d.npu_id} ({d.health})" for d in devices if d.health.upper() != "OK"
    ]
    if unhealthy_others:
        warnings.append("Non-healthy host cards observed: " + ", ".join(unhealthy_others))

    if issues:
        status = "FAIL"
        detail = "; ".join(issues + warnings)
    elif warnings and not strict_npu:
        status = "WARN"
        detail = "; ".join(warnings)
    else:
        status = "PASS"
        base_detail = f"Visible device(s) healthy; PR={dt_eval.pr_count}, DT={dt_eval.dt_count}"
        detail = base_detail + (f"; {'; '.join(warnings)}" if warnings else "")

    return (
        CheckResult(
            name="npu_and_dt",
            status=status,
            detail=detail,
            metadata={
                "visible_devices": visible_raw,
                "pr_count": dt_eval.pr_count,
                "dt_count": dt_eval.dt_count,
                "p0_dt_outcome": dt_eval.outcome,
                "p0_dt_availability": dt_eval.availability,
                "devices": [asdict(d) for d in devices],
            },
        ),
        dt_eval,
        smi_out,
    )


def _write_dt_log(
    evidence_r0: Path,
    *,
    dt_eval: DtEvaluation,
    smi_out: str,
) -> Path:
    evidence_r0.mkdir(parents=True, exist_ok=True)
    rc_dev, dev_nodes = _run_cmd(["sh", "-c", "ls -la /dev/davinci* 2>&1 || true"])
    lines = [
        f"Generated UTC: {datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}",
        "Case ID: P0-DT",
        "Class: probe",
        "Target: Ascend950DT",
        f"Outcome: {dt_eval.outcome} / {dt_eval.availability}",
        f"DT Device Count: {dt_eval.dt_count}",
        f"PR Device Count: {dt_eval.pr_count}",
        f"Reason: {dt_eval.reason}",
        "",
        "=== npu-smi info ===",
        smi_out,
        "",
        f"=== /dev/davinci* (exit={rc_dev}) ===",
        dev_nodes,
        "",
    ]
    dt_log = evidence_r0 / "dt_check.log"
    dt_log.write_text("\n".join(lines), encoding="utf-8")
    return dt_log


def _write_doctor_evidence(
    evidence_dir: Path,
    *,
    report: dict[str, object],
    dt_eval: DtEvaluation,
    smi_out: str,
) -> tuple[Path, Path, Path]:
    r0_dir = evidence_dir / "r0"
    r0_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    dt_log = _write_dt_log(r0_dir, dt_eval=dt_eval, smi_out=smi_out)
    timestamped = r0_dir / f"doctor_{ts}.json"
    latest = r0_dir / "doctor_latest.json"
    payload = json.dumps(report, indent=2) + "\n"
    timestamped.write_text(payload, encoding="utf-8")
    latest.write_text(payload, encoding="utf-8")
    return timestamped, latest, dt_log


def run_doctor(
    argv: list[str] | None = None,
    *,
    npu_smi_output: str | None = None,
) -> int:
    parser = argparse.ArgumentParser(prog="ail-doctor", description="AIL P0 environment doctor")
    parser.add_argument("--config", default=None, help="Override config TOML path")
    parser.add_argument("--evidence-dir", default=None, help="Override AIL_EVIDENCE_DIR")
    parser.add_argument(
        "--strict-npu",
        action="store_true",
        help="Fail if hw-native-sys stack or visible NPU device is missing",
    )
    parser.add_argument("--dt-only", action="store_true", help="Run only the P0-DT check")
    parser.add_argument("--json", action="store_true", help="Emit JSON output to stdout")
    args = parser.parse_args(argv)

    cfg = load_runtime_config(args.config)
    strict_npu = bool(args.strict_npu or os.environ.get("AIL_STRICT_NPU", "").strip() == "1")
    evidence_dir = Path(args.evidence_dir) if args.evidence_dir else cfg.evidence_dir

    results: list[CheckResult] = []
    if not args.dt_only:
        results.append(_check_python_isolation(cfg))
        results.append(_check_cann_toolchain(cfg, strict_npu=strict_npu))
        results.append(_check_hw_native_stack(cfg, strict_npu=strict_npu))

    npu_check, dt_eval, smi_out = _check_npu_and_dt(
        cfg,
        strict_npu=strict_npu,
        npu_smi_output=npu_smi_output,
    )
    results.append(npu_check)

    overall_fail = any(r.status == "FAIL" for r in results)
    report: dict[str, object] = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": cfg.to_sanitized_dict(),
        "p0_dt": asdict(dt_eval),
        "checks": [asdict(r) for r in results],
        "overall_status": "FAIL" if overall_fail else "PASS",
    }

    if evidence_dir is not None:
        ts_path, latest_path, dt_log_path = _write_doctor_evidence(
            evidence_dir,
            report=report,
            dt_eval=dt_eval,
            smi_out=smi_out,
        )
        report["evidence_files"] = {
            "doctor_timestamped": str(ts_path),
            "doctor_latest": str(latest_path),
            "dt_check_log": str(dt_log_path),
        }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for res in results:
            print(f"[{res.status}] {res.name}: {res.detail}")
        print(f"[P0-DT] {dt_eval.outcome} ({dt_eval.availability}): {dt_eval.reason}")
        if evidence_dir is not None:
            print(f"[EVIDENCE] Wrote {evidence_dir / 'r0' / 'doctor_latest.json'}")

    return 1 if overall_fail else 0


def main(argv: list[str] | None = None) -> int:
    return run_doctor(argv)


if __name__ == "__main__":
    raise SystemExit(main())
