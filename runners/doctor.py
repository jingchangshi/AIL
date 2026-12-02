"""Environment, anti-shadowing, authorized NPU, and P0-DT doctor checks."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
import hashlib
import importlib
import importlib.metadata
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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _discover_pypto_lib_path(cfg: RuntimeConfig) -> Path | None:
    candidates: list[str] = []
    pythonpath_env = os.environ.get("PYTHONPATH", "")
    if pythonpath_env:
        candidates.extend(p for p in pythonpath_env.split(os.pathsep) if p)
    candidates.extend(p for p in sys.path if p)

    for raw in candidates:
        path = Path(raw)
        for probe in (path, *list(path.parents)[:3]):
            if probe.name in ("pypto-lib", "pypto_lib") and probe.is_dir():
                return probe.resolve()

    if cfg.deps_dir is not None:
        deps_candidate = cfg.deps_dir / "pypto-lib"
        if deps_candidate.is_dir():
            return deps_candidate.resolve()
    return None


def _module_version(mod_name: str, mod: object, mod_file: str | None) -> str | None:
    direct = getattr(mod, "__version__", None)
    if isinstance(direct, str) and direct:
        return direct
    if mod_file and Path(mod_file).exists():
        try:
            return importlib.metadata.version(mod_name)
        except importlib.metadata.PackageNotFoundError:
            return None
    return None


def _check_hw_native_stack(cfg: RuntimeConfig, *, strict_npu: bool) -> CheckResult:
    ascend_home = os.environ.get("ASCEND_HOME_PATH")
    issues: list[str] = []
    warnings: list[str] = []
    meta: dict[str, object] = {}

    for mod_name in ("torch", "pypto", "simpler", "ptoas"):
        try:
            mod = importlib.import_module(mod_name)
            mod_file = getattr(mod, "__file__", None)
            if mod_file is None:
                mod_path = getattr(mod, "__path__", None)
                if mod_path:
                    mod_file = next(iter(mod_path), None)
            meta[f"{mod_name}_file"] = mod_file
            meta[f"{mod_name}_version"] = _module_version(mod_name, mod, mod_file)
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

    pypto_lib_path = _discover_pypto_lib_path(cfg)
    meta["pypto_lib_path"] = str(pypto_lib_path) if pypto_lib_path is not None else None

    lock_data: dict[str, object] | None = None
    if cfg.upstream_lock_path.is_file():
        with cfg.upstream_lock_path.open("rb") as handle:
            loaded_lock = tomllib.load(handle)
        if isinstance(loaded_lock, dict):
            lock_data = loaded_lock

    components = lock_data.get("components", {}) if isinstance(lock_data, dict) else {}
    observed_shas: dict[str, str] = {}

    if pypto_lib_path is not None and (pypto_lib_path / ".git").exists():
        rc, head = _run_cmd(["git", "-C", str(pypto_lib_path), "rev-parse", "HEAD"])
        if rc == 0:
            observed_shas["pypto_lib"] = head
            meta["pypto_lib_commit"] = head
            if isinstance(components, dict):
                lib_comp = components.get("pypto_lib")
                if isinstance(lib_comp, dict):
                    expected_lib = lib_comp.get("commit")
                    if isinstance(expected_lib, str) and expected_lib != head:
                        issues.append(
                            f"pypto_lib commit mismatch: expected {expected_lib}, found {head}"
                        )

    if cfg.deps_dir is not None and isinstance(components, dict):
        repo_map = {
            "pypto": cfg.deps_dir / "pypto",
            "simpler": cfg.deps_dir / "pypto" / "runtime",
            "pto_isa": cfg.deps_dir / "pypto" / "runtime" / "build" / "pto-isa",
            "pypto_lib": cfg.deps_dir / "pypto-lib",
        }
        for key, repo_path in repo_map.items():
            comp = components.get(key)
            if isinstance(comp, dict) and repo_path.exists():
                rc, head = _run_cmd(["git", "-C", str(repo_path), "rev-parse", "HEAD"])
                if rc == 0:
                    observed_shas[key] = head
                    if key == "pypto_lib":
                        meta["pypto_lib_commit"] = head
                    expected = comp.get("commit")
                    if isinstance(expected, str) and expected != head:
                        issues.append(
                            f"{key} commit mismatch: expected {expected}, found {head}"
                        )
        meta["repo_commits"] = observed_shas

        simpler_root = cfg.deps_dir / "pypto" / "runtime"
        simpler_comp = components.get("simpler")
        pto_isa_comp = components.get("pto_isa")
        if isinstance(simpler_comp, dict):
            pto_isa_build_json = simpler_root / "build" / "lib" / "pto_isa_build.json"
            expected_build_sha = simpler_comp.get("pto_isa_build_json_sha256")
            parsed_build_json: dict[str, object] | None = None
            if pto_isa_build_json.is_file():
                actual_build_sha = _sha256_file(pto_isa_build_json)
                meta["pto_isa_build_json_path"] = str(pto_isa_build_json)
                meta["pto_isa_build_json_sha256"] = actual_build_sha
                sha_matches = (
                    actual_build_sha == expected_build_sha
                    if isinstance(expected_build_sha, str)
                    else True
                )
                meta["pto_isa_build_json_matches"] = sha_matches
                if isinstance(expected_build_sha, str) and not sha_matches:
                    issues.append(
                        "pto_isa_build.json SHA-256 mismatch: "
                        f"expected {expected_build_sha}, found {actual_build_sha}"
                    )
                try:
                    raw_json = json.loads(pto_isa_build_json.read_text(encoding="utf-8"))
                    if isinstance(raw_json, dict):
                        parsed_build_json = raw_json
                    else:
                        issues.append(f"pto_isa_build.json is not a JSON object: {pto_isa_build_json}")
                except (OSError, json.JSONDecodeError) as exc:
                    issues.append(f"Failed to parse pto_isa_build.json ({pto_isa_build_json}): {exc}")
            else:
                meta["pto_isa_build_json_exists"] = False
                msg = f"Missing simpler pto_isa_build.json: {pto_isa_build_json}"
                (issues if strict_npu else warnings).append(msg)

            built_runtimes = simpler_comp.get("built_runtimes")
            if isinstance(built_runtimes, list):
                rt_artifacts = (
                    parsed_build_json.get("runtime_artifacts", {})
                    if isinstance(parsed_build_json, dict)
                    else {}
                )
                rt_status: dict[str, dict[str, object]] = {}
                for rt in built_runtimes:
                    rt_name = str(rt)
                    rt_dir = simpler_root / "build" / "lib" / "a5" / "onboard" / rt_name
                    host_so = rt_dir / "libhost_runtime.so"
                    in_json = (
                        f"a5/onboard/{rt_name}" in rt_artifacts
                        if isinstance(rt_artifacts, dict)
                        else False
                    )
                    rt_ok = rt_dir.is_dir() and host_so.is_file()
                    rt_status[rt_name] = {
                        "dir_exists": rt_dir.is_dir(),
                        "libhost_runtime_exists": host_so.is_file(),
                        "in_pto_isa_build_json": in_json,
                        "ok": rt_ok,
                    }
                    if not rt_ok:
                        msg = f"Missing built simpler runtime '{rt_name}' at {rt_dir}"
                        (issues if strict_npu else warnings).append(msg)
                    elif isinstance(parsed_build_json, dict) and not in_json:
                        issues.append(
                            f"simpler runtime '{rt_name}' missing from pto_isa_build.json runtime_artifacts"
                        )
                meta["built_runtimes"] = rt_status

            expected_stamp = simpler_comp.get("built_commit_stamp")
            if isinstance(expected_stamp, str):
                actual_simpler_head = observed_shas.get("simpler")
                stamp_matches = (
                    actual_simpler_head == expected_stamp
                    if actual_simpler_head is not None
                    else False
                )
                meta["built_commit_stamp_expected"] = expected_stamp
                meta["built_commit_stamp_actual"] = actual_simpler_head
                meta["built_commit_stamp_matches"] = stamp_matches
                if actual_simpler_head is not None and not stamp_matches:
                    issues.append(
                        "simpler built_commit_stamp mismatch: "
                        f"expected {expected_stamp}, found {actual_simpler_head}"
                    )
                elif actual_simpler_head is None:
                    msg = f"Unable to verify simpler built_commit_stamp at {simpler_root}"
                    (issues if strict_npu else warnings).append(msg)

            if isinstance(pto_isa_comp, dict) and isinstance(parsed_build_json, dict):
                expected_isa = pto_isa_comp.get("commit")
                actual_pin = parsed_build_json.get("actual_checkout_commit")
                if (
                    isinstance(expected_isa, str)
                    and isinstance(actual_pin, str)
                    and actual_pin != expected_isa
                ):
                    issues.append(
                        "pto_isa_build.json actual_checkout_commit mismatch: "
                        f"expected {expected_isa}, found {actual_pin}"
                    )

            patch_file = (
                simpler_root
                / "src"
                / "a5"
                / "platform"
                / "onboard"
                / "host"
                / "ccu_domain_registration_hcomm.cpp"
            )
            if patch_file.is_file():
                patch_text = patch_file.read_text(encoding="utf-8", errors="replace")
                has_hcomm = "namespace ccu = hcomm::ccu;" in patch_text
                has_legacy = "namespace ccu = AscendC::ccu;" in patch_text
                patch_ok = has_hcomm and not has_legacy
                meta["simpler_cann930_patch"] = {
                    "file": str(patch_file),
                    "present": True,
                    "ok": patch_ok,
                    "has_hcomm_ccu": has_hcomm,
                    "has_legacy_ascendc_ccu": has_legacy,
                    "file_sha256": _sha256_file(patch_file),
                }
                if not patch_ok:
                    issues.append(
                        f"Simpler CANN 9.3.0 compatibility patch missing or invalid in {patch_file}"
                    )
            else:
                meta["simpler_cann930_patch"] = {
                    "file": str(patch_file),
                    "present": False,
                    "ok": False,
                }
                msg = f"Simpler CANN 9.3.0 patch target file missing: {patch_file}"
                (issues if strict_npu else warnings).append(msg)

        ptoas_comp = components.get("ptoas")
        if isinstance(ptoas_comp, dict):
            wheel_name = ptoas_comp.get("artifact_name")
            expected_wheel_sha = ptoas_comp.get("artifact_sha256")
            if isinstance(wheel_name, str) and wheel_name:
                wheel_path = cfg.deps_dir / wheel_name
                if wheel_path.is_file():
                    actual_wheel_sha = _sha256_file(wheel_path)
                    wheel_matches = (
                        actual_wheel_sha == expected_wheel_sha
                        if isinstance(expected_wheel_sha, str)
                        else True
                    )
                    meta["ptoas_wheel"] = {
                        "path": str(wheel_path),
                        "present": True,
                        "sha256": actual_wheel_sha,
                        "expected_sha256": expected_wheel_sha,
                        "matches": wheel_matches,
                    }
                    if not wheel_matches:
                        issues.append(
                            f"ptoas wheel SHA-256 mismatch ({wheel_name}): "
                            f"expected {expected_wheel_sha}, found {actual_wheel_sha}"
                        )
                else:
                    meta["ptoas_wheel"] = {
                        "path": str(wheel_path),
                        "present": False,
                    }
    elif observed_shas:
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
    write_dt_log: bool = True,
) -> tuple[Path, Path, Path | None]:
    r0_dir = evidence_dir / "r0"
    r0_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    dt_log = _write_dt_log(r0_dir, dt_eval=dt_eval, smi_out=smi_out) if write_dt_log else None
    timestamped = r0_dir / f"doctor_{ts}.json"
    latest = r0_dir / "doctor_latest.json"
    payload = json.dumps(report, indent=2) + "\n"
    timestamped.write_text(payload, encoding="utf-8")
    latest.write_text(payload, encoding="utf-8")
    return timestamped, latest, dt_log


def _build_loaded_runtime_summary(results: list[CheckResult]) -> dict[str, object]:
    by_name = {res.name: res.metadata for res in results}
    py_meta = by_name.get("python_isolation", {})
    cann_meta = by_name.get("cann_toolchain", {})
    hw_meta = by_name.get("hw_native_stack", {})
    return {
        "python_version": py_meta.get("python_version"),
        "python_executable": py_meta.get("executable"),
        "torch_version": hw_meta.get("torch_version"),
        "pypto_file": hw_meta.get("pypto_file"),
        "pypto_version": hw_meta.get("pypto_version"),
        "simpler_file": hw_meta.get("simpler_file"),
        "simpler_version": hw_meta.get("simpler_version"),
        "ptoas_module_file": hw_meta.get("ptoas_file"),
        "ptoas_module_version": hw_meta.get("ptoas_version"),
        "ptoas_cli_path": cann_meta.get("ptoas_exe"),
        "ptoas_cli_version": cann_meta.get("ptoas_version_output"),
        "pypto_lib_path": hw_meta.get("pypto_lib_path"),
        "pypto_lib_commit": hw_meta.get("pypto_lib_commit"),
        "repo_commits": hw_meta.get("repo_commits"),
        "pto_isa_build_json_sha256": hw_meta.get("pto_isa_build_json_sha256"),
        "pto_isa_build_json_matches": hw_meta.get("pto_isa_build_json_matches"),
        "built_runtimes": hw_meta.get("built_runtimes"),
        "built_commit_stamp_expected": hw_meta.get("built_commit_stamp_expected"),
        "built_commit_stamp_actual": hw_meta.get("built_commit_stamp_actual"),
        "built_commit_stamp_matches": hw_meta.get("built_commit_stamp_matches"),
        "ptoas_wheel": hw_meta.get("ptoas_wheel"),
        "simpler_cann930_patch": hw_meta.get("simpler_cann930_patch"),
    }


def run_doctor(
    argv: list[str] | None = None,
    *,
    npu_smi_output: str | None = None,
    cpu_only: bool = False,
) -> int:
    parser = argparse.ArgumentParser(prog="ail-doctor", description="AIL P0 environment doctor")
    parser.add_argument("--config", default=None, help="Override config TOML path")
    parser.add_argument("--evidence-dir", default=None, help="Override AIL_EVIDENCE_DIR")
    parser.add_argument(
        "--strict-npu",
        action="store_true",
        help="Fail if hw-native-sys stack or visible NPU device is missing",
    )
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Check Python isolation only; skip CANN, hw-native-sys imports, and NPU/DT checks",
    )
    parser.add_argument("--dt-only", action="store_true", help="Run only the P0-DT check")
    parser.add_argument("--json", action="store_true", help="Emit JSON output to stdout")
    args = parser.parse_args(argv)

    if (cpu_only or args.cpu_only) and args.strict_npu:
        parser.error("--cpu-only cannot be combined with --strict-npu")
    if (cpu_only or args.cpu_only) and args.dt_only:
        parser.error("--cpu-only cannot be combined with --dt-only")

    cfg = load_runtime_config(args.config)
    effective_cpu_only = bool(cpu_only or args.cpu_only)
    strict_npu = (
        False
        if effective_cpu_only
        else bool(args.strict_npu or os.environ.get("AIL_STRICT_NPU", "").strip() == "1")
    )
    evidence_dir = Path(args.evidence_dir) if args.evidence_dir else cfg.evidence_dir

    results: list[CheckResult] = []
    if effective_cpu_only:
        results.append(_check_python_isolation(cfg))
        dt_eval = DtEvaluation(
            dt_count=0,
            pr_count=0,
            outcome="NOT_RUN",
            availability="BLOCKED",
            reason="Skipped in --cpu-only mode (CANN/NPU checks disabled).",
        )
        smi_out = ""
    else:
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
    mode = (
        "cpu_only"
        if effective_cpu_only
        else ("dt_only" if args.dt_only else ("strict_npu" if strict_npu else "full"))
    )
    report: dict[str, object] = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": mode,
        "config": cfg.to_sanitized_dict(),
        "p0_dt": asdict(dt_eval),
        "checks": [asdict(r) for r in results],
        "overall_status": "FAIL" if overall_fail else "PASS",
    }
    if not effective_cpu_only and not args.dt_only:
        report["loaded_runtime"] = _build_loaded_runtime_summary(results)

    if evidence_dir is not None:
        ts_path, latest_path, dt_log_path = _write_doctor_evidence(
            evidence_dir,
            report=report,
            dt_eval=dt_eval,
            smi_out=smi_out,
            write_dt_log=not effective_cpu_only,
        )
        ev_files: dict[str, str] = {
            "doctor_timestamped": str(ts_path),
            "doctor_latest": str(latest_path),
        }
        if dt_log_path is not None:
            ev_files["dt_check_log"] = str(dt_log_path)
        report["evidence_files"] = ev_files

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
