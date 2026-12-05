"""Configuration loader for AIL P0 runners."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tomllib

DEFAULT_CONFIG_PATH = Path("configs/p0_default.toml")


@dataclass(frozen=True)
class RuntimeConfig:
    """Resolved AIL P0 runtime configuration."""

    repo_root: Path
    backend_type: str
    execution_mode: str
    runtime_kind: str
    require_no_usersite: bool
    cmake_bin: str
    build_jobs_max: int
    build_jobs: int
    logical_device_id: int
    cann_setup: str | None
    python_bin: str | None
    evidence_dir: Path | None
    deps_dir: Path | None
    ptoas_root: Path | None
    visible_devices: str | None
    upstream_lock_path: Path
    weights_dir: Path | None = None

    def to_sanitized_dict(self) -> dict[str, object]:
        """Return a JSON-serializable summary suitable for evidence logs."""
        return {
            "backend_type": self.backend_type,
            "execution_mode": self.execution_mode,
            "runtime_kind": self.runtime_kind,
            "require_no_usersite": self.require_no_usersite,
            "cmake_bin": _sanitize_bin_path(self.cmake_bin),
            "build_jobs_max": self.build_jobs_max,
            "build_jobs": self.build_jobs,
            "logical_device_id": self.logical_device_id,
            "cann_setup_configured": bool(self.cann_setup),
            "python_bin_configured": bool(self.python_bin),
            "evidence_dir_configured": self.evidence_dir is not None,
            "deps_dir_configured": self.deps_dir is not None,
            "weights_dir_configured": self.weights_dir is not None,
            "ptoas_root_configured": self.ptoas_root is not None,
            "visible_devices": self.visible_devices,
            "upstream_lock_exists": self.upstream_lock_path.exists(),
        }


def _find_repo_root(start: Path | None = None) -> Path:
    if start is not None:
        return start.resolve()
    env_root = os.environ.get("AIL_REPO_ROOT")
    if env_root:
        return Path(env_root).resolve()
    candidate = Path(__file__).resolve().parent.parent
    if (candidate / "configs" / "p0_default.toml").exists():
        return candidate
    return Path.cwd().resolve()


def _sanitize_bin_path(value: str) -> str:
    norm = value.replace("\\", "/")
    home_str = str(Path.home()).replace("\\", "/").rstrip("/")
    if home_str and (norm == home_str or norm.startswith(home_str + "/")):
        rel = norm[len(home_str) :].lstrip("/")
        return f"<home>/{rel}" if rel else "<home>"
    if "/home/" in norm:
        return Path(norm).name or "<redacted>"
    return value


def _as_optional_str(value: object) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    return None


def _parse_optional_int(value: object, *, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer, got bool ({value!r})")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        return int(stripped)
    raise ValueError(f"{field_name} must be an integer, got {type(value).__name__}")


def _read_toml_table(path: Path) -> dict[str, object]:
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected TOML table at root of {path}")
    return data


def _get_subtable(root: dict[str, object], key: str) -> dict[str, object]:
    value = root.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"Expected TOML table for [{key}]")
    return value


def load_runtime_config(
    config_path: str | Path | None = None,
    *,
    repo_root: str | Path | None = None,
    environ: dict[str, str] | None = None,
) -> RuntimeConfig:
    """Load default TOML config, optional local override, and environment variables."""
    env = os.environ if environ is None else environ
    root = _find_repo_root(Path(repo_root) if repo_root is not None else None)

    default_path = root / DEFAULT_CONFIG_PATH if config_path is None else Path(config_path)
    if not default_path.is_absolute():
        default_path = root / default_path
    default_data = _read_toml_table(default_path)

    runtime_tbl = _get_subtable(default_data, "runtime")
    env_tbl = _get_subtable(default_data, "env_vars")
    paths_tbl = _get_subtable(default_data, "paths")

    local_override_rel = str(paths_tbl.get("local_override", "configs/p0_local.toml"))
    override_env_path = _as_optional_str(env.get("AIL_CONFIG_FILE"))
    override_path = (
        Path(override_env_path) if override_env_path is not None else root / local_override_rel
    )
    if not override_path.is_absolute():
        override_path = root / override_path

    local_tbl: dict[str, object] = {}
    if override_env_path is not None and not override_path.is_file():
        raise FileNotFoundError(f"AIL_CONFIG_FILE does not exist: {override_path}")
    if override_path.exists():
        override_data = _read_toml_table(override_path)
        local_tbl = _get_subtable(override_data, "local")

    def resolve_env(env_key_name: str, local_key: str) -> str | None:
        env_var = str(env_tbl.get(env_key_name, ""))
        if env_var:
            from_env = _as_optional_str(env.get(env_var))
            if from_env is not None:
                return from_env
        return _as_optional_str(local_tbl.get(local_key))

    def resolve_int(env_key_name: str, local_key: str) -> int | None:
        env_var = str(env_tbl.get(env_key_name, ""))
        if env_var:
            from_env = _as_optional_str(env.get(env_var))
            if from_env is not None:
                return _parse_optional_int(from_env, field_name=env_var)
        return _parse_optional_int(local_tbl.get(local_key), field_name=f"[local].{local_key}")

    parsed_max = _parse_optional_int(
        runtime_tbl.get("build_jobs_max"), field_name="[runtime].build_jobs_max"
    )
    build_jobs_max = 12 if parsed_max is None else parsed_max
    if build_jobs_max < 1:
        raise ValueError(f"build_jobs_max must be >= 1, got {build_jobs_max}")

    raw_jobs = resolve_int("build_jobs", "build_jobs")
    build_jobs = raw_jobs if raw_jobs is not None else build_jobs_max
    if build_jobs < 1:
        raise ValueError(f"build_jobs must be >= 1, got {build_jobs}")
    build_jobs = min(build_jobs, build_jobs_max)

    raw_device_id = resolve_int("device_id", "device_id")
    default_device_id = _parse_optional_int(
        runtime_tbl.get("logical_device_id"), field_name="[runtime].logical_device_id"
    )
    logical_device_id = (
        raw_device_id
        if raw_device_id is not None
        else (0 if default_device_id is None else default_device_id)
    )
    if logical_device_id < 0:
        raise ValueError(f"logical_device_id must be >= 0, got {logical_device_id}")

    cmake_bin = resolve_env("cmake_bin", "cmake_bin") or str(
        runtime_tbl.get("cmake_bin_default", "/usr/bin/cmake")
    )
    evidence_str = resolve_env("evidence_dir", "evidence_dir")
    deps_str = resolve_env("deps_dir", "deps_dir")
    weights_str = resolve_env("weights_dir", "weights_dir")
    ptoas_str = resolve_env("ptoas_root", "ptoas_root")
    upstream_lock_rel = str(paths_tbl.get("upstream_lock", "upstream.lock"))
    upstream_lock_path = root / upstream_lock_rel

    return RuntimeConfig(
        repo_root=root,
        backend_type=str(runtime_tbl.get("backend_type", "ascend950")),
        execution_mode=str(runtime_tbl.get("execution_mode", "onboard")),
        runtime_kind=str(runtime_tbl.get("runtime_kind", "simpler")),
        require_no_usersite=bool(runtime_tbl.get("require_no_usersite", True)),
        cmake_bin=cmake_bin,
        build_jobs_max=build_jobs_max,
        build_jobs=build_jobs,
        logical_device_id=logical_device_id,
        cann_setup=resolve_env("cann_setup", "cann_setup"),
        python_bin=resolve_env("python", "python"),
        evidence_dir=Path(evidence_str) if evidence_str is not None else None,
        deps_dir=Path(deps_str) if deps_str is not None else None,
        ptoas_root=Path(ptoas_str) if ptoas_str is not None else None,
        visible_devices=resolve_env("visible_devices", "visible_devices"),
        upstream_lock_path=upstream_lock_path,
        weights_dir=Path(weights_str) if weights_str is not None else None,
    )


__all__ = ["DEFAULT_CONFIG_PATH", "RuntimeConfig", "load_runtime_config"]
