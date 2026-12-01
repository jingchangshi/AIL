"""Shared fixtures and evidence helpers for M1 foundation tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from typing import Any

import pytest

from ail.backends.pypto import PyPTOBackend
from ail.contracts.backend import BackendTarget
from runners.config import load_runtime_config

REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_evidence_dir(tmp_path: Path | None = None) -> Path:
    """Resolve local evidence directory dynamically without hardcoding user paths."""
    cfg = load_runtime_config(repo_root=REPO_ROOT)
    base = cfg.evidence_dir
    if base is None:
        env_dir = os.environ.get("AIL_EVIDENCE_DIR", "").strip()
        if env_dir:
            base = Path(env_dir)
    if base is None:
        base = tmp_path if tmp_path is not None else (REPO_ROOT / ".ail_evidence_tmp")
    r_dir = base / "r1_r4"
    r_dir.mkdir(parents=True, exist_ok=True)
    return r_dir


def get_git_head() -> str:
    """Return current HEAD commit SHA or 'UNKNOWN'."""
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "UNKNOWN"


def write_evidence_json(evidence_dir: Path, filename: str, payload: dict[str, Any]) -> Path:
    """Write structured JSON evidence under evidence_dir/filename."""
    evidence_dir.mkdir(parents=True, exist_ok=True)
    out_path = evidence_dir / filename
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path


@pytest.fixture
def evidence_r1_r4_dir(tmp_path: Path) -> Path:
    """Directory for R1-R4 structured evidence artifacts."""
    return resolve_evidence_dir(tmp_path)


@pytest.fixture
def npu_backend(evidence_r1_r4_dir: Path) -> PyPTOBackend:
    """Create a real Ascend950 onboard PyPTOBackend bound to configured logical device."""
    cfg = load_runtime_config(repo_root=REPO_ROOT)
    target = BackendTarget(
        backend_type=cfg.backend_type,
        execution_mode="onboard",
        runtime_kind=cfg.runtime_kind,
        device_id=cfg.logical_device_id,
    )
    compile_root = evidence_r1_r4_dir.parent / "build_output"
    backend = PyPTOBackend(target=target, compile_root=compile_root, save_kernels=True)
    try:
        yield backend
    finally:
        backend.close()
