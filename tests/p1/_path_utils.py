"""Shared dependency and weight path resolution helpers for P1 tests across worktrees."""

from __future__ import annotations

import os
from pathlib import Path

from runners.config import load_runtime_config

_WEIGHTS_ENV_VARS = (
    "AIL_GDN_WEIGHTS_DIR",
    "AIL_FULL_WEIGHTS_DIR",
    "AIL_P2_WEIGHTS_DIR",
    "AIL_WEIGHTS_DIR",
)


def _ancestor_roots(repo_root: Path) -> tuple[Path, Path, Path]:
    resolved = repo_root.resolve()
    return (resolved.parent, resolved.parent.parent, resolved.parent.parent.parent)


def resolve_deps_dir(repo_root: Path) -> Path | None:
    """Resolve `.ail_deps` directory via env vars, RuntimeConfig, or ancestor walk."""
    env_deps = os.environ.get("AIL_DEPS_DIR", "").strip()
    if env_deps:
        cand = Path(env_deps)
        if cand.is_dir():
            return cand

    cfg = load_runtime_config(repo_root=repo_root)
    if cfg.deps_dir is not None and cfg.deps_dir.is_dir():
        return cfg.deps_dir

    for ancestor in _ancestor_roots(repo_root):
        cand = ancestor / ".ail_deps"
        if cand.is_dir():
            return cand
    return None


def resolve_pypto_lib_gdn_dir(repo_root: Path) -> Path | None:
    """Resolve `pypto-lib/models/qwen3_8_27b` directory if present."""
    deps_dir = resolve_deps_dir(repo_root)
    if deps_dir is not None:
        gdn_dir = deps_dir / "pypto-lib" / "models" / "qwen3_8_27b"
        if gdn_dir.is_dir():
            return gdn_dir

    for ancestor in _ancestor_roots(repo_root):
        gdn_dir = ancestor / ".ail_deps" / "pypto-lib" / "models" / "qwen3_8_27b"
        if gdn_dir.is_dir():
            return gdn_dir
    return None


def resolve_weights_dir(repo_root: Path) -> Path | None:
    """Resolve `qwen3_8_27b` weights directory via env vars, RuntimeConfig, or ancestor walk."""
    for var in _WEIGHTS_ENV_VARS:
        raw = os.environ.get(var, "").strip()
        if raw:
            cand = Path(raw)
            if cand.is_dir():
                return cand

    cfg = load_runtime_config(repo_root=repo_root)
    if cfg.weights_dir is not None and cfg.weights_dir.is_dir():
        return cfg.weights_dir

    env_deps = os.environ.get("AIL_DEPS_DIR", "").strip()
    if env_deps:
        cand = Path(env_deps).parent / ".ail_weights" / "qwen3_8_27b"
        if cand.is_dir():
            return cand

    for ancestor in _ancestor_roots(repo_root):
        cand = ancestor / ".ail_weights" / "qwen3_8_27b"
        if cand.is_dir():
            return cand
    return None


def resolve_real_layer0_paths(repo_root: Path) -> tuple[Path, Path]:
    """Resolve real Layer 0 GDN `.pt` and `.manifest.json` paths (with fallback path)."""
    base = resolve_weights_dir(repo_root)
    if base is None:
        base = repo_root.resolve().parent / ".ail_weights" / "qwen3_8_27b"
    return base / "linear_attn_layer0.pt", base / "linear_attn_layer0.manifest.json"
