"""Real Ascend950PR Card 2 P6 collaborative benchmark using Qwen/Qwen3.8-27B BF16 (18-launch LLLA)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from ail.backends.pypto.serving_adapter import PyPTOQwen38ServingAdapter
from ail.models.qwen3_8_gdn.full_config import QWEN3_8_27B_FULL_CONFIG
from ail.runtime.engine import S0RequestEngine
from experiments.collaboration.p6_benchmark import (
    ALL_POLICIES,
    default_evidence_dir,
    resolve_weights_dir,
    run_npu_real_experiment,
)


@pytest.mark.npu
@pytest.mark.skipif(
    not os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip(),
    reason="ASCEND_RT_VISIBLE_DEVICES not set (CPU isolation)",
)
def test_npu_p6_real_qwen38_6arm_collaborative_pareto(tmp_path: Path) -> None:
    wdir = resolve_weights_dir()
    if wdir is None:
        pytest.skip("Real Qwen3.8-27B weights directory unavailable")

    ev_path = default_evidence_dir() / "p6_real_card2_pareto.json"

    def _build_runner() -> PyPTOQwen38ServingAdapter:
        return PyPTOQwen38ServingAdapter.from_weights_dir(
            wdir,
            config=QWEN3_8_27B_FULL_CONFIG,
            max_seq=512,
            compile_root=tmp_path / "p6_build",
            validate_full_inventory=False,
            verify_live_hbm=True,
            use_llla_block_decode=True,
        )

    engine = S0RequestEngine(runner_factory=_build_runner, owns_runner=True)
    try:
        engine.wait_ready(timeout=240.0)
        hbm_before = engine.metrics_snapshot().runner_health.hbm_used_bytes
        cids_before = engine.metrics_snapshot().runner_health.worker_occupied_cids
        assert cids_before is not None and cids_before < 64

        payload = run_npu_real_experiment(engine, output_path=ev_path, max_tasks=6)
        assert ev_path.is_file()
        parsed = json.loads(ev_path.read_text(encoding="utf-8"))
        assert parsed["num_tasks"] == 6
        assert len(parsed["sample_records"]) == 6 * len(ALL_POLICIES)
        pts = parsed["pareto_device_seconds"]["points"]
        assert len(pts) == len(ALL_POLICIES)
        for pt in pts:
            assert pt["mean_total_tokens"] > 0.0
            assert pt["mean_device_seconds"] > 0.0
            assert 0.0 <= pt["success_rate_ci_low"] <= pt["success_rate"] <= pt["success_rate_ci_high"] <= 1.0

        hbm_after = engine.metrics_snapshot().runner_health.hbm_used_bytes
        if hbm_before is not None and hbm_after is not None:
            assert (hbm_after - hbm_before) <= 64 * 1024 * 1024
    finally:
        engine.close(timeout=30.0)
