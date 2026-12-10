"""Real Ascend950PR Card 2 P6 collaborative benchmark using Qwen/Qwen3.8-27B BF16 (18-launch LLLA)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from ail.backends.pypto.qwen3_8_runner import query_live_npu_hbm_info, resolve_physical_device_id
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
    phys_dev = resolve_physical_device_id(0)
    pre_init_hbm_mb = float(query_live_npu_hbm_info(phys_dev).used_bytes) / (1024.0 * 1024.0)
    external_contention_detected = pre_init_hbm_mb > 6500.0
    adapter_holder: list[PyPTOQwen38ServingAdapter] = []

    def _build_runner() -> PyPTOQwen38ServingAdapter:
        ad = PyPTOQwen38ServingAdapter.from_weights_dir(
            wdir,
            config=QWEN3_8_27B_FULL_CONFIG,
            max_seq=512,
            compile_root=tmp_path / "p6_build",
            validate_full_inventory=False,
            verify_live_hbm=True,
            use_llla_block_decode=True,
        )
        adapter_holder.append(ad)
        return ad

    engine = S0RequestEngine(runner_factory=_build_runner, owns_runner=True)
    try:
        engine.wait_ready(timeout=600.0)
        assert len(adapter_holder) == 1
        adapter = adapter_holder[0]
        snap_before = engine.metrics_snapshot().runner_health
        hbm_before = snap_before.hbm_used_bytes
        cids_before = snap_before.worker_occupied_cids
        assert cids_before is not None and cids_before < 64
        ail_bytes_before = sum(int(v) for v in adapter._backend.buffer_bytes_by_role().values())

        run_npu_real_experiment(engine, output_path=ev_path, max_tasks=6)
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

        snap_after = engine.metrics_snapshot().runner_health
        hbm_after = snap_after.hbm_used_bytes
        cids_after = snap_after.worker_occupied_cids
        ail_bytes_after = sum(int(v) for v in adapter._backend.buffer_bytes_by_role().values())
        ail_delta = ail_bytes_after - ail_bytes_before
        mib = 1024.0 * 1024.0
        shared_card_delta_mb = (
            (float(hbm_after - hbm_before) / mib)
            if (hbm_before is not None and hbm_after is not None)
            else None
        )
        parsed["telemetry"] = {
            "physical_device_id": phys_dev,
            "pre_init_card_hbm_mb": round(pre_init_hbm_mb, 2),
            "post_init_card_hbm_mb": round(float(hbm_before) / mib, 2) if hbm_before is not None else None,
            "end_card_hbm_mb": round(float(hbm_after) / mib, 2) if hbm_after is not None else None,
            "shared_card_hbm_delta_mb": (
                round(shared_card_delta_mb, 2) if shared_card_delta_mb is not None else None
            ),
            "ail_owned_bytes_before": ail_bytes_before,
            "ail_owned_bytes_after": ail_bytes_after,
            "ail_owned_bytes_delta": ail_delta,
            "cids_before": cids_before,
            "cids_after": cids_after,
            "external_contention_detected": external_contention_detected,
        }
        ev_path.write_text(json.dumps(parsed, indent=2), encoding="utf-8")

        assert cids_after == cids_before
        assert cids_after is not None and cids_after < 64
        assert ail_delta == 0
        if not external_contention_detected and hbm_before is not None and hbm_after is not None:
            assert (hbm_after - hbm_before) <= 64 * 1024 * 1024
    finally:
        engine.close(timeout=30.0)
