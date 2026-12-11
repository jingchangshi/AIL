"""CPU-only import, CLI `--help`, and paired-benchmark helper tests for P2-PERF rework."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

from experiments.p2_perf import bench_baseline, bench_model_smoke, bench_paired

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.cpu
@pytest.mark.parametrize(
    "module_name",
    (
        "experiments.p2_perf.bench_baseline",
        "experiments.p2_perf.bench_model_smoke",
        "experiments.p2_perf.bench_paired",
    ),
)
def test_p2_perf_bench_scripts_cli_help(module_name: str) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-m", module_name, "--help"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--json-out" in proc.stdout
    assert "--evidence-dir" in proc.stdout


@pytest.mark.cpu
def test_bench_paired_arm_specs_and_speedup_helpers() -> None:
    assert tuple(bench_paired.DEFAULT_ARMS) == (
        "r0_tmr_uninstrumented",
        "percounter_comp_uninstrumented",
        "candidate_uninstrumented",
        "r0_tmr_strace",
        "candidate_strace",
    )
    assert bench_paired.ARM_SPECS["r0_tmr_uninstrumented"].expected_decode_launches == 947
    assert bench_paired.ARM_SPECS["percounter_comp_uninstrumented"].expected_runtime == "percounter"
    assert bench_paired.ARM_SPECS["percounter_comp_uninstrumented"].use_component_composites is True
    assert bench_paired.ARM_SPECS["percounter_comp_uninstrumented"].use_layer_composite is False
    assert bench_paired.ARM_SPECS["candidate_uninstrumented"].runtime_override is None
    assert bench_paired.ARM_SPECS["candidate_uninstrumented"].expected_prefill_launches == 197
    assert bench_paired.ARM_SPECS["candidate_uninstrumented"].expected_decode_launches == 18

    assert bench_paired._resolve_arm_execution_order(
        ["r0_tmr_uninstrumented", "percounter_comp_uninstrumented", "candidate_uninstrumented", "r0_tmr_strace", "candidate_strace"],
        has_explicit_tokens=False,
    ) == [
        "candidate_uninstrumented",
        "percounter_comp_uninstrumented",
        "candidate_strace",
        "r0_tmr_uninstrumented",
        "r0_tmr_strace",
    ]
    assert bench_paired._resolve_arm_execution_order(
        ["r0_tmr_uninstrumented", "candidate_uninstrumented"],
        has_explicit_tokens=True,
    ) == ["candidate_uninstrumented", "r0_tmr_uninstrumented"]

    base = {
        "caller_ttft_ms": 1000.0,
        "caller_decode_dist": {"mean": 200.0, "median": 190.0},
        "caller_decode_tps": 5.0,
    }
    cand = {
        "caller_ttft_ms": 250.0,
        "caller_decode_dist": {"mean": 50.0, "median": 47.5},
        "caller_decode_tps": 20.0,
    }
    sp = bench_paired._compute_pair_speedup(base, cand)
    assert sp["ttft_speedup"] == pytest.approx(4.0)
    assert sp["decode_mean_speedup"] == pytest.approx(4.0)
    assert sp["decode_median_speedup"] == pytest.approx(4.0)
    assert sp["decode_tps_speedup"] == pytest.approx(4.0)

    assert bench_paired._parse_arms_arg("all") is None
    assert bench_paired._parse_arms_arg("r0_tmr_strace,candidate_strace") == [
        "r0_tmr_strace",
        "candidate_strace",
    ]
    assert bench_paired._parse_decode_tokens_arg("1, 2, 3") == [1, 2, 3]
    assert hasattr(bench_baseline, "run_baseline")
    assert hasattr(bench_model_smoke, "run_model_smoke")
