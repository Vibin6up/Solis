"""Phase 5 verification tests: no silent synthetic fallback, receipts, and CSP/stress checks."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from benchmarks.alpha_kagome_probation import eval_frustrated_kagome_csp
from benchmarks.memory_capacity_stress import run_capacity_stress
from benchmarks.real_qwen4_loader import DEFAULT_LPD1_PATH, load_qwen4_lpd1_sequences


def _assert_no_nan_inf(obj: object) -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float found: {obj}"
    elif isinstance(obj, dict):
        for v in obj.values():
            _assert_no_nan_inf(v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_no_nan_inf(v)


def test_real_qwen4_loader_refuses_silent_synthetic_fallback(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.bin"
    with pytest.raises(FileNotFoundError, match="collect_teacher_rollouts.py"):
        load_qwen4_lpd1_sequences(path=missing)


def test_live_arcuate_bench_require_live_exits_nonzero_when_ring_absent() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "benchmarks/live_arcuate_bench.py",
            "--require-live",
            "--shm-name",
            "solis_nonexistent_live_ring_test",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "segment_absent" in proc.stderr
    assert "collect_teacher_rollouts.py" in proc.stderr


def test_phase5_receipts_schema_hashes_and_finiteness() -> None:
    expected = (
        "results/experiments/phase5-live-arcuate.json",
        "results/experiments/phase5-live-polyphase.json",
        "results/experiments/phase5-memory-capacity.json",
        "results/experiments/phase5-alpha-kagome-probation.json",
    )
    for rel in expected:
        p = Path(rel)
        assert p.is_file(), f"Missing receipt: {rel}"
        data = json.loads(p.read_text(encoding="utf-8"))
        _assert_no_nan_inf(data)
        assert len(data["preregistration_sha256"]) == 64
        preds = data["preregistered_predictions"]
        assert len(preds) == len(data["predictions_passed"]) + len(data["predictions_failed"])
        assert all(isinstance(pr["passed"], bool) for pr in preds)

    prob = json.loads(Path("results/experiments/phase5-alpha-kagome-probation.json").read_text())
    assert prob["kagome_verdict"] in ("KEEP_DEFAULT", "KEEP_OPT_IN_ONLY", "PRUNE")


def test_frustrated_kagome_csp_improves_monotonically_with_g() -> None:
    res = eval_frustrated_kagome_csp(g_values=(0.0, 0.1, 0.5), steps=32, seed=42)
    by_g = res["results_by_g_kagome"]
    assert by_g["0.5"]["energy"] < by_g["0.1"]["energy"] < by_g["0.0"]["energy"]
    assert by_g["0.5"]["corrupted_site_cos"] > by_g["0.1"]["corrupted_site_cos"] > by_g["0.0"]["corrupted_site_cos"]


@pytest.mark.skipif(not DEFAULT_LPD1_PATH.is_file(), reason="Real Qwen4 LPD1 dump unavailable")
def test_memory_capacity_stress_n32_smoke() -> None:
    rep = run_capacity_stress(lpd1_path=DEFAULT_LPD1_PATH, loads=(32,), n_anchors=16, batch_size=8, seed=42)
    r32 = rep["results_by_n"]["32"]
    assert r32["solis_alphaedit_woodbury"]["top1"] == 1.0
    assert r32["solis_alphaedit_woodbury"]["anchor_retention"] >= 0.999
    assert r32["solis_alphaedit_woodbury"]["anchor_retention"] > r32["matched_mlp"]["anchor_retention"]
