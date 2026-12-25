"""Unit tests for explicit SPEC_LOCK.json and Lean proof-build reporting (Astra D2)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

import benchmarks.regression_battery as reg_mod
from localrsi.verify.lean_gate import LeanGate

REAL_LEAN_DIR = Path("lean/SolisInvariants")


def _copy_lean_sources(dest: Path, include_lock: bool = False) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    for lean_file in sorted(REAL_LEAN_DIR.glob("*.lean")):
        shutil.copy2(lean_file, dest / lean_file.name)
    if include_lock:
        shutil.copy2(REAL_LEAN_DIR / "SPEC_LOCK.json", dest / "SPEC_LOCK.json")
    return dest


def test_missing_spec_lock_never_passes_in_dev_or_release_mode(tmp_path: Path) -> None:
    proj = _copy_lean_sources(tmp_path / "lean_no_lock", include_lock=False)

    dev_res = reg_mod.run_regression_battery(lean_project_dir=proj, release=False)
    assert dev_res["mode"] == "dev"
    assert dev_res["all_passed"] is False
    assert dev_res["checks"]["lean_spec_lock_intact"] is False
    assert dev_res["check_statuses"]["lean_spec_lock_intact"] == "UNVERIFIED"
    assert dev_res["check_statuses"]["lean_proof_build"] == "SKIPPED"
    assert dev_res["lean_verification"]["spec_lock_present"] is False
    assert dev_res["lean_verification"]["spec_lock_status"] == "UNVERIFIED"
    assert dev_res["lean_verification"]["status"] == "UNVERIFIED"

    rel_res = reg_mod.run_regression_battery(lean_project_dir=proj, release=True)
    assert rel_res["mode"] == "release"
    assert rel_res["all_passed"] is False
    assert rel_res["checks"]["lean_spec_lock_intact"] is False
    assert rel_res["checks"]["lean_proof_build_verified"] is False
    assert rel_res["check_statuses"]["lean_spec_lock_intact"] == "UNVERIFIED"
    assert rel_res["check_statuses"]["lean_proof_build"] == "SKIPPED"
    assert rel_res["lean_verification"]["status"] == "FAIL"

    for extra_args in ([], ["--release"]):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "benchmarks.regression_battery",
                "--lean-project-dir",
                str(proj),
                *extra_args,
            ],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        assert proc.returncode == 1
        payload = json.loads(proc.stdout)
        assert payload["all_passed"] is False
        assert payload["check_statuses"]["lean_spec_lock_intact"] == "UNVERIFIED"


def test_empty_lean_dir_reports_unverified_not_pass(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_lean"
    empty_dir.mkdir()

    res = reg_mod.run_regression_battery(lean_project_dir=empty_dir, release=False)
    assert res["all_passed"] is False
    assert res["checks"]["lean_zero_sorry"] is False
    assert res["checks"]["lean_spec_lock_intact"] is False
    assert res["check_statuses"]["lean_zero_sorry"] == "UNVERIFIED"
    assert res["check_statuses"]["lean_spec_lock_intact"] == "UNVERIFIED"


def test_dev_mode_real_repo_marks_proof_build_skipped_and_unverified() -> None:
    res = reg_mod.run_regression_battery(lean_project_dir=REAL_LEAN_DIR, release=False)
    assert res["mode"] == "dev"
    assert res["all_passed"] is True
    assert res["check_statuses"]["lean_spec_lock_intact"] == "PASS"
    assert res["check_statuses"]["lean_proof_build"] == "SKIPPED"
    assert res["lean_verification"]["status"] == "UNVERIFIED"
    assert "lean_proof_build_verified" not in res["checks"]


def test_release_mode_verifies_real_repo_proof_build_and_oleans() -> None:
    res = reg_mod.run_regression_battery(lean_project_dir=REAL_LEAN_DIR, release=True)
    assert res["mode"] == "release"
    assert res["all_passed"] is True
    assert res["checks"]["lean_spec_lock_intact"] is True
    assert res["checks"]["lean_proof_build_verified"] is True
    assert res["check_statuses"]["lean_proof_build"] == "PASS"
    assert res["lean_verification"]["status"] == "PASS"
    assert res["lean_verification"]["missing_oleans"] == []
    assert res["lean_verification"]["anti_vacuity"]["all_passed"] is True


def test_release_mode_fails_when_anti_vacuity_or_oleans_fail(monkeypatch) -> None:
    monkeypatch.setattr(
        LeanGate,
        "verify_anti_vacuity",
        lambda self, strict_file_hash=False: (False, {"build_error": "simulated_build_fail"}),
    )
    res_av = reg_mod.run_regression_battery(lean_project_dir=REAL_LEAN_DIR, release=True)
    assert res_av["all_passed"] is False
    assert res_av["checks"]["lean_proof_build_verified"] is False
    assert res_av["check_statuses"]["lean_proof_build"] == "FAIL"
    assert res_av["lean_verification"]["status"] == "FAIL"

    monkeypatch.setattr(
        LeanGate,
        "verify_anti_vacuity",
        lambda self, strict_file_hash=False: (True, {"all_passed": True}),
    )
    monkeypatch.setattr(reg_mod, "_missing_locked_oleans", lambda _gate: ["UnitSphere.olean"])
    res_ol = reg_mod.run_regression_battery(lean_project_dir=REAL_LEAN_DIR, release=True)
    assert res_ol["all_passed"] is False
    assert res_ol["checks"]["lean_proof_build_verified"] is False
    assert res_ol["lean_verification"]["missing_oleans"] == ["UnitSphere.olean"]


def test_tampered_spec_lock_fails_in_dev_and_release_modes(tmp_path: Path) -> None:
    proj = _copy_lean_sources(tmp_path / "lean_bad_lock", include_lock=True)
    lock_path = proj / "SPEC_LOCK.json"
    lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
    lock_data["modules"]["UnitSphere.lean"]["spec_sha256"] = "0" * 64
    lock_path.write_text(json.dumps(lock_data, indent=2) + "\n", encoding="utf-8")

    for release_flag in (False, True):
        res = reg_mod.run_regression_battery(lean_project_dir=proj, release=release_flag)
        assert res["all_passed"] is False
        assert res["checks"]["lean_spec_lock_intact"] is False
        assert res["check_statuses"]["lean_spec_lock_intact"] == "FAIL"
        assert res["lean_verification"]["status"] == "FAIL"
