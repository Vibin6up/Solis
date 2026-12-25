"""Phase 7 tests: Lean proofs, Coherence Capital, Bounded Operator, Bessel/SO(D), receipts, and refs."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from localrsi import PLATONIC_DIM_256
from localrsi.solis import (
    BesselCouplingMatrix,
    BoundedFastWeightOperator,
    CoherenceCapitalSettler,
    Rank2CayleyContextSpinor,
    rank2_cayley_apply,
)
from localrsi.verify import LeanGate

REQUIRED_REFERENCE_URLS: tuple[str, ...] = (
    "https://coherence.greenloom.org/labs/the-platonic-manifold/",
    "https://github.com/project-89/coherence-lattice",
    "https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key",
    "https://arxiv.org/html/2612.33762v1",
    "https://www.pnas.org/doi/10.1073/pnas.2219150120",
    "https://ieeexplore.ieee.org/document/1353448",
    "https://www.pnas.org/doi/abs/10.1073/pnas.79.8.2554",
    "https://physoc.onlinelibrary.wiley.com/doi/10.1113/jphysiol.1952.sp004764",
    "https://www.anthropic.com/research/tools-for-a-golden-library",
    "https://arxiv.org/abs/2612.39608",
    "https://github.com/ndrsn0208/Polyphase-Looped-Language-Models",
    "https://arxiv.org/abs/2301.08243",
    "https://www.alphaxiv.org/abs/2612.nnt",
    "https://zenodo.org/records/25614284",
    "https://datatracker.ietf.org/doc/html/draft-lmtlssss-glean",
    "https://github.com/colonytech/glean",
    "https://github.com/colonytech/pbit",
    "https://github.com/colonytech/qbit",
    "https://ctftheory.com/golden-geodesic-spherical-computer/",
)


def _assert_no_nan_inf(obj: object) -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float found: {obj}"
    elif isinstance(obj, dict):
        for v in obj.values():
            _assert_no_nan_inf(v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_no_nan_inf(v)


def test_phase7_lean_theorems_and_axioms() -> None:
    gate = LeanGate()
    theorems = (
        "SolisPhase7.InnerSpace.boundedUpdate_preserves_norm_le_one",
        "SolisPhase7.InnerSpace.boundedUpdateOrbit_norm_le_one",
        "SolisPhase7.InnerSpace.rank2Cayley_normSq",
        "SolisPhase7.boundedUpdate_nondegenerate_witness",
        "SolisPhase7.unprojected_hebbian_exceeds_one_counterexample",
    )
    allowed = {"Classical.choice", "Quot.sound", "propext"}
    for thm in theorems:
        res = gate.verify_theorem(thm, module_name="Phase7Candidates")
        assert res.passed, f"Lean verification failed for {thm}: {res.error}"
        assert set(res.axioms).issubset(allowed), f"Unexpected axioms for {thm}: {res.axioms}"


def test_coherence_capital_scale_invariance_and_ingest_cli(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    anchors = rng.standard_normal((16, PLATONIC_DIM_256))
    settler = CoherenceCapitalSettler(anchors=anchors, beta=2.5, lr=0.25, steps=8)
    anc_orig = settler.anchors.copy()
    w = rng.uniform(0.1, 3.0, size=16)
    x0 = rng.standard_normal(PLATONIC_DIM_256)
    y1 = settler.settle_one(x0, couplings=w)
    y2 = settler.settle_one(x0, couplings=w * 1_000_000.0)
    assert float(np.linalg.norm(y1 - y2)) < 1e-12
    assert float(np.max(np.abs(settler.anchors - anc_orig))) == 0.0

    state_dir = tmp_path / "ingest_state"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "localrsi.solis.identity",
            "ingest",
            "--state-dir",
            str(state_dir),
            "--text",
            "Solis zero-LLM local coherence ingest test note",
            "--id",
            "note-1",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["memory_id"] == "note-1"
    assert out["zero_llm_pass"] is True


def test_bounded_operator_norm_and_many_to_one() -> None:
    gen = torch.Generator().manual_seed(11)
    ks = torch.randn(32, PLATONIC_DIM_256, generator=gen, dtype=torch.float32)
    vs = torch.randn(32, PLATONIC_DIM_256, generator=gen, dtype=torch.float32)

    op = BoundedFastWeightOperator(key_dim=128, val_dim=128)
    for i in range(32):
        op.update(ks[i], vs[i], s_t=1.0)
    assert op.spectral_norm() <= 1.0 + 1e-5

    # Many-to-one: 4 Hermitian-orthogonal keys in C^128 mapped to same target value
    q_c, _ = torch.linalg.qr(
        torch.complex(
            torch.randn(128, 8, generator=gen, dtype=torch.float32),
            torch.randn(128, 8, generator=gen, dtype=torch.float32),
        ),
        mode="reduced",
    )
    k_m = q_c.T[:4]
    v_same = q_c.T[4]
    op_s1 = BoundedFastWeightOperator(key_dim=128, val_dim=128)
    op_s05 = BoundedFastWeightOperator(key_dim=128, val_dim=128)
    for i in range(4):
        op_s1.update(k_m[i], v_same, s_t=1.0)
        op_s05.update(k_m[i], v_same, s_t=0.5)
    assert op_s1.spectral_norm() <= 1.0 + 1e-5
    assert op_s05.spectral_norm() <= 1.0 + 1e-5
    # With s=1.0, earlier key 0 is erased to ~0; with s=0.5, it remains positive.
    r0_s1 = float(torch.linalg.vector_norm(op_s1.read(k_m[0])).item())
    r0_s05 = float(torch.linalg.vector_norm(op_s05.read(k_m[0])).item())
    assert r0_s1 < 1e-5
    # Exact geometric retention after 3 subsequent s=0.5 steps: 0.5 * (1 - 0.5)^3 = 0.0625
    assert r0_s05 == pytest.approx(0.0625, abs=1e-4)


def test_bessel_pruning_and_rank2_cayley_exact_dense_match() -> None:
    bessel = BesselCouplingMatrix(eta=0.5)
    c = torch.tensor([2.0, 6.0], dtype=torch.float64) / 4.0
    r = torch.tensor([4.0, 4.0], dtype=torch.float64)
    evo = bessel.evolve(torch.tensor([2.0, 2.0], dtype=torch.float64), c, r, steps=2000, dt=0.25)
    kf = evo["k_final"]
    assert float(kf[0].item()) < 1e-6
    assert 0.0 < float(kf[1].item()) <= 3.0
    assert float(evo["rhs"][1].item()) < 1e-6

    # Rank-2 SO(D) Cayley matches dense (I - tau Omega)^{-1} (I + tau Omega)
    gen = torch.Generator().manual_seed(21)
    a = F.normalize(torch.randn(PLATONIC_DIM_256, generator=gen, dtype=torch.float32), dim=0)
    b_raw = torch.randn(PLATONIC_DIM_256, generator=gen, dtype=torch.float32)
    b = F.normalize(b_raw - torch.dot(a, b_raw) * a, dim=0)
    x = torch.randn(PLATONIC_DIM_256, generator=gen, dtype=torch.float32)
    tau = 0.37
    fast = rank2_cayley_apply(a, b, tau, x)
    omega = torch.outer(b, a) - torch.outer(a, b)
    eye = torch.eye(PLATONIC_DIM_256, dtype=torch.float32)
    dense = torch.linalg.solve(eye - tau * omega, (eye + tau * omega) @ x)
    assert float((fast - dense).abs().max().item()) < 1e-5

    # K=64 norm preservation
    sp = Rank2CayleyContextSpinor(dim=PLATONIC_DIM_256, tau_scale=0.35)
    max_err = 0.0
    for _ in range(64):
        st = sp.update(torch.randn(PLATONIC_DIM_256, generator=gen, dtype=torch.float32))
        max_err = max(max_err, abs(float(torch.linalg.vector_norm(st).item()) - 1.0))
    assert max_err < 1e-6


def test_phase7_receipts_and_research_references() -> None:
    valid_verdicts = {"ADOPT_DEFAULT", "KEEP_OPT_IN_ONLY", "CUT"}
    for rel in (
        "results/experiments/phase7-coherence-ingest.json",
        "results/experiments/phase7-bounded-operator.json",
        "results/experiments/phase7-bessel-context.json",
    ):
        p = Path(rel)
        assert p.is_file(), f"Missing receipt: {rel}"
        data = json.loads(p.read_text(encoding="utf-8"))
        _assert_no_nan_inf(data)
        assert len(data["preregistration_sha256"]) == 64
        preds = data["preregistered_predictions"]
        assert len(preds) == len(data["predictions_passed"]) + len(data["predictions_failed"])
        if "verdict" in data:
            assert data["verdict"] in valid_verdicts
        else:
            assert data["verdict_bessel"] in valid_verdicts
            assert data["verdict_context_spinor"] in valid_verdicts

    refs_text = Path("docs/RESEARCH_REFERENCES.md").read_text(encoding="utf-8")
    for url in REQUIRED_REFERENCE_URLS:
        assert url in refs_text, f"Missing required reference URL: {url}"
