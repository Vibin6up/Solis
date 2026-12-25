"""Cross-domain structural vocabulary schema (``W01..Wn`` — One Word, Many Worlds).

Each structural word pairs a compact multi-scale phase trajectory inside the
Canonical Platonic Mesh with one or more domain-specific Lean-4 theorem readings.
A word cannot be promoted to permanent vocabulary until at least ``min_domains``
independent readings carry ``VerificationStatus.VERIFIED``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

if TYPE_CHECKING:
    from localrsi.solis.core import SolisCore
    from localrsi.verify.lean_gate import LeanGate, LeanVerificationResult

_WORD_ID_RE = re.compile(r"^W\d{2,}$")


class VerificationStatus(str, Enum):
    """Independent verification status of a structural word's domain reading."""

    UNVERIFIED = "UNVERIFIED"
    VERIFIED = "VERIFIED"
    FAILED = "FAILED"
    REVOKED = "REVOKED"


@dataclass
class PhaseTrajectory:
    """Compact multi-scale phase trajectory (concentric scale rings x time steps)."""

    num_scales: int
    num_steps: int
    phases: list[list[float]]
    platonic_dim: int = 256
    amplitudes: list[list[float]] | None = None

    def __post_init__(self) -> None:
        if self.num_scales < 1 or self.num_steps < 1:
            raise ValueError(
                f"num_scales and num_steps must be >= 1, got {self.num_scales}, {self.num_steps}."
            )
        if self.platonic_dim < 1:
            raise ValueError(f"platonic_dim must be >= 1, got {self.platonic_dim}.")
        if len(self.phases) != self.num_scales:
            raise ValueError(f"Expected {self.num_scales} phase rows, got {len(self.phases)}.")
        for row in self.phases:
            if len(row) != self.num_steps:
                raise ValueError(f"Expected {self.num_steps} phase steps per row, got {len(row)}.")
            for val in row:
                if not math.isfinite(val):
                    raise ValueError(f"Phase value must be finite, got {val}.")

        if self.amplitudes is not None:
            if len(self.amplitudes) != self.num_scales:
                raise ValueError(
                    f"Expected {self.num_scales} amplitude rows, got {len(self.amplitudes)}."
                )
            for row in self.amplitudes:
                if len(row) != self.num_steps:
                    raise ValueError(
                        f"Expected {self.num_steps} amplitude steps per row, got {len(row)}."
                    )
                for val in row:
                    if not math.isfinite(val) or val < 0.0:
                        raise ValueError(f"Amplitude must be finite and >= 0, got {val}.")

    def to_complex_tensor(self, device: str | torch.device | None = None) -> Tensor:
        """Convert to ``complex64`` tensor of shape ``(num_scales, num_steps)``."""
        phi = torch.tensor(self.phases, dtype=torch.float32, device=device)
        if self.amplitudes is not None:
            amp = torch.tensor(self.amplitudes, dtype=torch.float32, device=device)
        else:
            amp = torch.ones_like(phi)
        return torch.polar(amp, phi).to(torch.complex64)

    def coherence(self, other: PhaseTrajectory) -> float:
        """Normalized phase-locking coherence in ``[0, 1]`` (global-phase invariant)."""
        if self.num_scales != other.num_scales or self.num_steps != other.num_steps:
            raise ValueError(
                f"Trajectory shape mismatch: {(self.num_scales, self.num_steps)} vs "
                f"{(other.num_scales, other.num_steps)}."
            )
        a = self.to_complex_tensor().reshape(-1)
        b = other.to_complex_tensor().reshape(-1)
        denom = float((torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)).item())
        if denom == 0.0:
            return 0.0
        inner = torch.vdot(b, a)
        return float(torch.abs(inner).item()) / denom

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_scales": self.num_scales,
            "num_steps": self.num_steps,
            "platonic_dim": self.platonic_dim,
            "phases": [list(row) for row in self.phases],
            "amplitudes": (
                [list(row) for row in self.amplitudes] if self.amplitudes is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PhaseTrajectory:
        return cls(
            num_scales=int(data["num_scales"]),
            num_steps=int(data["num_steps"]),
            platonic_dim=int(data.get("platonic_dim", 256)),
            phases=[[float(x) for x in row] for row in data["phases"]],
            amplitudes=(
                [[float(x) for x in row] for row in data["amplitudes"]]
                if data.get("amplitudes") is not None
                else None
            ),
        )


def trajectory_to_platonic_key(
    trajectory: PhaseTrajectory,
    platonic_dim: int | None = None,
    device: str | torch.device | None = None,
) -> Tensor:
    """Deterministically embed a ``PhaseTrajectory`` into the ``fp32`` Platonic Mesh.

    Tiles the ``(num_scales, num_steps)`` complex phasor pattern harmonically
    across ``platonic_dim // 2`` complex coordinates (packed as ``fp32`` real/imag)
    with norm ``sqrt(platonic_dim)``.
    """
    dim = int(trajectory.platonic_dim if platonic_dim is None else platonic_dim)
    if dim <= 0 or dim % 2 != 0:
        raise ValueError(f"platonic_dim must be a positive even integer, got {dim}.")
    half = dim // 2
    z_flat = trajectory.to_complex_tensor(device=device).reshape(-1)
    n_modes = int(z_flat.numel())
    idx = torch.arange(half, device=z_flat.device, dtype=torch.float32)
    # Deterministic harmonic lift preserving relative phase signature across modes.
    modes = torch.arange(n_modes, device=z_flat.device, dtype=torch.float32)
    basis_phase = (2.0 * math.pi / float(half)) * (idx.unsqueeze(1) * (modes.unsqueeze(0) + 1.0))
    basis = torch.polar(torch.ones_like(basis_phase), basis_phase).to(torch.complex64)
    z_key = basis @ z_flat
    real_vec = torch.stack((z_key.real, z_key.imag), dim=-1).reshape(dim).to(torch.float32)
    norm = torch.linalg.vector_norm(real_vec, ord=2)
    if float(norm.item()) == 0.0:
        return real_vec
    return real_vec * (math.sqrt(float(dim)) / norm)


@dataclass
class DomainReading:
    """One domain-specific instantiation ('reading') of a structural word."""

    domain: str
    lhs: str
    rhs: str
    rewrite_steps: list[str]
    lean_theorem: str
    lean_statement: str
    status: VerificationStatus = VerificationStatus.UNVERIFIED
    proof_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "lhs": self.lhs,
            "rhs": self.rhs,
            "rewrite_steps": list(self.rewrite_steps),
            "lean_theorem": self.lean_theorem,
            "lean_statement": self.lean_statement,
            "status": self.status.value,
            "proof_sha256": self.proof_sha256,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DomainReading:
        return cls(
            domain=str(data["domain"]),
            lhs=str(data["lhs"]),
            rhs=str(data["rhs"]),
            rewrite_steps=[str(s) for s in data["rewrite_steps"]],
            lean_theorem=str(data["lean_theorem"]),
            lean_statement=str(data["lean_statement"]),
            status=VerificationStatus(data.get("status", VerificationStatus.UNVERIFIED.value)),
            proof_sha256=data.get("proof_sha256"),
        )


@dataclass
class StructuralWord:
    """A reusable cross-domain structural word (e.g., ``W01: Exchange the two parts``)."""

    word_id: str
    name: str
    description: str
    arity: int
    step_count: int
    trajectory: PhaseTrajectory
    readings: dict[str, DomainReading] = field(default_factory=dict)
    promoted: bool = False
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not _WORD_ID_RE.match(self.word_id):
            raise ValueError(
                f"word_id must match '^W\\d{{2,}}$' (e.g. 'W01'), got {self.word_id!r}."
            )
        if self.arity < 0:
            raise ValueError(f"arity must be >= 0, got {self.arity}.")
        if self.step_count < 1:
            raise ValueError(f"step_count must be >= 1, got {self.step_count}.")

    def verified_domains(self) -> list[str]:
        return sorted(
            domain
            for domain, reading in self.readings.items()
            if reading.status == VerificationStatus.VERIFIED
        )

    def can_promote(self, min_domains: int = 2) -> bool:
        return len(self.verified_domains()) >= min_domains

    def to_dict(self) -> dict[str, Any]:
        return {
            "word_id": self.word_id,
            "name": self.name,
            "description": self.description,
            "arity": self.arity,
            "step_count": self.step_count,
            "trajectory": self.trajectory.to_dict(),
            "readings": {k: v.to_dict() for k, v in self.readings.items()},
            "promoted": self.promoted,
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StructuralWord:
        readings = {k: DomainReading.from_dict(v) for k, v in data.get("readings", {}).items()}
        return cls(
            word_id=str(data["word_id"]),
            name=str(data["name"]),
            description=str(data["description"]),
            arity=int(data["arity"]),
            step_count=int(data["step_count"]),
            trajectory=PhaseTrajectory.from_dict(data["trajectory"]),
            readings=readings,
            promoted=bool(data.get("promoted", False)),
            provenance=dict(data.get("provenance", {})),
        )


class StructuralVocabulary:
    """Registry of cross-domain structural words with verification-gated promotion."""

    def __init__(self, words: dict[str, StructuralWord] | None = None) -> None:
        self._words: dict[str, StructuralWord] = dict(words) if words is not None else {}

    def register(self, word: StructuralWord) -> None:
        if word.word_id in self._words:
            raise ValueError(f"Structural word {word.word_id!r} is already registered.")
        self._words[word.word_id] = word

    def get(self, word_id: str) -> StructuralWord:
        return self._words[word_id]

    def remove(self, word_id: str) -> StructuralWord:
        return self._words.pop(word_id)

    def list_words(self, promoted_only: bool = False) -> list[StructuralWord]:
        items = list(self._words.values())
        if promoted_only:
            items = [w for w in items if w.promoted]
        return sorted(items, key=lambda w: w.word_id)

    def promote(self, word_id: str, min_domains: int = 2) -> StructuralWord:
        word = self._words[word_id]
        verified = word.verified_domains()
        if len(verified) < min_domains:
            raise ValueError(
                f"Cannot promote {word_id}: requires >= {min_domains} VERIFIED domain readings, "
                f"found {len(verified)} ({verified})."
            )
        word.promoted = True
        return word

    def match(
        self,
        query: PhaseTrajectory,
        top_k: int = 5,
        promoted_only: bool = False,
    ) -> list[tuple[str, float]]:
        candidates = self.list_words(promoted_only=promoted_only)
        scored = [(w.word_id, w.trajectory.coherence(query)) for w in candidates]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "words": {wid: w.to_dict() for wid, w in sorted(self._words.items())},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StructuralVocabulary:
        words = {
            wid: StructuralWord.from_dict(wdata)
            for wid, wdata in data.get("words", {}).items()
        }
        return cls(words=words)

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> StructuralVocabulary:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


class StructuralWordDistiller:
    """Distills, Lean-verifies, promotes, and binds structural words into ``SolisCore``."""

    def __init__(
        self,
        vocabulary: StructuralVocabulary,
        lean_gate: LeanGate,
        core: SolisCore | None = None,
        min_domains: int = 2,
    ) -> None:
        self.vocabulary = vocabulary
        self.lean_gate = lean_gate
        self.core = core
        self.min_domains = int(min_domains)

    def distill_verify_and_promote(
        self,
        word: StructuralWord,
        module_name: str = "StructuralWords",
        bind_to_core: bool = True,
    ) -> tuple[bool, dict[str, LeanVerificationResult], Tensor | None]:
        """Verify all readings with Lean 4, promote if gated, and bind trajectory key."""
        results = self.lean_gate.verify_word_readings(word, module_name=module_name)
        if word.word_id not in {w.word_id for w in self.vocabulary.list_words()}:
            self.vocabulary.register(word)
        if not word.can_promote(min_domains=self.min_domains):
            return False, results, None

        self.vocabulary.promote(word.word_id, min_domains=self.min_domains)
        key_tensor: Tensor | None = None
        if bind_to_core and self.core is not None:
            dev = self.core.holographic.field.device
            key_tensor = trajectory_to_platonic_key(
                word.trajectory, platonic_dim=self.core.platonic_dim, device=dev
            )
            self.core.imprint_memories(key_tensor.unsqueeze(0), passes=3)
        return True, results, key_tensor


def create_seed_w01() -> StructuralWord:
    """Construct seed structural word ``W01: 'Exchange the two parts'``.

    Readings start ``UNVERIFIED`` until ``LeanGate`` checks them against
    ``lean/SolisInvariants/StructuralWords.lean``.
    """
    pi = math.pi
    trajectory = PhaseTrajectory(
        num_scales=3,
        num_steps=3,
        platonic_dim=256,
        phases=[
            [0.0, pi / 2.0, pi],
            [0.0, pi, 0.0],
            [0.0, -pi / 2.0, -pi],
        ],
    )
    return StructuralWord(
        word_id="W01",
        name="Exchange the two parts",
        description="3-step contravariant involution reversing composition and cancelling double inverse.",
        arity=2,
        step_count=3,
        trajectory=trajectory,
        readings={
            "list_algebra": DomainReading(
                domain="list_algebra",
                lhs="rev(rev(x) ++ rev(y))",
                rhs="y ++ x",
                rewrite_steps=[
                    "rev(a ++ b) = rev(b) ++ rev(a)",
                    "rev(rev(x) ++ rev(y)) = rev(rev(y)) ++ rev(rev(x))",
                    "rev(rev(z)) = z => y ++ x",
                ],
                lean_theorem="SolisInvariants.w01_list_exchange",
                lean_statement="∀ {α : Type u} (x y : List α), (x.reverse ++ y.reverse).reverse = y ++ x",
                status=VerificationStatus.UNVERIFIED,
            ),
            "group_algebra": DomainReading(
                domain="group_algebra",
                lhs="(x⁻¹ * y⁻¹)⁻¹",
                rhs="y * x",
                rewrite_steps=[
                    "(a * b)⁻¹ = b⁻¹ * a⁻¹",
                    "(x⁻¹ * y⁻¹)⁻¹ = (y⁻¹)⁻¹ * (x⁻¹)⁻¹",
                    "(z⁻¹)⁻¹ = z => y * x",
                ],
                lean_theorem="SolisInvariants.w01_group_exchange",
                lean_statement="∀ {G : Type u} [SolisGroup G] (x y : G), inv (mul (inv x) (inv y)) = mul y x",
                status=VerificationStatus.UNVERIFIED,
            ),
            "matrix_transpose": DomainReading(
                domain="matrix_transpose",
                lhs="(Aᵀ * Bᵀ)ᵀ",
                rhs="B * A",
                rewrite_steps=[
                    "(X * Y)ᵀ = Yᵀ * Xᵀ",
                    "(Aᵀ * Bᵀ)ᵀ = (Bᵀ)ᵀ * (Aᵀ)ᵀ",
                    "(Zᵀ)ᵀ = Z => B * A",
                ],
                lean_theorem="SolisInvariants.w01_mat2_transpose_exchange",
                lean_statement="∀ {R : Type} [SolisField R] (A B : Mat2 R), transpose (matMul (transpose A) (transpose B)) = matMul B A",
                status=VerificationStatus.UNVERIFIED,
            ),
        },
        promoted=False,
        provenance={
            "source": "solis_core_localrsi_handoff.md Section 2.6",
            "phase": "phase2-seed",
        },
    )


def create_seed_w02() -> StructuralWord:
    """Construct seed structural word ``W02: 'Conjugate Transport'`` (similarity invariant)."""
    pi = math.pi
    trajectory = PhaseTrajectory(
        num_scales=3,
        num_steps=3,
        platonic_dim=256,
        phases=[
            [0.0, 2.0 * pi / 3.0, 0.0],
            [pi / 4.0, 5.0 * pi / 4.0, pi / 4.0],
            [0.0, -2.0 * pi / 3.0, 0.0],
        ],
    )
    return StructuralWord(
        word_id="W02",
        name="Conjugate transport",
        description="Cancel interior encode/decode bridge when composing conjugated operators.",
        arity=3,
        step_count=3,
        trajectory=trajectory,
        readings={
            "group_algebra": DomainReading(
                domain="group_algebra",
                lhs="(g * x * g⁻¹) * (g * y * g⁻¹)",
                rhs="g * (x * y) * g⁻¹",
                rewrite_steps=[
                    "reassociate interior (g⁻¹ * g)",
                    "g⁻¹ * g = 1",
                    "g * (x * y) * g⁻¹",
                ],
                lean_theorem="SolisInvariants.w02_group_conjugate_mul",
                lean_statement="∀ {G : Type u} [SolisGroup G] (g x y : G), (g*x*g⁻¹)*(g*y*g⁻¹) = g*(x*y)*g⁻¹",
                status=VerificationStatus.UNVERIFIED,
            ),
            "bijection_code": DomainReading(
                domain="bijection_code",
                lhs="dec(f(enc(dec(g(enc(a))))))",
                rhs="dec(f(g(enc(a))))",
                rewrite_steps=[
                    "identify interior enc(dec(b))",
                    "apply retraction enc(dec(b)) = b",
                    "dec(f(g(enc(a))))",
                ],
                lean_theorem="SolisInvariants.w02_bijection_conjugate_comp",
                lean_statement="∀ enc dec f g, (∀ b, enc (dec b) = b) → ∀ a, dec (f (enc (dec (g (enc a))))) = dec (f (g (enc a)))",
                status=VerificationStatus.UNVERIFIED,
            ),
        },
        promoted=False,
        provenance={"source": "Solis Phase 2 Structural Vocabulary", "phase": "phase2-seed"},
    )


def create_seed_w03() -> StructuralWord:
    """Construct seed structural word ``W03: 'Cancel the Middle Bridge'`` (telescoping)."""
    pi = math.pi
    trajectory = PhaseTrajectory(
        num_scales=3,
        num_steps=3,
        platonic_dim=256,
        phases=[
            [0.0, pi / 3.0, -pi / 3.0],
            [pi / 2.0, -pi / 2.0, pi / 2.0],
            [0.0, 2.0 * pi / 3.0, 4.0 * pi / 3.0],
        ],
    )
    return StructuralWord(
        word_id="W03",
        name="Cancel the middle bridge",
        description="Telescoping cancellation of adjacent inverse intermediates.",
        arity=3,
        step_count=2,
        trajectory=trajectory,
        readings={
            "group_algebra": DomainReading(
                domain="group_algebra",
                lhs="(x * y⁻¹) * (y * z)",
                rhs="x * z",
                rewrite_steps=[
                    "reassociate x * (y⁻¹ * y) * z",
                    "y⁻¹ * y = 1 => x * z",
                ],
                lean_theorem="SolisInvariants.w03_group_telescope",
                lean_statement="∀ {G : Type u} [SolisGroup G] (x y z : G), (x * y⁻¹) * (y * z) = x * z",
                status=VerificationStatus.UNVERIFIED,
            ),
            "field_algebra": DomainReading(
                domain="field_algebra",
                lhs="(x - y) + (y - z)",
                rhs="x - z",
                rewrite_steps=[
                    "reassociate x + (-y + y) + (-z)",
                    "-y + y = 0 => x - z",
                ],
                lean_theorem="SolisInvariants.w03_field_telescope",
                lean_statement="∀ {R : Type} [SolisField R] (x y z : R), (x - y) + (y - z) = x - z",
                status=VerificationStatus.UNVERIFIED,
            ),
        },
        promoted=False,
        provenance={"source": "Solis Phase 2 Structural Vocabulary", "phase": "phase2-seed"},
    )


def create_seed_w04() -> StructuralWord:
    """Construct seed structural word ``W04: 'Double Involution Cancel'``."""
    pi = math.pi
    trajectory = PhaseTrajectory(
        num_scales=3,
        num_steps=3,
        platonic_dim=256,
        phases=[
            [0.0, pi, 0.0],
            [pi / 2.0, -pi / 2.0, pi / 2.0],
            [pi, 0.0, pi],
        ],
    )
    return StructuralWord(
        word_id="W04",
        name="Double involution cancel",
        description="Self-inverse operator applied twice cancels to identity across domains.",
        arity=1,
        step_count=2,
        trajectory=trajectory,
        readings={
            "bool_logic": DomainReading(
                domain="bool_logic",
                lhs="not(not(b))",
                rhs="b",
                rewrite_steps=[
                    "case split on Bool",
                    "not(not(b)) = b",
                ],
                lean_theorem="SolisInvariants.w04_bool_not_not",
                lean_statement="∀ (b : Bool), !(!b) = b",
                status=VerificationStatus.UNVERIFIED,
            ),
            "list_algebra": DomainReading(
                domain="list_algebra",
                lhs="rev(rev(xs))",
                rhs="xs",
                rewrite_steps=[
                    "apply List.reverse_reverse",
                    "rev(rev(xs)) = xs",
                ],
                lean_theorem="SolisInvariants.w04_list_reverse_reverse",
                lean_statement="∀ {α : Type u} (xs : List α), xs.reverse.reverse = xs",
                status=VerificationStatus.UNVERIFIED,
            ),
            "group_algebra": DomainReading(
                domain="group_algebra",
                lhs="(a⁻¹)⁻¹",
                rhs="a",
                rewrite_steps=[
                    "apply uniqueness of left inverse to a * a⁻¹ = 1",
                    "(a⁻¹)⁻¹ = a",
                ],
                lean_theorem="SolisInvariants.w04_group_inv_inv",
                lean_statement="∀ {G : Type u} [SolisGroup G] (a : G), SolisGroup.inv (SolisGroup.inv a) = a",
                status=VerificationStatus.UNVERIFIED,
            ),
            "field_algebra": DomainReading(
                domain="field_algebra",
                lhs="-(-a)",
                rhs="a",
                rewrite_steps=[
                    "add a to both sides of -(-a) + (-a) = a + (-a)",
                    "-(-a) = a",
                ],
                lean_theorem="SolisInvariants.w04_field_neg_neg",
                lean_statement="∀ {R : Type} [SolisField R] (a : R), -(-a) = a",
                status=VerificationStatus.UNVERIFIED,
            ),
        },
        promoted=False,
        provenance={"source": "Solis Phase 3 Active Play", "phase": "phase3-seed"},
    )
