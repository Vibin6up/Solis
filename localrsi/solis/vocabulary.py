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
from typing import Any

import torch
from torch import Tensor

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


def create_seed_w01() -> StructuralWord:
    """Construct seed structural word ``W01: 'Exchange the two parts'``.

    Domain readings are honestly marked ``UNVERIFIED`` until Lean 4 proves them
    in ``lean/SolisInvariants/StructuralWords.lean`` (Phase 2).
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
    list_reading = DomainReading(
        domain="list_algebra",
        lhs="rev(rev(x) ++ rev(y))",
        rhs="y ++ x",
        rewrite_steps=[
            "rev(a ++ b) = rev(b) ++ rev(a)",
            "rev(rev(x) ++ rev(y)) = rev(rev(y)) ++ rev(rev(x))",
            "rev(rev(z)) = z => y ++ x",
        ],
        lean_theorem="SolisInvariants.StructuralWords.w01_list_exchange",
        lean_statement="∀ (x y : List α), (x.reverse ++ y.reverse).reverse = y ++ x",
        status=VerificationStatus.UNVERIFIED,
    )
    group_reading = DomainReading(
        domain="group_algebra",
        lhs="(x⁻¹ * y⁻¹)⁻¹",
        rhs="y * x",
        rewrite_steps=[
            "(a * b)⁻¹ = b⁻¹ * a⁻¹",
            "(x⁻¹ * y⁻¹)⁻¹ = (y⁻¹)⁻¹ * (x⁻¹)⁻¹",
            "(z⁻¹)⁻¹ = z => y * x",
        ],
        lean_theorem="SolisInvariants.StructuralWords.w01_group_exchange",
        lean_statement="∀ {G : Type} [Group G] (x y : G), (x⁻¹ * y⁻¹)⁻¹ = y * x",
        status=VerificationStatus.UNVERIFIED,
    )
    return StructuralWord(
        word_id="W01",
        name="Exchange the two parts",
        description="3-step contravariant involution reversing composition and cancelling double inverse.",
        arity=2,
        step_count=3,
        trajectory=trajectory,
        readings={
            "list_algebra": list_reading,
            "group_algebra": group_reading,
        },
        promoted=False,
        provenance={
            "source": "solis_core_localrsi_handoff.md Section 2.6",
            "phase": "phase0-seed",
        },
    )
