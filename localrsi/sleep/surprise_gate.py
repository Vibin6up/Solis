"""External reality-shock gate for wake/sleep consolidation.

Per LocalRSI accountability principles (``SWARM57`` / ``X01``), worker
self-reports NEVER trigger learning or count as verification. Only external
reality shocks (independent verifier/compiler/Lean failures, user corrections,
or cross-modal disagreements) exceeding threshold are admitted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

if TYPE_CHECKING:
    from localrsi.solis.core import SolisCore


class ShockSource(str, Enum):
    """Origin of a surprise/correction signal."""

    VERIFIER_FAILURE = "VERIFIER_FAILURE"
    COMPILER_ERROR = "COMPILER_ERROR"
    LEAN_FAILURE = "LEAN_FAILURE"
    USER_CORRECTION = "USER_CORRECTION"
    CROSS_MODAL_DISAGREEMENT = "CROSS_MODAL_DISAGREEMENT"
    WORKER_SELF_REPORT = "WORKER_SELF_REPORT"


_BASE_PRIORITY: dict[ShockSource, float] = {
    ShockSource.USER_CORRECTION: 1.5,
    ShockSource.LEAN_FAILURE: 1.3,
    ShockSource.VERIFIER_FAILURE: 1.2,
    ShockSource.COMPILER_ERROR: 1.1,
    ShockSource.CROSS_MODAL_DISAGREEMENT: 1.0,
    ShockSource.WORKER_SELF_REPORT: 0.0,
}


@dataclass
class SurpriseEvent:
    """Single external reality-shock candidate submitted to ``SurpriseGate``."""

    event_id: str
    source: ShockSource
    key: Tensor
    expected_value: Tensor
    observed_value: Tensor | None = None
    lyapunov_mean: float | None = None
    description: str = ""
    domain: str = "general"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.event_id:
            raise ValueError("event_id must be non-empty.")
        self.key = self.key.detach()
        self.expected_value = self.expected_value.detach()
        if self.observed_value is not None:
            self.observed_value = self.observed_value.detach()


@dataclass
class GateDecision:
    """Admission decision returned by ``SurpriseGate.evaluate``."""

    admitted: bool
    reason: str
    surprise_score: float
    priority: float


class SurpriseGate:
    """Filters candidate learning episodes so only verified external surprise enters Sleep."""

    def __init__(
        self,
        surprise_threshold: float = 1e-3,
        user_correction_threshold: float = 1e-6,
        eps: float = 1e-8,
    ) -> None:
        if surprise_threshold < 0.0:
            raise ValueError(f"surprise_threshold must be >= 0, got {surprise_threshold}.")
        self.surprise_threshold = float(surprise_threshold)
        self.user_correction_threshold = float(user_correction_threshold)
        self.eps = float(eps)
        self._queue: list[tuple[SurpriseEvent, GateDecision]] = []

    def evaluate(
        self,
        event: SurpriseEvent,
        core: SolisCore | None = None,
    ) -> GateDecision:
        """Evaluate whether ``event`` is admitted for wake delta-write & sleep consolidation."""
        if event.source == ShockSource.WORKER_SELF_REPORT:
            return GateDecision(
                admitted=False,
                reason="worker_self_report_rejected",
                surprise_score=0.0,
                priority=0.0,
            )

        observed = event.observed_value
        expected = event.expected_value
        if observed is None and core is not None:
            k_t = event.key.to(device=core.holographic.field.device)
            if torch.is_complex(k_t):
                z_k = k_t.to(dtype=torch.complex64)
            else:
                kf = k_t.to(dtype=torch.float32)
                z_k = torch.complex(kf[..., 0::2], kf[..., 1::2]).to(dtype=torch.complex64)
            z_k = z_k / torch.clamp(torch.linalg.vector_norm(z_k, ord=2), min=core.config.eps)
            observed = core.holographic.read(z_k)
            if not torch.is_complex(expected):
                ef = expected.to(dtype=torch.float32, device=core.holographic.field.device)
                z_exp = torch.complex(ef[..., 0::2], ef[..., 1::2]).to(dtype=torch.complex64)
                expected = z_exp / torch.clamp(
                    torch.linalg.vector_norm(z_exp, ord=2), min=core.config.eps
                )

        if observed is None:
            score = 1.0
        else:
            exp = expected.to(dtype=observed.dtype, device=observed.device)
            diff_norm = float(torch.linalg.vector_norm(exp - observed).item())
            ref_norm = max(float(torch.linalg.vector_norm(exp).item()), self.eps)
            score = diff_norm / ref_norm

        instability_bonus = 0.25 if (event.lyapunov_mean is not None and event.lyapunov_mean >= 0.0) else 0.0
        thresh = (
            self.user_correction_threshold
            if event.source == ShockSource.USER_CORRECTION
            else self.surprise_threshold
        )

        if score + instability_bonus > thresh:
            priority = _BASE_PRIORITY[event.source] * (score + instability_bonus)
            decision = GateDecision(
                admitted=True,
                reason=f"admitted:{event.source.value}",
                surprise_score=score,
                priority=priority,
            )
            self._queue.append((event, decision))
            return decision

        return GateDecision(
            admitted=False,
            reason="below_surprise_threshold",
            surprise_score=score,
            priority=0.0,
        )

    def pending(self) -> list[SurpriseEvent]:
        return [ev for ev, _ in self._queue]

    def drain(self) -> list[tuple[SurpriseEvent, GateDecision]]:
        items = list(self._queue)
        self._queue.clear()
        items.sort(key=lambda pair: pair[1].priority, reverse=True)
        return items

    def drop(self, event_id: str) -> bool:
        before = len(self._queue)
        self._queue = [(ev, dec) for ev, dec in self._queue if ev.event_id != event_id]
        return len(self._queue) < before


__all__ = ["GateDecision", "ShockSource", "SurpriseEvent", "SurpriseGate"]
