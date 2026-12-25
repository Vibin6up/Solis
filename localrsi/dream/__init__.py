"""Idle-time self-play and active inquiry modules."""

from localrsi.dream.active_play import (
    ActivePlayEngine,
    DreamProposal,
    DreamReceipt,
    build_default_curriculum,
)

__all__ = [
    "ActivePlayEngine",
    "DreamProposal",
    "DreamReceipt",
    "build_default_curriculum",
]
