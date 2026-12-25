"""Sleep-phase consolidation & structural growth modules."""

from localrsi.sleep.mitosis import MitosisChannel, MitosisManager
from localrsi.sleep.surprise_gate import (
    GateDecision,
    ShockSource,
    SurpriseEvent,
    SurpriseGate,
)
from localrsi.sleep.woodbury_imprint import (
    SleepConsolidator,
    WoodburyImprintStats,
    fit_complex_alphaedit_woodbury,
)

__all__ = [
    "GateDecision",
    "MitosisChannel",
    "MitosisManager",
    "ShockSource",
    "SleepConsolidator",
    "SurpriseEvent",
    "SurpriseGate",
    "WoodburyImprintStats",
    "fit_complex_alphaedit_woodbury",
]
