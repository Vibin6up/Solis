"""Solis Core modules (``localrsi.solis``)."""

from localrsi.solis.core import (
    RefinementResult,
    SolisCore,
    SolisCoreConfig,
    spinors_to_platonic,
    su2_cayley_step,
)
from localrsi.solis.holographic_field import (
    HolographicField,
    PruneStats,
    WriteResult,
    complex_to_real,
    real_to_complex,
)
from localrsi.solis.kagome_coupling import (
    AnalyticalLaplacian9Pt,
    KagomeCoupling,
    KagomeTopology,
    MultiScaleKagomeCoupling,
    build_kagome_edges,
)
from localrsi.solis.spinor_llg import (
    LyapunovTrace,
    LyapunovTracker,
    SpinorLLGIntegrator,
    cayley_step,
    llg_angular_velocity,
    platonic_to_bloch,
    platonic_to_spinors,
    rodrigues_step,
    spinors_to_bloch,
    to_wire_bf16,
)
from localrsi.solis.vocabulary import (
    DomainReading,
    PhaseTrajectory,
    StructuralVocabulary,
    StructuralWord,
    VerificationStatus,
    create_seed_w01,
)

__all__ = [
    "AnalyticalLaplacian9Pt",
    "DomainReading",
    "HolographicField",
    "KagomeCoupling",
    "KagomeTopology",
    "LyapunovTrace",
    "LyapunovTracker",
    "MultiScaleKagomeCoupling",
    "PhaseTrajectory",
    "PruneStats",
    "RefinementResult",
    "SolisCore",
    "SolisCoreConfig",
    "SpinorLLGIntegrator",
    "StructuralVocabulary",
    "StructuralWord",
    "VerificationStatus",
    "WriteResult",
    "build_kagome_edges",
    "cayley_step",
    "complex_to_real",
    "create_seed_w01",
    "llg_angular_velocity",
    "platonic_to_bloch",
    "platonic_to_spinors",
    "real_to_complex",
    "rodrigues_step",
    "spinors_to_bloch",
    "spinors_to_platonic",
    "su2_cayley_step",
    "to_wire_bf16",
]
