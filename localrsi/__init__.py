"""LocalRSI package root — Solis Core identity, constants, and hardware profile."""

from __future__ import annotations

SOLIS_IDENTITY: str = "Solis, a locally owned learning core running inside LocalRSI."
__version__: str = "0.1.0"

PLATONIC_DIM_256: int = 256
PLATONIC_DIM_512: int = 512
VRAM_BUDGET_MIB: float = 50.0

HARDWARE_PROFILE: dict[str, object] = {
    "target_gpu": "ASUS RTX 3090 24 GiB SM86",
    "target_power_w": 275,
    "cuda_version": "13.5",
    "boundary_engine": "Seppia Fable20-i (Qwen4-35B-A3B UD-IQ4_XS, 204,800 ctx, 22,875 MiB peak)",
    "solis_fp32_budget_mib": VRAM_BUDGET_MIB,
    "household_replication_vram_gb": "6-8 GB VRAM",
    "offline_first": True,
}

__all__ = [
    "HARDWARE_PROFILE",
    "PLATONIC_DIM_256",
    "PLATONIC_DIM_512",
    "SOLIS_IDENTITY",
    "VRAM_BUDGET_MIB",
    "__version__",
]
