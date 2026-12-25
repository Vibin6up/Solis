# Colab Offload Notebooks (Phases 1–4)

Heavy sweeps and multi-seed ablations offload to Colab GPU credits and export only lightweight `.pt` charts (`weights_only=True`-safe) and JSON receipts back to `LocalRSI`:

- `01_kagome_phase_sweep.ipynb` — `(J_R, J_G)` frustrated kagome phase sweeps & 5-axis matched-budget ablation matrix.
- `02_jepa_platonic_align.ipynb` — Fit multimodal **Short-Hop JEPA / V-JEPA 2** (`1024-D`) → **512-D** Canonical Platonic Mesh Procrustes bridge (`jepa_platonic_512d.pt` + receipt).
- `03_overnight_continual_arc.ipynb` — Multi-seed `Continual-ARC`, cross-domain structural word transfer, and sandboxed `ActivePlayEngine` (`W01..W04`) runs.
