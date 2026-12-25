# Colab Offload Notebooks (Planned: Phases 1–4)

Heavy sweeps and multi-seed ablations offload to Colab GPU credits and export only lightweight `.pt` charts and JSON receipts back to `LocalRSI`:

- `01_kagome_phase_sweep.ipynb` — `(J_R, J_G)` phase sweeps & multi-seed ablations.
- `02_jepa_platonic_align.ipynb` — Fit multimodal Short-Hop JEPA -> 512-D Platonic Procrustes charts.
- `03_overnight_continual_arc.ipynb` — Long multi-seed Continual-ARC & Absolute-Zero transfer runs.
