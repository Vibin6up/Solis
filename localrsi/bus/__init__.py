"""Canonical Platonic Mesh bus bridges (Phase 1 & Phase 4).

Planned modules:
- ``platonic_shm.py``: 512-byte (256-PC bf16 + CRC-32) ``/dev/shm`` reader/writer
  compatible with Project Arcuate.
- ``procrustes.py``: Closed-form orthogonal Procrustes (``R = U V^T``), uniform scale
  ``s``, and nullspace basis extraction.
- ``jepa_adapter.py``: Phase 4 Short-Hop JEPA vision/world-model boundary bridge.
"""
