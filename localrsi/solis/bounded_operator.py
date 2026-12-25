"""Double-projected bounded-norm fast-weight operator (``||A_t||_op <= 1``).

Implements the convex-damped double-projected update proved in
``lean/SolisInvariants/Phase7Candidates.lean``:

    A_{t+1} = (1 - s_t) A_t + s_t ( |v_t><k_t| + (I - |v_t><v_t|) A_t (I - |k_t><k_t|) )

with ``A_0 = 0``, unit ``k_t, v_t``, and ``s_t in [0, 1]``.

Note: The left-projection ``(I - |v_t><v_t|)`` guarantees ``||A_t||_op <= 1``
without rescaling, but also erases prior bindings pointing to the same target
``v_t`` when ``s_t == 1.0`` (many-to-one erasure). Use ``bounded_operator_bench.py``
to evaluate that trade-off head-to-head against ``AutoMitosisConsolidator``.
"""

from __future__ import annotations

import torch
from torch import Tensor


def _unit_complex_vec(x: Tensor, device: torch.device, eps: float = 1e-12) -> Tensor:
    t = x.to(device=device)
    if torch.is_complex(t):
        z = t.to(dtype=torch.complex128)
    else:
        tf = t.to(dtype=torch.float64)
        if tf.shape[-1] % 2 != 0:
            raise ValueError(f"Real vector last dim must be even, got {tf.shape[-1]}.")
        z = torch.complex(tf[..., 0::2], tf[..., 1::2]).to(dtype=torch.complex128)
    norm = torch.linalg.vector_norm(z, ord=2, dim=-1, keepdim=True)
    return z / torch.clamp(norm, min=eps)


class BoundedFastWeightOperator:
    """Single-matrix complex fast-weight operator with formally proved ``||A_t||_op <= 1``."""

    def __init__(
        self,
        key_dim: int = 128,
        val_dim: int = 128,
        device: str | torch.device = "cpu",
    ) -> None:
        if key_dim < 1 or val_dim < 1:
            raise ValueError(f"Dimensions must be positive, got ({val_dim}, {key_dim}).")
        self.key_dim = int(key_dim)
        self.val_dim = int(val_dim)
        self.device = torch.device(device)
        self._a64 = torch.zeros((self.val_dim, self.key_dim), device=self.device, dtype=torch.complex128)
        self.num_updates = 0

    @property
    def matrix(self) -> Tensor:
        """Return ``complex64`` view of ``A_t`` (matching ``SolisCore`` band precision)."""
        return self._a64.to(dtype=torch.complex64)

    def reset(self) -> None:
        self._a64.zero_()
        self.num_updates = 0

    def memory_bytes(self) -> int:
        # Match SolisCore complex64 storage accounting
        return int(self.val_dim * self.key_dim * 8)

    def memory_mib(self) -> float:
        return self.memory_bytes() / (1024.0 * 1024.0)

    def update(self, key: Tensor, value: Tensor, s_t: float = 1.0) -> None:
        """Apply one exact double-projected update in ``complex128``."""
        s = float(s_t)
        if not (0.0 <= s <= 1.0):
            raise ValueError(f"s_t must be in [0, 1], got {s_t}.")
        k = _unit_complex_vec(key, device=self.device)
        v = _unit_complex_vec(value, device=self.device)
        if k.ndim != 1 or v.ndim != 1:
            raise ValueError("update() expects single 1D key and value vectors.")
        with torch.no_grad():
            # Compute double-projected operator P_{v⊥} A (P_{k⊥}) + |v><k| in O(D^2)
            # without materializing full D x D projectors:
            #   (I - vv^H) A (I - kk^H)
            #     = A - (Ak) k^H - v (v^H A) + v (v^H A k) k^H
            ak = self._a64 @ k  # [d_v]
            vha = v.conj() @ self._a64  # [d_k]
            vhak = torch.dot(v.conj(), ak)  # scalar
            a_proj = (
                self._a64
                - torch.outer(ak, k.conj())
                - torch.outer(v, vha)
                + torch.outer(v, vhak * k.conj())
                + torch.outer(v, k.conj())
            )
            if s == 1.0:
                self._a64 = a_proj
            else:
                self._a64 = (1.0 - s) * self._a64 + s * a_proj
        self.num_updates += 1

    def read(self, keys: Tensor) -> Tensor:
        """Read ``A_t @ k`` for single ``[d_k]`` or batched ``[B, d_k]`` keys (``complex64``)."""
        zk = _unit_complex_vec(keys, device=self.device)
        single = zk.ndim == 1
        out = (self._a64 @ zk) if single else (zk @ self._a64.T)
        return out.to(dtype=torch.complex64)

    def forget(self, key: Tensor) -> dict[str, float]:
        """Rank-1 orthogonal unbind ``A <- A - (A k) k^H`` (preserves ``||A||_op <= 1``)."""
        zk = _unit_complex_vec(key, device=self.device)
        if zk.ndim != 1:
            raise ValueError("forget() expects a single 1D key vector.")
        with torch.no_grad():
            ak = self._a64 @ zk
            before = float(torch.linalg.vector_norm(ak).item())
            self._a64 = self._a64 - torch.outer(ak, zk.conj())
            after_v = self._a64 @ zk
            res = float(torch.linalg.vector_norm(after_v).item())
        return {
            "before_norm": before,
            "residual_norm": res,
            "relative_norm": res / max(before, 1e-12),
        }

    def spectral_norm(self) -> float:
        """Compute exact largest singular value ``||A_t||_op``."""
        sv = torch.linalg.svdvals(self._a64)
        return float(sv[0].item()) if sv.numel() > 0 else 0.0


__all__ = ["BoundedFastWeightOperator"]
