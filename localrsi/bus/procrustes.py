"""Closed-form orthogonal Procrustes alignment & nullspace extraction.

All internal SVD and matrix solves execute in ``torch.float64`` for numerical
accuracy; stored chart tensors default to ``torch.float32`` to match Solis Core.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor


def _validate_paired_2d(X: Tensor, Y: Tensor) -> None:
    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError(f"Expected 2D tensors, got X.ndim={X.ndim}, Y.ndim={Y.ndim}.")
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"Sample count mismatch: X has {X.shape[0]}, Y has {Y.shape[0]}.")
    if X.shape[0] == 0:
        raise ValueError("Cannot fit alignment on empty tensors (N=0).")


@dataclass
class ProcrustesChart:
    """Isometric affine Procrustes chart ``z_B = mu_B + s * (z_A - mu_A) @ M``."""

    mu_a: Tensor
    mu_b: Tensor
    rotation: Tensor
    scale: float
    pca_a: Tensor | None = None
    pca_b: Tensor | None = None
    rank_pca: int | None = None

    @property
    def operator(self) -> Tensor:
        """Unscaled linear alignment operator ``[d_a, d_b]``."""
        if self.pca_a is not None and self.pca_b is not None:
            return self.pca_a @ self.rotation @ self.pca_b.T
        return self.rotation

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> ProcrustesChart:
        return ProcrustesChart(
            mu_a=self.mu_a.to(device=device, dtype=dtype),
            mu_b=self.mu_b.to(device=device, dtype=dtype),
            rotation=self.rotation.to(device=device, dtype=dtype),
            scale=self.scale,
            pca_a=None if self.pca_a is None else self.pca_a.to(device=device, dtype=dtype),
            pca_b=None if self.pca_b is None else self.pca_b.to(device=device, dtype=dtype),
            rank_pca=self.rank_pca,
        )

    def transform(self, x: Tensor) -> Tensor:
        """Map ``x`` (``[..., d_a]``) into space B (``[..., d_b]``)."""
        orig_dtype = x.dtype
        dev = x.device
        xc = x.to(dtype=torch.float64) - self.mu_a.to(device=dev, dtype=torch.float64)
        if self.pca_a is not None and self.pca_b is not None:
            pca_a = self.pca_a.to(device=dev, dtype=torch.float64)
            rot = self.rotation.to(device=dev, dtype=torch.float64)
            pca_b = self.pca_b.to(device=dev, dtype=torch.float64)
            mapped = ((xc @ pca_a) @ rot) @ pca_b.T
        else:
            rot = self.rotation.to(device=dev, dtype=torch.float64)
            mapped = xc @ rot
        out = self.mu_b.to(device=dev, dtype=torch.float64) + float(self.scale) * mapped
        return out.to(dtype=orig_dtype)

    def inverse_transform(self, y: Tensor) -> Tensor:
        """Map ``y`` (``[..., d_b]``) back into space A (``[..., d_a]``)."""
        if self.scale == 0.0:
            raise ValueError("Cannot invert a ProcrustesChart with scale == 0.")
        orig_dtype = y.dtype
        dev = y.device
        yc = (y.to(dtype=torch.float64) - self.mu_b.to(device=dev, dtype=torch.float64)) / float(
            self.scale
        )
        if self.pca_a is not None and self.pca_b is not None:
            pca_a = self.pca_a.to(device=dev, dtype=torch.float64)
            rot = self.rotation.to(device=dev, dtype=torch.float64)
            pca_b = self.pca_b.to(device=dev, dtype=torch.float64)
            mapped = ((yc @ pca_b) @ rot.T) @ pca_a.T
        else:
            rot = self.rotation.to(device=dev, dtype=torch.float64)
            mapped = yc @ rot.T
        out = self.mu_a.to(device=dev, dtype=torch.float64) + mapped
        return out.to(dtype=orig_dtype)

    def orthogonality_error(self) -> float:
        """Return ``||R^T R - I||_F`` (or ``||R R^T - I||_F`` if rectangular)."""
        r64 = self.rotation.to(dtype=torch.float64)
        rows, cols = r64.shape
        if rows >= cols:
            gram = r64.T @ r64
            eye = torch.eye(cols, device=r64.device, dtype=torch.float64)
        else:
            gram = r64 @ r64.T
            eye = torch.eye(rows, device=r64.device, dtype=torch.float64)
        return float(torch.linalg.norm(gram - eye).item())


def fit_orthogonal_procrustes(
    X: Tensor,
    Y: Tensor,
    rank_pca: int | None = None,
    enforce_proper_rotation: bool = False,
    dtype: torch.dtype = torch.float32,
) -> ProcrustesChart:
    """Fit centered orthogonal Procrustes map ``X -> Y`` with uniform scale ``s``."""
    _validate_paired_2d(X, Y)
    if rank_pca is not None and rank_pca <= 0:
        raise ValueError(f"rank_pca must be positive, got {rank_pca}.")

    x64 = X.to(dtype=torch.float64)
    y64 = Y.to(dtype=torch.float64)

    mu_a = x64.mean(dim=0)
    mu_b = y64.mean(dim=0)
    xc = x64 - mu_a
    yc = y64 - mu_b

    n_samples, d_a = xc.shape
    d_b = yc.shape[1]

    def _solve_rot(a: Tensor, b: Tensor) -> Tensor:
        u, _, vh = torch.linalg.svd(a.T @ b, full_matrices=False)
        if enforce_proper_rotation and u.shape[0] == vh.shape[1]:
            det_sign = torch.det(u @ vh)
            if det_sign < 0.0:
                u = u.clone()
                u[:, -1] = -u[:, -1]
        return u @ vh

    if rank_pca is not None and rank_pca < min(n_samples, d_a, d_b):
        _, _, vha = torch.linalg.svd(xc, full_matrices=False)
        _, _, vhb = torch.linalg.svd(yc, full_matrices=False)
        pca_a = vha[:rank_pca, :].T
        pca_b = vhb[:rank_pca, :].T
        xc_r = xc @ pca_a
        yc_r = yc @ pca_b
        rot = _solve_rot(xc_r, yc_r)
        scale = float((torch.linalg.norm(yc_r) / (torch.linalg.norm(xc_r) + 1e-12)).item())
        return ProcrustesChart(
            mu_a=mu_a.to(dtype=dtype),
            mu_b=mu_b.to(dtype=dtype),
            rotation=rot.to(dtype=dtype),
            scale=scale,
            pca_a=pca_a.to(dtype=dtype),
            pca_b=pca_b.to(dtype=dtype),
            rank_pca=rank_pca,
        )

    rot = _solve_rot(xc, yc)
    scale = float((torch.linalg.norm(yc) / (torch.linalg.norm(xc) + 1e-12)).item())
    return ProcrustesChart(
        mu_a=mu_a.to(dtype=dtype),
        mu_b=mu_b.to(dtype=dtype),
        rotation=rot.to(dtype=dtype),
        scale=scale,
        pca_a=None,
        pca_b=None,
        rank_pca=rank_pca,
    )


def compose_charts(
    chart_ab: ProcrustesChart,
    chart_bc: ProcrustesChart,
    dtype: torch.dtype = torch.float32,
) -> ProcrustesChart:
    """Compose ``A -> B`` and ``B -> C`` Procrustes charts into a single ``A -> C`` chart."""
    if chart_ab.mu_b.shape != chart_bc.mu_a.shape:
        raise ValueError(
            f"Chain dimension mismatch: chart_ab.mu_b={tuple(chart_ab.mu_b.shape)} "
            f"vs chart_bc.mu_a={tuple(chart_bc.mu_a.shape)}."
        )
    op_ab = chart_ab.operator.to(dtype=torch.float64)
    op_bc = chart_bc.operator.to(device=op_ab.device, dtype=torch.float64)
    if op_ab.shape[1] != op_bc.shape[0]:
        raise ValueError(f"Operator shape mismatch: {tuple(op_ab.shape)} vs {tuple(op_bc.shape)}.")

    rot_ac = op_ab @ op_bc
    scale_bc = float(chart_bc.scale)
    mu_b_ab = chart_ab.mu_b.to(device=op_ab.device, dtype=torch.float64)
    mu_b_bc = chart_bc.mu_a.to(device=op_ab.device, dtype=torch.float64)
    mu_c = chart_bc.mu_b.to(device=op_ab.device, dtype=torch.float64)
    mu_c_eff = mu_c + scale_bc * ((mu_b_ab - mu_b_bc) @ op_bc)

    return ProcrustesChart(
        mu_a=chart_ab.mu_a.to(device=op_ab.device, dtype=dtype),
        mu_b=mu_c_eff.to(dtype=dtype),
        rotation=rot_ac.to(dtype=dtype),
        scale=float(chart_ab.scale * chart_bc.scale),
        pca_a=None,
        pca_b=None,
        rank_pca=None,
    )


def compute_nullspace_basis(
    X: Tensor,
    rank: int | None = None,
    rtol: float = 1e-5,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Return orthonormal basis ``N`` of shape ``[D, D - r]`` orthogonal to centered ``X``."""
    if X.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got X.ndim={X.ndim}.")
    if X.shape[0] == 0:
        raise ValueError("Cannot compute nullspace on empty tensor (N=0).")
    x64 = X.to(dtype=torch.float64)
    xc = x64 - x64.mean(dim=0, keepdim=True)
    _, sv, vh = torch.linalg.svd(xc, full_matrices=True)
    d = xc.shape[1]

    if rank is not None:
        if not (0 <= rank <= d):
            raise ValueError(f"rank must be in [0, {d}], got {rank}.")
        r = int(rank)
    else:
        sv_max = float(sv[0].item()) if sv.numel() > 0 else 0.0
        thresh = rtol * max(sv_max, 1e-12)
        r = int((sv > thresh).sum().item())

    return vh[r:, :].T.contiguous().to(dtype=dtype)


def linear_cka(X: Tensor, Y: Tensor) -> float:
    """Compute linear Centered Kernel Alignment (CKA) in ``[0.0, 1.0]``."""
    _validate_paired_2d(X, Y)
    x64 = X.to(dtype=torch.float64)
    y64 = Y.to(dtype=torch.float64)
    xc = x64 - x64.mean(dim=0, keepdim=True)
    yc = y64 - y64.mean(dim=0, keepdim=True)

    n_samples, d_a = xc.shape
    d_b = yc.shape[1]
    if n_samples < min(d_a, d_b):
        k_x = xc @ xc.T
        k_y = yc @ yc.T
        num = (k_x * k_y).sum()
        denom = torch.linalg.norm(k_x) * torch.linalg.norm(k_y) + 1e-12
    else:
        cross = xc.T @ yc
        num = (cross * cross).sum()
        denom = torch.linalg.norm(xc.T @ xc) * torch.linalg.norm(yc.T @ yc) + 1e-12
    return max(0.0, min(1.0, float((num / denom).item())))


def retrieval_metrics(Y_hat: Tensor, Y_true: Tensor) -> dict[str, float]:
    """Evaluate cosine Top-1, Top-5 retrieval accuracy, mean cosine, and relative L2 error."""
    _validate_paired_2d(Y_hat, Y_true)
    if Y_hat.shape[1] != Y_true.shape[1]:
        raise ValueError(
            f"Feature dim mismatch: Y_hat={tuple(Y_hat.shape)}, Y_true={tuple(Y_true.shape)}."
        )
    yh64 = Y_hat.to(dtype=torch.float64)
    yt64 = Y_true.to(device=yh64.device, dtype=torch.float64)
    yh_norm = F.normalize(yh64, dim=-1, eps=1e-12)
    yt_norm = F.normalize(yt64, dim=-1, eps=1e-12)

    n = yh64.shape[0]
    k_top = min(5, n)
    top1_hits = 0
    top5_hits = 0
    cos_sum = 0.0

    chunk_size = 1024
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sim = yh_norm[start:end] @ yt_norm.T
        targets = torch.arange(start, end, device=yh64.device)
        cos_sum += float(sim[torch.arange(end - start, device=yh64.device), targets].sum().item())
        top1_hits += int((sim.argmax(dim=1) == targets).sum().item())
        topk_idx = sim.topk(k_top, dim=1).indices
        top5_hits += int((topk_idx == targets.unsqueeze(1)).any(dim=1).sum().item())

    rel_l2 = float((torch.linalg.norm(yh64 - yt64) / (torch.linalg.norm(yt64) + 1e-12)).item())
    return {
        "top1": top1_hits / float(n),
        "top5": top5_hits / float(n),
        "mean_cosine": cos_sum / float(n),
        "rel_l2_error": rel_l2,
    }


__all__ = [
    "ProcrustesChart",
    "compose_charts",
    "compute_nullspace_basis",
    "fit_orthogonal_procrustes",
    "linear_cka",
    "retrieval_metrics",
]
