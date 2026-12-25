"""Frustrated 3-J kagome lattice coupling and analytical 9-point Laplacian.

Implements sparse ``O(N)`` exchange operators in ``fp32`` with three distinct
bond couplings ``(J_R, J_G, J_B)`` across explicit scale bands ``z_0, z_1, ...``
and a parameter-free isotropic 9-point finite-difference Laplacian.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

BoundaryMode = Literal["periodic", "neumann"]


@dataclass
class KagomeTopology:
    """Directed edge lists and metadata for a 3-sublattice kagome lattice."""

    lx: int
    ly: int
    periodic: bool
    num_sites: int
    # Each entry maps color -> (src, dst, is_down_triangle) directed tensors.
    edges_r: tuple[Tensor, Tensor, Tensor]
    edges_g: tuple[Tensor, Tensor, Tensor]
    edges_b: tuple[Tensor, Tensor, Tensor]
    # Triangle indices of shape (num_triangles, 3) for frustration diagnostics.
    triangles: Tensor


def _site_index(u: int, v: int, sub: int, lx: int, ly: int) -> int:
    return ((u % lx) * ly + (v % ly)) * 3 + sub


def build_kagome_edges(lx: int, ly: int, periodic: bool = True) -> KagomeTopology:
    """Construct a ``3 * lx * ly`` kagome lattice with R/G/B 3-J bond colors.

    Up-triangles (intra-cell ``(u, v)``):
    - ``A(u,v) - B(u,v)`` [R]
    - ``B(u,v) - C(u,v)`` [G]
    - ``C(u,v) - A(u,v)`` [B]

    Down-triangles (inter-cell):
    - ``B(u,v) - A(u+1, v)`` [R]
    - ``C(u,v) - A(u, v+1)`` [B]
    - ``B(u,v) - C(u+1, v-1)`` [G]
    """
    if lx < 1 or ly < 1:
        raise ValueError(f"Lattice dimensions must be >= 1, got lx={lx}, ly={ly}.")
    if periodic and (lx < 3 or ly < 3):
        raise ValueError(
            f"Periodic simple kagome graph requires lx>=3, ly>=3 to avoid multi-edges; "
            f"got lx={lx}, ly={ly}."
        )

    num_sites = 3 * lx * ly
    buckets: dict[str, tuple[list[int], list[int], list[float]]] = {
        "R": ([], [], []),
        "G": ([], [], []),
        "B": ([], [], []),
    }
    triangles: list[list[int]] = []

    def add_undirected(color: str, i: int, j: int, is_down: float) -> None:
        src, dst, flag = buckets[color]
        src.extend((i, j))
        dst.extend((j, i))
        flag.extend((is_down, is_down))

    for u in range(lx):
        for v in range(ly):
            a = _site_index(u, v, 0, lx, ly)
            b = _site_index(u, v, 1, lx, ly)
            c = _site_index(u, v, 2, lx, ly)

            # Intra-cell up-triangle
            add_undirected("R", a, b, 0.0)
            add_undirected("G", b, c, 0.0)
            add_undirected("B", c, a, 0.0)
            triangles.append([a, b, c])

            # Inter-cell down-triangle edges
            has_u_plus = periodic or (u + 1 < lx)
            has_v_plus = periodic or (v + 1 < ly)
            has_v_minus = periodic or (v - 1 >= 0)

            if has_u_plus:
                a_up = _site_index(u + 1, v, 0, lx, ly)
                add_undirected("R", b, a_up, 1.0)
            if has_v_plus:
                a_vp = _site_index(u, v + 1, 0, lx, ly)
                add_undirected("B", c, a_vp, 1.0)
            if has_u_plus and has_v_minus:
                c_um = _site_index(u + 1, v - 1, 2, lx, ly)
                add_undirected("G", b, c_um, 1.0)
                if has_u_plus:
                    a_up = _site_index(u + 1, v, 0, lx, ly)
                    triangles.append([a_up, b, c_um])

    def pack(color: str) -> tuple[Tensor, Tensor, Tensor]:
        src, dst, flag = buckets[color]
        return (
            torch.tensor(src, dtype=torch.long),
            torch.tensor(dst, dtype=torch.long),
            torch.tensor(flag, dtype=torch.float32),
        )

    return KagomeTopology(
        lx=lx,
        ly=ly,
        periodic=periodic,
        num_sites=num_sites,
        edges_r=pack("R"),
        edges_g=pack("G"),
        edges_b=pack("B"),
        triangles=torch.tensor(triangles, dtype=torch.long),
    )


class KagomeCoupling(nn.Module):
    """Single-scale frustrated 3-J kagome exchange operator in ``fp32``.

    Sign convention:
    ``H_ex,i = sum_c J_c * sum_{j in N_c(i)} s_j`` with energy
    ``E = -0.5 * sum_i s_i . H_ex,i``. Thus positive ``J`` is ferromagnetic
    and negative ``J`` is antiferromagnetic (frustrated on triangles).
    """

    def __init__(
        self,
        lx: int = 4,
        ly: int = 4,
        j_r: float = -1.0,
        j_g: float = -1.0,
        j_b: float = -1.0,
        breathing_ratio: float = 1.0,
        periodic: bool = True,
        learnable: bool = False,
    ) -> None:
        super().__init__()
        topo = build_kagome_edges(lx=lx, ly=ly, periodic=periodic)
        self.lx = topo.lx
        self.ly = topo.ly
        self.periodic = topo.periodic
        self.num_sites = topo.num_sites
        self.breathing_ratio = float(breathing_ratio)

        self.register_buffer("src_r", topo.edges_r[0])
        self.register_buffer("dst_r", topo.edges_r[1])
        self.register_buffer("down_r", topo.edges_r[2])
        self.register_buffer("src_g", topo.edges_g[0])
        self.register_buffer("dst_g", topo.edges_g[1])
        self.register_buffer("down_g", topo.edges_g[2])
        self.register_buffer("src_b", topo.edges_b[0])
        self.register_buffer("dst_b", topo.edges_b[1])
        self.register_buffer("down_b", topo.edges_b[2])
        self.register_buffer("triangles", topo.triangles)

        j_init = torch.tensor([float(j_r), float(j_g), float(j_b)], dtype=torch.float32)
        if learnable:
            self.j_rgb = nn.Parameter(j_init)
        else:
            self.register_buffer("j_rgb", j_init)

    def _edge_weights(self, is_down: Tensor, j_val: Tensor) -> Tensor:
        return j_val * torch.where(is_down > 0.5, self.breathing_ratio, 1.0)

    def effective_field(self, s: Tensor) -> Tensor:
        """Compute ``H_ex`` for spins ``s`` of shape ``(..., num_sites, 3)`` in ``fp32``."""
        if s.dtype != torch.float32:
            raise TypeError(f"KagomeCoupling expects float32 spins, got {s.dtype}.")
        if s.shape[-2] != self.num_sites or s.shape[-1] != 3:
            raise ValueError(
                f"Expected shape (..., {self.num_sites}, 3), got {tuple(s.shape)}."
            )

        lead = s.shape[:-2]
        flat = s.reshape(-1, self.num_sites, 3)
        out = torch.zeros_like(flat)

        j_rgb = self.j_rgb.to(device=s.device, dtype=torch.float32)
        for idx, (src, dst, is_down) in enumerate(
            (
                (self.src_r, self.dst_r, self.down_r),
                (self.src_g, self.dst_g, self.down_g),
                (self.src_b, self.dst_b, self.down_b),
            )
        ):
            w = self._edge_weights(is_down, j_rgb[idx]).view(1, -1, 1)
            contrib = flat.index_select(dim=1, index=src) * w
            out.index_add_(dim=1, index=dst, source=contrib)

        return out.reshape(*lead, self.num_sites, 3)

    def forward(self, s: Tensor) -> Tensor:
        return self.effective_field(s)

    def spin_energy(self, s: Tensor) -> Tensor:
        """Compute Heisenberg exchange energy ``-0.5 * sum_i s_i . H_ex,i`` per batch item."""
        h_ex = self.effective_field(s)
        return -0.5 * (s * h_ex).sum(dim=(-1, -2))

    def dense_coupling_matrix(self) -> Tensor:
        """Materialize the symmetric ``(N, N)`` coupling matrix for spectral diagnostics."""
        j_rgb = self.j_rgb.to(dtype=torch.float32)
        mat = torch.zeros((self.num_sites, self.num_sites), device=j_rgb.device, dtype=torch.float32)
        for idx, (src, dst, is_down) in enumerate(
            (
                (self.src_r, self.dst_r, self.down_r),
                (self.src_g, self.dst_g, self.down_g),
                (self.src_b, self.dst_b, self.down_b),
            )
        ):
            w = self._edge_weights(is_down, j_rgb[idx])
            mat.index_put_((dst, src), w, accumulate=True)
        return mat

    def degrees(self) -> Tensor:
        """Return undirected degree per site."""
        ones = torch.ones_like(self.dst_r, dtype=torch.long)
        deg = torch.zeros(self.num_sites, device=self.dst_r.device, dtype=torch.long)
        deg.index_add_(0, self.dst_r, ones)
        deg.index_add_(0, self.dst_g, torch.ones_like(self.dst_g, dtype=torch.long))
        deg.index_add_(0, self.dst_b, torch.ones_like(self.dst_b, dtype=torch.long))
        return deg

    def frustration_metrics(self, s: Tensor) -> dict[str, float]:
        """Compute mean triangle spin sum ``||s_a + s_b + s_c||`` and magnetization."""
        if s.shape[-2] != self.num_sites or s.shape[-1] != 3:
            raise ValueError(
                f"Expected shape (..., {self.num_sites}, 3), got {tuple(s.shape)}."
            )
        with torch.no_grad():
            flat = s.reshape(-1, self.num_sites, 3)
            tri_spins = flat.index_select(dim=1, index=self.triangles.reshape(-1)).reshape(
                flat.shape[0], self.triangles.shape[0], 3, 3
            )
            tri_sum = tri_spins.sum(dim=2)
            tri_norm = torch.linalg.vector_norm(tri_sum, ord=2, dim=-1)
            mag = torch.linalg.vector_norm(flat.mean(dim=1), ord=2, dim=-1)
            energy_per_site = float(self.spin_energy(flat).mean().item()) / self.num_sites
            return {
                "mean_triangle_spin_sum": float(tri_norm.mean().item()),
                "magnetization": float(mag.mean().item()),
                "energy_per_site": energy_per_site,
            }

    def classify_regime(self, s: Tensor) -> str:
        """Heuristically classify spin configuration as plateau, supersolid, or disordered."""
        m = self.frustration_metrics(s)
        tri = m["mean_triangle_spin_sum"]
        mag = m["magnetization"]
        if tri < 0.15 and mag < 0.15:
            return "frustrated_120_plateau"
        if mag > 0.45 and mag < 0.70 and tri > 0.5:
            return "magnetization_plateau"
        if tri >= 0.15 and tri <= 1.2 and mag >= 0.1 and mag <= 0.7:
            return "supersolid_mixed"
        if mag >= 0.85:
            return "ferromagnetic_locked"
        return "disordered"

    def memory_bytes(self) -> int:
        total = 0
        for p in self.parameters():
            total += p.numel() * p.element_size()
        for b in self.buffers():
            total += b.numel() * b.element_size()
        return total


class MultiScaleKagomeCoupling(nn.Module):
    """Multi-scale frustrated 3-J kagome exchange operator across ``S`` scale bands.

    Accepts spin tensors of shape ``(..., num_scales, num_sites, 3)`` and adds
    sparse inter-scale coupling ``J_z * (s^{b-1} + s^{b+1})``.
    """

    def __init__(
        self,
        lx: int = 4,
        ly: int = 4,
        num_scales: int = 3,
        j_rgb_per_scale: Sequence[tuple[float, float, float]] | None = None,
        j_z: float = 0.25,
        breathing_ratio: float = 1.0,
        periodic: bool = True,
        learnable: bool = False,
    ) -> None:
        super().__init__()
        if num_scales < 1:
            raise ValueError(f"num_scales must be >= 1, got {num_scales}.")
        if j_rgb_per_scale is None:
            j_rgb_per_scale = [(-1.0, -0.9, -1.1) for _ in range(num_scales)]
        if len(j_rgb_per_scale) != num_scales:
            raise ValueError(
                f"Expected {num_scales} (J_R, J_G, J_B) tuples, got {len(j_rgb_per_scale)}."
            )

        topo = build_kagome_edges(lx=lx, ly=ly, periodic=periodic)
        self.lx = topo.lx
        self.ly = topo.ly
        self.periodic = topo.periodic
        self.num_sites = topo.num_sites
        self.num_scales = int(num_scales)
        self.breathing_ratio = float(breathing_ratio)

        self.register_buffer("src_r", topo.edges_r[0])
        self.register_buffer("dst_r", topo.edges_r[1])
        self.register_buffer("down_r", topo.edges_r[2])
        self.register_buffer("src_g", topo.edges_g[0])
        self.register_buffer("dst_g", topo.edges_g[1])
        self.register_buffer("down_g", topo.edges_g[2])
        self.register_buffer("src_b", topo.edges_b[0])
        self.register_buffer("dst_b", topo.edges_b[1])
        self.register_buffer("down_b", topo.edges_b[2])
        self.register_buffer("triangles", topo.triangles)

        j_init = torch.tensor(j_rgb_per_scale, dtype=torch.float32)
        jz_init = torch.tensor(float(j_z), dtype=torch.float32)
        if learnable:
            self.j_rgb = nn.Parameter(j_init)
            self.j_z = nn.Parameter(jz_init)
        else:
            self.register_buffer("j_rgb", j_init)
            self.register_buffer("j_z", jz_init)

    def effective_field(self, s: Tensor) -> Tensor:
        """Compute multi-scale 3-J kagome exchange field for ``(..., S, N, 3)``."""
        if s.dtype != torch.float32:
            raise TypeError(f"MultiScaleKagomeCoupling expects float32 spins, got {s.dtype}.")
        if (
            s.ndim < 3
            or s.shape[-3] != self.num_scales
            or s.shape[-2] != self.num_sites
            or s.shape[-1] != 3
        ):
            raise ValueError(
                f"Expected shape (..., {self.num_scales}, {self.num_sites}, 3), got {tuple(s.shape)}."
            )

        lead = s.shape[:-3]
        flat = s.reshape(-1, self.num_scales, self.num_sites, 3)
        out = torch.zeros_like(flat)
        j_rgb = self.j_rgb.to(device=s.device, dtype=torch.float32)

        for idx, (src, dst, is_down) in enumerate(
            (
                (self.src_r, self.dst_r, self.down_r),
                (self.src_g, self.dst_g, self.down_g),
                (self.src_b, self.dst_b, self.down_b),
            )
        ):
            breath = torch.where(is_down > 0.5, self.breathing_ratio, 1.0)
            w = j_rgb[:, idx].view(1, self.num_scales, 1, 1) * breath.view(1, 1, -1, 1)
            contrib = flat.index_select(dim=2, index=src) * w
            out.index_add_(dim=2, index=dst, source=contrib)

        if self.num_scales > 1:
            jz = self.j_z.to(device=s.device, dtype=torch.float32)
            out[:, :-1] = out[:, :-1] + jz * flat[:, 1:]
            out[:, 1:] = out[:, 1:] + jz * flat[:, :-1]

        return out.reshape(*lead, self.num_scales, self.num_sites, 3)

    def forward(self, s: Tensor) -> Tensor:
        return self.effective_field(s)

    def spin_energy(self, s: Tensor) -> Tensor:
        h_ex = self.effective_field(s)
        return -0.5 * (s * h_ex).sum(dim=(-1, -2, -3))

    def dense_coupling_matrix(self, scale_idx: int = 0) -> Tensor:
        """Return the intra-scale symmetric ``(N, N)`` matrix for ``scale_idx``."""
        if not (0 <= scale_idx < self.num_scales):
            raise IndexError(f"scale_idx {scale_idx} out of range [0, {self.num_scales}).")
        j_row = self.j_rgb[scale_idx].to(dtype=torch.float32)
        mat = torch.zeros((self.num_sites, self.num_sites), device=j_row.device, dtype=torch.float32)
        for idx, (src, dst, is_down) in enumerate(
            (
                (self.src_r, self.dst_r, self.down_r),
                (self.src_g, self.dst_g, self.down_g),
                (self.src_b, self.dst_b, self.down_b),
            )
        ):
            breath = torch.where(is_down > 0.5, self.breathing_ratio, 1.0)
            w = j_row[idx] * breath
            mat.index_put_((dst, src), w, accumulate=True)
        return mat

    def memory_bytes(self) -> int:
        total = 0
        for p in self.parameters():
            total += p.numel() * p.element_size()
        for b in self.buffers():
            total += b.numel() * b.element_size()
        return total


class AnalyticalLaplacian9Pt(nn.Module):
    """Parameter-free isotropic 9-point finite-difference Laplacian in ``fp32``.

    Stencil:
    ``[[1, 4, 1], [4, -20, 4], [1, 4, 1]] / (6 * h^2)``
    """

    def __init__(self, h: float = 1.0, boundary: BoundaryMode = "periodic") -> None:
        super().__init__()
        if h <= 0.0:
            raise ValueError(f"Grid spacing h must be > 0, got {h}.")
        if boundary not in ("periodic", "neumann"):
            raise ValueError(
                f"Unsupported boundary mode {boundary!r}; expected 'periodic' or 'neumann'."
            )
        self.h = float(h)
        self.boundary: BoundaryMode = boundary
        self.scale = 1.0 / (6.0 * self.h * self.h)

    def forward(self, u: Tensor, channels_last: bool = False) -> Tensor:
        """Apply the 9-point Laplacian to ``(..., H, W)`` or ``(..., H, W, C)``."""
        if u.dtype != torch.float32:
            raise TypeError(f"AnalyticalLaplacian9Pt expects float32 input, got {u.dtype}.")

        if channels_last:
            if u.ndim < 3:
                raise ValueError("channels_last=True requires at least 3 dims (..., H, W, C).")
            x = u.movedim(-1, -3)
        else:
            if u.ndim < 2:
                raise ValueError("Expected at least 2 dims (..., H, W).")
            x = u

        if self.boundary == "periodic":
            n = torch.roll(x, shifts=1, dims=-2)
            s = torch.roll(x, shifts=-1, dims=-2)
            w = torch.roll(x, shifts=1, dims=-1)
            e = torch.roll(x, shifts=-1, dims=-1)
            nw = torch.roll(n, shifts=1, dims=-1)
            ne = torch.roll(n, shifts=-1, dims=-1)
            sw = torch.roll(s, shifts=1, dims=-1)
            se = torch.roll(s, shifts=-1, dims=-1)
            lap = (4.0 * (n + s + w + e) + (nw + ne + sw + se) - 20.0 * x) * self.scale
        else:
            lead_shape = x.shape[:-2]
            h_dim, w_dim = x.shape[-2], x.shape[-1]
            padded = F.pad(
                x.reshape(-1, 1, h_dim, w_dim),
                pad=(1, 1, 1, 1),
                mode="replicate",
            ).reshape(*lead_shape, h_dim + 2, w_dim + 2)
            c = padded[..., 1:-1, 1:-1]
            n = padded[..., :-2, 1:-1]
            s = padded[..., 2:, 1:-1]
            w = padded[..., 1:-1, :-2]
            e = padded[..., 1:-1, 2:]
            nw = padded[..., :-2, :-2]
            ne = padded[..., :-2, 2:]
            sw = padded[..., 2:, :-2]
            se = padded[..., 2:, 2:]
            lap = (4.0 * (n + s + w + e) + (nw + ne + sw + se) - 20.0 * c) * self.scale

        if channels_last:
            return lap.movedim(-3, -1)
        return lap

    def memory_bytes(self) -> int:
        return 0
