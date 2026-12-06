"""Coupled Optical Operator A(u, H), Exact Adjoint A^T, Polar PSF Basis,
and Multi-SNR Overlapping Tile-FFT Spectral Proximal Solver (v6).
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from sim_liquid_lens import _normalized_grid_torch, fisheye_sensor_to_target_torch
from src.geometry import FisheyeParams


def precompute_nominal_taps(
    g_0: FisheyeParams,
    sensor_hw: Tuple[int, int],
    psf_radius: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute exact nominal target coordinates [K2, Hs, Ws, 2] for each sensor 5x5 tap."""
    hs, ws = sensor_hw
    p_base = _normalized_grid_torch(hs, ws, device, dtype)
    dx_s = 2.0 / ws
    dy_s = 2.0 / hs
    off_1d = torch.arange(-psf_radius, psf_radius + 1, device=device, dtype=dtype)
    oy, ox = torch.meshgrid(off_1d, off_1d, indexing="ij")
    offs = torch.stack([ox * dx_s, oy * dy_s], dim=-1).reshape(-1, 2)
    p_taps = p_base.unsqueeze(0) + offs.view(-1, 1, 1, 2)
    return fisheye_sensor_to_target_torch(p_taps, g_0)


def build_polar_psf_basis(
    er_s: torch.Tensor,
    psf_radius: int = 2,
) -> torch.Tensor:
    """Build Jacobian/polar-aligned, strictly zero-sum & zero-centroid PSF basis [B, 6, K2, Hs, Ws]."""
    b, hs, ws, _ = er_s.shape
    device, dtype = er_s.device, er_s.dtype
    et_s = torch.stack([-er_s[..., 1], er_s[..., 0]], dim=-1)

    off_1d = torch.arange(-psf_radius, psf_radius + 1, device=device, dtype=dtype)
    oy, ox = torch.meshgrid(off_1d, off_1d, indexing="ij")
    offs = torch.stack([ox, oy], dim=-1).reshape(-1, 2)

    u_r = torch.einsum("bhwc,kc->bhwk", er_s, offs)
    u_t = torch.einsum("bhwc,kc->bhwk", et_s, offs)
    r2 = u_r * u_r + u_t * u_t

    modes = torch.stack([
        r2,
        u_r * u_r - u_t * u_t,
        u_r * u_t,
        u_r * r2,
        u_t * r2,
        r2 * r2,
    ], dim=1)  # [B, 6, Hs, Ws, K2]

    ones = torch.ones_like(offs[:, 0])
    basis_3 = torch.stack([ones, offs[:, 0], offs[:, 1]], dim=0)
    q, _ = torch.linalg.qr(basis_3.T)
    modes = modes - (modes @ q) @ q.T
    norm = torch.sqrt((modes * modes).sum(dim=-1, keepdim=True).clamp_min(1e-12))
    modes = modes / norm
    return modes.permute(0, 1, 4, 2, 3)


def apply_local_psf(z: torch.Tensor, H_psf: torch.Tensor) -> torch.Tensor:
    """Apply spatially-varying 5x5 RGB PSF H_psf [B, 3, 25, Hs, Ws] to [B, 3*M, Hs, Ws]."""
    b, cm, hs, ws = z.shape
    m = cm // 3
    z_unf = F.unfold(z, kernel_size=5, padding=2).reshape(b, 3, m, 25, hs, ws)
    return (z_unf * H_psf.unsqueeze(2)).sum(dim=3).reshape(b, cm, hs, ws)


def tile_fft_wiener(
    rhs: torch.Tensor,
    H_psf: torch.Tensor,
    lam: torch.Tensor,
    tile: int = 8,
    pad: int = 8,
) -> torch.Tensor:
    """Closed-form Overlapping Tile-FFT Wiener solver across M stacked RGB images.

    Solves (H^T H + lam_m I)^{-1} H^T rhs_m per overlapping local isoplanatic patch (8x8 center, P=24).
    """
    b, cm, hs, ws = rhs.shape
    m = cm // 3
    nh, nw = hs // tile, ws // tile
    p_sz = tile + 2 * pad

    yp = F.pad(rhs, (pad, pad, pad, pad), mode="reflect")
    patches = yp.unfold(2, p_sz, tile).unfold(3, p_sz, tile)  # [B, M*3, nh, nw, P, P]
    patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(b, nh, nw, m, 3, p_sz, p_sz)
    yf = torch.fft.rfft2(patches)

    H_t = (
        H_psf.reshape(b, 3, 5, 5, nh, tile, nw, tile)
        .mean(dim=(5, 7))
        .permute(0, 4, 5, 1, 2, 3)
    )  # [B, nh, nw, 3, 5, 5]
    ker = rhs.new_zeros((b, nh, nw, 3, p_sz, p_sz))
    ker[..., :5, :5] = H_t.flip(-2, -1)
    ker = torch.roll(ker, shifts=(-2, -2), dims=(-2, -1))
    hf = torch.fft.rfft2(ker).unsqueeze(3)  # [B, nh, nw, 1, 3, P, P//2+1]

    lam_t = (
        lam.reshape(b, m, 3, nh, tile, nw, tile)
        .mean(dim=(4, 6))
        .permute(0, 3, 4, 1, 2)
        .reshape(b, nh, nw, m, 3, 1, 1)
    )
    wf = hf.conj() / (hf.abs().square() + lam_t.clamp_min(1e-5))
    x_patches = torch.fft.irfft2(wf * yf, s=(p_sz, p_sz))
    center = x_patches[..., pad : pad + tile, pad : pad + tile]
    return center.reshape(b, nh, nw, cm, tile, tile).permute(0, 3, 1, 4, 2, 5).reshape(b, cm, hs, ws)


def _apply_psf_grouped(z: torch.Tensor, H_psf: torch.Tensor) -> torch.Tensor:
    """Apply spatially-varying 5x5 PSF H_psf [B, 3, 25, Hs, Ws] to stacked [B, M*3, Hs, Ws]."""
    b, cm, hs, ws = z.shape
    m = cm // 3
    z_unf = F.unfold(z, kernel_size=5, padding=2).reshape(b, m, 3, 25, hs, ws)
    return (z_unf * H_psf.unsqueeze(1)).sum(dim=3).reshape(b, cm, hs, ws)


def _apply_psf_grouped_T(r: torch.Tensor, H_psf: torch.Tensor) -> torch.Tensor:
    """Exact adjoint of _apply_psf_grouped on stacked [B, M*3, Hs, Ws]."""
    b, cm, hs, ws = r.shape
    m = cm // 3
    contrib = (r.reshape(b, m, 3, 1, hs, ws) * H_psf.unsqueeze(1)).reshape(b, cm * 25, hs * ws)
    return F.fold(contrib, output_size=(hs, ws), kernel_size=5, padding=2)


def fft_precond_cg(
    rhs: torch.Tensor,
    H_psf: torch.Tensor,
    lam: torch.Tensor,
    n_cg: int = 1,
    tile: int = 8,
    pad: int = 8,
) -> torch.Tensor:
    """Dual Spectral-Spatial Solver: Tile-FFT Fourier Preconditioner + n_cg pixel-exact spatial CG steps.

    Combines O(1) Fourier multi-band inversion (eliminating slow spatial CG convergence) with
    pixel-exact spatially-varying 5x5 H_psf^T H_psf residual correction (eliminating isoplanatic
    tile-boundary seams across the distorted outer periphery).
    """
    z = tile_fft_wiener(rhs, H_psf, lam, tile=tile, pad=pad)
    if n_cg <= 0:
        return z
    lam_c = lam.clamp_min(1e-5)
    b_vec = _apply_psf_grouped_T(rhs, H_psf)
    Az = _apply_psf_grouped_T(_apply_psf_grouped(z, H_psf), H_psf) + lam_c * z
    r = b_vec - Az
    p = r
    rsold = (r * r).sum(dim=(-2, -1), keepdim=True)
    for _ in range(n_cg):
        Ap = _apply_psf_grouped_T(_apply_psf_grouped(p, H_psf), H_psf) + lam_c * p
        alpha = rsold / (p * Ap).sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        z = z + alpha * p
        r = r - alpha * Ap
        if n_cg > 1:
            rsnew = (r * r).sum(dim=(-2, -1), keepdim=True)
            p = r + (rsnew / rsold.clamp_min(1e-8)) * p
            rsold = rsnew
    return z


def _bilinear_corners(grid: torch.Tensor, ht: int, wt: int):
    px = (grid[..., 0] + 1.0) * (wt * 0.5) - 0.5
    py = (grid[..., 1] + 1.0) * (ht * 0.5) - 0.5

    x0 = torch.floor(px).long()
    y0 = torch.floor(py).long()
    fx = px - x0.to(grid.dtype)
    fy = py - y0.to(grid.dtype)
    x1 = x0 + 1
    y1 = y0 + 1

    v_x0 = (x0 >= 0) & (x0 < wt)
    v_x1 = (x1 >= 0) & (x1 < wt)
    v_y0 = (y0 >= 0) & (y0 < ht)
    v_y1 = (y1 >= 0) & (y1 < ht)

    cx0 = x0.clamp(0, wt - 1)
    cx1 = x1.clamp(0, wt - 1)
    cy0 = y0.clamp(0, ht - 1)
    cy1 = y1.clamp(0, ht - 1)

    w00 = ((1.0 - fx) * (1.0 - fy)) * (v_x0 & v_y0).to(grid.dtype)
    w01 = (fx * (1.0 - fy)) * (v_x1 & v_y0).to(grid.dtype)
    w10 = ((1.0 - fx) * fy) * (v_x0 & v_y1).to(grid.dtype)
    w11 = (fx * fy) * (v_x1 & v_y1).to(grid.dtype)

    return (cy0 * wt + cx0, cy0 * wt + cx1, cy1 * wt + cx0, cy1 * wt + cx1), (w00, w01, w10, w11)


class CoupledOpticalOperator(nn.Module):
    """Differentiable coupled forward A(u, H) and exact adjoint A^T(u, H)."""

    def __init__(self, target_hw: Tuple[int, int]):
        super().__init__()
        self.target_hw = target_hw

    def forward_op(
        self,
        x: torch.Tensor,
        u_taps: torch.Tensor,
        H: torch.Tensor,
        sensor_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, c, ht, wt = x.shape
        _, k2, hs, ws, _ = u_taps.shape
        grid = u_taps.reshape(b, k2 * hs, ws, 2)
        sampled = F.grid_sample(
            x, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        ).reshape(b, c, k2, hs, ws)
        if H.shape[1] == 1 and c > 1:
            H = H.expand(-1, c, -1, -1, -1)
        y_hat = (sampled * H).sum(dim=2)
        if sensor_valid is not None:
            y_hat = y_hat * sensor_valid
        return y_hat

    def adjoint_op(
        self,
        r: torch.Tensor,
        u_taps: torch.Tensor,
        H: torch.Tensor,
        sensor_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, c, hs, ws = r.shape
        k2 = u_taps.shape[1]
        ht, wt = self.target_hw
        if sensor_valid is not None:
            r = r * sensor_valid
        if H.shape[1] == 1 and c > 1:
            H = H.expand(-1, c, -1, -1, -1)

        w_r = (r.unsqueeze(2) * H).reshape(b, c, k2 * hs * ws)
        grid = u_taps.reshape(b, k2 * hs * ws, 2)
        (i00, i01, i10, i11), (w00, w01, w10, w11) = _bilinear_corners(grid, ht, wt)

        out = r.new_zeros((b, c, ht * wt))
        for idx, w in ((i00, w00), (i01, w01), (i10, w10), (i11, w11)):
            idx_c = idx.unsqueeze(1).expand(-1, c, -1)
            out.scatter_add_(2, idx_c, w_r * w.unsqueeze(1))
        return out.reshape(b, c, ht, wt)
