"""PureOmni-GS v5: Feature-Domain Multi-Wiener HQS Unfolding + Reparameterized Gaussian-Hermite Prior + Continuous 2DGS.

Unified Pure-Blood Architecture (Strictly Zero Learnable nn.Conv2d with kernel_size > 1):
  1. Module 0 (PhotometricFieldM0): Smooth illumination/vignetting + tilt field + MAD noise + glint mask.
  2. Soft-Prior Multi-Regime PSF & Smooth Micro-Warp Estimation (OmniLens++ paradigm):
     Pools 4 optical-regime PSFs from nominal H_0 with learned softmax residual correction and
     smooth continuous sub-pixel warp calibration.
  3. K=3 Feature-Domain Multi-Wiener HQS Unfolding at 128x128 sensor resolution:
     - Closed-form rfft2 Multi-Wiener quadratic subproblem (DC-preserving, ~1.8 ms)
     - Multi-scale ReparamGHUNet prior using Reparameterized Gaussian-Hermite basis DWConv
       (linearly combines 12 analytic 5x5 Gaussian-Hermite bases via matrix multiply before ONE
       fused cuDNN F.conv2d) and batched single-launch 1/2x Top-2 optical-regime MoE routing.
  4. Single-Render Continuous Anisotropic 2DGS Head (128x128 -> 256x256, GSASR paradigm):
     Predicts continuous anisotropic 2D Gaussians conditioned on sub-pixel coordinates and
     local fisheye Jacobian, rendering a single orthogonal high-pass refinement anchored at I_ewa.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_pureomni_gs import (
    _jacobian_t2s_px,
    _pointwise_mlp3,
    _separable_blur_2d,
    _target_polar_frame,
)
from model_pureomni_gs_v3 import PhotometricFieldM0


class FastNorm2d(nn.Module):
    """Single-kernel NCHW channel normalization via GroupNorm(1, C) (zero tensor permutes)."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.group_norm(x, 1, self.weight, self.bias, self.eps)


def _build_gauss_hermite_basis(sigmas: Tuple[float, ...]) -> torch.Tensor:
    """Construct [6*len(sigmas), 5, 5] normalized analytic 2nd-order Gaussian-Hermite filters."""
    off = torch.arange(-2, 3, dtype=torch.float32)
    filters: List[torch.Tensor] = []
    for sigma in sigmas:
        g0 = torch.exp(-0.5 * (off / sigma) ** 2)
        g0 = g0 / g0.sum().clamp_min(1e-8)

        g1 = -(off / (sigma ** 2)) * g0
        g1 = g1 - g1.mean()
        g1 = g1 / g1.abs().sum().clamp_min(1e-8)

        g2 = ((off ** 2 - sigma ** 2) / (sigma ** 4)) * g0
        g2 = g2 - (g2.sum() / g0.sum()) * g0
        g2 = g2 / g2.abs().sum().clamp_min(1e-8)

        G0 = torch.outer(g0, g0)
        Gx = torch.outer(g0, g1)
        Gy = torch.outer(g1, g0)
        Gxx = torch.outer(g0, g2)
        Gxy = torch.outer(g1, g1)
        Gyy = torch.outer(g2, g0)
        filters.extend([G0, Gx, Gy, Gxx, Gxy, Gyy])
    return torch.stack(filters, dim=0).contiguous()


class ReparamGaussHermiteDWConv2d(nn.Module):
    """Depthwise 5x5 conv whose kernel is strictly synthesized from analytic Gaussian-Hermite bases."""

    def __init__(self, channels: int, sigmas: Tuple[float, ...] = (0.85, 1.60)) -> None:
        super().__init__()
        self.channels = channels
        basis = _build_gauss_hermite_basis(sigmas)  # [n_b, 5, 5]
        n_b = basis.shape[0]
        self.register_buffer("basis_flat", basis.view(n_b, 25).contiguous(), persistent=False)
        coeff = torch.randn(channels, n_b) * 0.05
        coeff[:, 0] += 0.70
        if n_b > 6:
            coeff[:, 6] += 0.30
        self.coeff = nn.Parameter(coeff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k_eff = torch.mm(self.coeff.to(dtype=x.dtype), self.basis_flat.to(dtype=x.dtype)).view(
            self.channels, 1, 5, 5
        )
        return F.conv2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), k_eff, groups=self.channels)


class ReparamGHBlock(nn.Module):
    """NAFNet-style residual block with reparameterized Gaussian-Hermite basis DWConv & 1x1 mixing."""

    def __init__(self, dim: int, res_init: float = 0.35) -> None:
        super().__init__()
        self.norm1 = FastNorm2d(dim)
        self.pw_sp_in = nn.Conv2d(dim, 2 * dim, kernel_size=1, bias=True)
        self.gh_dw = ReparamGaussHermiteDWConv2d(2 * dim)
        self.sca = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.pw_sp_out = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.beta = nn.Parameter(torch.full((1, dim, 1, 1), res_init))

        self.norm2 = FastNorm2d(dim)
        self.pw_ffn_in = nn.Conv2d(dim, 2 * dim, kernel_size=1, bias=True)
        self.pw_ffn_out = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), res_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.gh_dw(self.pw_sp_in(self.norm1(x)))
        a, b = z.chunk(2, dim=1)
        z = a * b
        z = z * self.sca(F.adaptive_avg_pool2d(z, 1))
        x = x + self.pw_sp_out(z) * self.beta

        fa, fb = self.pw_ffn_in(self.norm2(x)).chunk(2, dim=1)
        x = x + self.pw_ffn_out(fa * fb) * self.gamma
        return x


class BatchedMoE4Experts(nn.Module):
    """Single-launch grouped 4-expert MoE block at 64x64 conditioned only on unit polar frame er_64."""

    def __init__(self, dim: int, res_init: float = 0.35) -> None:
        super().__init__()
        self.dim = dim
        self.pw_in = nn.Conv2d(4 * (dim + 2), 4 * 2 * dim, kernel_size=1, groups=4, bias=True)
        self.gh_dw = ReparamGaussHermiteDWConv2d(4 * 2 * dim)
        self.sca = nn.Conv2d(4 * dim, 4 * dim, kernel_size=1, groups=4, bias=True)
        self.pw_out = nn.Conv2d(4 * dim, 4 * dim, kernel_size=1, groups=4, bias=True)
        self.beta = nn.Parameter(torch.full((1, 4, dim, 1, 1), res_init))

    def forward(self, x_norm: torch.Tensor, w_m_64: torch.Tensor, er_64: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x_norm.shape
        x_cat = torch.cat([x_norm, er_64], dim=1).repeat(1, 4, 1, 1)  # [B, 4*(dim+2), H, W]
        z = self.gh_dw(self.pw_in(x_cat))
        a, b_gate = z.view(b, 4, 2 * self.dim, h, w).chunk(2, dim=2)
        z = (a * b_gate).reshape(b, 4 * self.dim, h, w)
        z = z * self.sca(F.adaptive_avg_pool2d(z, 1))
        out = self.pw_out(z).view(b, 4, self.dim, h, w)
        return (out * self.beta * w_m_64).sum(dim=1)


class ReparamGHUNet(nn.Module):
    """3-scale U-Net prior at 128x128 sensor resolution using single-block reparameterized GH stages."""

    def __init__(self, dims: Tuple[int, int, int] = (64, 96, 160), n_unroll: int = 3) -> None:
        super().__init__()
        d1, d2, d4 = dims
        self.stage_scale = nn.Parameter(torch.ones(n_unroll, 1, d1, 1, 1))
        self.stage_shift = nn.Parameter(torch.zeros(n_unroll, 1, d1, 1, 1))

        self.enc1 = ReparamGHBlock(d1, res_init=0.35)
        self.down1_ps = nn.PixelUnshuffle(2)
        self.down1_proj = nn.Conv2d(4 * d1, d2, kernel_size=1, bias=True)

        self.enc2 = ReparamGHBlock(d2, res_init=0.35)
        self.moe_norm = FastNorm2d(d2)
        self.moe_4 = BatchedMoE4Experts(d2, res_init=0.35)

        self.down2_ps = nn.PixelUnshuffle(2)
        self.down2_proj = nn.Conv2d(4 * d2, d4, kernel_size=1, bias=True)

        self.bot = ReparamGHBlock(d4, res_init=0.35)

        self.up2_proj = nn.Conv2d(d4, 4 * d2, kernel_size=1, bias=True)
        self.up2_ps = nn.PixelShuffle(2)
        self.up2_merge = nn.Conv2d(2 * d2, d2, kernel_size=1, bias=True)
        self.dec2 = ReparamGHBlock(d2, res_init=0.35)

        self.up1_proj = nn.Conv2d(d2, 4 * d1, kernel_size=1, bias=True)
        self.up1_ps = nn.PixelShuffle(2)
        self.up1_merge = nn.Conv2d(2 * d1, d1, kernel_size=1, bias=True)
        self.dec1 = ReparamGHBlock(d1, res_init=0.35)

        # Standard Kaiming init on out_proj + explicit 0.25 residual scale avoids tiny-init gradient vanishing
        self.out_proj = nn.Conv2d(d1, d1, kernel_size=1, bias=True)
        self.out_scale = nn.Parameter(torch.full((1, d1, 1, 1), 0.25))

    def forward(
        self,
        x: torch.Tensor,
        stage_idx: int,
        w_m_64: torch.Tensor,
        er_64: torch.Tensor,
    ) -> torch.Tensor:
        x_in = x * self.stage_scale[stage_idx] + self.stage_shift[stage_idx]
        x1 = self.enc1(x_in)

        x2 = self.enc2(self.down1_proj(self.down1_ps(x1)))
        x2_moe = x2 + self.moe_4(self.moe_norm(x2), w_m_64, er_64)

        x4 = self.bot(self.down2_proj(self.down2_ps(x2_moe)))

        u2 = self.up2_ps(self.up2_proj(x4))
        d2 = self.dec2(self.up2_merge(torch.cat([u2, x2_moe], dim=1)))

        u1 = self.up1_ps(self.up1_proj(d2))
        d1 = self.dec1(self.up1_merge(torch.cat([u1, x1], dim=1)))
        return self.out_proj(d1) * self.out_scale


def _psf2otf(h_5x5: torch.Tensor, pad_hw: Tuple[int, int]) -> torch.Tensor:
    """Convert [B, M, 5, 5] cross-correlation PSF to [B, M, 1, Hp, Wp//2+1] OTF for rfft2."""
    b, m, kh, kw = h_5x5.shape
    hp, wp = pad_hw
    h_conv = h_5x5.float().flip(-2, -1)
    pad = h_conv.new_zeros((b, m, hp, wp))
    pad[:, :, :kh, :kw] = h_conv
    pad = torch.roll(pad, shifts=(-(kh // 2), -(kw // 2)), dims=(-2, -1))
    return torch.fft.rfft2(pad).unsqueeze(2)


def _multi_wiener_rgb(
    y_clean: torch.Tensor,
    H_otf: torch.Tensor,
    w_m: torch.Tensor,
    rho_rgb: torch.Tensor,
    pad: int = 8,
) -> torch.Tensor:
    """DC-preserving closed-form Multi-Wiener RGB deconvolution at 128x128."""
    _, _, hs, ws = y_clean.shape
    hp, wp = hs + 2 * pad, ws + 2 * pad
    Y_fft = torch.fft.rfft2(F.pad(y_clean.float(), (pad, pad, pad, pad), mode="reflect")).unsqueeze(1)
    num = H_otf.conj() * (Y_fft - H_otf * Y_fft)
    den = (H_otf.real * H_otf.real + H_otf.imag * H_otf.imag) + rho_rgb.float().clamp_min(1e-3)
    dy_m = torch.fft.irfft2(num / den, s=(hp, wp))[..., pad : pad + hs, pad : pad + ws]
    return (y_clean.float() + (w_m.float() * dy_m).sum(dim=1)).to(dtype=y_clean.dtype)


def _multi_wiener_hqs_step(
    Z: torch.Tensor,
    F_y_fft: torch.Tensor,
    H_otf: torch.Tensor,
    w_m: torch.Tensor,
    rho: torch.Tensor,
    pad: int = 8,
) -> torch.Tensor:
    """DC-preserving closed-form Feature-Domain Multi-Wiener HQS quadratic subproblem."""
    _, _, hs, ws = Z.shape
    hp, wp = hs + 2 * pad, ws + 2 * pad
    Z_fft = torch.fft.rfft2(F.pad(Z.float(), (pad, pad, pad, pad), mode="reflect")).unsqueeze(1)
    num = H_otf.conj() * (F_y_fft - H_otf * Z_fft)
    den = (H_otf.real * H_otf.real + H_otf.imag * H_otf.imag) + rho.float().clamp_min(1e-3)
    dF_m = torch.fft.irfft2(num / den, s=(hp, wp))[..., pad : pad + hs, pad : pad + ws]
    return (Z.float() + (w_m.float() * dF_m).sum(dim=1)).to(dtype=Z.dtype)


def _multi_psf_blur(
    x_s: torch.Tensor,
    h_m: torch.Tensor,
    w_m: torch.Tensor,
) -> torch.Tensor:
    """Apply M spatially-varying 5x5 PSFs using one grouped conv2d and blend by w_m."""
    b, c, hs, ws = x_s.shape
    m = h_m.shape[1]
    weight = (
        h_m.to(dtype=x_s.dtype)
        .unsqueeze(2)
        .expand(b, m, c, 5, 5)
        .permute(0, 2, 1, 3, 4)
        .reshape(b * c * m, 1, 5, 5)
    )
    x_pad = F.pad(x_s.reshape(1, b * c, hs, ws), (2, 2, 2, 2), mode="reflect")
    y_m = F.conv2d(x_pad, weight, groups=b * c).view(b, c, m, hs, ws).permute(0, 2, 1, 3, 4)
    return (y_m * w_m).sum(dim=1)


def _fast_aniso_2dgs_splat(
    dmu_rt: torch.Tensor,
    sig_rt: torch.Tensor,
    ang_rel: torch.Tensor,
    alpha: torch.Tensor,
    rgb: torch.Tensor,
    er: torch.Tensor,
    s_mip: float,
    stride_px: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized 3x3 continuous anisotropic 2D Gaussian splat (zero Python loops)."""
    b, _, h, w = dmu_rt.shape
    device, dtype = rgb.device, rgb.dtype

    phi = torch.atan2(er[:, 1:2], er[:, 0:1]) + ang_rel
    cp = torch.cos(phi)
    sp = torch.sin(phi)

    dmu_x = dmu_rt[:, 0:1] * er[:, 0:1] - dmu_rt[:, 1:2] * er[:, 1:2]
    dmu_y = dmu_rt[:, 0:1] * er[:, 1:2] + dmu_rt[:, 1:2] * er[:, 0:1]

    mip_u = s_mip / float(stride_px)
    lam_r = (sig_rt[:, 0:1] / float(stride_px)) ** 2 + mip_u * mip_u
    lam_t = (sig_rt[:, 1:2] / float(stride_px)) ** 2 + mip_u * mip_u

    s_xx = cp * cp * lam_r + sp * sp * lam_t
    s_yy = sp * sp * lam_r + cp * cp * lam_t
    s_xy = cp * sp * (lam_r - lam_t)

    det = (s_xx * s_yy - s_xy * s_xy).clamp_min(1e-5)
    inv_xx = s_yy / det
    inv_yy = s_xx / det
    inv_xy = -s_xy / det

    geom_pack = torch.cat([dmu_x, dmu_y, inv_xx, inv_yy, inv_xy, alpha], dim=1)
    unf = F.unfold(F.pad(geom_pack, (1, 1, 1, 1), mode="replicate"), kernel_size=3).view(b, 6, 9, h, w)

    nb_ox, nb_oy = unf[:, 0], unf[:, 1]
    nb_ixx, nb_iyy, nb_ixy, nb_alpha = unf[:, 2], unf[:, 3], unf[:, 4], unf[:, 5]

    oy_t, ox_t = torch.meshgrid(
        torch.tensor([-1.0, 0.0, 1.0], device=device, dtype=dtype),
        torch.tensor([-1.0, 0.0, 1.0], device=device, dtype=dtype),
        indexing="ij",
    )
    rel_x = -ox_t.reshape(1, 9, 1, 1) - nb_ox
    rel_y = -oy_t.reshape(1, 9, 1, 1) - nb_oy

    qform = (nb_ixx * rel_x * rel_x + 2.0 * nb_ixy * rel_x * rel_y + nb_iyy * rel_y * rel_y).clamp(0.0, 24.0)
    kern = torch.exp(-0.5 * qform)

    kern_sum = kern.sum(dim=1, keepdim=True).clamp_min(1e-6)
    alpha_tilde = (nb_alpha * (kern / kern_sum)).sum(dim=1, keepdim=True).clamp(0.0, 0.995)

    w_a = (nb_alpha * kern).clamp_min(1e-8)
    norm_w = w_a / w_a.sum(dim=1, keepdim=True).clamp_min(1e-6)

    rgb_unf = F.unfold(F.pad(rgb, (1, 1, 1, 1), mode="replicate"), kernel_size=3).view(b, 3, 9, h, w)
    rendered_rgb = (rgb_unf * norm_w.unsqueeze(1)).sum(dim=2)
    return alpha_tilde, rendered_rgb


class Continuous2DGSHead(nn.Module):
    """Single-Render Continuous Anisotropic 2DGS Super-Resolution & Undistortion Head (128 -> 256)."""

    def __init__(self, feat_dim: int = 64, hidden_dim: int = 48, s_mip: float = 0.35) -> None:
        super().__init__()
        self.s_mip = s_mip
        in_ch = feat_dim + 3 + 2 + 1 + 2 + 2 + 1 + 1  # 76
        self.proj_in = nn.Conv2d(in_ch, hidden_dim, kernel_size=1, bias=True)
        self.refine = ReparamGHBlock(hidden_dim, res_init=0.35)

        self.head_0 = nn.Conv2d(hidden_dim, 9, kernel_size=1, bias=True)
        self.head_1 = nn.Conv2d(hidden_dim, 9, kernel_size=1, bias=True)
        for hd in (self.head_0, self.head_1):
            nn.init.normal_(hd.weight, std=5e-3)
            nn.init.zeros_(hd.bias)

    def forward(
        self,
        Z_s: torch.Tensor,
        y_w_res: torch.Tensor,
        p_t2s_cal: torch.Tensor,
        er_1x: torch.Tensor,
        er_2x: torch.Tensor,
        sig_t: torch.Tensor,
        mspec_t: torch.Tensor,
        sensor_hw: Tuple[int, int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        hs, ws = sensor_hw
        _, _, ht, wt = er_1x.shape

        xs = (p_t2s_cal[..., 0] + 1.0) * (0.5 * ws) - 0.5
        ys = (p_t2s_cal[..., 1] + 1.0) * (0.5 * hs) - 0.5
        frac_xy = torch.stack([xs - xs.round(), ys - ys.round()], dim=1)

        j_mat = _jacobian_t2s_px(p_t2s_cal, hs, ws)
        j00, j01 = j_mat[:, 0, 0], j_mat[:, 0, 1]
        j10, j11 = j_mat[:, 1, 0], j_mat[:, 1, 1]
        log_jdet = torch.log((j00 * j11 - j01 * j10).abs().clamp(1e-3, 16.0)).unsqueeze(1)
        j_aniso = torch.stack([j00 - j11, j01 + j10], dim=1).clamp(-4.0, 4.0)

        Z_t = F.grid_sample(Z_s, p_t2s_cal, mode="bilinear", padding_mode="border", align_corners=False)
        y_w_t = F.grid_sample(y_w_res, p_t2s_cal, mode="bilinear", padding_mode="zeros", align_corners=False)

        feats = torch.cat([Z_t, y_w_t, frac_xy, log_jdet, j_aniso, er_1x, sig_t, mspec_t], dim=1)
        h_256 = self.refine(self.proj_in(feats))
        h_128 = F.avg_pool2d(h_256, 2)

        p0 = self.head_0(h_256)
        a0, c0 = _fast_aniso_2dgs_splat(
            dmu_rt=0.85 * torch.tanh(p0[:, 0:2]),
            sig_rt=0.22 + (1.00 - 0.22) * torch.sigmoid(p0[:, 2:4]),
            ang_rel=1.2 * torch.tanh(p0[:, 4:5]),
            alpha=0.005 + (0.70 - 0.005) * torch.sigmoid(p0[:, 5:6] - 1.0),
            rgb=0.50 * torch.tanh(p0[:, 6:9]),
            er=er_1x,
            s_mip=self.s_mip,
            stride_px=1,
        )

        p1 = self.head_1(h_128)
        a1, c1 = _fast_aniso_2dgs_splat(
            dmu_rt=0.85 * torch.tanh(p1[:, 0:2]),
            sig_rt=0.80 + (2.50 - 0.80) * torch.sigmoid(p1[:, 2:4]),
            ang_rel=1.2 * torch.tanh(p1[:, 4:5]),
            alpha=0.005 + (0.55 - 0.005) * torch.sigmoid(p1[:, 5:6] - 1.0),
            rgb=0.30 * torch.tanh(p1[:, 6:9]),
            er=er_2x,
            s_mip=self.s_mip,
            stride_px=2,
        )
        a1_up = F.interpolate(a1, size=(ht, wt), mode="bilinear", align_corners=False)
        c1_up = F.interpolate(c1, size=(ht, wt), mode="bilinear", align_corners=False)

        O_rgb = a0 * c0 + (1.0 - a0) * a1_up * c1_up
        T_final = (1.0 - a0) * (1.0 - a1_up)
        O_rgb_hp = O_rgb - _separable_blur_2d(O_rgb, sigma=12.0, radius=14)
        return O_rgb_hp, T_final


class PureOmniGSv5(nn.Module):
    """PureOmni-GS v5: Feature-Domain Multi-Wiener HQS Unfolding + Single Continuous 2DGS SR."""

    def __init__(
        self,
        target_hw: Tuple[int, int] = (256, 256),
        feat_dim: int = 64,
        unet_dims: Tuple[int, int, int] = (64, 96, 160),
        gs_hidden_dim: int = 48,
        n_unroll: int = 3,
        s_mip: float = 0.35,
    ) -> None:
        super().__init__()
        self.target_hw = target_hw
        self.feat_dim = feat_dim
        self.n_unroll = n_unroll

        ht, wt = target_hw
        _, er_1x, _ = _target_polar_frame(ht, wt, torch.device("cpu"), torch.float32)
        _, er_2x, _ = _target_polar_frame(ht // 2, wt // 2, torch.device("cpu"), torch.float32)
        self.register_buffer("er_1x_buf", er_1x, persistent=False)
        self.register_buffer("er_2x_buf", er_2x, persistent=False)

        self.module0 = PhotometricFieldM0()

        self.tile_router = nn.Sequential(
            nn.Linear(4, 16),
            nn.GELU(),
            nn.Linear(16, 4),
        )
        nn.init.normal_(self.tile_router[-1].weight, std=0.05)
        nn.init.zeros_(self.tile_router[-1].bias)

        # Soft-prior multi-regime PSF residual correction (4 regimes x 25 taps)
        self.psf_res_mlp = nn.Sequential(
            nn.Linear(8, 32),
            nn.GELU(),
            nn.Linear(32, 25),
        )
        nn.init.normal_(self.psf_res_mlp[-1].weight, std=1e-3)
        nn.init.zeros_(self.psf_res_mlp[-1].bias)

        # Smooth micro-warp calibration on sensor grid
        self.warp_net = _pointwise_mlp3(11, 32, 2)
        nn.init.normal_(self.warp_net[-1].weight, std=1e-3)
        nn.init.zeros_(self.warp_net[-1].bias)

        # Direct RGB Multi-Wiener preview parameters
        self.rgb_rho_mu = nn.Parameter(torch.full((1, 4, 3, 1, 1), -1.8))
        self.rgb_rho_lam = nn.Parameter(torch.full((1, 4, 3, 1, 1), -2.5))

        # Sensor feature encoder stem
        self.stem_in = nn.Conv2d(12, feat_dim, kernel_size=1, bias=True)
        self.stem_gh = ReparamGaussHermiteDWConv2d(feat_dim)
        self.stem_out = nn.Conv2d(feat_dim, feat_dim, kernel_size=1, bias=True)

        # Learnable per-stage, per-regime, per-channel HQS quadratic penalties
        self.mu_param = nn.Parameter(torch.full((n_unroll, 1, 4, feat_dim, 1, 1), -1.8))
        self.lam_param = nn.Parameter(torch.full((n_unroll, 1, 4, feat_dim, 1, 1), -2.5))

        self.prior_unet = ReparamGHUNet(dims=unet_dims, n_unroll=n_unroll)

        self.aux_heads = nn.ModuleList([
            nn.Conv2d(feat_dim, 3, kernel_size=1, bias=True) for _ in range(max(0, n_unroll - 1))
        ])
        for ah in self.aux_heads:
            nn.init.normal_(ah.weight, std=5e-3)
            nn.init.zeros_(ah.bias)

        self.gs_head = Continuous2DGSHead(feat_dim=feat_dim, hidden_dim=gs_hidden_dim, s_mip=s_mip)

    @staticmethod
    def _unpack_nominal_h0(H_0: torch.Tensor, er_s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, _, k2, _, _ = H_0.shape
        device, dtype = H_0.device, H_0.dtype
        off_1d = torch.arange(-2, 3, device=device, dtype=dtype)
        oy, ox = torch.meshgrid(off_1d, off_1d, indexing="ij")
        offs = torch.stack([ox, oy], dim=-1).reshape(k2, 2)

        h_lum = H_0.mean(dim=1)
        h_lum = h_lum / h_lum.sum(dim=1, keepdim=True).clamp_min(1e-6)
        er_hw = er_s if er_s.shape[-1] == 2 else er_s.permute(0, 2, 3, 1)
        et_hw = torch.stack([-er_hw[..., 1], er_hw[..., 0]], dim=-1)

        ur = (er_hw[..., 0:1] * offs[:, 0].view(1, 1, 1, k2) + er_hw[..., 1:2] * offs[:, 1].view(1, 1, 1, k2)).permute(0, 3, 1, 2)
        ut = (et_hw[..., 0:1] * offs[:, 0].view(1, 1, 1, k2) + et_hw[..., 1:2] * offs[:, 1].view(1, 1, 1, k2)).permute(0, 3, 1, 2)

        sig_r0 = torch.sqrt((h_lum * ur * ur).sum(dim=1, keepdim=True).clamp(0.10, 4.0))
        sig_t0 = torch.sqrt((h_lum * ut * ut).sum(dim=1, keepdim=True).clamp(0.10, 4.0))
        return h_lum, sig_r0, sig_t0

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        y_raw = batch["y"]
        H_0 = batch["H_0"]
        p_t2s = batch["p_t2s"]
        u_s2t = batch["u_s2t"]
        er_s_in = batch["er_s"]
        r_s = batch["r_s"]
        sv = batch["sensor_valid"].unsqueeze(1) if batch["sensor_valid"].ndim == 3 else batch["sensor_valid"]
        tv = batch["target_valid"].unsqueeze(1) if batch["target_valid"].ndim == 3 else batch["target_valid"]

        b, _, hs, ws = y_raw.shape
        er_s = er_s_in.permute(0, 3, 1, 2) if er_s_in.shape[-1] == 2 else er_s_in
        r_s_1 = r_s.unsqueeze(1) if r_s.ndim == 3 else r_s

        # 0) Module 0: Smooth illumination/vignetting + MAD noise + Glint mask
        m0 = self.module0(y_raw, sv, r_s_1)
        y_clean = m0["y_clean"]
        w_sat = m0["w_sat"]
        sigma_calib = m0["sigma_calib"]
        m_spec = m0["m_spec"]

        # 1) Optical-Regime Top-2 MoE Router on sensor (r_s^2 strictly isolated to router & Module 0)
        h0_lum, sr0, st0 = self._unpack_nominal_h0(H_0, er_s_in)
        inv_map = torch.cat([
            r_s_1 * r_s_1,
            torch.log((sr0 / st0.clamp_min(1e-3)).clamp(0.2, 5.0)),
            torch.log10((sigma_calib + 1e-4).reciprocal().clamp(1.0, 500.0)),
            m_spec,
        ], dim=1)
        tile_inv = F.avg_pool2d(inv_map, 8)
        sv_t8 = (F.avg_pool2d(sv, 8) > 0.25).float().permute(0, 2, 3, 1)

        logits = self.tile_router(tile_inv.permute(0, 2, 3, 1))
        probs = F.softmax(logits, dim=-1)
        _, top2_idx = torch.topk(probs, k=2, dim=-1)
        hard_mask = torch.zeros_like(probs).scatter_(-1, top2_idx, 1.0)
        sparse_w = probs * hard_mask
        sparse_w = sparse_w / sparse_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        w_grid = sparse_w.permute(0, 3, 1, 2)

        mean_load = (probs * sv_t8).sum(dim=(0, 1, 2)) / sv_t8.sum().clamp_min(1.0)
        moe_bal = ((mean_load - 0.25) ** 2).sum()

        w_m_s = F.interpolate(w_grid, size=(hs, ws), mode="bilinear", align_corners=False).unsqueeze(2)
        w_m_64 = F.interpolate(w_grid, size=(hs // 2, ws // 2), mode="bilinear", align_corners=False).unsqueeze(2)
        er_64 = F.avg_pool2d(er_s, 2)
        er_64 = er_64 / torch.linalg.norm(er_64, dim=1, keepdim=True).clamp_min(1e-4)

        # 2) Soft-Prior Multi-Regime PSF & Smooth Micro-Warp Calibration
        w_sv = w_m_s * sv.unsqueeze(1)
        w_den = w_sv.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-5)
        h_nom = (w_sv * h0_lum.unsqueeze(1)).sum(dim=(-2, -1)) / w_den.squeeze(-1).squeeze(-1)

        y_hf = y_clean - _separable_blur_2d(y_clean, sigma=1.5, radius=3)
        psf_ctx = torch.cat([y_clean, y_hf, sigma_calib, sr0, st0], dim=1)
        psf_stats = (w_sv * psf_ctx.unsqueeze(1)).sum(dim=(-2, -1)) / w_den.squeeze(-1).squeeze(-1)
        dh_logits = 0.5 * torch.tanh(self.psf_res_mlp(psf_stats[:, :, :8]))
        h_m = F.softmax(torch.log(h_nom.clamp_min(1e-5)) + dh_logits, dim=-1).view(b, 4, 5, 5)

        warp_in = torch.cat([sr0, st0, r_s_1, sigma_calib, m_spec, y_clean, y_hf], dim=1)
        dw_s = _separable_blur_2d(self.warp_net(warp_in), sigma=3.0, radius=4)
        dw_t = F.grid_sample(dw_s, p_t2s, mode="bilinear", padding_mode="border", align_corners=False)
        p_t2s_cal = (p_t2s + 0.025 * torch.tanh(dw_t).permute(0, 2, 3, 1)).clamp(-1.05, 1.05)
        u_s2t_cal = (u_s2t - 0.025 * torch.tanh(dw_s).permute(0, 2, 3, 1)).clamp(-1.05, 1.05)

        I_ewa = F.grid_sample(y_clean, p_t2s_cal, mode="bilinear", padding_mode="zeros", align_corners=False).clamp(0.0, 1.25) * tv

        # 3) Multi-Wiener RGB Preview + Sensor Feature Encoder Stem
        pad_w = 8
        hp, wp = hs + 2 * pad_w, ws + 2 * pad_w
        H_otf = _psf2otf(h_m, (hp, wp))

        sig_bar_norm = (
            (sigma_calib * sv).sum(dim=(2, 3), keepdim=True) / sv.sum(dim=(2, 3), keepdim=True).clamp_min(1.0) / 0.01
        ).clamp(0.05, 10.0)
        rho_rgb = F.softplus(self.rgb_rho_mu) + F.softplus(self.rgb_rho_lam) * sig_bar_norm.unsqueeze(1)
        y_wiener = _multi_wiener_rgb(y_clean, H_otf, w_m_s, rho_rgb, pad=pad_w) * sv
        y_w_res = (y_wiener - y_clean) * sv

        stem_in_map = torch.cat([y_clean, y_w_res, sigma_calib, m_spec, sr0, st0, er_s], dim=1)
        F_y = self.stem_out(self.stem_gh(self.stem_in(stem_in_map)))
        F_y_fft = torch.fft.rfft2(F.pad(F_y.float(), (pad_w, pad_w, pad_w, pad_w), mode="reflect")).unsqueeze(1)

        # 4) K=3 Feature-Domain Multi-Wiener HQS Unfolding at 128x128
        Z = F_y
        x_stages: List[torch.Tensor] = []
        l_cal_acc = y_raw.new_zeros(())

        for t in range(self.n_unroll):
            rho_t = (
                F.softplus(self.mu_param[t]) + F.softplus(self.lam_param[t]) * sig_bar_norm.unsqueeze(1)
            ).clamp_min(1e-3)
            X_data = _multi_wiener_hqs_step(Z, F_y_fft, H_otf, w_m_s, rho_t, pad=pad_w)
            Z = X_data + self.prior_unet(X_data, t, w_m_64, er_64)

            if t < self.n_unroll - 1:
                d_rgb_s = 0.45 * torch.tanh(self.aux_heads[t](Z))
                d_rgb_s_hp = d_rgb_s - _separable_blur_2d(d_rgb_s, sigma=6.0, radius=8)
                x_s_t = (y_clean + d_rgb_s_hp).clamp(0.0, 1.25) * sv
                x_t = (
                    F.grid_sample(x_s_t, p_t2s_cal, mode="bilinear", padding_mode="zeros", align_corners=False).clamp(0.0, 1.0)
                    * tv
                )
                x_stages.append(x_t)

                if self.training:
                    y_cl_t = _multi_psf_blur(x_s_t, h_m, w_m_s) * sv
                    diff_t = (y_cl_t - y_clean) * w_sat
                    l_cal_acc = l_cal_acc + torch.sqrt(diff_t * diff_t + 1e-6).sum() / (w_sat.sum() * 3.0 + 1e-6)

        # 5) Single-Render Continuous Anisotropic 2DGS Head (128x128 -> 256x256)
        er_1x_b = self.er_1x_buf.to(dtype=y_raw.dtype).expand(b, -1, -1, -1)
        er_2x_b = self.er_2x_buf.to(dtype=y_raw.dtype).expand(b, -1, -1, -1)

        sig_t = F.grid_sample(sigma_calib, p_t2s_cal, mode="bilinear", padding_mode="border", align_corners=False)
        mspec_t = F.grid_sample(m_spec, p_t2s_cal, mode="bilinear", padding_mode="zeros", align_corners=False)

        O_rgb_hp, T_final = self.gs_head(
            Z, y_w_res, p_t2s_cal, er_1x_b, er_2x_b, sig_t, mspec_t, (hs, ws)
        )
        x_hat = ((I_ewa + O_rgb_hp) * tv).clamp(0.0, 1.0)
        x_stages.append(x_hat)

        if self.training:
            x_hat_s = F.grid_sample(x_hat, u_s2t_cal, mode="bilinear", padding_mode="zeros", align_corners=False) * sv
            last_y_closure = _multi_psf_blur(x_hat_s, h_m, w_m_s) * sv
            diff_f = (last_y_closure - y_clean) * w_sat
            l_cal_acc = l_cal_acc + torch.sqrt(diff_f * diff_f + 1e-6).sum() / (w_sat.sum() * 3.0 + 1e-6)
            l_cal = l_cal_acc / float(max(1, self.n_unroll))
        else:
            last_y_closure = y_clean
            l_cal = y_raw.new_zeros(())

        return {
            "x_hat": x_hat,
            "x_stages": x_stages[::-1],
            "I_ewa": I_ewa,
            "y_clean": y_clean,
            "y_closure": last_y_closure,
            "w_sat": w_sat,
            "l_cal": l_cal,
            "moe_bal": moe_bal,
            "stats": {
                "T_final_mean": float(((T_final * tv).sum() / tv.sum().clamp_min(1.0)).item()),
                "active_1x_ratio": 1.0,
                "active_deep_ratio": 1.0,
                "cuda_bucket": 256,
            },
        }


class LogPhotometricFieldM0(nn.Module):
    """Module 0 v5.1: Closed-Form Per-Image Log-Polynomial Vignetting/Tilt Fit + Log-Domain Residual Field."""

    def __init__(self) -> None:
        super().__init__()
        self.retinex_gamma = nn.Parameter(torch.tensor(0.0))
        self.poly_gamma = nn.Parameter(torch.tensor(-4.0))
        self.photo_net = _pointwise_mlp3(11, 48, 3)
        nn.init.normal_(self.photo_net[-1].weight, std=1e-3)
        nn.init.zeros_(self.photo_net[-1].bias)

    def forward(self, y_raw: torch.Tensor, sv: torch.Tensor, r_s: torch.Tensor) -> Dict[str, torch.Tensor]:
        b, _, hs, ws = y_raw.shape
        sv = sv.unsqueeze(1) if sv.ndim == 3 else sv
        r1 = r_s.unsqueeze(1) if r_s.ndim == 3 else r_s

        # Specular highlight mask & fidelity weights
        y_max = y_raw.max(dim=1, keepdim=True).values
        y_min = y_raw.min(dim=1, keepdim=True).values
        chroma = (y_max - y_min).clamp_min(0.0)
        m_spec = torch.sigmoid(24.0 * (y_max - 0.90)) * torch.sigmoid(12.0 * (0.22 - chroma)) * sv
        w_sat = ((1.0 - 0.92 * m_spec) * sv).clamp(0.0, 1.0)

        # Dual-scale unsaturated log-Retinex shading estimation
        y_lum = (0.299 * y_raw[:, 0:1] + 0.587 * y_raw[:, 1:2] + 0.114 * y_raw[:, 2:3]) * sv
        sv_den9 = _separable_blur_2d(sv, sigma=9.0, radius=12).clamp_min(1e-3)
        illum_9 = (_separable_blur_2d(y_lum, sigma=9.0, radius=12) / sv_den9).clamp_min(0.05)
        sv_sum = sv.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
        mean_l9 = (illum_9 * sv).sum(dim=(2, 3), keepdim=True) / sv_sum
        inv_sh9 = (mean_l9 / illum_9).clamp(0.40, 3.00)
        log_inv_sh9 = torch.log(inv_sh9)

        sv_den16 = _separable_blur_2d(sv, sigma=16.0, radius=20).clamp_min(1e-3)
        illum_16 = (_separable_blur_2d(y_lum, sigma=16.0, radius=20) / sv_den16).clamp_min(0.05)
        mean_l16 = (illum_16 * sv).sum(dim=(2, 3), keepdim=True) / sv_sum
        log_inv_sh16 = torch.log((mean_l16 / illum_16).clamp(0.40, 3.00))

        # Exact closed-form per-image 4-DOF weighted polynomial fit on log(illum_9)
        grid_s, _, _ = _target_polar_frame(hs, ws, y_raw.device, y_raw.dtype)
        grid_b = grid_s.expand(b, -1, -1, -1)
        gx = grid_b[:, 0:1]
        gy = grid_b[:, 1:2]
        r2 = (r1 * r1).clamp(0.0, 2.25)
        r2_mean = (r2 * sv).sum(dim=(2, 3), keepdim=True) / sv_sum
        r2_c = r2 - r2_mean

        phi = torch.cat([torch.ones_like(r2_c), gx, gy, r2_c], dim=1).reshape(b, 4, hs * ws).float()
        w_fit = (sv * (1.0 - 0.90 * m_spec)).reshape(b, 1, hs * ws).float()
        target_log = torch.log(illum_9).reshape(b, hs * ws, 1).float()
        phi_w = phi * w_fit
        gram = torch.bmm(phi_w, phi.transpose(1, 2)) + 1e-3 * torch.eye(
            4, device=y_raw.device, dtype=torch.float32
        ).unsqueeze(0)
        rhs = torch.bmm(phi_w, target_log)
        beta = torch.linalg.solve(gram, rhs)  # [B, 4, 1]
        s_poly = (
            beta[:, 1:2, 0].view(b, 1, 1, 1) * gx
            + beta[:, 2:3, 0].view(b, 1, 1, 1) * gy
            + beta[:, 3:4, 0].view(b, 1, 1, 1) * r2_c
        ).clamp(-1.35, 1.35).to(dtype=y_raw.dtype)

        photo_in = torch.cat(
            [grid_b, r1, r2, log_inv_sh9, log_inv_sh16, -s_poly, y_lum, y_raw], dim=1
        )  # [B, 11, Hs, Ws]
        smooth_field = _separable_blur_2d(self.photo_net(photo_in), sigma=6.0, radius=8)
        g_illum = torch.exp(1.15 * torch.tanh(smooth_field))
        gain = (
            g_illum
            * torch.exp(-torch.sigmoid(self.poly_gamma) * s_poly)
            * torch.exp(0.5 * torch.tanh(self.retinex_gamma) * log_inv_sh16)
        ).clamp(0.40, 3.20)
        y_clean = (y_raw * gain).clamp(0.0, 1.30) * sv

        # MAD photon + readout noise via 2x2 Haar HH1 subband
        y00 = y_lum[:, :, 0::2, 0::2]
        y01 = y_lum[:, :, 0::2, 1::2]
        y10 = y_lum[:, :, 1::2, 0::2]
        y11 = y_lum[:, :, 1::2, 1::2]
        hh1 = (0.5 * (y00 - y01 - y10 + y11)).abs()
        h2, w2 = hh1.shape[-2], hh1.shape[-1]
        ph = max(2, h2 // 8)
        pw = max(2, w2 // 8)
        blk = hh1.reshape(b, 1, 8, ph, 8, pw).permute(0, 1, 2, 4, 3, 5).reshape(b, 1, 8, 8, ph * pw)
        med = blk.median(dim=-1).values
        sig_grid = (med / 0.6745).clamp(1e-4, 0.08)
        sigma_calib = F.interpolate(sig_grid, size=(hs, ws), mode="bilinear", align_corners=False) * sv

        return {
            "y_clean": y_clean,
            "inv_sh": inv_sh9,
            "sigma_calib": sigma_calib,
            "m_spec": m_spec,
            "w_sat": w_sat,
        }


class PureOmniGSv51(PureOmniGSv5):
    """PureOmni-GS v5.1: Log-Domain Physical Photometric Fit + Convex Blind-Fallback PSF + Wider Micro-Warp."""

    def __init__(
        self,
        target_hw: Tuple[int, int] = (256, 256),
        feat_dim: int = 64,
        unet_dims: Tuple[int, int, int] = (64, 96, 160),
        gs_hidden_dim: int = 48,
        n_unroll: int = 3,
        s_mip: float = 0.35,
    ) -> None:
        super().__init__(
            target_hw=target_hw,
            feat_dim=feat_dim,
            unet_dims=unet_dims,
            gs_hidden_dim=gs_hidden_dim,
            n_unroll=n_unroll,
            s_mip=s_mip,
        )
        self.module0 = LogPhotometricFieldM0()
        del self.psf_res_mlp

        off = torch.arange(-2, 3, dtype=torch.float32)
        oy, ox = torch.meshgrid(off, off, indexing="ij")
        g_iso = torch.exp(-0.5 * (ox * ox + oy * oy) / (1.25 * 1.25))
        g_iso = (g_iso / g_iso.sum()).reshape(1, 1, 25)
        self.register_buffer("base_gauss_logits", torch.log(g_iso.clamp_min(1e-6)), persistent=False)

        self.psf_blind_mlp = nn.Sequential(
            nn.Linear(10, 48),
            nn.GELU(),
            nn.Linear(48, 25),
        )
        nn.init.normal_(self.psf_blind_mlp[-1].weight, std=1e-3)
        nn.init.zeros_(self.psf_blind_mlp[-1].bias)

        self.psf_mix_mlp = nn.Sequential(
            nn.Linear(10, 24),
            nn.GELU(),
            nn.Linear(24, 1),
        )
        nn.init.normal_(self.psf_mix_mlp[-1].weight, std=1e-2)
        nn.init.constant_(self.psf_mix_mlp[-1].bias, -1.8)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        y_raw = batch["y"]
        H_0 = batch["H_0"]
        p_t2s = batch["p_t2s"]
        u_s2t = batch["u_s2t"]
        er_s_in = batch["er_s"]
        r_s = batch["r_s"]
        sv = batch["sensor_valid"].unsqueeze(1) if batch["sensor_valid"].ndim == 3 else batch["sensor_valid"]
        tv = batch["target_valid"].unsqueeze(1) if batch["target_valid"].ndim == 3 else batch["target_valid"]

        b, _, hs, ws = y_raw.shape
        er_s = er_s_in.permute(0, 3, 1, 2) if er_s_in.shape[-1] == 2 else er_s_in
        r_s_1 = r_s.unsqueeze(1) if r_s.ndim == 3 else r_s

        # Training-only nominal PSF modality dropout (p=0.15) to teach blind fallback
        H_0_eff = H_0
        if self.training and torch.rand((), device=H_0.device) < 0.15:
            if torch.rand((), device=H_0.device) < 0.5:
                dirac = torch.zeros((1, 1, 25, 1, 1), device=H_0.device, dtype=H_0.dtype)
                dirac[0, 0, 12, 0, 0] = 1.0
                H_0_eff = dirac.expand_as(H_0)
            else:
                off = torch.arange(-2, 3, device=H_0.device, dtype=H_0.dtype)
                oy, ox = torch.meshgrid(off, off, indexing="ij")
                g15 = torch.exp(-0.5 * (ox * ox + oy * oy) / (1.5 * 1.5))
                H_0_eff = (g15 / g15.sum()).reshape(1, 1, 25, 1, 1).expand_as(H_0)

        # 0) Module 0: Log-Domain Physical Illumination Field + MAD noise + Glint mask
        m0 = self.module0(y_raw, sv, r_s_1)
        y_clean = m0["y_clean"]
        w_sat = m0["w_sat"]
        sigma_calib = m0["sigma_calib"]
        m_spec = m0["m_spec"]

        # 1) Optical-Regime Top-2 MoE Router on sensor (r_s^2 strictly isolated to router & Module 0)
        h0_lum, sr0, st0 = self._unpack_nominal_h0(H_0_eff, er_s_in)
        inv_map = torch.cat([
            r_s_1 * r_s_1,
            torch.log((sr0 / st0.clamp_min(1e-3)).clamp(0.2, 5.0)),
            torch.log10((sigma_calib + 1e-4).reciprocal().clamp(1.0, 500.0)),
            m_spec,
        ], dim=1)
        tile_inv = F.avg_pool2d(inv_map, 8)
        sv_t8 = (F.avg_pool2d(sv, 8) > 0.25).float().permute(0, 2, 3, 1)

        logits = self.tile_router(tile_inv.permute(0, 2, 3, 1))
        probs = F.softmax(logits, dim=-1)
        _, top2_idx = torch.topk(probs, k=2, dim=-1)
        hard_mask = torch.zeros_like(probs).scatter_(-1, top2_idx, 1.0)
        sparse_w = probs * hard_mask
        sparse_w = sparse_w / sparse_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        w_grid = sparse_w.permute(0, 3, 1, 2)

        mean_load = (probs * sv_t8).sum(dim=(0, 1, 2)) / sv_t8.sum().clamp_min(1.0)
        moe_bal = ((mean_load - 0.25) ** 2).sum()

        w_m_s = F.interpolate(w_grid, size=(hs, ws), mode="bilinear", align_corners=False).unsqueeze(2)
        w_m_64 = F.interpolate(w_grid, size=(hs // 2, ws // 2), mode="bilinear", align_corners=False).unsqueeze(2)
        er_64 = F.avg_pool2d(er_s, 2)
        er_64 = er_64 / torch.linalg.norm(er_64, dim=1, keepdim=True).clamp_min(1e-4)

        # 2) Convex Soft-Prior + Blind-Fallback PSF & Wider Smooth Micro-Warp Calibration
        w_sv = w_m_s * sv.unsqueeze(1)
        w_den = w_sv.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-5)
        h_nom = (w_sv * h0_lum.unsqueeze(1)).sum(dim=(-2, -1)) / w_den.squeeze(-1).squeeze(-1)  # [B, 4, 25]

        y_hf = y_clean - _separable_blur_2d(y_clean, sigma=1.5, radius=3)
        y_hf_abs = y_hf.abs().mean(dim=1, keepdim=True)
        y_mf_abs = (y_clean - _separable_blur_2d(y_clean, sigma=3.0, radius=5)).abs().mean(dim=1, keepdim=True)
        sharp_ratio = (y_hf_abs / (y_mf_abs + 1e-4)).clamp(0.0, 2.0)

        psf_ctx = torch.cat([y_clean, y_hf_abs, y_mf_abs, sharp_ratio, sigma_calib, sr0, st0], dim=1)  # [B, 9, Hs, Ws]
        psf_stats = (w_sv * psf_ctx.unsqueeze(1)).sum(dim=(-2, -1)) / w_den.squeeze(-1).squeeze(-1)
        psf_in = torch.cat([psf_stats, h_nom[:, :, 12:13]], dim=-1)  # [B, 4, 10]
        h_blind = F.softmax(
            self.base_gauss_logits.to(dtype=y_raw.dtype) + 2.5 * torch.tanh(self.psf_blind_mlp(psf_in)),
            dim=-1,
        )
        alpha_mix = torch.sigmoid(self.psf_mix_mlp(psf_in))
        h_m = ((1.0 - alpha_mix) * h_nom + alpha_mix * h_blind).view(b, 4, 5, 5)

        warp_in = torch.cat([sr0, st0, r_s_1, sigma_calib, m_spec, y_clean, y_hf], dim=1)
        dw_s = _separable_blur_2d(self.warp_net(warp_in), sigma=3.0, radius=4)
        dw_t = F.grid_sample(dw_s, p_t2s, mode="bilinear", padding_mode="border", align_corners=False)
        p_t2s_cal = (p_t2s + 0.045 * torch.tanh(dw_t).permute(0, 2, 3, 1)).clamp(-1.05, 1.05)
        u_s2t_cal = (u_s2t - 0.045 * torch.tanh(dw_s).permute(0, 2, 3, 1)).clamp(-1.05, 1.05)

        I_ewa = F.grid_sample(y_clean, p_t2s_cal, mode="bilinear", padding_mode="zeros", align_corners=False).clamp(0.0, 1.25) * tv

        # 3) Multi-Wiener RGB Preview + Sensor Feature Encoder Stem
        pad_w = 8
        hp, wp = hs + 2 * pad_w, ws + 2 * pad_w
        H_otf = _psf2otf(h_m, (hp, wp))

        sig_bar_norm = (
            (sigma_calib * sv).sum(dim=(2, 3), keepdim=True) / sv.sum(dim=(2, 3), keepdim=True).clamp_min(1.0) / 0.01
        ).clamp(0.05, 10.0)
        rho_rgb = F.softplus(self.rgb_rho_mu) + F.softplus(self.rgb_rho_lam) * sig_bar_norm.unsqueeze(1)
        y_wiener = _multi_wiener_rgb(y_clean, H_otf, w_m_s, rho_rgb, pad=pad_w) * sv
        y_w_res = (y_wiener - y_clean) * sv

        stem_in_map = torch.cat([y_clean, y_w_res, sigma_calib, m_spec, sr0, st0, er_s], dim=1)
        F_y = self.stem_out(self.stem_gh(self.stem_in(stem_in_map)))
        F_y_fft = torch.fft.rfft2(F.pad(F_y.float(), (pad_w, pad_w, pad_w, pad_w), mode="reflect")).unsqueeze(1)

        # 4) K=3 Feature-Domain Multi-Wiener HQS Unfolding at 128x128
        Z = F_y
        x_stages: List[torch.Tensor] = []
        l_cal_acc = y_raw.new_zeros(())

        for t in range(self.n_unroll):
            rho_t = (
                F.softplus(self.mu_param[t]) + F.softplus(self.lam_param[t]) * sig_bar_norm.unsqueeze(1)
            ).clamp_min(1e-3)
            X_data = _multi_wiener_hqs_step(Z, F_y_fft, H_otf, w_m_s, rho_t, pad=pad_w)
            Z = X_data + self.prior_unet(X_data, t, w_m_64, er_64)

            if t < self.n_unroll - 1:
                d_rgb_s = 0.45 * torch.tanh(self.aux_heads[t](Z))
                d_rgb_s_hp = d_rgb_s - _separable_blur_2d(d_rgb_s, sigma=6.0, radius=8)
                x_s_t = (y_clean + d_rgb_s_hp).clamp(0.0, 1.25) * sv
                x_t = (
                    F.grid_sample(x_s_t, p_t2s_cal, mode="bilinear", padding_mode="zeros", align_corners=False).clamp(0.0, 1.0)
                    * tv
                )
                x_stages.append(x_t)

                if self.training:
                    y_cl_t = _multi_psf_blur(x_s_t, h_m, w_m_s) * sv
                    diff_t = (y_cl_t - y_clean) * w_sat
                    l_cal_acc = l_cal_acc + torch.sqrt(diff_t * diff_t + 1e-6).sum() / (w_sat.sum() * 3.0 + 1e-6)

        # 5) Single-Render Continuous Anisotropic 2DGS Head (128x128 -> 256x256)
        er_1x_b = self.er_1x_buf.to(dtype=y_raw.dtype).expand(b, -1, -1, -1)
        er_2x_b = self.er_2x_buf.to(dtype=y_raw.dtype).expand(b, -1, -1, -1)

        sig_t = F.grid_sample(sigma_calib, p_t2s_cal, mode="bilinear", padding_mode="border", align_corners=False)
        mspec_t = F.grid_sample(m_spec, p_t2s_cal, mode="bilinear", padding_mode="zeros", align_corners=False)

        O_rgb_hp, T_final = self.gs_head(
            Z, y_w_res, p_t2s_cal, er_1x_b, er_2x_b, sig_t, mspec_t, (hs, ws)
        )
        x_hat = ((I_ewa + O_rgb_hp) * tv).clamp(0.0, 1.0)
        x_stages.append(x_hat)

        if self.training:
            x_hat_s = F.grid_sample(x_hat, u_s2t_cal, mode="bilinear", padding_mode="zeros", align_corners=False) * sv
            last_y_closure = _multi_psf_blur(x_hat_s, h_m, w_m_s) * sv
            diff_f = (last_y_closure - y_clean) * w_sat
            l_cal_acc = l_cal_acc + torch.sqrt(diff_f * diff_f + 1e-6).sum() / (w_sat.sum() * 3.0 + 1e-6)
            l_cal = l_cal_acc / float(max(1, self.n_unroll))
        else:
            last_y_closure = y_clean
            l_cal = y_raw.new_zeros(())

        return {
            "x_hat": x_hat,
            "x_stages": x_stages[::-1],
            "I_ewa": I_ewa,
            "y_clean": y_clean,
            "y_closure": last_y_closure,
            "w_sat": w_sat,
            "l_cal": l_cal,
            "moe_bal": moe_bal,
            "stats": {
                "T_final_mean": float(((T_final * tv).sum() / tv.sum().clamp_min(1.0)).item()),
                "active_1x_ratio": 1.0,
                "active_deep_ratio": 1.0,
                "cuda_bucket": 256,
            },
        }
