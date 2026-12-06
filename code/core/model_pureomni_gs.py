"""PureOmni-GS: Single Unified Multi-Scale Layered 2D Gaussian Field Architecture.

Strict Pure-Blood Axioms (Zero 3x3 Conv2d, Zero NAFNet, Zero U-Net, Zero Final-Polish CNN):
  1. Single Representation: Multi-scale ordered 2D Gaussian primitive field G = {G_0 ... G_5}
     across 1x (d=0,1), 1/2x (d=2,3), and 1/4x (d=4,5), parameterized in local polar frames
     (e_r, e_t) for continuous SO(2) rotation equivariance.
  2. Single Spatial Operator: Intra-layer anisotropic 2D Gaussian diffusion x Inter-layer
     front-to-back non-commutative Alpha occlusion compositing + strictly pointwise 1x1 MLP.
  3. Dual-Render K=3 Gaussian Unrolling: Synchronizes target-domain Analytic-Mip rendering
     (Sigma_t = Sigma_scene + s_mip^2 I) with sensor-domain 1D-separable 2-lobe polar Gaussian
     closure (Sigma_obs = J Sigma_scene J^T + Sigma_PSF,l), connected by exact EM 0/100 Stop-Grad
     optical calibration and analytic EWA adjoint pushforward.
  4. 2D Cross-Cutting Sparse MoE: Horizontal 16x16-tile Top-2 optical-regime dispatch (with 1px
     Halo feathering) x Vertical Empty-Space Skipping & Transmittance Early-Exit.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_1d_gauss_kernel(sigma: float, radius: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    off = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    w = torch.exp(-0.5 * (off / max(1e-3, sigma)) ** 2)
    return w / w.sum().clamp_min(1e-8)


def _separable_blur_2d(x: torch.Tensor, sigma: float, radius: int) -> torch.Tensor:
    """Fixed analytic separable Gaussian filter (zero learnable spatial kernels)."""
    _, c, _, _ = x.shape
    k1 = _make_1d_gauss_kernel(sigma, radius, x.device, x.dtype)
    kh = k1.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    kv = k1.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    x = F.pad(x, (radius, radius, radius, radius), mode="reflect")
    x = F.conv2d(x, kh, groups=c)
    return F.conv2d(x, kv, groups=c)


def _pointwise_mlp(in_ch: int, hid_ch: int, out_ch: int) -> nn.Sequential:
    """Strictly 1x1 2-layer pointwise MLP (zero spatial coupling)."""
    return nn.Sequential(
        nn.Conv2d(in_ch, hid_ch, kernel_size=1, bias=True),
        nn.GELU(),
        nn.Conv2d(hid_ch, out_ch, kernel_size=1, bias=True),
    )


def _pointwise_mlp3(in_ch: int, hid_ch: int, out_ch: int) -> nn.Sequential:
    """Strictly 1x1 3-layer pointwise MLP (zero spatial coupling)."""
    return nn.Sequential(
        nn.Conv2d(in_ch, hid_ch, kernel_size=1, bias=True),
        nn.GELU(),
        nn.Conv2d(hid_ch, hid_ch, kernel_size=1, bias=True),
        nn.GELU(),
        nn.Conv2d(hid_ch, out_ch, kernel_size=1, bias=True),
    )


def _dwconv_mlp3(in_ch: int, hid_ch: int, out_ch: int) -> nn.Sequential:
    """Route-C probe block: 1x1 -> GELU -> DWConv 3x3 -> GELU -> 1x1 -> GELU -> 1x1."""
    return nn.Sequential(
        nn.Conv2d(in_ch, hid_ch, kernel_size=1, bias=True),
        nn.GELU(),
        nn.Conv2d(hid_ch, hid_ch, kernel_size=3, padding=1, groups=hid_ch, bias=True),
        nn.GELU(),
        nn.Conv2d(hid_ch, hid_ch, kernel_size=1, bias=True),
        nn.GELU(),
        nn.Conv2d(hid_ch, out_ch, kernel_size=1, bias=True),
    )


def _target_polar_frame(ht: int, wt: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return [1, 2, Ht, Wt] normalized coordinates, radial unit vector er_t, and radius r_t."""
    ys = torch.linspace(-1.0 + 1.0 / ht, 1.0 - 1.0 / ht, ht, device=device, dtype=dtype)
    xs = torch.linspace(-1.0 + 1.0 / wt, 1.0 - 1.0 / wt, wt, device=device, dtype=dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack([gx, gy], dim=0).unsqueeze(0)  # [1, 2, Ht, Wt] (x, y)
    r = torch.sqrt((gx * gx + gy * gy).clamp_min(1e-8)).clamp_max(1.5)
    er_x = gx / r.clamp_min(1e-4)
    er_y = gy / r.clamp_min(1e-4)
    center = r < 1e-4
    er_x = torch.where(center, torch.ones_like(er_x), er_x)
    er_y = torch.where(center, torch.zeros_like(er_y), er_y)
    er = torch.stack([er_x, er_y], dim=0).unsqueeze(0)  # [1, 2, Ht, Wt]
    return grid, er, r.view(1, 1, ht, wt)


def _jacobian_t2s_px(p_t2s: torch.Tensor, hs: int, ws: int) -> torch.Tensor:
    """Compute local target->sensor Jacobian in pixel units [B, 2, 2, Ht, Wt]."""
    px = p_t2s[..., 0] * (ws * 0.5)
    py = p_t2s[..., 1] * (hs * 0.5)
    dpx_dx = F.pad((px[:, :, 2:] - px[:, :, :-2]) * 0.5, (1, 1, 0, 0), mode="replicate")
    dpy_dx = F.pad((py[:, :, 2:] - py[:, :, :-2]) * 0.5, (1, 1, 0, 0), mode="replicate")
    dpx_dy = F.pad((px[:, 2:, :] - px[:, :-2, :]) * 0.5, (0, 0, 1, 1), mode="replicate")
    dpy_dy = F.pad((py[:, 2:, :] - py[:, :-2, :]) * 0.5, (0, 0, 1, 1), mode="replicate")
    row0 = torch.stack([dpx_dx, dpx_dy], dim=1)  # [B, 2, Ht, Wt]
    row1 = torch.stack([dpy_dx, dpy_dy], dim=1)
    return torch.stack([row0, row1], dim=1)  # [B, 2, 2, Ht, Wt]


class PureOmniModule0(nn.Module):
    """Module 0: Physical Retinex Illumination (identity-initialized), MAD Noise, & Glint Mask."""

    def __init__(self, use_radial_vignetting: bool = False, use_photo_m0: bool = False) -> None:
        super().__init__()
        self.use_radial_vignetting = use_radial_vignetting
        self.use_photo_m0 = use_photo_m0
        self.retinex_gamma = nn.Parameter(torch.tensor(0.0))
        if use_radial_vignetting:
            self.radial_v1 = nn.Parameter(torch.zeros(1, 3, 1, 1))
            self.radial_v2 = nn.Parameter(torch.zeros(1, 3, 1, 1))
        if use_photo_m0:
            self.photo_net = _pointwise_mlp(6, 32, 3)
            nn.init.normal_(self.photo_net[-1].weight, std=1e-3)
            nn.init.zeros_(self.photo_net[-1].bias)

    def forward(
        self,
        y_raw: torch.Tensor,
        sv: torch.Tensor,
        r_s: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        b, _, hs, ws = y_raw.shape
        sv = sv.unsqueeze(1) if sv.ndim == 3 else sv

        # Specular highlight saturation mask m_spec & fidelity weight w_sat (computed early for photo_net)
        y_max = y_raw.max(dim=1, keepdim=True).values
        y_min = y_raw.min(dim=1, keepdim=True).values
        chroma = (y_max - y_min).clamp_min(0.0)
        m_spec = torch.sigmoid(24.0 * (y_max - 0.90)) * torch.sigmoid(12.0 * (0.22 - chroma)) * sv
        w_sat = ((1.0 - 0.92 * m_spec) * sv).clamp(0.0, 1.0)

        # 1) Retinex slow illumination estimation (masked normalized Gaussian blur)
        y_lum = (0.299 * y_raw[:, 0:1] + 0.587 * y_raw[:, 1:2] + 0.114 * y_raw[:, 2:3]) * sv
        illum_num = _separable_blur_2d(y_lum, sigma=9.0, radius=12)
        illum_den = _separable_blur_2d(sv, sigma=9.0, radius=12).clamp_min(1e-3)
        illum = (illum_num / illum_den).clamp_min(0.12)
        mean_l = (illum * sv).sum(dim=(2, 3), keepdim=True) / sv.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
        inv_sh = (mean_l / illum).clamp(0.70, 1.55)
        gain = 1.0 + torch.tanh(self.retinex_gamma) * (inv_sh - 1.0)
        if self.use_radial_vignetting and r_s is not None:
            r1 = r_s.unsqueeze(1) if r_s.ndim == 3 else r_s
            r2 = (r1 * r1).clamp(0.0, 2.25)
            v_rad = (
                1.0
                + 0.5 * torch.tanh(self.radial_v1) * r2
                + 0.5 * torch.tanh(self.radial_v2) * (r2 * r2)
            ).clamp(0.6, 1.8)
            gain = gain * v_rad
        if self.use_photo_m0 and r_s is not None:
            r1 = r_s.unsqueeze(1) if r_s.ndim == 3 else r_s
            r2 = (r1 * r1).clamp(0.0, 2.25)
            photo_in = torch.cat([r1, r2, r2 * r2, inv_sh - 1.0, y_lum, m_spec], dim=1)
            photo_gain = (1.0 + 0.60 * torch.tanh(self.photo_net(photo_in))).clamp(0.65, 1.75)
            gain = gain * photo_gain
        y_clean = (y_raw * gain).clamp(0.0, 1.20) * sv

        # 2) MAD photon + readout noise via 2x2 Haar HH1 subband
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
            "inv_sh": inv_sh,
            "sigma_calib": sigma_calib,
            "m_spec": m_spec,
            "w_sat": w_sat,
        }


def _polar_two_lobe_batched(
    img: torch.Tensor,
    er_s: torch.Tensor,
    sr1: torch.Tensor,
    st1: torch.Tensor,
    sr2: torch.Tensor,
    st2: torch.Tensor,
    sh1_r: torch.Tensor,
    sh1_t: torch.Tensor,
    sh2_r: torch.Tensor,
    sh2_t: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batched 1D-separable 5+5 tap polar Gaussian pass for BOTH lobes simultaneously.

    Stacks lobes along batch [2*B, ...] and executes 5 radial taps in 1 CUDA grid_sample
    followed by 5 tangential taps in 1 CUDA grid_sample (total: 2 grid_sample launches).
    """
    b, c, hs, ws = img.shape
    b2 = 2 * b
    device, dtype = img.device, img.dtype

    img2 = torch.cat([img, img], dim=0)
    er2 = torch.cat([er_s, er_s], dim=0)
    et2 = torch.stack([-er2[:, 1], er2[:, 0]], dim=1)
    sr = torch.cat([sr1, sr2], dim=0).squeeze(1).clamp(0.20, 3.20)  # [2B, Hs, Ws]
    st = torch.cat([st1, st2], dim=0).squeeze(1).clamp(0.20, 3.20)
    dr0 = torch.cat([sh1_r, sh2_r], dim=0).squeeze(1)
    dt0 = torch.cat([sh1_t, sh2_t], dim=0).squeeze(1)

    ys = torch.linspace(-1.0 + 1.0 / hs, 1.0 - 1.0 / hs, hs, device=device, dtype=dtype)
    xs = torch.linspace(-1.0 + 1.0 / ws, 1.0 - 1.0 / ws, ws, device=device, dtype=dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    base_xy = torch.stack([gx, gy], dim=-1).view(1, 1, hs, ws, 2)  # [1, 1, Hs, Ws, 2]
    px_to_norm = torch.tensor([2.0 / ws, 2.0 / hs], device=device, dtype=dtype).view(1, 1, 1, 1, 2)

    er_hw2 = er2.permute(0, 2, 3, 1).unsqueeze(0)  # [1, 2B, Hs, Ws, 2]
    et_hw2 = et2.permute(0, 2, 3, 1).unsqueeze(0)
    taps = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], device=device, dtype=dtype).view(5, 1, 1, 1)

    # Radial 5-tap pass in ONE grid_sample launch
    step_r = (sr * 0.75).clamp(0.35, 1.65)  # [2B, Hs, Ws]
    offs_r = taps * step_r.unsqueeze(0)     # [5, 2B, Hs, Ws]
    w_r = torch.exp(-0.5 * (offs_r / sr.unsqueeze(0)) ** 2)
    w_r = w_r / w_r.sum(dim=0, keepdim=True).clamp_min(1e-6)  # [5, 2B, Hs, Ws]

    g_r = base_xy + ((offs_r + dr0.unsqueeze(0)).unsqueeze(-1) * er_hw2) * px_to_norm  # [5, 2B, Hs, Ws, 2]
    img_r_in = img2.unsqueeze(0).expand(5, -1, -1, -1, -1).reshape(5 * b2, c, hs, ws)
    samp_r = F.grid_sample(
        img_r_in, g_r.reshape(5 * b2, hs, ws, 2), mode="bilinear", padding_mode="border", align_corners=False
    ).view(5, b2, c, hs, ws)
    acc_r = (samp_r * w_r.unsqueeze(2)).sum(dim=0)  # [2B, C, Hs, Ws]

    # Tangential 5-tap pass in ONE grid_sample launch
    step_t = (st * 0.75).clamp(0.35, 1.65)
    offs_t = taps * step_t.unsqueeze(0)
    w_t = torch.exp(-0.5 * (offs_t / st.unsqueeze(0)) ** 2)
    w_t = w_t / w_t.sum(dim=0, keepdim=True).clamp_min(1e-6)

    g_t = base_xy + ((offs_t + dt0.unsqueeze(0)).unsqueeze(-1) * et_hw2) * px_to_norm
    acc_t_in = acc_r.unsqueeze(0).expand(5, -1, -1, -1, -1).reshape(5 * b2, c, hs, ws)
    samp_t = F.grid_sample(
        acc_t_in, g_t.reshape(5 * b2, hs, ws, 2), mode="bilinear", padding_mode="border", align_corners=False
    ).view(5, b2, c, hs, ws)
    acc_rt = (samp_t * w_t.unsqueeze(2)).sum(dim=0)  # [2B, C, Hs, Ws]

    return acc_rt[:b], acc_rt[b:]


def _eval_layer_aniso_splat(
    dmu_rt: torch.Tensor,
    sig_rt: torch.Tensor,
    ang_rel: torch.Tensor,
    alpha: torch.Tensor,
    payload: torch.Tensor,
    er: torch.Tensor,
    s_mip: float,
    stride_px: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate continuous 3x3 anisotropic 2D Gaussian layer splat + intra-layer diffusion.

    Unfolds only the 6 geometry/opacity channels to avoid high-VRAM payload replication,
    uses normalized kernel weights so alpha_tilde stays true to per-primitive opacity,
    and accumulates padded payload slices over the 3x3 neighborhood.
    """
    b, _, h, w = dmu_rt.shape
    device, dtype = payload.device, payload.dtype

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

    geom_pack = torch.cat([dmu_x, dmu_y, inv_xx, inv_yy, inv_xy, alpha], dim=1)  # [B, 6, h, w]
    unf = F.unfold(F.pad(geom_pack, (1, 1, 1, 1), mode="replicate"), kernel_size=3).view(b, 6, 9, h, w)

    nb_ox = unf[:, 0]
    nb_oy = unf[:, 1]
    nb_ixx = unf[:, 2]
    nb_iyy = unf[:, 3]
    nb_ixy = unf[:, 4]
    nb_alpha = unf[:, 5]

    oy_t, ox_t = torch.meshgrid(
        torch.tensor([-1.0, 0.0, 1.0], device=device, dtype=dtype),
        torch.tensor([-1.0, 0.0, 1.0], device=device, dtype=dtype),
        indexing="ij",
    )
    rel_x = -ox_t.reshape(1, 9, 1, 1) - nb_ox
    rel_y = -oy_t.reshape(1, 9, 1, 1) - nb_oy

    qform = (nb_ixx * rel_x * rel_x + 2.0 * nb_ixy * rel_x * rel_y + nb_iyy * rel_y * rel_y).clamp(0.0, 24.0)
    kern = torch.exp(-0.5 * qform)  # [B, 9, h, w]

    # Normalized opacity (no 5-9x neighbor sum inflation)
    kern_sum = kern.sum(dim=1, keepdim=True).clamp_min(1e-6)
    alpha_tilde = (nb_alpha * (kern / kern_sum)).sum(dim=1, keepdim=True).clamp(0.0, 0.995)

    w_a = (nb_alpha * kern).clamp_min(1e-8)
    norm_w = w_a / w_a.sum(dim=1, keepdim=True).clamp_min(1e-6)  # [B, 9, h, w]

    # Slice-accumulate over 3x3 replicate-padded payload (zero [B, C, 9, h, w] allocation!)
    pay_pad = F.pad(payload, (1, 1, 1, 1), mode="replicate")
    rendered_pay = torch.zeros_like(payload)
    k_idx = 0
    for dy in (-1, 0, 1):
        y0 = 1 + dy
        for dx in (-1, 0, 1):
            x0 = 1 + dx
            rendered_pay = rendered_pay + pay_pad[:, :, y0 : y0 + h, x0 : x0 + w] * norm_w[:, k_idx : k_idx + 1]
            k_idx += 1

    s_xx_px = cp * cp * sig_rt[:, 0:1] ** 2 + sp * sp * sig_rt[:, 1:2] ** 2
    s_yy_px = sp * sp * sig_rt[:, 0:1] ** 2 + cp * cp * sig_rt[:, 1:2] ** 2
    s_xy_px = cp * sp * (sig_rt[:, 0:1] ** 2 - sig_rt[:, 1:2] ** 2)
    eff_cov = torch.cat([s_xx_px, s_yy_px, s_xy_px], dim=1)
    return alpha_tilde, rendered_pay, eff_cov


class PureOmniGS(nn.Module):
    """Pure-Blood Multi-Scale Layered 2D Gaussian Unrolling Network (PureOmni-GS)."""

    def __init__(
        self,
        target_hw: Tuple[int, int] = (256, 256),
        feat_dim: int = 32,
        n_unroll: int = 3,
        s_mip: float = 0.35,
        use_ste_gate: bool = False,
        use_stage_damping: bool = False,
        disable_adjoint: bool = False,
        use_gauss_diff_context: bool = False,
        use_dwconv_expert: bool = False,
        use_photo_m0: bool = False,
        use_decoupled_heads: bool = False,
        use_residual_gauss: bool = False,
        use_zeromean_refine: bool = False,
    ):
        super().__init__()
        self.target_hw = target_hw
        self.feat_dim = feat_dim
        self.n_unroll = n_unroll
        self.s_mip = s_mip
        self.use_ste_gate = use_ste_gate
        self.use_stage_damping = use_stage_damping
        self.disable_adjoint = disable_adjoint
        self.use_gauss_diff_context = use_gauss_diff_context
        self.use_dwconv_expert = use_dwconv_expert
        self.use_photo_m0 = use_photo_m0
        self.use_decoupled_heads = use_decoupled_heads
        self.use_residual_gauss = use_residual_gauss
        self.use_zeromean_refine = use_zeromean_refine
        # D=6 ordered layers across 3 pyramid scales: (scale_stride, sig_min, sig_max, alpha_init)
        self.layer_specs = [
            (1, 0.22, 1.00, 0.015),  # d=0: fine 1x capillary edge
            (1, 0.30, 1.00, 0.015),  # d=1: fine 1x secondary twigs
            (2, 0.80, 2.50, 0.020),  # d=2: mid 1/2x vessels & folds
            (2, 1.00, 2.50, 0.020),  # d=3: mid 1/2x structures
            (4, 2.50, 6.00, 0.025),  # d=4: coarse 1/4x shading relief
            (4, 3.00, 6.00, 0.025),  # d=5: coarse 1/4x EWA background
        ]
        self.cuda_graph_buckets = (128, 256, 384, 512, 768, 1024)

        self.module0 = PureOmniModule0(use_radial_vignetting=use_stage_damping, use_photo_m0=use_photo_m0)

        # EM 0/100 Optical Calibrator (strictly 1x1 MLP -> physical 2-lobe PSF + micro-warp)
        self.calibrator = _pointwise_mlp3(10, 48, 9)
        nn.init.normal_(self.calibrator[-1].weight, std=1e-3)
        nn.init.zeros_(self.calibrator[-1].bias)

        # Horizontal 4 Optical-Regime 1x1 Tile Router + 4 Independent Optical Experts
        self.tile_router = nn.Sequential(
            nn.Linear(4, 16),
            nn.GELU(),
            nn.Linear(16, 4),
        )
        nn.init.normal_(self.tile_router[-1].weight, std=0.05)
        nn.init.zeros_(self.tile_router[-1].bias)

        stage_ch = self.n_unroll if use_stage_damping else 0
        if use_stage_damping:
            self.stage_rho = nn.Parameter(torch.tensor([0.25, 0.15, 0.10]))
            self.stage_alp_rho = nn.Parameter(torch.tensor([0.15, 0.10, 0.06]))
            self.g_scale = nn.Parameter(torch.tensor(8.0))

        exp_in = 11 + feat_dim + stage_ch
        exp_builder = _dwconv_mlp3 if use_dwconv_expert else _pointwise_mlp3
        self.experts = nn.ModuleList([exp_builder(exp_in, 96, 3 + feat_dim) for _ in range(4)])

        if use_gauss_diff_context:
            c_exp_out = 3 + feat_dim
            self.gauss_ctx_mix = nn.Conv2d(3 * c_exp_out, c_exp_out, kernel_size=1, bias=True)
            nn.init.zeros_(self.gauss_ctx_mix.weight)
            nn.init.zeros_(self.gauss_ctx_mix.bias)
            with torch.no_grad():
                eye_w = torch.eye(c_exp_out, dtype=self.gauss_ctx_mix.weight.dtype)
                self.gauss_ctx_mix.weight[:, :c_exp_out, 0, 0].copy_(eye_w)

        # Per-scale pointwise decoders mapping updated latent + primitive state -> delta
        # Inputs: [f_in (F), f_d["feat"] (F), g_in (3), rgb_hint_s (3), rgb (3), alpha (1), sig_rt (2), x_cur_s (3), stage_onehot]
        head_in = 2 * feat_dim + 15 + stage_ch
        self.head_dim = 9 + feat_dim
        if use_decoupled_heads:
            self.layer_trunks = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(head_in, 96, kernel_size=1, bias=True),
                    nn.GELU(),
                    nn.Conv2d(96, 96, kernel_size=1, bias=True),
                    nn.GELU(),
                )
                for _ in range(6)
            ])
            self.layer_outs = nn.ModuleList([
                nn.ModuleList([nn.Conv2d(96, self.head_dim, kernel_size=1, bias=True) for _ in range(6)])
                for _ in range(self.n_unroll)
            ])
            for stage_outs in self.layer_outs:
                for out_c in stage_outs:
                    nn.init.normal_(out_c.weight, std=1e-3)
                    nn.init.zeros_(out_c.bias)
        else:
            self.layer_heads = nn.ModuleList([
                _pointwise_mlp3(head_in, 96, self.head_dim) for _ in range(6)
            ])
            for h in self.layer_heads:
                nn.init.normal_(h[-1].weight, std=1e-3)
                nn.init.zeros_(h[-1].bias)

    @staticmethod
    def _unpack_nominal_h0_stats(H_0: torch.Tensor, er_s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract radial/tangential second moments [B, 2, Hs, Ws] of nominal 5x5 PSF H_0."""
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
        return sig_r0, sig_t0

    def _init_layered_field(self, I_ewa: torch.Tensor) -> List[Dict[str, torch.Tensor]]:
        """Pure physics EWA initialization of the 3-scale, D=6 layered Gaussian primitive field G^(0)."""
        b, _, ht, wt = I_ewa.shape
        device, dtype = I_ewa.device, I_ewa.dtype
        fields: List[Dict[str, torch.Tensor]] = []
        i_half = F.avg_pool2d(I_ewa, 2)
        i_quar = F.avg_pool2d(I_ewa, 4)

        for stride, smin, smax, a_init in self.layer_specs:
            hd, wd = ht // stride, wt // stride
            if self.use_residual_gauss:
                base_rgb = torch.zeros((b, 3, hd, wd), device=device, dtype=dtype)
            elif stride == 1:
                base_rgb = I_ewa.clone()
            elif stride == 2:
                base_rgb = i_half.clone()
            else:
                base_rgb = i_quar.clone()

            sig_mid = 0.5 * (smin + smax)
            fields.append({
                "stride": stride,
                "smin": smin,
                "smax": smax,
                "dmu_rt": torch.zeros((b, 2, hd, wd), device=device, dtype=dtype),
                "sig_rt": torch.full((b, 2, hd, wd), sig_mid, device=device, dtype=dtype),
                "ang_rel": torch.zeros((b, 1, hd, wd), device=device, dtype=dtype),
                "alpha": torch.full((b, 1, hd, wd), a_init, device=device, dtype=dtype),
                "rgb": base_rgb,
                "feat": torch.zeros((b, self.feat_dim, hd, wd), device=device, dtype=dtype),
            })
        return fields

    def _render_target_ordered(
        self,
        fields: List[Dict[str, torch.Tensor]],
        I_ewa_bg: torch.Tensor,
        er_scales: Dict[int, torch.Tensor],
        ht: int,
        wt: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """Batched same-scale Gaussian splat + ordered front-to-back Alpha compositing."""
        b = I_ewa_bg.shape[0]
        O_rgb = I_ewa_bg.new_zeros((b, 3, ht, wt))
        O_feat = I_ewa_bg.new_zeros((b, self.feat_dim, ht, wt))
        T = I_ewa_bg.new_ones((b, 1, ht, wt))
        cov_acc = I_ewa_bg.new_zeros((b, 3, ht, wt))
        T_before_list: List[torch.Tensor] = []

        # Batch pairs of same-scale layers: (0,1) at 1x, (2,3) at 1/2x, (4,5) at 1/4x
        for pair_idx in range(3):
            f_a = fields[2 * pair_idx]
            f_b = fields[2 * pair_idx + 1]
            stride = f_a["stride"]
            er_pair = er_scales[stride].repeat(2, 1, 1, 1)

            pay_a = torch.cat([f_a["rgb"], f_a["feat"]], dim=1)
            pay_b = torch.cat([f_b["rgb"], f_b["feat"]], dim=1)
            a_pair, pay_pair, cov_pair = _eval_layer_aniso_splat(
                torch.cat([f_a["dmu_rt"], f_b["dmu_rt"]], dim=0),
                torch.cat([f_a["sig_rt"], f_b["sig_rt"]], dim=0),
                torch.cat([f_a["ang_rel"], f_b["ang_rel"]], dim=0),
                torch.cat([f_a["alpha"], f_b["alpha"]], dim=0),
                torch.cat([pay_a, pay_b], dim=0),
                er_pair,
                self.s_mip,
                stride,
            )
            if stride > 1:
                a_pair = F.interpolate(a_pair, size=(ht, wt), mode="bilinear", align_corners=False)
                pay_pair = F.interpolate(pay_pair, size=(ht, wt), mode="bilinear", align_corners=False)
                cov_pair = F.interpolate(cov_pair, size=(ht, wt), mode="bilinear", align_corners=False)

            for sub_idx in range(2):
                s_sl = slice(sub_idx * b, (sub_idx + 1) * b)
                a_full = a_pair[s_sl]
                pay_full = pay_pair[s_sl]
                cov_full = cov_pair[s_sl]

                T_before_list.append(T)
                w_layer = T * a_full
                O_rgb = O_rgb + w_layer * pay_full[:, :3]
                O_feat = O_feat + w_layer * pay_full[:, 3:]
                cov_acc = cov_acc + w_layer * cov_full
                T = T * (1.0 - a_full)

        if self.use_residual_gauss:
            x_rgb = (I_ewa_bg + O_rgb).clamp(0.0, 1.25)
        else:
            x_rgb = (O_rgb + T * I_ewa_bg).clamp(0.0, 1.25)
        return x_rgb, T, O_feat, cov_acc, T_before_list

    def _sensor_closure_render(
        self,
        x_t: torch.Tensor,
        cov_t: torch.Tensor,
        u_s2t_cal: torch.Tensor,
        p_t2s_cal: torch.Tensor,
        sv: torch.Tensor,
        er_s: torch.Tensor,
        sr1: torch.Tensor,
        st1: torch.Tensor,
        sr2: torch.Tensor,
        st2: torch.Tensor,
        sh2_r: torch.Tensor,
        sh2_t: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        """Closed-form sensor Gaussian closure render: Sigma_obs = J Sigma_scene J^T + Sigma_PSF,l."""
        b, _, hs, ws = sv.shape
        x_s = F.grid_sample(x_t, u_s2t_cal, mode="bilinear", padding_mode="zeros", align_corners=False) * sv
        cov_s_raw = F.grid_sample(cov_t, u_s2t_cal, mode="bilinear", padding_mode="zeros", align_corners=False)

        j_mat = _jacobian_t2s_px(p_t2s_cal, hs, ws)
        j_s = F.grid_sample(j_mat.reshape(b, 4, x_t.shape[-2], x_t.shape[-1]), u_s2t_cal, mode="bilinear", padding_mode="border", align_corners=False)
        j00, j01, j10, j11 = j_s[:, 0:1], j_s[:, 1:2], j_s[:, 2:3], j_s[:, 3:4]

        sxx, syy, sxy = cov_s_raw[:, 0:1], cov_s_raw[:, 1:2], cov_s_raw[:, 2:3]
        c_xx = j00 * j00 * sxx + 2.0 * j00 * j01 * sxy + j01 * j01 * syy
        c_yy = j10 * j10 * sxx + 2.0 * j10 * j11 * sxy + j11 * j11 * syy
        c_xy = j00 * j10 * sxx + (j00 * j11 + j01 * j10) * sxy + j01 * j11 * syy

        er_x, er_y = er_s[:, 0:1], er_s[:, 1:2]
        et_x, et_y = -er_y, er_x
        var_scene_r = (er_x * er_x * c_xx + 2.0 * er_x * er_y * c_xy + er_y * er_y * c_yy).clamp(0.02, 2.5)
        var_scene_t = (et_x * et_x * c_xx + 2.0 * et_x * et_y * c_xy + et_y * et_y * c_yy).clamp(0.02, 2.5)

        obs_sr1 = torch.sqrt(var_scene_r + sr1 * sr1)
        obs_st1 = torch.sqrt(var_scene_t + st1 * st1)
        obs_sr2 = torch.sqrt(var_scene_r + sr2 * sr2)
        obs_st2 = torch.sqrt(var_scene_t + st2 * st2)

        zero_sh = torch.zeros_like(sh2_r)
        y1, y2 = _polar_two_lobe_batched(
            x_s, er_s, obs_sr1, obs_st1, obs_sr2, obs_st2, zero_sh, zero_sh, sh2_r, sh2_t
        )
        return ((1.0 - beta) * y1 + beta * y2) * sv

    def _analytic_adjoint_pushforward(
        self,
        r_sensor: torch.Tensor,
        p_t2s_cal: torch.Tensor,
        er_s: torch.Tensor,
        sr1: torch.Tensor,
        st1: torch.Tensor,
        sr2: torch.Tensor,
        st2: torch.Tensor,
        sh2_r: torch.Tensor,
        sh2_t: torch.Tensor,
        beta: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply exact transpose of 2-lobe polar blur on residual r^(t) and push to 3 target scales."""
        zero_sh = torch.zeros_like(sh2_r)
        adj1, adj2 = _polar_two_lobe_batched(
            r_sensor, er_s, sr1, st1, sr2, st2, zero_sh, zero_sh, -sh2_r, -sh2_t
        )
        adj_s = (1.0 - beta) * adj1 + beta * adj2

        g_1x = F.grid_sample(adj_s, p_t2s_cal, mode="bilinear", padding_mode="zeros", align_corners=False)
        g_half = F.avg_pool2d(g_1x, 2)
        g_quar = F.avg_pool2d(g_1x, 4)
        return g_1x, g_half, g_quar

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
        ht, wt = self.target_hw
        er_s = er_s_in.permute(0, 3, 1, 2) if er_s_in.shape[-1] == 2 else er_s_in
        r_s_1 = r_s.unsqueeze(1) if r_s.ndim == 3 else r_s

        # 0) Module 0: Physical Retinex + MAD noise + Deglint mask
        m0 = self.module0(y_raw, sv, r_s=r_s_1)
        y_clean = m0["y_clean"]
        inv_sh = m0["inv_sh"]
        w_sat = m0["w_sat"]
        sigma_calib = m0["sigma_calib"]
        m_spec = m0["m_spec"]

        # 1) Pure Physics EWA Initialization (bilinear -> zero mask-ringing overshoot)
        I_ewa_raw = F.grid_sample(y_clean, p_t2s, mode="bilinear", padding_mode="zeros", align_corners=False)
        I_ewa = I_ewa_raw.clamp(0.0, 1.25) * tv
        fields = self._init_layered_field(I_ewa)

        _, er_1x, r_1x = _target_polar_frame(ht, wt, y_raw.device, y_raw.dtype)
        _, er_2x, _ = _target_polar_frame(ht // 2, wt // 2, y_raw.device, y_raw.dtype)
        _, er_4x, _ = _target_polar_frame(ht // 4, wt // 4, y_raw.device, y_raw.dtype)
        er_scales = {
            1: er_1x.expand(b, -1, -1, -1),
            2: er_2x.expand(b, -1, -1, -1),
            4: er_4x.expand(b, -1, -1, -1),
        }
        r_1x_b = r_1x.expand(b, -1, -1, -1)

        sr0, st0 = self._unpack_nominal_h0_stats(H_0, er_s_in)
        theta_psf_s = y_raw.new_zeros((b, 7, hs, ws))
        dw_s = y_raw.new_zeros((b, 2, hs, ws))

        x_stages: List[torch.Tensor] = []
        l_cal_acc = y_raw.new_zeros(())
        moe_bal_acc = y_raw.new_zeros(())
        last_y_closure = y_clean
        last_act_1x_t = y_raw.new_ones(())
        last_act_deep_t = y_raw.new_ones(())

        sig_t = F.grid_sample(sigma_calib, p_t2s, mode="bilinear", padding_mode="border", align_corners=False)
        mspec_t = F.grid_sample(m_spec, p_t2s, mode="bilinear", padding_mode="zeros", align_corners=False)
        sr0_t = F.grid_sample(sr0, p_t2s, mode="bilinear", padding_mode="border", align_corners=False)
        st0_t = F.grid_sample(st0, p_t2s, mode="bilinear", padding_mode="border", align_corners=False)
        inv_sh_m1 = inv_sh - 1.0
        y_lum_s = y_raw.mean(dim=1, keepdim=True)

        # 2) K=3 Dual-Render Gaussian Unrolling Loop
        for t in range(self.n_unroll):
            # 2A) Target-domain Analytic-Mip ordered render
            x_cur, T_cur, O_feat_cur, cov_cur, T_before = self._render_target_ordered(
                fields, I_ewa, er_scales, ht, wt
            )
            if t > 0:
                x_stages.append((x_cur * tv).clamp(0.0, 1.0))

            sr1 = (sr0 * torch.exp(0.35 * torch.tanh(theta_psf_s[:, 0:1]))).clamp(0.20, 2.8)
            st1 = (st0 * torch.exp(0.35 * torch.tanh(theta_psf_s[:, 1:2]))).clamp(0.20, 2.8)
            sr2 = (sr1 * 1.45 * torch.exp(0.35 * torch.tanh(theta_psf_s[:, 2:3]))).clamp(0.35, 3.6)
            st2 = (st1 * 1.45 * torch.exp(0.35 * torch.tanh(theta_psf_s[:, 3:4]))).clamp(0.35, 3.6)
            sh2_r = 0.85 * torch.tanh(theta_psf_s[:, 4:5])
            sh2_t = 0.85 * torch.tanh(theta_psf_s[:, 5:6])
            beta = torch.sigmoid(theta_psf_s[:, 6:7] - 1.4) * 0.45

            dw_t = F.grid_sample(dw_s, p_t2s, mode="bilinear", padding_mode="border", align_corners=False)
            p_t2s_cal = (p_t2s + 0.015 * torch.tanh(dw_t).permute(0, 2, 3, 1)).clamp(-1.05, 1.05)
            u_s2t_cal = (u_s2t - 0.015 * torch.tanh(dw_s).permute(0, 2, 3, 1)).clamp(-1.05, 1.05)

            # 2B) EM 0/100 Calibration Step: detach scene completely so PSF updates never touch scene grads
            x_det = x_cur.detach()
            cov_det = cov_cur.detach()
            with torch.no_grad():
                y_pred_det = self._sensor_closure_render(
                    x_det, cov_det, u_s2t_cal.detach(), p_t2s_cal.detach(), sv, er_s,
                    sr1.detach(), st1.detach(), sr2.detach(), st2.detach(),
                    sh2_r.detach(), sh2_t.detach(), beta.detach()
                )
            r_det = (y_clean - y_pred_det) * w_sat
            cal_in = torch.cat([
                sr0, st0, r_s_1, sigma_calib, m_spec, r_det, inv_sh_m1, y_lum_s
            ], dim=1)  # [B, 10, Hs, Ws]
            cal_upd = _separable_blur_2d(self.calibrator(cal_in), sigma=2.2, radius=4)
            theta_new = (theta_psf_s + 0.35 * cal_upd[:, :7]).clamp(-2.5, 2.5)
            dw_new = (dw_s + 0.35 * cal_upd[:, 7:9]).clamp(-2.0, 2.0)

            sr1_c = (sr0 * torch.exp(0.35 * torch.tanh(theta_new[:, 0:1]))).clamp(0.20, 2.8)
            st1_c = (st0 * torch.exp(0.35 * torch.tanh(theta_new[:, 1:2]))).clamp(0.20, 2.8)
            sr2_c = (sr1_c * 1.45 * torch.exp(0.35 * torch.tanh(theta_new[:, 2:3]))).clamp(0.35, 3.6)
            st2_c = (st1_c * 1.45 * torch.exp(0.35 * torch.tanh(theta_new[:, 3:4]))).clamp(0.35, 3.6)
            sh2_rc = 0.85 * torch.tanh(theta_new[:, 4:5])
            sh2_tc = 0.85 * torch.tanh(theta_new[:, 5:6])
            beta_c = torch.sigmoid(theta_new[:, 6:7] - 1.4) * 0.45
            dw_tc = F.grid_sample(dw_new, p_t2s, mode="bilinear", padding_mode="border", align_corners=False)
            p_t2s_c = (p_t2s + 0.015 * torch.tanh(dw_tc).permute(0, 2, 3, 1)).clamp(-1.05, 1.05)
            u_s2t_c = (u_s2t - 0.015 * torch.tanh(dw_new).permute(0, 2, 3, 1)).clamp(-1.05, 1.05)

            y_closure_cal = self._sensor_closure_render(
                x_det, cov_det, u_s2t_c, p_t2s_c, sv, er_s, sr1_c, st1_c, sr2_c, st2_c, sh2_rc, sh2_tc, beta_c
            )
            diff_c = (y_closure_cal - y_clean) * w_sat
            l_cal_t = torch.sqrt(diff_c * diff_c + 1e-6).sum() / (w_sat.sum() * 3.0 + 1e-6)
            l_cal_acc = l_cal_acc + l_cal_t

            theta_psf_s = theta_new.detach()
            dw_s = dw_new.detach()
            sr1_f, st1_f = sr1_c.detach(), st1_c.detach()
            sr2_f, st2_f = sr2_c.detach(), st2_c.detach()
            sh2_rf, sh2_tf, beta_f = sh2_rc.detach(), sh2_tc.detach(), beta_c.detach()
            p_t2s_f = p_t2s_c.detach()
            u_s2t_f = u_s2t_c.detach()

            # 2C) Sensor Closure Forward (attached to scene) + Masked Residual + Analytic Adjoint
            y_closure = self._sensor_closure_render(
                x_cur, cov_cur, u_s2t_f, p_t2s_f, sv, er_s, sr1_f, st1_f, sr2_f, st2_f, sh2_rf, sh2_tf, beta_f
            )
            last_y_closure = y_closure
            r_sensor = (y_clean - y_closure) * w_sat
            g_1x, g_half, g_quar = self._analytic_adjoint_pushforward(
                r_sensor, p_t2s_f, er_s, sr1_f, st1_f, sr2_f, st2_f, sh2_rf, sh2_tf, beta_f
            )
            if self.disable_adjoint:
                g_1x = torch.zeros_like(g_1x)
                g_half = torch.zeros_like(g_half)
                g_quar = torch.zeros_like(g_quar)
            elif self.use_stage_damping:
                gs = self.g_scale.clamp(0.1, 30.0)
                g_1x, g_half, g_quar = g_1x * gs, g_half * gs, g_quar * gs

            # 2D) Horizontal 16x16 Tile Optical-Regime Sparse MoE + 1px Halo Feathering
            nh, nw = ht // 16, wt // 16
            inv_map = torch.cat([
                r_1x_b * r_1x_b,
                torch.log((sr0_t / st0_t.clamp_min(1e-3)).clamp(0.2, 5.0)),
                torch.log10((sig_t + 1e-4).reciprocal().clamp(1.0, 500.0)),
                mspec_t,
            ], dim=1)
            tile_inv = F.avg_pool2d(inv_map, 16)
            logits = self.tile_router(tile_inv.permute(0, 2, 3, 1))
            probs = F.softmax(logits, dim=-1)
            _, top2_idx = torch.topk(probs, k=2, dim=-1)
            hard_mask = torch.zeros_like(probs).scatter_(-1, top2_idx, 1.0)
            sparse_w = probs * hard_mask
            sparse_w = sparse_w / sparse_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            expert_w_full = F.interpolate(
                sparse_w.permute(0, 3, 1, 2), size=(ht, wt), mode="bilinear", align_corners=False
            )

            tv_tile_w = (F.avg_pool2d(tv, 16) > 0.25).float().permute(0, 2, 3, 1)  # [B, nh, nw, 1]
            mean_load = (probs * tv_tile_w).sum(dim=(0, 1, 2)) / tv_tile_w.sum().clamp_min(1.0)
            moe_bal_acc = moe_bal_acc + ((mean_load - 0.25) ** 2).sum()

            res_img_1x = x_cur - I_ewa
            if self.use_stage_damping:
                st_1x = y_raw.new_zeros((b, self.n_unroll, ht, wt))
                st_1x[:, t] = 1.0
                exp_in_map = torch.cat([T_cur, O_feat_cur, g_1x, res_img_1x, inv_map, st_1x], dim=1)
            else:
                exp_in_map = torch.cat([T_cur, O_feat_cur, g_1x, res_img_1x, inv_map], dim=1)
            # Sync-free dense evaluation weighted by sparse Halo gates (zero nonzero/item stalls)
            exp_out = y_raw.new_zeros((b, 3 + self.feat_dim, ht, wt))
            for e_idx in range(4):
                ew = expert_w_full[:, e_idx : e_idx + 1]
                exp_out = exp_out + ew * self.experts[e_idx](exp_in_map)

            if self.use_gauss_diff_context:
                eo_b1 = _separable_blur_2d(exp_out, sigma=1.0, radius=2)
                eo_b2 = _separable_blur_2d(exp_out, sigma=2.5, radius=4)
                exp_out = self.gauss_ctx_mix(torch.cat([exp_out, eo_b1, eo_b2], dim=1))

            # 2E) Vertical Double-Sparse Gates: Empty-Space Skipping (sync-free valid-FOV median) + T_d<eps Early-Exit
            energy_tile = F.avg_pool2d(g_1x.abs().mean(dim=1, keepdim=True) + res_img_1x.abs().mean(dim=1, keepdim=True), 16)
            tv_t16 = (F.avg_pool2d(tv, 16) > 0.05).float()
            valid_e = torch.where(tv_t16 > 0.5, energy_tile, torch.full_like(energy_tile, float("nan")))
            thresh_skip = torch.nanmedian(valid_e.flatten(1), dim=1).values.nan_to_num(0.0).view(b, 1, 1, 1)

            T_mid_tile = F.avg_pool2d(T_before[4], 16)
            if self.use_ste_gate:
                hard_1x = ((energy_tile >= thresh_skip) & (tv_t16 > 0.5)).float()
                soft_1x = torch.sigmoid(20.0 * (energy_tile - thresh_skip) / thresh_skip.clamp_min(1e-4)) * tv_t16
                keep_1x = (hard_1x - soft_1x.detach() + soft_1x) if self.training else hard_1x

                hard_deep = ((T_mid_tile >= 0.15) & (tv_t16 > 0.5)).float()
                soft_deep = torch.sigmoid(12.0 * (T_mid_tile - 0.15)) * tv_t16
                keep_deep = (hard_deep - soft_deep.detach() + soft_deep) if self.training else hard_deep
            else:
                keep_1x_soft = torch.sigmoid(10.0 * (energy_tile - thresh_skip)) * tv_t16
                keep_1x = keep_1x_soft if self.training else ((energy_tile >= thresh_skip) & (tv_t16 > 0.5)).float()

                keep_deep_soft = torch.sigmoid(12.0 * (T_mid_tile - 0.15)) * tv_t16
                keep_deep = keep_deep_soft if self.training else ((T_mid_tile >= 0.15) & (tv_t16 > 0.5)).float()

            if self.use_decoupled_heads:
                keep_1x_full = F.interpolate(keep_1x, size=(ht, wt), mode="bilinear", align_corners=False)
            else:
                keep_1x_full = F.interpolate(keep_1x, size=(ht, wt), mode="nearest")
            keep_deep_full = F.interpolate(keep_deep, size=(ht, wt), mode="nearest")

            last_act_1x_t = keep_1x.sum() / tv_t16.sum().clamp_min(1.0)
            last_act_deep_t = keep_deep.sum() / tv_t16.sum().clamp_min(1.0)

            # 2F) Update Multi-Scale Ordered Gaussian Primitives G^(t-1) -> G^(t)
            feat_upd_1x = exp_out[:, 3:]
            rgb_hint_1x = exp_out[:, :3]
            feat_upd_2x = F.avg_pool2d(feat_upd_1x, 2)
            rgb_hint_2x = F.avg_pool2d(rgb_hint_1x, 2)
            x_cur_2x = F.avg_pool2d(x_cur, 2)
            tv_2x = F.avg_pool2d(tv, 2)

            feat_upd_4x = F.avg_pool2d(feat_upd_1x, 4)
            rgb_hint_4x = F.avg_pool2d(rgb_hint_1x, 4)
            x_cur_4x = F.avg_pool2d(x_cur, 4)
            k_d4 = F.avg_pool2d(keep_deep_full, 4)

            if self.use_stage_damping:
                st_2x = y_raw.new_zeros((b, self.n_unroll, ht // 2, wt // 2))
                st_2x[:, t] = 1.0
                st_4x = y_raw.new_zeros((b, self.n_unroll, ht // 4, wt // 4))
                st_4x[:, t] = 1.0
                rho = self.stage_rho[t].clamp(0.02, 0.80)
                alp_rho = self.stage_alp_rho[t].clamp(0.01, 0.50)
                feat_rho = (rho * 2.5).clamp(0.05, 0.95)
            else:
                st_2x = st_4x = None

            new_fields: List[Dict[str, torch.Tensor]] = []
            for d, f_d in enumerate(fields):
                stride = f_d["stride"]
                smin, smax = f_d["smin"], f_d["smax"]
                if stride == 1:
                    f_in = feat_upd_1x * keep_1x_full
                    g_in = g_1x * keep_1x_full
                    rgb_h, x_c, gate = rgb_hint_1x, x_cur, keep_1x_full
                elif stride == 2:
                    f_in = feat_upd_2x
                    g_in = g_half
                    rgb_h, x_c, gate = rgb_hint_2x, x_cur_2x, tv_2x
                else:
                    f_in = feat_upd_4x * k_d4
                    g_in = g_quar * k_d4
                    rgb_h, x_c, gate = rgb_hint_4x, x_cur_4x, k_d4

                h_parts = [f_in, f_d["feat"], g_in, rgb_h, f_d["rgb"], f_d["alpha"], f_d["sig_rt"], x_c]
                if self.use_stage_damping:
                    h_parts.append(st_1x if stride == 1 else (st_2x if stride == 2 else st_4x))
                h_in = torch.cat(h_parts, dim=1)
                if self.use_decoupled_heads:
                    delta = self.layer_outs[t][d](self.layer_trunks[d](h_in)) * gate
                else:
                    delta = self.layer_heads[d](h_in) * gate

                rgb_lo, rgb_hi = (-1.0, 1.0) if self.use_residual_gauss else (-0.5, 1.5)
                d_rgb_raw = torch.tanh(delta[:, 6:9])
                if self.use_zeromean_refine:
                    gw = gate.clamp(0.0, 1.0)
                    g_sum = gw.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
                    d_mean = (d_rgb_raw * gw).sum(dim=(2, 3), keepdim=True) / g_sum
                    d_rgb_raw = (d_rgb_raw - d_mean) * (gw > 1e-4).to(d_rgb_raw.dtype)
                if self.use_stage_damping:
                    eff_alp_rho = alp_rho * 0.5 if (self.use_zeromean_refine and t >= 1) else alp_rho
                    new_dmu = (f_d["dmu_rt"] + (rho * 1.2) * torch.tanh(delta[:, 0:2])).clamp(-0.85, 0.85)
                    new_sig = (f_d["sig_rt"] * torch.exp(rho * torch.tanh(delta[:, 2:4]))).clamp(smin, smax)
                    new_ang = (f_d["ang_rel"] + rho * torch.tanh(delta[:, 4:5])).clamp(-1.2, 1.2)
                    new_alp = (f_d["alpha"] + eff_alp_rho * torch.tanh(delta[:, 5:6])).clamp(0.002, 0.992)
                    new_rgb = (f_d["rgb"] + (rho * 1.8) * d_rgb_raw).clamp(rgb_lo, rgb_hi)
                    new_feat = (f_d["feat"] + feat_rho * torch.tanh(delta[:, 9:])).clamp(-3.0, 3.0)
                else:
                    eff_alp_step = 0.175 if (self.use_zeromean_refine and t >= 1) else 0.35
                    new_dmu = (f_d["dmu_rt"] + 0.35 * torch.tanh(delta[:, 0:2])).clamp(-0.85, 0.85)
                    new_sig = (f_d["sig_rt"] * torch.exp(0.25 * torch.tanh(delta[:, 2:4]))).clamp(smin, smax)
                    new_ang = (f_d["ang_rel"] + 0.30 * torch.tanh(delta[:, 4:5])).clamp(-1.2, 1.2)
                    new_alp = (f_d["alpha"] + eff_alp_step * torch.tanh(delta[:, 5:6])).clamp(0.002, 0.992)
                    new_rgb = (f_d["rgb"] + 0.50 * d_rgb_raw).clamp(rgb_lo, rgb_hi)
                    new_feat = (f_d["feat"] + 0.65 * torch.tanh(delta[:, 9:])).clamp(-3.0, 3.0)
                new_fields.append({
                    "stride": stride,
                    "smin": smin,
                    "smax": smax,
                    "dmu_rt": new_dmu,
                    "sig_rt": new_sig,
                    "ang_rel": new_ang,
                    "alpha": new_alp,
                    "rgb": new_rgb,
                    "feat": new_feat,
                })
            fields = new_fields

        # 3) Final Zero-CNN Analytic Target Render
        x_final, T_final, _, _, _ = self._render_target_ordered(fields, I_ewa, er_scales, ht, wt)
        x_hat = (x_final * tv).clamp(0.0, 1.0)
        x_stages.append(x_hat)

        last_act_1x = float(last_act_1x_t.item())
        last_act_deep = float(last_act_deep_t.item())
        n_eff_tiles = max(1, int(round((last_act_1x * 0.4 + 0.6 * last_act_deep) * (ht // 16) * (wt // 16))))
        last_bucket = next((bk for bk in self.cuda_graph_buckets if bk >= n_eff_tiles), self.cuda_graph_buckets[-1])

        return {
            "x_hat": x_hat,
            "x_stages": x_stages[::-1],
            "I_ewa": I_ewa,
            "y_clean": y_clean,
            "y_closure": last_y_closure,
            "w_sat": w_sat,
            "l_cal": l_cal_acc / max(1, self.n_unroll),
            "moe_bal": moe_bal_acc / max(1, self.n_unroll),
            "stats": {
                "T_final_mean": float(((T_final * tv).sum() / tv.sum().clamp_min(1.0)).item()),
                "active_1x_ratio": last_act_1x,
                "active_deep_ratio": last_act_deep,
                "cuda_bucket": last_bucket,
            },
        }
