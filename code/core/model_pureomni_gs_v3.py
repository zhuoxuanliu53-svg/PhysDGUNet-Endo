"""PureOmni-GS v3: Closed-Loop Anisotropic Gaussian-Jet Proximal Unrolling.

Unified Architecture (Strictly Zero nn.Conv2d with kernel_size > 1):
  1. Smooth Physical Illumination Field (Module 0) + Wider Online EM Calibration:
     Cancels both radial vignetting and off-axis fiber tilt smoothly before unrolling.
  2. Steerable Anisotropic Gaussian-Jet Operator (J_0, J_lap, J_dr, J_dt):
     Simultaneously computes continuous SO(2)-equivariant 0th-order Gaussian diffusion,
     2nd-order anisotropic DoG Laplacian, and 1st-order polar radial/tangential derivatives
     using a single 3x3 neighbor graph (Zero k>1 Conv2d).
  3. True Closed-Loop Proximal Contraction + Router/Expert Isolation:
     Static coordinates r^2 are isolated to the 16x16 MoE tile router (eliminating radial
     bowl shortcuts); Gaussian primitives update via bounded convex proximal contraction
     rather than open-loop additive integration.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_pureomni_gs import (
    _jacobian_t2s_px,
    _pointwise_mlp3,
    _polar_two_lobe_batched,
    _separable_blur_2d,
    _target_polar_frame,
)


def _eval_layer_aniso_jet_splat(
    dmu_rt: torch.Tensor,
    sig_rt: torch.Tensor,
    ang_rel: torch.Tensor,
    alpha: torch.Tensor,
    payload: torch.Tensor,
    er: torch.Tensor,
    s_mip: float,
    stride_px: int,
    jet_ch: int = 19,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate 3x3 anisotropic Gaussian splat J_0 + oriented jets [J_lap, J_dr, J_dt].

    All covariances and directional derivatives are projected onto the local polar frame
    (e_r, e_t) for continuous SO(2) equivariance. Zero learnable k>1 conv kernels.
    Returns (alpha_tilde [B,1,h,w], j0_payload [B,C,h,w], jets [B,3*jet_ch,h,w], eff_cov [B,3,h,w]).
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

    kern_sum = kern.sum(dim=1, keepdim=True).clamp_min(1e-6)
    alpha_tilde = (nb_alpha * (kern / kern_sum)).sum(dim=1, keepdim=True).clamp(0.0, 0.995)

    w_a = (nb_alpha * kern).clamp_min(1e-8)
    norm_w = w_a / w_a.sum(dim=1, keepdim=True).clamp_min(1e-6)

    # Project displacements onto local polar rotated axes for steerable 1st-order Gaussian derivatives
    u_r = rel_x * cp + rel_y * sp
    u_t = -rel_x * sp + rel_y * cp

    raw_dr = -(u_r / lam_r.clamp_min(0.15)) * kern
    w_dr = raw_dr - raw_dr.mean(dim=1, keepdim=True)
    w_dr = w_dr / w_dr.abs().sum(dim=1, keepdim=True).clamp_min(1.0)

    raw_dt = -(u_t / lam_t.clamp_min(0.15)) * kern
    w_dt = raw_dt - raw_dt.mean(dim=1, keepdim=True)
    w_dt = w_dt / w_dt.abs().sum(dim=1, keepdim=True).clamp_min(1.0)

    pay_pad = F.pad(payload, (1, 1, 1, 1), mode="replicate")
    pay_jet_pad = pay_pad[:, :jet_ch]

    j0 = torch.zeros_like(payload)
    j_dr = torch.zeros_like(payload[:, :jet_ch])
    j_dt = torch.zeros_like(payload[:, :jet_ch])

    k_idx = 0
    for dy in (-1, 0, 1):
        y0 = 1 + dy
        for dx in (-1, 0, 1):
            x0 = 1 + dx
            sl = pay_pad[:, :, y0 : y0 + h, x0 : x0 + w]
            sl_j = pay_jet_pad[:, :, y0 : y0 + h, x0 : x0 + w]
            j0 = j0 + sl * norm_w[:, k_idx : k_idx + 1]
            j_dr = j_dr + sl_j * w_dr[:, k_idx : k_idx + 1]
            j_dt = j_dt + sl_j * w_dt[:, k_idx : k_idx + 1]
            k_idx += 1

    j_lap = payload[:, :jet_ch] - j0[:, :jet_ch]
    jets = torch.cat([j_lap, j_dr, j_dt], dim=1)  # [B, 3*jet_ch, h, w]

    s_xx_px = cp * cp * sig_rt[:, 0:1] ** 2 + sp * sp * sig_rt[:, 1:2] ** 2
    s_yy_px = sp * sp * sig_rt[:, 0:1] ** 2 + cp * cp * sig_rt[:, 1:2] ** 2
    s_xy_px = cp * sp * (sig_rt[:, 0:1] ** 2 - sig_rt[:, 1:2] ** 2)
    eff_cov = torch.cat([s_xx_px, s_yy_px, s_xy_px], dim=1)
    return alpha_tilde, j0, jets, eff_cov


def _polar_image_jets(img: torch.Tensor, er: torch.Tensor) -> torch.Tensor:
    """Compute SO(2)-equivariant 9-channel 1x oriented Gaussian-derivative jets on RGB [B, 3, H, W]."""
    pad = F.pad(img, (1, 1, 1, 1), mode="replicate")
    _, _, h, w = img.shape
    dx = 0.5 * (pad[:, :, 1 : 1 + h, 2 : 2 + w] - pad[:, :, 1 : 1 + h, 0:w])
    dy = 0.5 * (pad[:, :, 2 : 2 + h, 1 : 1 + w] - pad[:, :, 0:h, 1 : 1 + w])
    er_x, er_y = er[:, 0:1], er[:, 1:2]
    d_r = dx * er_x + dy * er_y
    d_t = -dx * er_y + dy * er_x
    lap = img - _separable_blur_2d(img, sigma=1.1, radius=2)
    return torch.cat([lap, d_r, d_t], dim=1)  # [B, 9, H, W]


class PhotometricFieldM0(nn.Module):
    """Module 0: Smooth Physical Illumination Field (radial + off-axis tilt), MAD Noise, & Glint Mask."""

    def __init__(self) -> None:
        super().__init__()
        self.retinex_gamma = nn.Parameter(torch.tensor(0.0))
        # Pointwise 1x1 -> analytically smoothed low-frequency multiplicative illumination field
        self.photo_net = _pointwise_mlp3(10, 48, 3)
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

        # Retinex slow illumination estimation
        y_lum = (0.299 * y_raw[:, 0:1] + 0.587 * y_raw[:, 1:2] + 0.114 * y_raw[:, 2:3]) * sv
        illum_num = _separable_blur_2d(y_lum, sigma=9.0, radius=12)
        illum_den = _separable_blur_2d(sv, sigma=9.0, radius=12).clamp_min(1e-3)
        illum = (illum_num / illum_den).clamp_min(0.12)
        mean_l = (illum * sv).sum(dim=(2, 3), keepdim=True) / sv.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
        inv_sh = (mean_l / illum).clamp(0.70, 1.55)

        grid_s, _, _ = _target_polar_frame(hs, ws, y_raw.device, y_raw.dtype)
        grid_b = grid_s.expand(b, -1, -1, -1)
        r2 = (r1 * r1).clamp(0.0, 2.25)

        photo_in = torch.cat([grid_b, r1, r2, inv_sh - 1.0, y_lum, y_raw, m_spec], dim=1)  # [B, 10, Hs, Ws]
        raw_field = self.photo_net(photo_in)
        smooth_field = _separable_blur_2d(raw_field, sigma=6.0, radius=8)
        g_illum = (1.0 + 0.65 * torch.tanh(smooth_field)).clamp(0.60, 1.80)
        gain = g_illum * (1.0 + torch.tanh(self.retinex_gamma) * (inv_sh - 1.0))
        y_clean = (y_raw * gain).clamp(0.0, 1.20) * sv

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
            "inv_sh": inv_sh,
            "sigma_calib": sigma_calib,
            "m_spec": m_spec,
            "w_sat": w_sat,
        }


class PureOmniGSv3(nn.Module):
    """PureOmni-GS v3: Closed-Loop Anisotropic Gaussian-Jet Proximal Unrolling Network."""

    def __init__(
        self,
        target_hw: Tuple[int, int] = (256, 256),
        feat_dim: int = 48,
        jet_feat_dim: int = 16,
        n_unroll: int = 3,
        s_mip: float = 0.35,
    ):
        super().__init__()
        self.target_hw = target_hw
        self.feat_dim = feat_dim
        self.jet_feat_dim = jet_feat_dim
        self.jet_ch = 3 + jet_feat_dim  # 19
        self.n_unroll = n_unroll
        self.s_mip = s_mip

        # (scale_stride, sig_min, sig_max, alpha_init, alpha_max, rgb_res_scale)
        self.layer_specs = [
            (1, 0.22, 1.00, 0.020, 0.55, 0.45),  # d=0: fine 1x capillary primary
            (1, 0.30, 1.00, 0.020, 0.55, 0.45),  # d=1: fine 1x secondary twigs
            (2, 0.80, 2.50, 0.020, 0.45, 0.25),  # d=2: mid 1/2x vessels & folds
            (2, 1.00, 2.50, 0.020, 0.45, 0.25),  # d=3: mid 1/2x structures
            (4, 2.50, 6.00, 0.020, 0.30, 0.12),  # d=4: coarse 1/4x relief
            (4, 3.00, 6.00, 0.020, 0.30, 0.12),  # d=5: coarse 1/4x broad fill
        ]
        self.cuda_graph_buckets = (128, 256, 384, 512, 768, 1024)

        self.module0 = PhotometricFieldM0()

        # Enhanced EM 0/100 Optical Calibrator (13 ch -> 64 -> 64 -> 9)
        self.calibrator = _pointwise_mlp3(13, 64, 9)
        nn.init.normal_(self.calibrator[-1].weight, std=1e-3)
        nn.init.zeros_(self.calibrator[-1].bias)

        # Horizontal 4 Optical-Regime 1x1 Tile Router (sees inv_map; experts do NOT see static r^2)
        self.tile_router = nn.Sequential(
            nn.Linear(4, 16),
            nn.GELU(),
            nn.Linear(16, 4),
        )
        nn.init.normal_(self.tile_router[-1].weight, std=0.05)
        nn.init.zeros_(self.tile_router[-1].bias)

        # Closed-loop dynamic + oriented-jet input to 4 Optical Experts (zero static r^2!)
        # [T_cur(1), O_feat(F), O_jets(3*19=57), x_jets(9), g_scaled(3), g_hf(3), g_lf(3), res_1x(3), sig_t(1), mspec_t(1), st_1x(3)]
        exp_in = 1 + feat_dim + (3 * self.jet_ch) + 9 + 9 + 3 + 2 + n_unroll  # 132
        self.experts = nn.ModuleList([_pointwise_mlp3(exp_in, 192, 3 + feat_dim) for _ in range(4)])

        # Multi-scale pure analytic Gaussian context fusion on expert output
        c_exp_out = 3 + feat_dim
        self.gauss_ctx_mix = nn.Conv2d(3 * c_exp_out, c_exp_out, kernel_size=1, bias=True)
        nn.init.zeros_(self.gauss_ctx_mix.weight)
        nn.init.zeros_(self.gauss_ctx_mix.bias)
        with torch.no_grad():
            eye_w = torch.eye(c_exp_out, dtype=self.gauss_ctx_mix.weight.dtype)
            self.gauss_ctx_mix.weight[:, :c_exp_out, 0, 0].copy_(eye_w)

        # Shared 1x1 layer trunks + decoupled per-stage 1x1 output heads
        # head_in: [f_in(F), f_d["feat"](F), x_jets_s(9), g_in(3), rgb_h(3), rgb(3), alpha(1), sig_rt(2), x_c(3), st_s(3)]
        head_in = 2 * feat_dim + 9 + 15 + n_unroll  # 123
        self.head_dim = 9 + feat_dim
        self.layer_trunks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(head_in, 160, kernel_size=1, bias=True),
                nn.GELU(),
                nn.Conv2d(160, 160, kernel_size=1, bias=True),
                nn.GELU(),
            )
            for _ in range(6)
        ])
        self.layer_outs = nn.ModuleList([
            nn.ModuleList([nn.Conv2d(160, self.head_dim, kernel_size=1, bias=True) for _ in range(6)])
            for _ in range(n_unroll)
        ])
        for st_outs in self.layer_outs:
            for oc in st_outs:
                nn.init.normal_(oc.weight, std=1e-3)
                nn.init.zeros_(oc.bias)

        # Learnable proximal contraction rates & adjoint gradient scaling
        self.logit_eta_rgb = nn.Parameter(torch.tensor([0.0, -0.4, -0.85]))   # ~0.50, 0.40, 0.30
        self.logit_eta_alp = nn.Parameter(torch.tensor([-0.6, -1.1, -1.4]))   # ~0.35, 0.25, 0.20
        self.logit_eta_geom = nn.Parameter(torch.tensor([-0.4, -0.85, -1.2])) # ~0.40, 0.30, 0.23
        self.g_scale = nn.Parameter(torch.tensor(8.0))

    @staticmethod
    def _unpack_nominal_h0_stats(H_0: torch.Tensor, er_s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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

    def _init_layered_field(self, ht: int, wt: int, b: int, device: torch.device, dtype: torch.dtype) -> List[Dict[str, torch.Tensor]]:
        """Initialize residual layered 2D Gaussian primitives G^(0) around sharp EWA canvas."""
        fields: List[Dict[str, torch.Tensor]] = []
        for stride, smin, smax, a_init, a_max, res_sc in self.layer_specs:
            hd, wd = ht // stride, wt // stride
            sig_mid = 0.5 * (smin + smax)
            fields.append({
                "stride": stride,
                "smin": smin,
                "smax": smax,
                "amax": a_max,
                "res_scale": res_sc,
                "dmu_rt": torch.zeros((b, 2, hd, wd), device=device, dtype=dtype),
                "sig_rt": torch.full((b, 2, hd, wd), sig_mid, device=device, dtype=dtype),
                "ang_rel": torch.zeros((b, 1, hd, wd), device=device, dtype=dtype),
                "alpha": torch.full((b, 1, hd, wd), a_init, device=device, dtype=dtype),
                "rgb": torch.zeros((b, 3, hd, wd), device=device, dtype=dtype),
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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """Render ordered front-to-back residual compositing + multi-scale oriented Gaussian jets."""
        b = I_ewa_bg.shape[0]
        O_rgb = I_ewa_bg.new_zeros((b, 3, ht, wt))
        O_feat = I_ewa_bg.new_zeros((b, self.feat_dim, ht, wt))
        O_jets = I_ewa_bg.new_zeros((b, 3 * self.jet_ch, ht, wt))
        T = I_ewa_bg.new_ones((b, 1, ht, wt))
        cov_acc = I_ewa_bg.new_zeros((b, 3, ht, wt))
        T_before_list: List[torch.Tensor] = []

        for pair_idx in range(3):
            f_a = fields[2 * pair_idx]
            f_b = fields[2 * pair_idx + 1]
            stride = f_a["stride"]
            er_pair = er_scales[stride].repeat(2, 1, 1, 1)

            pay_a = torch.cat([f_a["rgb"], f_a["feat"]], dim=1)
            pay_b = torch.cat([f_b["rgb"], f_b["feat"]], dim=1)
            a_pair, pay_pair, jets_pair, cov_pair = _eval_layer_aniso_jet_splat(
                torch.cat([f_a["dmu_rt"], f_b["dmu_rt"]], dim=0),
                torch.cat([f_a["sig_rt"], f_b["sig_rt"]], dim=0),
                torch.cat([f_a["ang_rel"], f_b["ang_rel"]], dim=0),
                torch.cat([f_a["alpha"], f_b["alpha"]], dim=0),
                torch.cat([pay_a, pay_b], dim=0),
                er_pair,
                self.s_mip,
                stride,
                jet_ch=self.jet_ch,
            )
            if stride > 1:
                a_pair = F.interpolate(a_pair, size=(ht, wt), mode="bilinear", align_corners=False)
                pay_pair = F.interpolate(pay_pair, size=(ht, wt), mode="bilinear", align_corners=False)
                jets_pair = F.interpolate(jets_pair, size=(ht, wt), mode="bilinear", align_corners=False)
                cov_pair = F.interpolate(cov_pair, size=(ht, wt), mode="bilinear", align_corners=False)

            for sub_idx in range(2):
                s_sl = slice(sub_idx * b, (sub_idx + 1) * b)
                a_full = a_pair[s_sl]
                pay_full = pay_pair[s_sl]
                jet_full = jets_pair[s_sl]
                cov_full = cov_pair[s_sl]

                T_before_list.append(T)
                w_layer = T * a_full
                O_rgb = O_rgb + w_layer * pay_full[:, :3]
                O_feat = O_feat + w_layer * pay_full[:, 3:]
                O_jets = O_jets + w_layer * jet_full
                cov_acc = cov_acc + w_layer * cov_full
                T = T * (1.0 - a_full)

        x_rgb = (I_ewa_bg + O_rgb).clamp(0.0, 1.25)
        return x_rgb, T, O_feat, O_jets, cov_acc, T_before_list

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

        # 0) Module 0: Smooth Physical Illumination Field + MAD noise + Deglint mask
        m0 = self.module0(y_raw, sv, r_s_1)
        y_clean = m0["y_clean"]
        inv_sh = m0["inv_sh"]
        w_sat = m0["w_sat"]
        sigma_calib = m0["sigma_calib"]
        m_spec = m0["m_spec"]

        # 1) Pure Physics EWA Canvas + Zero-Residual Layered Gaussian Field G^(0)
        I_ewa_raw = F.grid_sample(y_clean, p_t2s, mode="bilinear", padding_mode="zeros", align_corners=False)
        I_ewa = I_ewa_raw.clamp(0.0, 1.25) * tv
        fields = self._init_layered_field(ht, wt, b, y_raw.device, y_raw.dtype)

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
        gs = self.g_scale.clamp(0.1, 30.0)

        # Router-only physical invariants (NEVER fed into experts to prevent radial shortcut leakage!)
        inv_map = torch.cat([
            r_1x_b * r_1x_b,
            torch.log((sr0_t / st0_t.clamp_min(1e-3)).clamp(0.2, 5.0)),
            torch.log10((sig_t + 1e-4).reciprocal().clamp(1.0, 500.0)),
            mspec_t,
        ], dim=1)
        tile_inv = F.avg_pool2d(inv_map, 16)
        tv_tile_w = (F.avg_pool2d(tv, 16) > 0.25).float().permute(0, 2, 3, 1)
        tv_t16 = (F.avg_pool2d(tv, 16) > 0.05).float()

        # 2) K=3 Closed-Loop Anisotropic Gaussian-Jet Proximal Unrolling Loop
        for t in range(self.n_unroll):
            x_cur, T_cur, O_feat_cur, O_jets_cur, cov_cur, T_before = self._render_target_ordered(
                fields, I_ewa, er_scales, ht, wt
            )
            if t > 0:
                x_stages.append((x_cur * tv).clamp(0.0, 1.0))

            sr1 = (sr0 * torch.exp(0.55 * torch.tanh(theta_psf_s[:, 0:1]))).clamp(0.18, 3.2)
            st1 = (st0 * torch.exp(0.55 * torch.tanh(theta_psf_s[:, 1:2]))).clamp(0.18, 3.2)
            sr2 = (sr1 * 1.45 * torch.exp(0.55 * torch.tanh(theta_psf_s[:, 2:3]))).clamp(0.32, 3.8)
            st2 = (st1 * 1.45 * torch.exp(0.55 * torch.tanh(theta_psf_s[:, 3:4]))).clamp(0.32, 3.8)
            sh2_r = 1.05 * torch.tanh(theta_psf_s[:, 4:5])
            sh2_t = 1.05 * torch.tanh(theta_psf_s[:, 5:6])
            beta = torch.sigmoid(theta_psf_s[:, 6:7] - 1.4) * 0.45

            dw_t = F.grid_sample(dw_s, p_t2s, mode="bilinear", padding_mode="border", align_corners=False)
            p_t2s_cal = (p_t2s + 0.025 * torch.tanh(dw_t).permute(0, 2, 3, 1)).clamp(-1.05, 1.05)
            u_s2t_cal = (u_s2t - 0.025 * torch.tanh(dw_s).permute(0, 2, 3, 1)).clamp(-1.05, 1.05)

            # 2B) EM 0/100 Calibration Step (detached scene)
            x_det = x_cur.detach()
            cov_det = cov_cur.detach()
            with torch.no_grad():
                y_pred_det = self._sensor_closure_render(
                    x_det, cov_det, u_s2t_cal.detach(), p_t2s_cal.detach(), sv, er_s,
                    sr1.detach(), st1.detach(), sr2.detach(), st2.detach(),
                    sh2_r.detach(), sh2_t.detach(), beta.detach()
                )
            r_det = (y_clean - y_pred_det) * w_sat
            r_det_hf = r_det - _separable_blur_2d(r_det, sigma=1.5, radius=3)
            cal_in = torch.cat([
                sr0, st0, r_s_1, sigma_calib, m_spec, r_det, r_det_hf, inv_sh_m1, y_lum_s
            ], dim=1)  # [B, 13, Hs, Ws]
            cal_upd = _separable_blur_2d(self.calibrator(cal_in), sigma=2.2, radius=4)
            theta_new = (theta_psf_s + 0.35 * cal_upd[:, :7]).clamp(-2.5, 2.5)
            dw_new = (dw_s + 0.35 * cal_upd[:, 7:9]).clamp(-2.0, 2.0)

            sr1_c = (sr0 * torch.exp(0.55 * torch.tanh(theta_new[:, 0:1]))).clamp(0.18, 3.2)
            st1_c = (st0 * torch.exp(0.55 * torch.tanh(theta_new[:, 1:2]))).clamp(0.18, 3.2)
            sr2_c = (sr1_c * 1.45 * torch.exp(0.55 * torch.tanh(theta_new[:, 2:3]))).clamp(0.32, 3.8)
            st2_c = (st1_c * 1.45 * torch.exp(0.55 * torch.tanh(theta_new[:, 3:4]))).clamp(0.32, 3.8)
            sh2_rc = 1.05 * torch.tanh(theta_new[:, 4:5])
            sh2_tc = 1.05 * torch.tanh(theta_new[:, 5:6])
            beta_c = torch.sigmoid(theta_new[:, 6:7] - 1.4) * 0.45
            dw_tc = F.grid_sample(dw_new, p_t2s, mode="bilinear", padding_mode="border", align_corners=False)
            p_t2s_c = (p_t2s + 0.025 * torch.tanh(dw_tc).permute(0, 2, 3, 1)).clamp(-1.05, 1.05)
            u_s2t_c = (u_s2t - 0.025 * torch.tanh(dw_new).permute(0, 2, 3, 1)).clamp(-1.05, 1.05)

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

            # 2C) Sensor Closure Forward + Masked Residual + Analytic Adjoint + Freq Split
            y_closure = self._sensor_closure_render(
                x_cur, cov_cur, u_s2t_f, p_t2s_f, sv, er_s, sr1_f, st1_f, sr2_f, st2_f, sh2_rf, sh2_tf, beta_f
            )
            last_y_closure = y_closure
            r_sensor = (y_clean - y_closure) * w_sat
            g_1x, g_half, g_quar = self._analytic_adjoint_pushforward(
                r_sensor, p_t2s_f, er_s, sr1_f, st1_f, sr2_f, st2_f, sh2_rf, sh2_tf, beta_f
            )
            g_1x = g_1x * gs
            g_half = g_half * gs
            g_quar = g_quar * gs
            g_1x_lf = _separable_blur_2d(g_1x, sigma=1.2, radius=3)
            g_1x_hf = g_1x - g_1x_lf

            # 2D) Horizontal 16x16 MoE Dispatch + Pure Closed-Loop Oriented-Jet Experts
            logits = self.tile_router(tile_inv.permute(0, 2, 3, 1))
            probs = F.softmax(logits, dim=-1)
            _, top2_idx = torch.topk(probs, k=2, dim=-1)
            hard_mask = torch.zeros_like(probs).scatter_(-1, top2_idx, 1.0)
            sparse_w = probs * hard_mask
            sparse_w = sparse_w / sparse_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            expert_w_full = F.interpolate(
                sparse_w.permute(0, 3, 1, 2), size=(ht, wt), mode="bilinear", align_corners=False
            )
            mean_load = (probs * tv_tile_w).sum(dim=(0, 1, 2)) / tv_tile_w.sum().clamp_min(1.0)
            moe_bal_acc = moe_bal_acc + ((mean_load - 0.25) ** 2).sum()

            x_jets_1x = _polar_image_jets(x_cur, er_scales[1])
            res_img_1x = x_cur - I_ewa
            st_1x = y_raw.new_zeros((b, self.n_unroll, ht, wt))
            st_1x[:, t] = 1.0

            exp_in_map = torch.cat([
                T_cur, O_feat_cur, O_jets_cur, x_jets_1x,
                g_1x, g_1x_hf, g_1x_lf, res_img_1x, sig_t, mspec_t, st_1x
            ], dim=1)  # 132 ch (ZERO static r^2!)
            exp_out = y_raw.new_zeros((b, 3 + self.feat_dim, ht, wt))
            for e_idx in range(4):
                ew = expert_w_full[:, e_idx : e_idx + 1]
                exp_out = exp_out + ew * self.experts[e_idx](exp_in_map)

            eo_b1 = _separable_blur_2d(exp_out, sigma=1.0, radius=2)
            eo_b2 = _separable_blur_2d(exp_out, sigma=2.5, radius=4)
            exp_out = self.gauss_ctx_mix(torch.cat([exp_out, eo_b1, eo_b2], dim=1))

            # 2E) Vertical STE Sparse Gates with Bilinear Halo Feathering
            energy_tile = F.avg_pool2d(g_1x.abs().mean(dim=1, keepdim=True) + res_img_1x.abs().mean(dim=1, keepdim=True), 16)
            valid_e = torch.where(tv_t16 > 0.5, energy_tile, torch.full_like(energy_tile, float("nan")))
            thresh_skip = torch.nanmedian(valid_e.flatten(1), dim=1).values.nan_to_num(0.0).view(b, 1, 1, 1)

            hard_1x = ((energy_tile >= thresh_skip) & (tv_t16 > 0.5)).float()
            soft_1x = torch.sigmoid(20.0 * (energy_tile - thresh_skip) / thresh_skip.clamp_min(1e-4)) * tv_t16
            keep_1x = (hard_1x - soft_1x.detach() + soft_1x) if self.training else hard_1x

            T_mid_tile = F.avg_pool2d(T_before[4], 16)
            hard_deep = ((T_mid_tile >= 0.15) & (tv_t16 > 0.5)).float()
            soft_deep = torch.sigmoid(12.0 * (T_mid_tile - 0.15)) * tv_t16
            keep_deep = (hard_deep - soft_deep.detach() + soft_deep) if self.training else hard_deep

            keep_1x_full = F.interpolate(keep_1x, size=(ht, wt), mode="bilinear", align_corners=False)
            keep_deep_full = F.interpolate(keep_deep, size=(ht, wt), mode="nearest")

            last_act_1x_t = keep_1x.sum() / tv_t16.sum().clamp_min(1.0)
            last_act_deep_t = keep_deep.sum() / tv_t16.sum().clamp_min(1.0)

            # 2F) Closed-Loop Proximal Contraction Update G^(t-1) -> G^(t)
            feat_upd_1x = exp_out[:, 3:]
            rgb_hint_1x = exp_out[:, :3]
            feat_upd_2x = F.avg_pool2d(feat_upd_1x, 2)
            rgb_hint_2x = F.avg_pool2d(rgb_hint_1x, 2)
            x_cur_2x = F.avg_pool2d(x_cur, 2)
            x_jets_2x = F.avg_pool2d(x_jets_1x, 2)
            tv_2x = F.avg_pool2d(tv, 2)
            st_2x = y_raw.new_zeros((b, self.n_unroll, ht // 2, wt // 2))
            st_2x[:, t] = 1.0

            feat_upd_4x = F.avg_pool2d(feat_upd_1x, 4)
            rgb_hint_4x = F.avg_pool2d(rgb_hint_1x, 4)
            x_cur_4x = F.avg_pool2d(x_cur, 4)
            x_jets_4x = F.avg_pool2d(x_jets_1x, 4)
            k_d4 = F.avg_pool2d(keep_deep_full, 4)
            st_4x = y_raw.new_zeros((b, self.n_unroll, ht // 4, wt // 4))
            st_4x[:, t] = 1.0

            eta_rgb = torch.sigmoid(self.logit_eta_rgb[t])
            eta_alp = torch.sigmoid(self.logit_eta_alp[t])
            eta_geom = torch.sigmoid(self.logit_eta_geom[t])

            new_fields: List[Dict[str, torch.Tensor]] = []
            for d, f_d in enumerate(fields):
                stride = f_d["stride"]
                smin, smax, a_max, res_sc = f_d["smin"], f_d["smax"], f_d["amax"], f_d["res_scale"]
                if stride == 1:
                    f_in = feat_upd_1x * keep_1x_full
                    g_in = g_1x * keep_1x_full
                    xj, rgb_h, x_c, st_s, gate = x_jets_1x, rgb_hint_1x, x_cur, st_1x, keep_1x_full
                elif stride == 2:
                    f_in = feat_upd_2x
                    g_in = g_half
                    xj, rgb_h, x_c, st_s, gate = x_jets_2x, rgb_hint_2x, x_cur_2x, st_2x, tv_2x
                else:
                    f_in = feat_upd_4x * k_d4
                    g_in = g_quar * k_d4
                    xj, rgb_h, x_c, st_s, gate = x_jets_4x, rgb_hint_4x, x_cur_4x, st_4x, k_d4

                h_in = torch.cat([
                    f_in, f_d["feat"], xj, g_in, rgb_h, f_d["rgb"], f_d["alpha"], f_d["sig_rt"], x_c, st_s
                ], dim=1)
                delta = self.layer_outs[t][d](self.layer_trunks[d](h_in))

                # Proximal targets masked smoothly by active gate (untouched on inactive tiles)
                w_rgb = (eta_rgb * gate).clamp(0.0, 1.0)
                w_alp = (eta_alp * gate).clamp(0.0, 1.0)
                w_geo = (eta_geom * gate).clamp(0.0, 1.0)

                tgt_dmu = 0.85 * torch.tanh(delta[:, 0:2])
                tgt_sig = smin + (smax - smin) * torch.sigmoid(delta[:, 2:4])
                tgt_ang = 1.2 * torch.tanh(delta[:, 4:5])
                tgt_alp = 0.005 + (a_max - 0.005) * torch.sigmoid(delta[:, 5:6] - 3.5)
                tgt_rgb = res_sc * torch.tanh(delta[:, 6:9])
                tgt_feat = 3.0 * torch.tanh(delta[:, 9:])

                new_fields.append({
                    "stride": stride,
                    "smin": smin,
                    "smax": smax,
                    "amax": a_max,
                    "res_scale": res_sc,
                    "dmu_rt": (1.0 - w_geo) * f_d["dmu_rt"] + w_geo * tgt_dmu,
                    "sig_rt": (1.0 - w_geo) * f_d["sig_rt"] + w_geo * tgt_sig,
                    "ang_rel": (1.0 - w_geo) * f_d["ang_rel"] + w_geo * tgt_ang,
                    "alpha": (1.0 - w_alp) * f_d["alpha"] + w_alp * tgt_alp,
                    "rgb": (1.0 - w_rgb) * f_d["rgb"] + w_rgb * tgt_rgb,
                    "feat": (1.0 - w_geo) * f_d["feat"] + w_geo * tgt_feat,
                })
            fields = new_fields

        # 3) Final Zero-CNN Analytic Target Render
        x_final, T_final, _, _, _, _ = self._render_target_ordered(fields, I_ewa, er_scales, ht, wt)
        x_hat = (x_final * tv).clamp(0.0, 1.0)
        x_stages.append(x_hat)

        last_act_1x = float(last_act_1x_t.item())
        last_act_deep = float(last_act_deep_t.item())
        nh, nw = ht // 16, wt // 16
        n_eff_tiles = max(1, int(round((last_act_1x * 0.4 + 0.6 * last_act_deep) * nh * nw)))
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
