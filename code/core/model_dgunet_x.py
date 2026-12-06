"""DGUNet-X: Surgical Physics-Guided Refactoring of Official DGUNet (CVPR 2022).

Unified codebase supporting 3 presets + honest shared control:
  - preset="pro"  (Option A): n_feat=80, su=48, K=4, ReparamGH-CSFF (~44% of Official DGUNet 17.33M)
  - preset="lite" (Option B): n_feat=64, su=36, K=3, ReparamGH-CSFF (~26% of Official DGUNet)
  - preset="gh"   (Option C): n_feat=80, su=48, K=4, Full ReparamGH backbone (~9.5% of Official DGUNet)
  - DGUNetSharedControl:     Shared Stage 1..K + ReparamGH-CSFF WITHOUT M0 / Multi-Wiener / 2DGS.

Key surgical replacements on Official DGUNet.py:
  1. Entry: LogPhotometricFieldM0 (4-DOF closed-form log-polynomial flat-field + 2x2 Haar MAD noise floor)
  2. Unfolding Domain & Triage: Latent 128x128 unfolding with r^2-isolated 16x16 Top-2 regime router
  3. Data Step (FGDM -> Multi-Wiener HQS): Convex simplex blind-fallback PSF (15% H0 dropout) +
     smooth +/-0.045 warp calibration + DC-preserving 144^2 rfft2 Multi-Wiener HQS
  4. Shared Stage Backbone: Unified Stage 1..K + stage FiLM + singularity-safe SafeMergeBlock +
     12-basis orthogonal zero-DC ReparamGHConv2d replacing 3.29M free 3x3 CSFF convolutions
  5. Terminal Output (Stage 7 -> Continuous2DGSHead): Single vectorized Jacobian-aware SO(2) 2DGS render
     with orthogonal sigma=12 DC-preserving projection anchored at I_ewa.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_pureomni_gs import _separable_blur_2d, _target_polar_frame
from model_pureomni_gs_v5 import (
    Continuous2DGSHead,
    LogPhotometricFieldM0,
    ReparamGaussHermiteDWConv2d,
    _multi_psf_blur,
    _multi_wiener_hqs_step,
    _multi_wiener_rgb,
    _pointwise_mlp3,
    _psf2otf,
)


def _conv(in_channels: int, out_channels: int, kernel_size: int, bias: bool = False, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size,
        padding=(kernel_size // 2),
        bias=bias,
        stride=stride,
    )


def _conv_down(in_chn: int, out_chn: int, bias: bool = False) -> nn.Conv2d:
    return nn.Conv2d(in_chn, out_chn, kernel_size=4, stride=2, padding=1, bias=bias)


class ReparamGHConv2d(nn.Module):
    """Pointwise 1x1 mixing followed by 12-basis orthogonal zero-DC ReparamGaussHermiteDWConv2d."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bias: bool = True,
        stride: int = 1,
        sigmas: Tuple[float, ...] = (0.85, 1.60),
    ) -> None:
        super().__init__()
        self.pw = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.gh = ReparamGaussHermiteDWConv2d(out_channels, sigmas=sigmas)
        self.stride = stride
        self.bias_param = nn.Parameter(torch.zeros(1, out_channels, 1, 1)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.gh(self.pw(x))
        if self.stride > 1:
            out = out[:, :, :: self.stride, :: self.stride]
        if self.bias_param is not None:
            out = out + self.bias_param
        return out


class CALayer(nn.Module):
    def __init__(self, channel: int, reduction: int = 16, bias: bool = False) -> None:
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=bias),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=bias),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.conv_du(self.avg_pool(x))


class CAB(nn.Module):
    def __init__(
        self,
        n_feat: int,
        kernel_size: int = 3,
        reduction: int = 4,
        bias: bool = False,
        act: Optional[nn.Module] = None,
        use_gh: bool = False,
    ) -> None:
        super().__init__()
        act_fn = act if act is not None else nn.PReLU()
        c1 = ReparamGHConv2d(n_feat, n_feat, bias=bias) if use_gh else _conv(n_feat, n_feat, kernel_size, bias=bias)
        c2 = ReparamGHConv2d(n_feat, n_feat, bias=bias) if use_gh else _conv(n_feat, n_feat, kernel_size, bias=bias)
        self.body = nn.Sequential(c1, act_fn, c2)
        self.CA = CALayer(n_feat, reduction, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.CA(self.body(x))


class ResBlock3ch(nn.Module):
    """Exact 3-ch -> 64 -> 3-ch ResBlock used in Official DGUNet GDM (only for Control)."""

    def __init__(self, kernel_size: int = 3, bias: bool = True) -> None:
        super().__init__()
        self.body = nn.Sequential(
            _conv(3, 64, kernel_size, bias=bias),
            nn.PReLU(),
            _conv(64, 3, kernel_size, bias=bias),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class SafeMergeBlock(nn.Module):
    """DGUNet subspace projection mergeblock hardened with float32 Tikhonov solve against NaN."""

    def __init__(self, n_feat: int, kernel_size: int = 3, bias: bool = True, subspace_dim: int = 16) -> None:
        super().__init__()
        self.conv_block = _conv(n_feat * 2, n_feat, kernel_size, bias=bias)
        self.num_subspace = subspace_dim
        self.subnet = _conv(n_feat * 2, self.num_subspace, kernel_size, bias=bias)

    def forward(self, x: torch.Tensor, bridge: torch.Tensor) -> torch.Tensor:
        out = torch.cat([x, bridge], dim=1)
        b_, c_, h_, w_ = bridge.shape
        sub = self.subnet(out)
        V_t = sub.view(b_, self.num_subspace, h_ * w_)
        V_t = V_t / (1e-6 + torch.abs(V_t).sum(dim=2, keepdim=True))
        V_t_f = V_t.float()
        V_f = V_t_f.transpose(1, 2)
        eye = torch.eye(self.num_subspace, device=x.device, dtype=torch.float32).unsqueeze(0)
        mat = torch.bmm(V_t_f, V_f) + 1e-4 * eye
        project_mat = torch.linalg.solve(mat, V_t_f)
        bridge_f = bridge.view(b_, c_, h_ * w_).float().transpose(1, 2)
        project_feature = torch.bmm(project_mat, bridge_f)
        bridge_proj = torch.bmm(V_f, project_feature).transpose(1, 2).view(b_, c_, h_, w_).to(dtype=x.dtype)
        merged = self.conv_block(torch.cat([x, bridge_proj], dim=1))
        return merged + x


class DGUNetXConvBlock(nn.Module):
    """DGUNet UNetConvBlock with HIN + ReparamGH-CSFF (replacing free 3x3 CSFF convolutions)."""

    def __init__(
        self,
        in_size: int,
        out_size: int,
        downsample: bool,
        relu_slope: float,
        use_csff: bool = True,
        use_HIN: bool = True,
        csff_gh: bool = True,
        full_gh: bool = False,
    ) -> None:
        super().__init__()
        self.has_down = downsample
        self.use_csff = use_csff
        self.use_HIN = use_HIN
        self.identity = nn.Conv2d(in_size, out_size, 1, 1, 0)

        if full_gh:
            self.conv_1 = ReparamGHConv2d(in_size, out_size, bias=True)
            self.conv_2 = ReparamGHConv2d(out_size, out_size, bias=True)
        else:
            self.conv_1 = nn.Conv2d(in_size, out_size, kernel_size=3, padding=1, bias=True)
            self.conv_2 = nn.Conv2d(out_size, out_size, kernel_size=3, padding=1, bias=True)

        self.relu_1 = nn.LeakyReLU(relu_slope, inplace=False)
        self.relu_2 = nn.LeakyReLU(relu_slope, inplace=False)

        if downsample and use_csff:
            if csff_gh or full_gh:
                self.csff_enc = ReparamGHConv2d(out_size, out_size, bias=True)
                self.csff_dec = ReparamGHConv2d(in_size, out_size, bias=True)
                self.phi = ReparamGHConv2d(out_size, out_size, bias=True)
                self.gamma = ReparamGHConv2d(out_size, out_size, bias=True)
            else:
                self.csff_enc = nn.Conv2d(out_size, out_size, 3, 1, 1)
                self.csff_dec = nn.Conv2d(in_size, out_size, 3, 1, 1)
                self.phi = nn.Conv2d(out_size, out_size, 3, 1, 1)
                self.gamma = nn.Conv2d(out_size, out_size, 3, 1, 1)

        if use_HIN:
            self.norm = nn.InstanceNorm2d(out_size // 2, affine=True)

        if downsample:
            self.downsample = ReparamGHConv2d(out_size, out_size, bias=False, stride=2) if full_gh else _conv_down(out_size, out_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        enc: Optional[torch.Tensor] = None,
        dec: Optional[torch.Tensor] = None,
    ):
        out = self.conv_1(x)
        if self.use_HIN:
            out_1, out_2 = torch.chunk(out, 2, dim=1)
            out = torch.cat([self.norm(out_1), out_2], dim=1)
        out = self.relu_1(out)
        out = self.relu_2(self.conv_2(out))
        out = out + self.identity(x)

        if enc is not None and dec is not None:
            assert self.use_csff
            skip_ = F.leaky_relu(self.csff_enc(enc) + self.csff_dec(dec), 0.1, inplace=True)
            out = out * torch.sigmoid(self.phi(skip_)) + self.gamma(skip_) + out

        if self.has_down:
            return self.downsample(out), out
        return out


class DGUNetXUpBlock(nn.Module):
    def __init__(self, in_size: int, out_size: int, relu_slope: float, full_gh: bool = False) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_size, out_size, kernel_size=2, stride=2, bias=True)
        self.conv_block = DGUNetXConvBlock(
            out_size * 2,
            out_size,
            downsample=False,
            relu_slope=relu_slope,
            use_csff=False,
            use_HIN=False,
            full_gh=full_gh,
        )

    def forward(self, x: torch.Tensor, bridge: torch.Tensor) -> torch.Tensor:
        up = self.up(x)
        return self.conv_block(torch.cat([up, bridge], dim=1))


class DGUNetXEncoder(nn.Module):
    def __init__(
        self,
        n_feat: int,
        scale_unetfeats: int,
        depth: int = 4,
        csff: bool = True,
        csff_gh: bool = True,
        full_gh: bool = False,
    ) -> None:
        super().__init__()
        self.depth = depth
        self.body = nn.ModuleList()
        for i in range(depth - 1):
            self.body.append(
                DGUNetXConvBlock(
                    in_size=n_feat + scale_unetfeats * i,
                    out_size=n_feat + scale_unetfeats * (i + 1),
                    downsample=True,
                    relu_slope=0.2,
                    use_csff=csff,
                    use_HIN=True,
                    csff_gh=csff_gh,
                    full_gh=full_gh,
                )
            )
        self.body.append(
            DGUNetXConvBlock(
                in_size=n_feat + scale_unetfeats * (depth - 1),
                out_size=n_feat + scale_unetfeats * (depth - 1),
                downsample=False,
                relu_slope=0.2,
                use_csff=csff,
                use_HIN=True,
                csff_gh=csff_gh,
                full_gh=full_gh,
            )
        )

    def forward(
        self,
        x: torch.Tensor,
        encoder_outs: Optional[List[torch.Tensor]] = None,
        decoder_outs: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        res: List[torch.Tensor] = []
        has_prev = encoder_outs is not None and decoder_outs is not None
        for i, down in enumerate(self.body):
            if (i + 1) < self.depth:
                if has_prev:
                    x, x_up = down(x, encoder_outs[i], decoder_outs[-i - 1])
                else:
                    x, x_up = down(x)
                res.append(x_up)
            else:
                x = down(x)
        return res, x


class DGUNetXDecoder(nn.Module):
    def __init__(self, n_feat: int, scale_unetfeats: int, depth: int = 4, full_gh: bool = False) -> None:
        super().__init__()
        self.body = nn.ModuleList()
        self.skip_conv = nn.ModuleList()
        for i in range(depth - 1):
            in_s = n_feat + scale_unetfeats * (depth - i - 1)
            out_s = n_feat + scale_unetfeats * (depth - i - 2)
            self.body.append(DGUNetXUpBlock(in_s, out_s, relu_slope=0.2, full_gh=full_gh))
            self.skip_conv.append(
                ReparamGHConv2d(in_s, out_s, bias=True) if full_gh else nn.Conv2d(in_s, out_s, 3, 1, 1)
            )

    def forward(self, x: torch.Tensor, bridges: List[torch.Tensor]) -> List[torch.Tensor]:
        res: List[torch.Tensor] = []
        for i, up in enumerate(self.body):
            x = up(x, self.skip_conv[i](bridges[-i - 1]))
            res.append(x)
        return res


class DGUNetXStage(nn.Module):
    """Unified shared prior stage combining DGUNet's 4-scale HIN U-Net + ISFF + SafeMergeBlock + SAM."""

    def __init__(
        self,
        n_feat: int = 80,
        scale_unetfeats: int = 48,
        n_stages: int = 4,
        depth: int = 4,
        csff_gh: bool = True,
        full_gh: bool = False,
    ) -> None:
        super().__init__()
        act = nn.PReLU()
        self.stage_scale = nn.Parameter(torch.ones(n_stages, 1, n_feat, 1, 1))
        self.stage_shift = nn.Parameter(torch.zeros(n_stages, 1, n_feat, 1, 1))

        self.in_cab = CAB(n_feat, kernel_size=3, reduction=4, bias=False, act=act, use_gh=full_gh)
        self.merge = SafeMergeBlock(n_feat, kernel_size=3, bias=True, subspace_dim=16)
        self.encoder = DGUNetXEncoder(
            n_feat, scale_unetfeats, depth=depth, csff=True, csff_gh=csff_gh, full_gh=full_gh
        )
        self.decoder = DGUNetXDecoder(n_feat, scale_unetfeats, depth=depth, full_gh=full_gh)
        self.sam_proj = nn.Conv2d(n_feat, n_feat, kernel_size=1, bias=False)
        self.out_proj = nn.Conv2d(n_feat, n_feat, kernel_size=1, bias=True)
        self.out_scale = nn.Parameter(torch.full((1, n_feat, 1, 1), 0.25))

    def forward(
        self,
        x_data: torch.Tensor,
        stage_idx: int,
        prev_sam: Optional[torch.Tensor],
        prev_enc: Optional[List[torch.Tensor]],
        prev_dec: Optional[List[torch.Tensor]],
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        x_in = x_data * self.stage_scale[stage_idx] + self.stage_shift[stage_idx]
        x_feat = self.in_cab(x_in)
        if prev_sam is not None:
            x_feat = self.merge(x_feat, prev_sam)
        enc_outs, enc_bot = self.encoder(x_feat, prev_enc, prev_dec)
        dec_outs = self.decoder(enc_bot, enc_outs)
        top_feat = dec_outs[-1]
        sam_feat = top_feat + self.sam_proj(top_feat)
        delta_z = self.out_proj(top_feat) * self.out_scale
        return delta_z, sam_feat, enc_outs, dec_outs


class DGUNetX(nn.Module):
    """Surgical DGUNet-X: Shared ReparamGH-CSFF U-Net + M0 + Blind Multi-Wiener HQS + Terminal 2DGS."""

    PRESETS: Dict[str, Dict[str, object]] = {
        "pro": {"n_feat": 80, "scale_unetfeats": 48, "n_stages": 4, "full_gh": False, "gs_hidden": 64},
        "lite": {"n_feat": 64, "scale_unetfeats": 36, "n_stages": 3, "full_gh": False, "gs_hidden": 48},
        "gh": {"n_feat": 80, "scale_unetfeats": 48, "n_stages": 4, "full_gh": True, "gs_hidden": 64},
    }

    def __init__(
        self,
        preset: str = "pro",
        target_hw: Tuple[int, int] = (256, 256),
        poly_gamma_init: float = -1.5,
        s_mip: float = 0.35,
    ) -> None:
        super().__init__()
        if preset not in self.PRESETS:
            raise ValueError(f"Unknown preset '{preset}', choose from {list(self.PRESETS)}")
        cfg = self.PRESETS[preset]
        n_feat = int(cfg["n_feat"])
        su = int(cfg["scale_unetfeats"])
        n_stages = int(cfg["n_stages"])
        full_gh = bool(cfg["full_gh"])
        gs_hidden = int(cfg["gs_hidden"])

        self.preset = preset
        self.target_hw = target_hw
        self.n_feat = n_feat
        self.n_stages = n_stages

        ht, wt = target_hw
        _, er_1x, _ = _target_polar_frame(ht, wt, torch.device("cpu"), torch.float32)
        _, er_2x, _ = _target_polar_frame(ht // 2, wt // 2, torch.device("cpu"), torch.float32)
        self.register_buffer("er_1x_buf", er_1x, persistent=False)
        self.register_buffer("er_2x_buf", er_2x, persistent=False)

        # 1) Entry: LogPhotometricFieldM0 with un-stagnated poly_gamma_init
        self.module0 = LogPhotometricFieldM0()
        with torch.no_grad():
            self.module0.poly_gamma.fill_(float(poly_gamma_init))

        # 2) r^2-isolated 16x16 Top-2 regime router (148 params)
        self.tile_router = nn.Sequential(
            nn.Linear(4, 16),
            nn.GELU(),
            nn.Linear(16, 4),
        )
        nn.init.normal_(self.tile_router[-1].weight, std=0.05)
        nn.init.zeros_(self.tile_router[-1].bias)

        # 3) Convex simplex blind-fallback PSF + smooth micro-warp calibration
        off = torch.arange(-2, 3, dtype=torch.float32)
        oy, ox = torch.meshgrid(off, off, indexing="ij")
        g_iso = torch.exp(-0.5 * (ox * ox + oy * oy) / (1.25 * 1.25))
        g_iso = (g_iso / g_iso.sum()).reshape(1, 1, 25)
        self.register_buffer("base_gauss_logits", torch.log(g_iso.clamp_min(1e-6)), persistent=False)

        self.psf_blind_mlp = nn.Sequential(nn.Linear(10, 48), nn.GELU(), nn.Linear(48, 25))
        nn.init.normal_(self.psf_blind_mlp[-1].weight, std=1e-3)
        nn.init.zeros_(self.psf_blind_mlp[-1].bias)

        self.psf_mix_mlp = nn.Sequential(nn.Linear(10, 24), nn.GELU(), nn.Linear(24, 1))
        nn.init.normal_(self.psf_mix_mlp[-1].weight, std=1e-2)
        nn.init.constant_(self.psf_mix_mlp[-1].bias, -1.8)

        self.warp_net = _pointwise_mlp3(11, 32, 2)
        nn.init.normal_(self.warp_net[-1].weight, std=1e-3)
        nn.init.zeros_(self.warp_net[-1].bias)

        # 4) Direct RGB Multi-Wiener preview & 12-ch -> n_feat sensor feature Stem
        self.rgb_rho_mu = nn.Parameter(torch.full((1, 4, 3, 1, 1), -1.8))
        self.rgb_rho_lam = nn.Parameter(torch.full((1, 4, 3, 1, 1), -2.5))

        self.stem_in = nn.Conv2d(12, n_feat, kernel_size=1, bias=True)
        self.stem_gh = ReparamGaussHermiteDWConv2d(n_feat)
        self.stem_out = nn.Conv2d(n_feat, n_feat, kernel_size=1, bias=True)

        # Per-stage, per-regime, per-channel HQS quadratic penalties
        self.mu_param = nn.Parameter(torch.full((n_stages, 1, 4, n_feat, 1, 1), -1.8))
        self.lam_param = nn.Parameter(torch.full((n_stages, 1, 4, n_feat, 1, 1), -2.5))

        # 5) Shared DGUNet U-Net + SafeMergeBlock + ReparamGH-CSFF prior backbone
        self.stage = DGUNetXStage(
            n_feat=n_feat,
            scale_unetfeats=su,
            n_stages=n_stages,
            depth=4,
            csff_gh=True,
            full_gh=full_gh,
        )
        self.sam_out_scale = nn.Parameter(torch.full((1, n_feat, 1, 1), 0.25))

        self.aux_heads = nn.ModuleList([
            nn.Conv2d(n_feat, 3, kernel_size=1, bias=True) for _ in range(max(0, n_stages - 1))
        ])
        for ah in self.aux_heads:
            nn.init.normal_(ah.weight, std=5e-3)
            nn.init.zeros_(ah.bias)

        # 6) Terminal Single-Render Continuous 2DGS Head (replaces DGUNet Stage 7)
        self.gs_head = Continuous2DGSHead(feat_dim=n_feat, hidden_dim=gs_hidden, s_mip=s_mip)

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

    def _get_target_polar(self, ht: int, wt: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        if (ht, wt) == self.target_hw:
            return self.er_1x_buf.to(device=device, dtype=dtype), self.er_2x_buf.to(device=device, dtype=dtype)
        _, er_1x, _ = _target_polar_frame(ht, wt, device, dtype)
        _, er_2x, _ = _target_polar_frame(max(1, ht // 2), max(1, wt // 2), device, dtype)
        return er_1x, er_2x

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
        ht, wt = tv.shape[-2:]
        er_s = er_s_in.permute(0, 3, 1, 2) if er_s_in.shape[-1] == 2 else er_s_in
        r_s_1 = r_s.unsqueeze(1) if r_s.ndim == 3 else r_s

        # Training-only nominal PSF modality dropout (p=0.15)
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

        # 0) Entry: LogPhotometricFieldM0
        m0 = self.module0(y_raw, sv, r_s_1)
        y_clean = m0["y_clean"]
        w_sat = m0["w_sat"]
        sigma_calib = m0["sigma_calib"]
        m_spec = m0["m_spec"]

        # 1) Optical-Regime Top-2 Tile Router (r_s^2 isolated to router & M0)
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

        # 2) Convex Blind-Fallback PSF & Smooth Micro-Warp Calibration
        w_sv = w_m_s * sv.unsqueeze(1)
        w_den = w_sv.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-5)
        h_nom = (w_sv * h0_lum.unsqueeze(1)).sum(dim=(-2, -1)) / w_den.squeeze(-1).squeeze(-1)

        y_hf = y_clean - _separable_blur_2d(y_clean, sigma=1.5, radius=3)
        y_hf_abs = y_hf.abs().mean(dim=1, keepdim=True)
        y_mf_abs = (y_clean - _separable_blur_2d(y_clean, sigma=3.0, radius=5)).abs().mean(dim=1, keepdim=True)
        sharp_ratio = (y_hf_abs / (y_mf_abs + 1e-4)).clamp(0.0, 2.0)

        psf_ctx = torch.cat([y_clean, y_hf_abs, y_mf_abs, sharp_ratio, sigma_calib, sr0, st0], dim=1)
        psf_stats = (w_sv * psf_ctx.unsqueeze(1)).sum(dim=(-2, -1)) / w_den.squeeze(-1).squeeze(-1)
        psf_in = torch.cat([psf_stats, h_nom[:, :, 12:13]], dim=-1)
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

        # 3) Multi-Wiener RGB Preview + Sensor Feature Stem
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

        # 4) K-Stage Multi-Wiener HQS Unfolding <-> Shared DGUNetXStage (128x128)
        Z = F_y
        prev_sam: Optional[torch.Tensor] = None
        prev_enc: Optional[List[torch.Tensor]] = None
        prev_dec: Optional[List[torch.Tensor]] = None
        sam_feats = Z
        x_stages: List[torch.Tensor] = []
        l_cal_acc = y_raw.new_zeros(())

        for t in range(self.n_stages):
            rho_t = (
                F.softplus(self.mu_param[t]) + F.softplus(self.lam_param[t]) * sig_bar_norm.unsqueeze(1)
            ).clamp_min(1e-3)
            X_data = _multi_wiener_hqs_step(Z, F_y_fft, H_otf, w_m_s, rho_t, pad=pad_w)
            delta_Z, sam_feats, prev_enc, prev_dec = self.stage(X_data, t, prev_sam, prev_enc, prev_dec)
            prev_sam = sam_feats
            Z = X_data + delta_Z

            if t < self.n_stages - 1:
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

        # 5) Terminal Single-Render Continuous Anisotropic 2DGS Head (replaces Stage 7)
        er_1x, er_2x = self._get_target_polar(ht, wt, y_raw.device, y_raw.dtype)
        er_1x_b = er_1x.expand(b, -1, -1, -1)
        er_2x_b = er_2x.expand(b, -1, -1, -1)

        sig_t = F.grid_sample(sigma_calib, p_t2s_cal, mode="bilinear", padding_mode="border", align_corners=False)
        mspec_t = F.grid_sample(m_spec, p_t2s_cal, mode="bilinear", padding_mode="zeros", align_corners=False)

        Z_out = Z + self.sam_out_scale * sam_feats
        O_rgb_hp, T_final = self.gs_head(
            Z_out, y_w_res, p_t2s_cal, er_1x_b, er_2x_b, sig_t, mspec_t, (hs, ws)
        )
        x_hat = ((I_ewa + O_rgb_hp) * tv).clamp(0.0, 1.0)
        x_stages.append(x_hat)

        if self.training:
            x_hat_s = F.grid_sample(x_hat, u_s2t_cal, mode="bilinear", padding_mode="zeros", align_corners=False) * sv
            last_y_closure = _multi_psf_blur(x_hat_s, h_m, w_m_s) * sv
            diff_f = (last_y_closure - y_clean) * w_sat
            l_cal_acc = l_cal_acc + torch.sqrt(diff_f * diff_f + 1e-6).sum() / (w_sat.sum() * 3.0 + 1e-6)
            l_cal = l_cal_acc / float(max(1, self.n_stages))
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
                "cuda_bucket": ht,
            },
        }


class DGUNetSharedControl(nn.Module):
    """Honest equal-param ablation control: Shared DGUNet (K=4) + ReparamGH-CSFF WITHOUT M0 / Wiener / 2DGS."""

    def __init__(
        self,
        n_feat: int = 80,
        scale_unetfeats: int = 48,
        scale_orsnetfeats: int = 32,
        n_stages: int = 4,
    ) -> None:
        super().__init__()
        self.n_stages = n_stages
        act = nn.PReLU()
        self.phi_k = ResBlock3ch()
        self.phit_k = ResBlock3ch()
        self.r_k = nn.Parameter(torch.full((n_stages,), 0.5))

        self.shallow = nn.Sequential(_conv(3, n_feat, 3, bias=False), CAB(n_feat, 3, 4, bias=False, act=act))
        self.merge = SafeMergeBlock(n_feat, kernel_size=3, bias=False, subspace_dim=16)
        self.encoder = DGUNetXEncoder(n_feat, scale_unetfeats, depth=4, csff=True, csff_gh=True, full_gh=False)
        self.decoder = DGUNetXDecoder(n_feat, scale_unetfeats, depth=4, full_gh=False)
        self.sam_conv1 = _conv(n_feat, n_feat, 1, bias=False)
        self.sam_conv2 = _conv(n_feat, 3, 1, bias=False)

        self.shallow_tail = nn.Sequential(_conv(3, n_feat, 3, bias=False), CAB(n_feat, 3, 4, bias=False, act=act))
        self.concat_tail = _conv(n_feat * 2, n_feat + scale_orsnetfeats, 3, bias=False)
        self.tail = _conv(n_feat + scale_orsnetfeats, 3, 3, bias=False)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        tv = batch["target_valid"].unsqueeze(1)
        x_in = F.grid_sample(batch["y"], batch["p_t2s"], mode="bilinear", padding_mode="zeros", align_corners=False) * tv

        cur_img = x_in
        prev_sam: Optional[torch.Tensor] = None
        prev_enc: Optional[List[torch.Tensor]] = None
        prev_dec: Optional[List[torch.Tensor]] = None
        stages: List[torch.Tensor] = []

        for t in range(max(1, self.n_stages - 1)):
            phixsy = self.phi_k(cur_img) - x_in
            x_gdm = cur_img - self.r_k[t] * self.phit_k(phixsy)
            feat_in = self.shallow(x_gdm)
            if prev_sam is not None:
                feat_in = self.merge(feat_in, prev_sam)
            prev_enc, enc_bot = self.encoder(feat_in, prev_enc, prev_dec)
            prev_dec = self.decoder(enc_bot, prev_enc)
            top = prev_dec[-1]
            prev_sam = top + self.sam_conv1(top)
            cur_img = (self.sam_conv2(top) + x_gdm) * tv
            stages.append(cur_img)

        phixsy_f = self.phi_k(cur_img) - x_in
        x_f = cur_img - self.r_k[-1] * self.phit_k(phixsy_f)
        feat_f = self.shallow_tail(x_f)
        cat_f = self.concat_tail(torch.cat([feat_f, prev_sam], dim=1)) if prev_sam is not None else self.concat_tail(torch.cat([feat_f, feat_f], dim=1))
        out_final = (self.tail(cat_f) + x_in) * tv
        stages.append(out_final)
        return {
            "x_hat": out_final.clamp(0.0, 1.0),
            "x_stages": stages[::-1],
        }
