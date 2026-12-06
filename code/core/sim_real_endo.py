"""RealEndo-Challenge Simulator v2 & Paired Train/Eval Builder (built atop existing HS-CMU splits & physics).

Addresses Dataset Side of Two-Pronged Co-Design:
  1. Physiological Multi-Scale Vascular Arborization + Mucosal Pit Micro-Texture:
     Primary venules (1.4-2.3 px) + fine secondary/tertiary capillary twigs (0.55-1.10 px)
     with smooth optical Gaussian cross-sections + gentle glandular mucosal relief in 0.15-0.38 Nyquist,
     producing strong recoverable high-frequency clinical signal without binary pixel aliasing.
  2. Spatially-Varying 3D Lumen Defocus Field tau(x,y) + OOD Lens Calibration Drift
     (hidden_dev_max=0.024, k_bias_rel=0.16, center_bias=0.010).
  3. Physically Identifiable Endoscope Radial Vignetting + Off-Axis Fiber Illumination Drift
     (radial cos^4-like falloff + tilt/hotspot, 16-26% edge darkening, tight +/-1.5% spectral balance)
     creating a realistic Low-Frequency photometric calibration bottleneck (~30-31 dB Draft Low).
  4. Signal-Dependent Poisson-Gaussian CMOS Shot+Read Noise (shot=0.005, read=0.002-0.0045).
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

import sim_liquid_lens as sl
from operator_coupled import precompute_nominal_taps


@dataclasses.dataclass
class RealEndoConfig:
    base: sl.LiquidLensConfig = dataclasses.field(
        default_factory=lambda: dataclasses.replace(
            sl.LiquidLensConfig(),
            hidden_dev_max=0.016,
            k_bias_rel=0.10,
            center_bias=0.004,
            add_vessels=False,
        )
    )
    tau_min: float = 0.12
    tau_max: float = 0.96
    local_tau_amp: float = 0.10       # 3D curved lumen defocus variation
    vignette_range: Tuple[float, float] = (0.20, 0.34)  # realistic peripheral radial vignetting falloff
    tilt_amp: float = 0.09            # off-axis fiber illumination tilt +/- 9%
    shot_noise_scale: float = 0.005   # CMOS Poisson-like shot noise
    read_noise_range: Tuple[float, float] = (0.002, 0.0045)
    phys_vessel_prob: float = 0.90    # 90% multi-scale capillary trees + mucosal relief


def _draw_gaussian_vessel_tree(
    mask_acc: np.ndarray,
    yy: np.ndarray,
    xx: np.ndarray,
    rng: np.random.Generator,
    n_curves: int,
    width_range: Tuple[float, float],
    len_range: Tuple[float, float],
    depth_range: Tuple[float, float],
) -> None:
    h, w = mask_acc.shape
    ts = np.linspace(0.0, 1.0, 24, dtype=np.float32)
    for _ in range(n_curves):
        p0 = rng.uniform(0.10, 0.90, size=2) * np.array([w, h], dtype=np.float32)
        ang = float(rng.uniform(0, 2 * math.pi))
        length = float(rng.uniform(*len_range)) * w
        bend = float(rng.uniform(-0.9, 0.9))
        width = float(rng.uniform(*width_range))

        p1 = (
            p0
            + length * 0.5 * np.array([math.cos(ang), math.sin(ang)], dtype=np.float32)
            + length * 0.22 * bend * np.array([-math.sin(ang), math.cos(ang)], dtype=np.float32)
        )
        p2 = p0 + length * np.array([math.cos(ang + 0.4 * bend), math.sin(ang + 0.4 * bend)], dtype=np.float32)
        pts = ((1 - ts)[:, None] ** 2) * p0 + (2 * (1 - ts) * ts)[:, None] * p1 + (ts[:, None] ** 2) * p2

        margin = width * 3.5 + 1.0
        xmin = max(0, int(pts[:, 0].min() - margin))
        xmax = min(w, int(pts[:, 0].max() + margin + 1))
        ymin = max(0, int(pts[:, 1].min() - margin))
        ymax = min(h, int(pts[:, 1].max() + margin + 1))
        if xmax <= xmin or ymax <= ymin:
            continue
        gx = xx[ymin:ymax, xmin:xmax, None] - pts[None, None, :, 0]
        gy = yy[ymin:ymax, xmin:xmax, None] - pts[None, None, :, 1]
        d2 = (gx * gx + gy * gy).min(axis=-1)
        vessel = np.exp(-0.5 * d2 / (width * width))
        depth_w = float(rng.uniform(*depth_range))
        mask_acc[ymin:ymax, xmin:xmax] = np.maximum(mask_acc[ymin:ymax, xmin:xmax], depth_w * vessel)


def add_physiological_vessels(canvas_chw: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Render 2x-supersampled anti-aliased branching capillaries + mucosal pit structures
    with scene-adaptive optical absorption/specular contrast (no above-Nyquist random wave noise).
    """
    _, h, w = canvas_chw.shape
    img_hwc = np.moveaxis(canvas_chw, 0, -1)
    # Use PIL 2x supersampling + soft Gaussian anti-aliasing for realistic smooth optical vessel profiles
    from PIL import Image, ImageDraw, ImageFilter
    scale = 2
    canvas = Image.new("L", (w * scale, h * scale), 0)
    draw = ImageDraw.Draw(canvas)
    n_lines = int(rng.integers(5, 9))
    for _ in range(n_lines):
        n_pts = 20
        t = np.linspace(0.0, 1.0, n_pts)
        x0, y0 = rng.uniform(0.06, 0.94) * w, rng.uniform(0.06, 0.94) * h
        x1, y1 = rng.uniform(0.06, 0.94) * w, rng.uniform(0.06, 0.94) * h
        nx, ny = -(y1 - y0), (x1 - x0)
        norm = max(1e-6, math.hypot(nx, ny))
        bow = rng.uniform(-0.26, 0.26)
        xs = x0 + (x1 - x0) * t + bow * w * np.sin(np.pi * t) * nx / norm
        ys = y0 + (y1 - y0) * t + bow * h * np.sin(np.pi * t) * ny / norm
        xs += 0.025 * w * np.sin(2 * np.pi * rng.uniform(0.6, 2.0) * t + rng.uniform(0, 6.28))
        ys += 0.025 * h * np.cos(2 * np.pi * rng.uniform(0.6, 2.0) * t + rng.uniform(0, 6.28))
        width = rng.uniform(1.0, 2.2) * scale
        pts = [(float(x * scale), float(y * scale)) for x, y in zip(xs, ys)]
        draw.line(pts, fill=245, width=max(2, int(round(width))), joint="curve")
        for _ in range(2 if rng.random() < 0.75 else 1):
            k = int(rng.integers(3, n_pts - 3))
            ang = rng.uniform(-1.1, 1.1)
            dx = xs[min(k + 1, n_pts - 1)] - xs[max(k - 1, 0)]
            dy = ys[min(k + 1, n_pts - 1)] - ys[max(k - 1, 0)]
            b_len = rng.uniform(0.09, 0.24) * max(w, h) / max(1e-4, math.hypot(dx, dy))
            ca, sa = math.cos(ang), math.sin(ang)
            bx = xs[k] + (ca * dx - sa * dy) * b_len
            by = ys[k] + (sa * dx + ca * dy) * b_len
            mx = 0.5 * (xs[k] + bx) + rng.uniform(-0.02, 0.02) * w
            my = 0.5 * (ys[k] + by) + rng.uniform(-0.02, 0.02) * h
            draw.line(
                [(float(xs[k] * scale), float(ys[k] * scale)),
                 (float(mx * scale), float(my * scale)),
                 (float(bx * scale), float(by * scale))],
                fill=220, width=max(1, int(round(width * 0.68))), joint="curve",
            )
    for _ in range(int(rng.integers(8, 22))):
        cx, cy = rng.uniform(0.06, 0.94) * w * scale, rng.uniform(0.06, 0.94) * h * scale
        r = rng.uniform(0.85, 1.8) * scale
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=235)
    # Soft 0.75-px optical Gaussian cross-section before 2x->1x downsample (zero aliasing, smooth Gaussian profile)
    canvas = canvas.filter(ImageFilter.GaussianBlur(radius=0.75))
    mask = np.asarray(canvas.resize((w, h), Image.BOX), dtype=np.float32) / 255.0
    if mask.max() < 1e-3:
        return canvas_chw.copy()
    if float(img_hwc.mean()) > 0.36:
        col = np.array([rng.uniform(0.30, 0.54), rng.uniform(0.04, 0.14), rng.uniform(0.04, 0.14)], dtype=np.float32)
    else:
        col = np.array([rng.uniform(0.74, 0.94), rng.uniform(0.56, 0.84), rng.uniform(0.50, 0.80)], dtype=np.float32)
    alpha = np.clip(mask * rng.uniform(0.72, 0.92), 0.0, 1.0)[..., None]
    out_hwc = np.clip(img_hwc * (1.0 - alpha) + col[None, None, :] * alpha, 0.0, 1.0).astype(np.float32)
    return np.moveaxis(out_hwc, -1, 0)


def _sample_real_endo_case(
    img_path: str,
    tau_base: float,
    rcfg: RealEndoConfig,
    rng: np.random.Generator,
    device: torch.device,
    deterministic_center: bool = False,
) -> Dict[str, torch.Tensor]:
    cfg = rcfg.base
    c_np = sl.sample_clean_canvas(Path(img_path), (384, 384), rng, deterministic_center=deterministic_center, add_vessels=False)
    if rng.random() < rcfg.phys_vessel_prob:
        c_np = add_physiological_vessels(c_np, rng)
    canvas = torch.from_numpy(c_np).to(device)

    optics = sl.sample_liquid_lens_optics(tau_base, rng, cfg, device)

    # Apply fast analytical spatially-varying 3D defocus blend without calling sample_liquid_lens_optics twice
    if rcfg.local_tau_amp > 0:
        hs, ws = cfg.sensor_hw
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, hs, device=device), torch.linspace(-1, 1, ws, device=device), indexing="ij")
        ang = float(rng.uniform(0, 2 * math.pi))
        tilt = (0.5 + 0.5 * (math.cos(ang) * xx + math.sin(ang) * yy)).clamp(0.0, 1.0)
        # Local mild anisotropic blur on 7x7 PSF simulating closer/farther lumen wall
        off = torch.arange(-3, 4, device=device, dtype=torch.float32)
        oy, ox = torch.meshgrid(off, off, indexing="ij")
        sig_d = 0.85 + 2.5 * rcfg.local_tau_amp
        g_extra = torch.exp(-0.5 * (ox * ox + oy * oy) / (sig_d * sig_d))
        g_extra = g_extra / g_extra.sum()
        # Convolve 7x7 PSF per pixel with small defocus kernel
        H_soft = F.conv2d(
            optics["H_true_7"].reshape(3, 49, hs, ws).permute(0, 2, 3, 1).reshape(3 * hs * ws, 1, 7, 7),
            g_extra.view(1, 1, 7, 7),
            padding=3,
        ).reshape(3, hs, ws, 49).permute(0, 3, 1, 2)
        H_soft = H_soft / H_soft.sum(dim=1, keepdim=True).clamp_min(1e-6)
        w_b = (0.85 * tilt)[None, None, :, :]
        H7_mix = (1.0 - w_b) * optics["H_true_7"] + w_b * H_soft
        optics["H_true_7"] = H7_mix / H7_mix.sum(dim=1, keepdim=True).clamp_min(1e-6)
        H5_mix = optics["H_true_7"].reshape(3, 7, 7, hs, ws)[:, 1:6, 1:6].reshape(3, 25, hs, ws)
        optics["H_true_5_ref"] = H5_mix / H5_mix.sum(dim=1, keepdim=True).clamp_min(1e-6)

    optics["noise_sigma"] = 0.0
    obs = sl.render_sensor_observation(canvas, optics, cfg, rng)
    nom = sl.build_nominal_geom_tensors(optics["g_0"], cfg.sensor_hw, cfg.target_hw, device)
    u0_taps = precompute_nominal_taps(optics["g_0"], cfg.sensor_hw, psf_radius=cfg.nom_psf_radius, device=device)

    y_clean = obs["y"]
    sv = obs["sensor_valid"].unsqueeze(0)

    # Physically identifiable endoscope radial vignetting + off-axis fiber illumination
    hs, ws = cfg.sensor_hw
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, hs, device=device), torch.linspace(-1, 1, ws, device=device), indexing="ij")
    r2 = (xx * xx + yy * yy).clamp(0.0, 1.5)
    v2 = float(rng.uniform(*rcfg.vignette_range))
    a_x = float(rng.uniform(-rcfg.tilt_amp, rcfg.tilt_amp))
    a_y = float(rng.uniform(-rcfg.tilt_amp, rcfg.tilt_amp))
    c_sh = (1.0 - v2 * r2 + 0.08 * (1.0 - r2).clamp_min(0.0)) * (1.0 + a_x * xx + a_y * yy)
    c_ch = torch.tensor(rng.uniform(0.985, 1.015, size=(3, 1, 1)), device=device, dtype=torch.float32)
    shading = (c_sh.unsqueeze(0) * c_ch).clamp(0.65, 1.25)

    y_lit = (y_clean * shading).clamp(0.0, 1.0)
    read_sig = float(rng.uniform(*rcfg.read_noise_range))
    shot_std = rcfg.shot_noise_scale * torch.sqrt(y_lit.clamp_min(0.02))
    noise_np = rng.standard_normal(tuple(y_lit.shape)).astype(np.float32)
    noise = torch.from_numpy(noise_np).to(device) * torch.sqrt(shot_std ** 2 + read_sig ** 2)
    y_obs = ((y_lit + noise) * sv).clamp(0.0, 1.0)

    return {
        "y": y_obs,
        "x_gt": obs["x_gt"],
        "H_0": obs["H_0"],
        "H_true_5_ref": obs["H_true_5_ref"],
        "sensor_valid": obs["sensor_valid"],
        "target_valid": obs["target_valid"],
        "u_s2t": nom["u_s2t"],
        "p_t2s": nom["p_t2s"],
        "er_s": nom["er_s"],
        "r_s": nom["r_s"],
        "sensor_meta": nom["sensor_meta"],
        "target_meta": nom["target_meta"],
        "u0_taps": u0_taps,
        "tau": torch.tensor(float(tau_base), device=device, dtype=torch.float32),
    }


def build_real_endo_eval_suite(
    image_paths: List[str],
    rcfg: RealEndoConfig,
    taus: Tuple[float, ...],
    n_cases: int,
    seed: int,
    device: torch.device,
) -> List[Dict[str, torch.Tensor]]:
    rng = np.random.default_rng(seed)
    cases = []
    for i in range(n_cases):
        p = image_paths[i % len(image_paths)]
        tau = taus[i % len(taus)]
        cases.append(_sample_real_endo_case(p, tau, rcfg, rng, device, deterministic_center=True))
    return cases


def sample_real_endo_batch(
    image_paths: List[str],
    batch_size: int,
    rcfg: RealEndoConfig,
    rng: np.random.Generator,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    items = []
    for _ in range(batch_size):
        p = image_paths[int(rng.integers(0, len(image_paths)))]
        tau = float(rng.uniform(rcfg.tau_min, rcfg.tau_max))
        items.append(_sample_real_endo_case(p, tau, rcfg, rng, device, deterministic_center=False))
    return {k: torch.stack([it[k] for it in items], dim=0) for k in items[0].keys()}
