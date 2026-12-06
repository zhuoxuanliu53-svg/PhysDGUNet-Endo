"""Liquid-lens large-FOV endoscope dataset & optical simulator (v3).

Upgrades over v2:
1. Multi-scale branching microvascular trees + fine mucosal pit phantoms blended
   with realistic mucosal hemoglobin absorption on HS-CMU clinical tissue.
2. Continuous operating-band training tau sampler covering [0.02, 0.88] while
   strictly holding out interpolation targets {0.15, 0.35, 0.55, 0.75} and
   out-of-range extrapolation targets {0.93, 1.00}.
3. Clean identifiable state-dependent liquid-lens curvature drift, gravity sag,
   off-axis coma/astigmatism, and lateral RGB chromatic dispersion.
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

DEEPLOOK_ROOT = Path(__file__).resolve().parents[1]
if str(DEEPLOOK_ROOT) not in sys.path:
    sys.path.insert(0, str(DEEPLOOK_ROOT))

from src.geometry import FisheyeParams, SmoothDeviation, make_deviation  # noqa: E402

DATA_ROOT = Path(os.environ.get("DEEPLOOK_DATA_ROOT", "./data"))
SPLITS_V1 = Path(os.environ.get("DEEPLOOK_SPLITS_JSON", "./data/splits.json"))

_CANVAS_CACHE: Dict[str, np.ndarray] = {}

TRAIN_BANDS: Tuple[Tuple[float, float], ...] = (
    (0.02, 0.11),
    (0.19, 0.31),
    (0.39, 0.51),
    (0.59, 0.71),
    (0.79, 0.88),
)


def sample_train_tau(rng: np.random.Generator) -> float:
    lo, hi = TRAIN_BANDS[int(rng.integers(0, len(TRAIN_BANDS)))]
    return float(rng.uniform(lo, hi))


def compute_active_bbox(arr_uint8: np.ndarray, thresh: int = 14) -> Tuple[int, int, int, int]:
    active = arr_uint8.max(axis=-1) > thresh
    row_ok = active.mean(axis=1) > 0.25
    col_ok = active.mean(axis=0) > 0.25
    ys = np.where(row_ok)[0]
    xs = np.where(col_ok)[0]
    if len(ys) < 64 or len(xs) < 64:
        h, w = arr_uint8.shape[:2]
        return 0, h, 0, w
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    my = max(4, int(0.04 * (y1 - y0)))
    mx = max(4, int(0.04 * (x1 - x0)))
    return y0 + my, max(y0 + my + 64, y1 - my), x0 + mx, max(x0 + mx + 64, x1 - mx)


def load_splits() -> Dict[str, List[str]]:
    if SPLITS_V1.exists():
        return json.loads(SPLITS_V1.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Expected split manifest at {SPLITS_V1}")


def add_microvascular_structures(image: np.ndarray, rng: np.random.Generator, max_lines: int = 8) -> np.ndarray:
    """Render multi-scale branching capillaries & mucosal pits at 2x supersampling."""
    h, w = image.shape[:2]
    scale = 2
    canvas = Image.new("L", (w * scale, h * scale), 0)
    draw = ImageDraw.Draw(canvas)
    n_lines = int(rng.integers(4, max_lines + 1))
    for _ in range(n_lines):
        n_pts = 18
        t = np.linspace(0, 1, n_pts)
        x0, y0 = rng.uniform(0.06, 0.94) * w, rng.uniform(0.06, 0.94) * h
        x1, y1 = rng.uniform(0.06, 0.94) * w, rng.uniform(0.06, 0.94) * h
        nx, ny = -(y1 - y0), (x1 - x0)
        norm = max(1e-6, math.hypot(nx, ny))
        bow = rng.uniform(-0.24, 0.24)
        xs = x0 + (x1 - x0) * t + bow * w * np.sin(np.pi * t) * nx / norm
        ys = y0 + (y1 - y0) * t + bow * h * np.sin(np.pi * t) * ny / norm
        xs += 0.025 * w * np.sin(2 * np.pi * rng.uniform(0.6, 2.0) * t + rng.uniform(0, 6.28))
        ys += 0.025 * h * np.cos(2 * np.pi * rng.uniform(0.6, 2.0) * t + rng.uniform(0, 6.28))
        width = rng.uniform(0.85, 2.0) * scale
        pts = [(float(x * scale), float(y * scale)) for x, y in zip(xs, ys)]
        draw.line(pts, fill=255, width=max(1, int(round(width))), joint="curve")
        # Secondary branching capillary + tertiary fine twig
        for _ in range(2 if rng.random() < 0.7 else 1):
            k = int(rng.integers(3, n_pts - 3))
            ang = rng.uniform(-1.1, 1.1)
            dx = (xs[min(k + 1, n_pts - 1)] - xs[max(k - 1, 0)])
            dy = (ys[min(k + 1, n_pts - 1)] - ys[max(k - 1, 0)])
            b_len = rng.uniform(0.08, 0.22) * max(w, h) / max(1e-4, math.hypot(dx, dy))
            ca, sa = math.cos(ang), math.sin(ang)
            bx = xs[k] + (ca * dx - sa * dy) * b_len
            by = ys[k] + (sa * dx + ca * dy) * b_len
            mx = 0.5 * (xs[k] + bx) + rng.uniform(-0.02, 0.02) * w
            my = 0.5 * (ys[k] + by) + rng.uniform(-0.02, 0.02) * h
            draw.line(
                [(float(xs[k] * scale), float(ys[k] * scale)),
                 (float(mx * scale), float(my * scale)),
                 (float(bx * scale), float(by * scale))],
                fill=225, width=max(1, int(round(width * 0.68))), joint="curve",
            )
    for _ in range(int(rng.integers(6, 20))):
        cx, cy = rng.uniform(0.06, 0.94) * w * scale, rng.uniform(0.06, 0.94) * h * scale
        r = rng.uniform(0.7, 1.7) * scale
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=240)
    mask = np.asarray(canvas.resize((w, h), Image.BOX), dtype=np.float32) / 255.0
    if mask.max() < 1e-3:
        return image
    if float(image.mean()) > 0.42:
        col = np.array([rng.uniform(0.32, 0.56), rng.uniform(0.04, 0.15), rng.uniform(0.04, 0.15)], dtype=np.float32)
    else:
        col = np.array([rng.uniform(0.76, 0.96), rng.uniform(0.58, 0.86), rng.uniform(0.52, 0.82)], dtype=np.float32)
    alpha = np.clip(mask * rng.uniform(0.72, 0.95), 0.0, 1.0)[..., None]
    return np.clip(image * (1.0 - alpha) + col[None, None, :] * alpha, 0.0, 1.0)


def sample_clean_canvas(
    img_path: Path,
    canvas_hw: Tuple[int, int],
    rng: np.random.Generator,
    deterministic_center: bool = False,
    add_vessels: bool = True,
) -> np.ndarray:
    """Load & cache pre-resized active-FOV tissue canvas [3, Hc, Wc] in [0, 1]."""
    hc, wc = canvas_hw
    key = str(img_path)
    base_u8 = _CANVAS_CACHE.get(key)
    if base_u8 is None:
        with Image.open(img_path) as im:
            arr_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
        y0, y1, x0, x1 = compute_active_bbox(arr_u8)
        region = arr_uint8_crop = arr_u8[y0:y1, x0:x1]
        rh, rw = region.shape[:2]
        side = min(rh, rw)
        cy = (rh - side) // 2
        cx = (rw - side) // 2
        sq = arr_uint8_crop[cy:cy + side, cx:cx + side]
        base_u8 = np.asarray(Image.fromarray(sq).resize((wc, hc), Image.BICUBIC), dtype=np.uint8)
        if len(_CANVAS_CACHE) < 2500:
            _CANVAS_CACHE[key] = base_u8

    arr = base_u8.astype(np.float32) / 255.0
    if not deterministic_center:
        if rng.random() < 0.5:
            arr = arr[:, ::-1, :]
        if rng.random() < 0.5:
            arr = arr[::-1, :, :]
        arr = np.ascontiguousarray(arr)
    if add_vessels:
        arr = add_microvascular_structures(arr, rng, max_lines=8)
    return np.moveaxis(arr, -1, 0)


@dataclass
class LiquidLensConfig:
    target_hw: Tuple[int, int] = (256, 256)
    sensor_hw: Tuple[int, int] = (128, 128)
    canvas_scale: float = 1.5
    supersample: int = 2
    sensor_valid_radius: float = 0.96
    target_valid_radius: float = 0.955
    k_bounds: Tuple[float, float] = (0.65, 2.35)
    hidden_dev_max: float = 0.016
    k_bias_rel: float = 0.08
    center_bias: float = 0.004
    true_psf_radius: int = 3
    nom_psf_radius: int = 2
    noise_sigma_range: Tuple[float, float] = (0.002, 0.005)
    add_vessels: bool = True

    @property
    def canvas_hw(self) -> Tuple[int, int]:
        return (int(round(self.target_hw[0] * self.canvas_scale)),
                int(round(self.target_hw[1] * self.canvas_scale)))


def _normalized_grid_torch(h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    xs = (torch.arange(w, device=device, dtype=dtype) + 0.5) * (2.0 / w) - 1.0
    ys = (torch.arange(h, device=device, dtype=dtype) + 0.5) * (2.0 / h) - 1.0
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], dim=-1)


def fisheye_sensor_to_target_torch(p: torch.Tensor, g: FisheyeParams) -> torch.Tensor:
    x = p[..., 0] - g.center_x
    y = p[..., 1] - g.center_y
    ct, st = math.cos(-g.theta), math.sin(-g.theta)
    xr = ct * x - st * y
    yr = st * x + ct * y
    u = xr / g.scale_x
    v = yr / g.scale_y
    r = torch.sqrt(u * u + v * v)
    c = g.c
    inside = torch.clamp(c * c - g.k * r * r, min=1e-12)
    rho = r / torch.sqrt(inside)
    safe = torch.clamp(r, min=1e-12)
    return torch.stack([rho * u / safe, rho * v / safe], dim=-1)


def fisheye_target_to_sensor_torch(q: torch.Tensor, g: FisheyeParams) -> torch.Tensor:
    rho = torch.linalg.norm(q, dim=-1, keepdim=True)
    fac = g.c / torch.sqrt(1.0 + g.k * rho * rho)
    p = fac * q
    p = p * p.new_tensor([g.scale_x, g.scale_y])
    ct, st = math.cos(g.theta), math.sin(g.theta)
    px = ct * p[..., 0] - st * p[..., 1]
    py = st * p[..., 0] + ct * p[..., 1]
    return torch.stack([px + g.center_x, py + g.center_y], dim=-1)


def fisheye_jacobian_torch(q: torch.Tensor, g: FisheyeParams) -> torch.Tensor:
    rho = torch.linalg.norm(q, dim=-1, keepdim=True)
    safe = torch.clamp(rho, min=1e-12)
    denom = 1.0 + g.k * rho * rho
    fac = g.c / torch.sqrt(denom)
    gp = -g.c * g.k * rho / (denom * torch.sqrt(denom))
    outer = q.unsqueeze(-1) * q.unsqueeze(-2) / safe.unsqueeze(-1)
    eye2 = torch.eye(2, device=q.device, dtype=q.dtype)
    base = fac.unsqueeze(-1) * eye2 + gp.unsqueeze(-1) * outer
    ct, st = math.cos(g.theta), math.sin(g.theta)
    rot_sm = q.new_tensor([[ct * g.scale_x, -st * g.scale_y], [st * g.scale_x, ct * g.scale_y]])
    return rot_sm @ base


def build_polar_psf_field(
    sensor_hw: Tuple[int, int],
    g: FisheyeParams,
    radius: int,
    sigma_center: float,
    coma_radial: float,
    astig_rad: float,
    astig_tan: float,
    coma_skew: float,
    chromatic_scale: Tuple[float, float, float],
    chromatic_shift_r: Tuple[float, float, float],
    angle_offset: float,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    hs, ws = sensor_hw
    p = _normalized_grid_torch(hs, ws, device, dtype)
    dx = p[..., 0] - g.center_x
    dy = p[..., 1] - g.center_y
    r = torch.sqrt(dx * dx + dy * dy + 1e-12)
    ang = torch.atan2(dy, dx) + angle_offset

    er = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)
    et = torch.stack([-torch.sin(ang), torch.cos(ang)], dim=-1)

    off_1d = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    oy, ox = torch.meshgrid(off_1d, off_1d, indexing="ij")
    offs = torch.stack([ox, oy], dim=-1).reshape(-1, 2)

    u_r = torch.einsum("hwc,kc->hwk", er, offs)
    u_t = torch.einsum("hwc,kc->hwk", et, offs)
    r2 = (r * r).unsqueeze(-1)
    r1 = r.unsqueeze(-1)

    kernels = []
    for ch in range(3):
        sc = chromatic_scale[ch]
        ur_c = u_r - chromatic_shift_r[ch] * r1
        sig_r = torch.clamp(sigma_center * sc + astig_rad * r2, min=0.25)
        sig_t = torch.clamp(sigma_center * sc + astig_tan * r2, min=0.25)
        skew_term = coma_skew * r2 * torch.tanh(ur_c / torch.clamp(sig_r, min=0.4))
        exponent = -0.5 * ((ur_c - coma_radial * r2) ** 2 / (sig_r ** 2) + (u_t ** 2) / (sig_t ** 2)) + skew_term
        ker = torch.exp(exponent)
        ker = ker / torch.clamp(ker.sum(dim=-1, keepdim=True), min=1e-12)
        kernels.append(ker.permute(2, 0, 1))
    return torch.stack(kernels, dim=0)


def sample_liquid_lens_optics(
    tau: float,
    rng: np.random.Generator,
    cfg: LiquidLensConfig,
    device: torch.device,
) -> Dict[str, object]:
    k_min, k_max = cfg.k_bounds
    k_true = float(np.clip(k_min + tau * (k_max - k_min) + rng.uniform(-0.025, 0.025), 0.35, 2.6))

    cx_true = float(rng.uniform(-0.015, 0.015))
    cy_true = float(rng.uniform(-0.015, 0.015))
    th_true = float(rng.uniform(-0.025, 0.025))
    sx_true = float(1.0 + 0.012 * (0.4 + tau) + rng.uniform(-0.004, 0.004))
    sy_true = float(1.0 - 0.010 * (0.4 + tau) + rng.uniform(-0.004, 0.004))
    g_true = FisheyeParams(
        k=k_true, center_x=cx_true, center_y=cy_true, theta=th_true,
        scale_x=sx_true, scale_y=sy_true, sensor_valid_radius=cfg.sensor_valid_radius
    )

    k_nom = float(k_true * (1.0 - cfg.k_bias_rel * (0.45 + tau) + rng.uniform(-0.006, 0.006)))
    cx_nom = float(cx_true + rng.uniform(-cfg.center_bias, cfg.center_bias))
    cy_nom = float(cy_true + 0.014 * (0.35 + tau) + rng.uniform(-cfg.center_bias, cfg.center_bias))
    th_nom = float(th_true + 0.010 * (tau - 0.3) + rng.uniform(-0.003, 0.003))
    g_0 = FisheyeParams(
        k=k_nom, center_x=cx_nom, center_y=cy_nom, theta=th_nom,
        scale_x=1.0, scale_y=1.0, sensor_valid_radius=cfg.sensor_valid_radius
    )

    sag_coeffs = np.zeros((2, 5, 5), dtype=np.float64)
    sag_coeffs[1, :, :] = -0.010 * (0.25 + tau)
    dev_true = make_deviation(rng, max_magnitude=float(cfg.hidden_dev_max * 0.25), mode="mixed", extent=cfg.canvas_scale)
    dev_true = SmoothDeviation(dev_true.coeffs + sag_coeffs, extent=cfg.canvas_scale, max_magnitude=cfg.hidden_dev_max)

    sigma_c_true = float(0.95 + 0.65 * abs(tau - 0.25) + rng.uniform(-0.02, 0.03))
    astig_rad_true = float(1.30 + 1.75 * tau + rng.uniform(-0.06, 0.06))
    astig_tan_true = float(0.45 + 0.70 * tau + rng.uniform(-0.05, 0.05))
    coma_rad_true = float(0.45 + 0.85 * tau + rng.uniform(-0.05, 0.05))
    coma_skew_true = float(0.50 + 0.60 * tau)
    chrom_scale_true = (1.20, 1.00, 0.84)
    chrom_shift_true = (0.65, 0.0, -0.55)

    H_true_7 = build_polar_psf_field(
        cfg.sensor_hw, g_true, cfg.true_psf_radius,
        sigma_c_true, coma_rad_true, astig_rad_true, astig_tan_true, coma_skew_true,
        chrom_scale_true, chrom_shift_true, angle_offset=0.0, device=device
    )
    H_true_5_ref = build_polar_psf_field(
        cfg.sensor_hw, g_true, cfg.nom_psf_radius,
        sigma_c_true, coma_rad_true, astig_rad_true, astig_tan_true, coma_skew_true,
        chrom_scale_true, chrom_shift_true, angle_offset=0.0, device=device
    )

    sigma_c_nom = float(sigma_c_true * rng.uniform(0.68, 0.88))
    astig_rad_nom = float(astig_rad_true * rng.uniform(0.45, 0.80))
    astig_tan_nom = float(astig_tan_true * rng.uniform(0.45, 0.85))
    coma_rad_nom = float(coma_rad_true * rng.uniform(0.10, 0.45))
    ang_err = float(rng.uniform(-0.18, 0.18))

    H_0 = build_polar_psf_field(
        cfg.sensor_hw, g_0, cfg.nom_psf_radius,
        sigma_c_nom, coma_rad_nom, astig_rad_nom, astig_tan_nom, 0.0,
        (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), angle_offset=ang_err, device=device
    )

    return {
        "tau": float(tau),
        "g_true": g_true,
        "g_0": g_0,
        "dev_true": dev_true,
        "H_true_7": H_true_7,
        "H_true_5_ref": H_true_5_ref,
        "H_0": H_0,
        "noise_sigma": float(rng.uniform(*cfg.noise_sigma_range)),
    }


def render_sensor_observation(
    canvas_chw: torch.Tensor,
    optics: Dict[str, object],
    cfg: LiquidLensConfig,
    rng: np.random.Generator,
) -> Dict[str, torch.Tensor]:
    device = canvas_chw.device
    dtype = canvas_chw.dtype
    ht, wt = cfg.target_hw
    hc, wc = cfg.canvas_hw
    hs, ws = cfg.sensor_hw
    extent = cfg.canvas_scale

    y0 = (hc - ht) // 2
    x0 = (wc - wt) // 2
    x_gt = canvas_chw[:, y0:y0 + ht, x0:x0 + wt].clone()

    g_true: FisheyeParams = optics["g_true"]  # type: ignore
    dev_true: SmoothDeviation = optics["dev_true"]  # type: ignore
    H_true_7: torch.Tensor = optics["H_true_7"]  # type: ignore
    rad = cfg.true_psf_radius
    k_side = 2 * rad + 1

    s = cfg.supersample
    offs_sub = (np.arange(s, dtype=np.float64) + 0.5) / s - 0.5
    p_base = _normalized_grid_torch(hs, ws, device, dtype)
    dx_s, dy_s = 2.0 / ws, 2.0 / hs

    psf_1d = torch.arange(-rad, rad + 1, device=device, dtype=dtype)
    py_k, px_k = torch.meshgrid(psf_1d, psf_1d, indexing="ij")
    psf_offs = torch.stack([px_k * dx_s, py_k * dy_s], dim=-1).reshape(-1, 2)

    dev_coeffs = torch.from_numpy(dev_true.coeffs.astype(np.float32)).to(device).unsqueeze(0)
    dev_ext = float(dev_true.extent)

    sub_list = [p_base + p_base.new_tensor([ox * dx_s, oy * dy_s]) for oy in offs_sub for ox in offs_sub]
    p_subs = torch.stack(sub_list, dim=0)
    p_taps = p_subs.unsqueeze(1) + psf_offs.view(1, -1, 1, 1, 2)
    q0 = fisheye_sensor_to_target_torch(p_taps, g_true)
    s2 = len(sub_list)
    k2 = k_side * k_side
    dev_grid = (q0 / dev_ext).clamp(-1.0, 1.0).reshape(1, s2 * k2 * hs, ws, 2)
    dev_val = F.grid_sample(dev_coeffs, dev_grid, mode="bilinear", padding_mode="border", align_corners=True)
    dev_val = dev_val.reshape(2, s2, k2, hs, ws).permute(1, 2, 3, 4, 0)
    q_true = q0 + dev_val
    grid = (q_true / extent).clamp(-1.0, 1.0).reshape(s2 * k2, hs, ws, 2)

    sampled = F.grid_sample(
        canvas_chw.unsqueeze(0).expand(s2 * k2, -1, -1, -1),
        grid, mode="bilinear", padding_mode="border", align_corners=False,
    ).reshape(s2, k2, 3, hs, ws).mean(dim=0)
    sensor_clean = (sampled.permute(1, 0, 2, 3) * H_true_7).sum(dim=1)

    r_p = torch.linalg.norm(p_base, dim=-1)
    sensor_valid = (r_p <= g_true.sensor_valid_radius).to(dtype)

    noise_sigma = float(optics["noise_sigma"])  # type: ignore
    noise = torch.from_numpy(rng.normal(0.0, noise_sigma, size=(3, hs, ws)).astype(np.float32)).to(device)
    y_obs = torch.clamp(sensor_clean + noise, 0.0, 1.0) * sensor_valid.unsqueeze(0)

    g_0: FisheyeParams = optics["g_0"]  # type: ignore
    q_tgt = _normalized_grid_torch(ht, wt, device, dtype)
    p_from_tgt = fisheye_target_to_sensor_torch(q_tgt, g_0)
    target_valid = (
        (torch.linalg.norm(q_tgt, dim=-1) <= cfg.target_valid_radius)
        & (torch.linalg.norm(p_from_tgt, dim=-1) <= g_0.sensor_valid_radius)
    ).to(dtype)

    return {
        "y": y_obs,
        "x_gt": x_gt,
        "H_0": optics["H_0"],
        "H_true_5_ref": optics["H_true_5_ref"],
        "sensor_valid": sensor_valid,
        "target_valid": target_valid,
    }


def build_nominal_geom_tensors(
    g_0: FisheyeParams,
    sensor_hw: Tuple[int, int],
    target_hw: Tuple[int, int],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Dict[str, torch.Tensor]:
    hs, ws = sensor_hw
    ht, wt = target_hw
    p_s = _normalized_grid_torch(hs, ws, device, dtype)
    q_t = _normalized_grid_torch(ht, wt, device, dtype)

    u_s2t = fisheye_sensor_to_target_torch(p_s, g_0)
    p_t2s = fisheye_target_to_sensor_torch(q_t, g_0)

    dx_s = p_s[..., 0] - g_0.center_x
    dy_s = p_s[..., 1] - g_0.center_y
    r_s = torch.sqrt(dx_s * dx_s + dy_s * dy_s + 1e-12)
    er_x, er_y = dx_s / r_s, dy_s / r_s

    j_t = fisheye_jacobian_torch(q_t, g_0)
    det_j = torch.abs(j_t[..., 0, 0] * j_t[..., 1, 1] - j_t[..., 0, 1] * j_t[..., 1, 0]).clamp_min(1e-6)
    rho_t = torch.linalg.norm(q_t, dim=-1)
    inv_det_s = (1.0 + g_0.k * torch.linalg.norm(u_s2t, dim=-1) ** 2) / max(g_0.c * g_0.c, 1e-6)

    return {
        "u_s2t": u_s2t,
        "p_t2s": p_t2s,
        "er_s": torch.stack([er_x, er_y], dim=-1),
        "r_s": r_s,
        "sensor_meta": torch.stack([r_s, er_x, er_y, dx_s, dy_s, torch.log(inv_det_s.clamp_min(1e-4))], dim=0),
        "target_meta": torch.stack([
            rho_t, q_t[..., 0], q_t[..., 1],
            j_t[..., 0, 0], j_t[..., 0, 1], j_t[..., 1, 0], j_t[..., 1, 1],
            torch.log(det_j),
        ], dim=0),
    }
