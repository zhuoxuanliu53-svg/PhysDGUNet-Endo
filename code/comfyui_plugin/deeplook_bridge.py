"""Bridge utilities connecting DeepLook optical models and RealEndo-v5 suites to ComfyUI."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

CODE_ROOT = Path(__file__).resolve().parents[1]
V6_DIR = Path(os.environ.get("DEEPLOOK_V6_DIR", str(CODE_ROOT / "core")))
DEEPLOOK_ROOT = Path(os.environ.get("DEEPLOOK_ROOT", str(CODE_ROOT)))
DGUNET_DIR = Path(os.environ.get("DGUNET_REF_DIR", str(CODE_ROOT / "third_party" / "DGUNet" / "Deblurring")))

for _p in (V6_DIR, DEEPLOOK_ROOT, DGUNET_DIR):
    _sp = str(_p)
    if _p.exists() and _sp not in sys.path:
        sys.path.insert(0, _sp)

from bench_longrun_and_ood import (  # noqa: E402
    ForensicKernelCache,
    RectifiedDGUNetBaseline,
    build_ood_suites,
    compute_masked_psnr,
)
from model_dgunet_x import DGUNetX  # noqa: E402
from model_pureomni_gs_v5 import PureOmniGSv51  # noqa: E402
from operator_coupled import precompute_nominal_taps  # noqa: E402
import sim_liquid_lens as sl  # noqa: E402
from sim_real_endo import RealEndoConfig  # noqa: E402
from src.geometry import FisheyeParams  # noqa: E402
from train_real_endo import _compute_ssim_masked  # noqa: E402


SUITE_NAMES: Tuple[str, ...] = (
    "ID_Standard",
    "OOD_1_Extrapolated_Tau",
    "OOD_2_Severe_Miscalib",
    "OOD_3a_Wrong_H0_Iso2",
    "OOD_3b_Blind_Impulse_H0",
    "OOD_4_Extreme_Noise",
    "OOD_5_Harsh_Vignette_Tilt",
)

MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
    "PhysDGUNet_512": {
        "arch": "dgunet_x_pro",
        "ckpt": V6_DIR / "checkpoints" / "dgunet_x_pro_res512_best.pt",
        "target_hw": (512, 512),
        "poly_gamma_init": -2.5,
        "desc": "PhysDGUNet (Ours, 512x512, 7.34M params, 7.93 GB native VRAM)",
    },
    "PhysDGUNet_256": {
        "arch": "dgunet_x_pro",
        "ckpt": V6_DIR / "checkpoints" / "dgunet_x_pro_res256_best.pt",
        "target_hw": (256, 256),
        "poly_gamma_init": -2.5,
        "desc": "PhysDGUNet (Ours, 256x256, 6,000 steps, 7.34M params)",
    },
    "DGUNet_CVPR22_512": {
        "arch": "official_dgunet",
        "ckpt": V6_DIR / "checkpoints" / "official_dgunet_res512_best.pt",
        "desc": "DGUNet (CVPR'22, 512x512, 17.33M params)",
    },
    "DGUNet_CVPR22_256": {
        "arch": "official_dgunet",
        "ckpt": V6_DIR / "checkpoints" / "official_dgunet_res256_best.pt",
        "desc": "DGUNet (CVPR'22, 256x256, 6,000 steps, 17.33M params)",
    },
    "Official_DGUNet_1000": {
        "arch": "official_dgunet",
        "ckpt": V6_DIR / "runs" / "longrun_1000_ood_v5" / "Official_DGUNet_step1000.pt",
        "desc": "Baseline Official DGUNet (CVPR 2022, 7-stage, FGDM + Free 3x3 CSFF + ORNet)",
    },
    "DGUNet_X_Pro_1000": {
        "arch": "dgunet_x_pro",
        "ckpt": V6_DIR / "runs" / "dgunet_x_pro_1000" / "DGUNet_X_Pro_step1000.pt",
        "desc": "Option A PhysDGUNet (M0 4-DOF + Simplex Multi-Wiener HQS + ReparamGH-CSFF + 2DGS Head)",
    },
    "PureOmni_GS_v51_1000": {
        "arch": "pureomni_v51",
        "ckpt": V6_DIR / "runs" / "longrun_1000_ood_v5" / "PureOmni_GS_v51_step1000.pt",
        "desc": "Lightweight PureOmni-GS v5.1 (0 free k>1 convs, ReparamGHUNet + Multi-Wiener + 2DGS)",
    },
}

_SUITE_CACHE: Dict[Tuple[int, int], Dict[str, List[Dict[str, torch.Tensor]]]] = {}
_MODEL_CACHE: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
_KCACHE_BY_DEV: Dict[str, ForensicKernelCache] = {}


def resolve_device(device_mode: str = "auto_cuda") -> torch.device:
    if device_mode == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda")


def get_kcache(device: torch.device) -> ForensicKernelCache:
    key = str(device)
    kc = _KCACHE_BY_DEV.get(key)
    if kc is None:
        kc = ForensicKernelCache(device=device)
        _KCACHE_BY_DEV[key] = kc
    return kc


def get_cached_suites(n_cases: int = 24, dataset_seed: int = 2026) -> Dict[str, List[Dict[str, torch.Tensor]]]:
    key = (int(n_cases), int(dataset_seed))
    if key not in _SUITE_CACHE:
        splits = sl.load_splits()
        _SUITE_CACHE[key] = build_ood_suites(splits["test"], n_cases=int(n_cases), seed=int(dataset_seed))
    return _SUITE_CACHE[key]


def load_model_bundle(
    model_preset: str,
    device_mode: str = "auto_cuda",
    custom_ckpt_path: str = "",
) -> Dict[str, Any]:
    if model_preset not in MODEL_PRESETS:
        raise ValueError(f"Unknown model_preset '{model_preset}'. Expected one of {list(MODEL_PRESETS)}")
    spec = MODEL_PRESETS[model_preset]
    ckpt_path = Path(custom_ckpt_path.strip()) if custom_ckpt_path.strip() else Path(spec["ckpt"])
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = resolve_device(device_mode)
    cache_key = (model_preset, str(ckpt_path.resolve()), str(device))
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    arch = str(spec["arch"])
    if arch == "official_dgunet":
        model: nn.Module = RectifiedDGUNetBaseline()
    elif arch == "dgunet_x_pro":
        model = DGUNetX(
            preset="pro",
            target_hw=spec.get("target_hw", (256, 256)),
            poly_gamma_init=spec.get("poly_gamma_init", -1.5),
        )
    elif arch == "pureomni_v51":
        model = PureOmniGSv51(target_hw=(256, 256))
    else:
        raise ValueError(f"Unsupported arch: {arch}")

    state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(device).eval()

    n_params = sum(p.numel() for p in model.parameters())
    bundle = {
        "preset": model_preset,
        "arch": arch,
        "model": model,
        "device": device,
        "n_params": n_params,
        "params_m": round(n_params / 1e6, 4),
        "ckpt_path": str(ckpt_path),
        "desc": spec["desc"],
    }
    _MODEL_CACHE[cache_key] = bundle
    return bundle


def chw_to_comfy(img_chw_or_bchw: torch.Tensor) -> torch.Tensor:
    """Convert [C,H,W] or [B,C,H,W] tensor in [0,1] to ComfyUI IMAGE [B,H,W,C] on CPU float32."""
    t = img_chw_or_bchw.detach().float().cpu()
    if t.ndim == 3:
        t = t.unsqueeze(0)
    if t.shape[1] == 1:
        t = t.repeat(1, 3, 1, 1)
    elif t.shape[1] > 3:
        t = t[:, :3]
    return t.clamp(0.0, 1.0).permute(0, 2, 3, 1).contiguous()


def comfy_to_bchw(img_bhwc: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Convert ComfyUI IMAGE [B,H,W,C] to [B,3,H,W] on target device."""
    t = img_bhwc.detach().float().to(device)
    if t.ndim == 3:
        t = t.unsqueeze(0)
    t = t[..., :3].permute(0, 3, 1, 2).contiguous()
    return t.clamp(0.0, 1.0)


def batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            t = v.to(device)
            if k in ("y", "x_gt", "H_0", "H_true_5_ref", "u_s2t", "p_t2s", "er_s", "u0_taps") and t.ndim in (3, 4):
                pass
            out[k] = t
    return out


def ensure_batched_case(case_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure sample tensors have leading batch dim B=1 while keeping metadata keys."""
    batched: Dict[str, Any] = {}
    for k, v in case_dict.items():
        if isinstance(v, torch.Tensor):
            if k in ("y", "x_gt", "sensor_meta", "target_meta", "er_s", "u_s2t", "p_t2s") and v.ndim == 3:
                batched[k] = v.unsqueeze(0)
            elif k in ("H_0", "H_true_5_ref") and v.ndim == 4:
                batched[k] = v.unsqueeze(0)
            elif k in ("sensor_valid", "target_valid", "r_s") and v.ndim == 2:
                batched[k] = v.unsqueeze(0)
            elif k == "u0_taps" and v.ndim == 3:
                batched[k] = v.unsqueeze(0)
            elif k == "tau" and v.ndim == 0:
                batched[k] = v.unsqueeze(0)
            else:
                batched[k] = v
        else:
            batched[k] = v
    return batched


def make_custom_endo_batch(
    image_bhwc: torch.Tensor,
    tau_defocus: float,
    fisheye_k: float,
    apply_endo_sim: bool,
    custom_seed: int = 2026,
) -> Dict[str, Any]:
    """Build a DL_BATCH dict from an arbitrary ComfyUI IMAGE [B,H,W,C]."""
    cpu = torch.device("cpu")
    img_bchw = comfy_to_bchw(image_bhwc[:1], cpu)  # [1, 3, H, W]
    cfg = RealEndoConfig()
    hs, ws = cfg.base.sensor_hw
    ht, wt = cfg.base.target_hw
    rng = np.random.default_rng(int(custom_seed))

    if apply_endo_sim:
        hc, wc = cfg.base.canvas_hw
        canvas_chw = F.interpolate(img_bchw, size=(hc, wc), mode="bilinear", align_corners=False)[0]
        optics = sl.sample_liquid_lens_optics(float(tau_defocus), rng, cfg.base, cpu)
        optics["noise_sigma"] = 0.0
        obs = sl.render_sensor_observation(canvas_chw, optics, cfg.base, rng)
        nom = sl.build_nominal_geom_tensors(optics["g_0"], (hs, ws), (ht, wt), cpu)
        u0_taps = precompute_nominal_taps(optics["g_0"], (hs, ws), psf_radius=cfg.base.nom_psf_radius, device=cpu)

        sv = obs["sensor_valid"].unsqueeze(0)
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, hs), torch.linspace(-1, 1, ws), indexing="ij")
        r2 = (xx * xx + yy * yy).clamp(0.0, 1.5)
        v2 = float(rng.uniform(*cfg.vignette_range))
        ax = float(rng.uniform(-cfg.tilt_amp, cfg.tilt_amp))
        ay = float(rng.uniform(-cfg.tilt_amp, cfg.tilt_amp))
        c_sh = (1.0 - v2 * r2 + 0.08 * (1.0 - r2).clamp_min(0.0)) * (1.0 + ax * xx + ay * yy)
        shading = c_sh.unsqueeze(0).clamp(0.65, 1.25)
        y_lit = (obs["y"] * shading).clamp(0.0, 1.0)
        read_sig = float(rng.uniform(*cfg.read_noise_range))
        shot_std = cfg.shot_noise_scale * torch.sqrt(y_lit.clamp_min(0.02))
        noise = torch.from_numpy(rng.standard_normal(tuple(y_lit.shape)).astype(np.float32)) * torch.sqrt(
            shot_std ** 2 + read_sig ** 2
        )
        y_obs = ((y_lit + noise) * sv).clamp(0.0, 1.0)

        case = {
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
            "tau": torch.tensor(float(tau_defocus), dtype=torch.float32),
            "suite_name": "Custom_Simulated_Endo",
            "case_idx": 0,
            "has_gt": True,
        }
        return ensure_batched_case(case)

    # Real-photo mode: treat uploaded image as distorted sensor input (resize to 128x128)
    g_0 = FisheyeParams(
        k=float(fisheye_k),
        center_x=0.0,
        center_y=0.0,
        theta=0.0,
        scale_x=1.0,
        scale_y=1.0,
        sensor_valid_radius=cfg.base.sensor_valid_radius,
    )
    p_s = sl._normalized_grid_torch(hs, ws, cpu, torch.float32)
    q_t = sl._normalized_grid_torch(ht, wt, cpu, torch.float32)
    sensor_valid = (torch.linalg.norm(p_s, dim=-1) <= g_0.sensor_valid_radius).float()
    p_from_tgt = sl.fisheye_target_to_sensor_torch(q_t, g_0)
    target_valid = (
        (torch.linalg.norm(q_t, dim=-1) <= cfg.base.target_valid_radius)
        & (torch.linalg.norm(p_from_tgt, dim=-1) <= g_0.sensor_valid_radius)
    ).float()

    y_s = F.interpolate(img_bchw, size=(hs, ws), mode="bilinear", align_corners=False)[0] * sensor_valid.unsqueeze(0)
    sigma_c = 0.85 + 0.50 * abs(float(tau_defocus) - 0.25)
    H_0 = sl.build_polar_psf_field(
        (hs, ws),
        g_0,
        cfg.base.nom_psf_radius,
        sigma_center=sigma_c,
        coma_radial=0.25 + 0.45 * float(tau_defocus),
        astig_rad=0.90 + 1.20 * float(tau_defocus),
        astig_tan=0.35 + 0.50 * float(tau_defocus),
        coma_skew=0.0,
        chromatic_scale=(1.0, 1.0, 1.0),
        chromatic_shift_r=(0.0, 0.0, 0.0),
        angle_offset=0.0,
        device=cpu,
    )
    nom = sl.build_nominal_geom_tensors(g_0, (hs, ws), (ht, wt), cpu)
    u0_taps = precompute_nominal_taps(g_0, (hs, ws), psf_radius=cfg.base.nom_psf_radius, device=cpu)
    rect_preview = F.grid_sample(
        y_s.unsqueeze(0), nom["p_t2s"].unsqueeze(0), mode="bilinear", padding_mode="zeros", align_corners=False
    )[0] * target_valid.unsqueeze(0)

    case = {
        "y": y_s,
        "x_gt": rect_preview,
        "H_0": H_0,
        "H_true_5_ref": H_0,
        "sensor_valid": sensor_valid,
        "target_valid": target_valid,
        "u_s2t": nom["u_s2t"],
        "p_t2s": nom["p_t2s"],
        "er_s": nom["er_s"],
        "r_s": nom["r_s"],
        "sensor_meta": nom["sensor_meta"],
        "target_meta": nom["target_meta"],
        "u0_taps": u0_taps,
        "tau": torch.tensor(float(tau_defocus), dtype=torch.float32),
        "suite_name": "Custom_Real_Photo",
        "case_idx": 0,
        "has_gt": False,
    }
    return ensure_batched_case(case)


@torch.no_grad()
def compute_single_forensic(
    pred_bchw: torch.Tensor,
    batch: Dict[str, Any],
) -> Dict[str, float]:
    """Compute exact masked forensic metrics for a single restored [1,3,H,W] image."""
    device = pred_bchw.device
    kcache = get_kcache(device)
    tv = batch["target_valid"].to(device)
    if tv.ndim == 3:
        tv = tv.unsqueeze(1)
    xh = pred_bchw.clamp(0.0, 1.0) * tv
    x_gt = batch["x_gt"].to(device)
    if x_gt.ndim == 3:
        x_gt = x_gt.unsqueeze(0)
    x_gt_m = x_gt.clamp(0.0, 1.0) * tv

    m1 = tv > 0.5
    m3 = m1.expand_as(xh)
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    psnr = compute_masked_psnr(xh, x_gt_m, tv)
    ssim = _compute_ssim_masked(xh, x_gt_m, tv)

    mu_x = kcache.blur_11(xh)
    mu_y = kcache.blur_11(x_gt_m)
    sxx = kcache.blur_11(xh * xh) - mu_x * mu_x
    syy = kcache.blur_11(x_gt_m * x_gt_m) - mu_y * mu_y
    sxy = kcache.blur_11(xh * x_gt_m) - mu_x * mu_y
    sig_x = sxx.clamp_min(0.0).sqrt()
    sig_y = syy.clamp_min(0.0).sqrt()

    L_val = float(((2 * mu_x * mu_y + C1) / (mu_x * mu_x + mu_y * mu_y + C1))[m3].mean().item())
    C_val = float(((2 * sig_x * sig_y + C2) / (sxx.clamp_min(0.0) + syy.clamp_min(0.0) + C2))[m3].mean().item())
    S_val = float(((sxy + 0.5 * C2) / (sig_x * sig_y + 0.5 * C2))[m3].mean().item())

    g_gt = kcache.grad_mag(x_gt_m)
    g_xh = kcache.grad_mag(xh)
    q80 = torch.quantile(g_gt[m1], 0.80)
    e_mask = ((g_gt >= q80) & m1).expand_as(xh)
    s_mask = ((g_gt < q80) & m1).expand_as(xh)
    edge_mse = float(((xh - x_gt_m) ** 2)[e_mask].mean().item() * 1e4)
    smth_mse = float(((xh - x_gt_m) ** 2)[s_mask].mean().item() * 1e4)
    gmag = float(g_xh[m1].mean().item())

    m_in = ((kcache.r_map < 0.35) & m1).expand_as(xh)
    m_out = ((kcache.r_map >= 0.70) & m1).expand_as(xh)
    r_in = 10.0 * math.log10(1.0 / max(1e-10, ((xh - x_gt_m) ** 2)[m_in].mean().item()))
    r_out = 10.0 * math.log10(1.0 / max(1e-10, ((xh - x_gt_m) ** 2)[m_out].mean().item()))
    b_in = float((xh - x_gt_m)[m_in].mean().item())
    b_out = float((xh - x_gt_m)[m_out].mean().item())

    return {
        "PSNR": round(psnr, 4),
        "SSIM": round(ssim, 4),
        "L": round(L_val, 4),
        "C": round(C_val, 4),
        "S": round(S_val, 4),
        "edge_mse": round(edge_mse, 3),
        "smth_mse": round(smth_mse, 3),
        "gmag": round(gmag, 5),
        "r_in": round(r_in, 4),
        "r_out": round(r_out, 4),
        "b_in": round(b_in, 5),
        "b_out": round(b_out, 5),
    }


def make_false_color_map(scalar_1hw: torch.Tensor, scale: Optional[float] = None) -> torch.Tensor:
    """Map [1, H, W] scalar tensor into an RGB turbo/inferno-like tensor [3, H, W] in [0,1]."""
    x = scalar_1hw.detach().float().cpu().squeeze(0)
    if scale is None:
        vmax = float(x.max().item())
        vmin = float(x.min().item())
        norm = ((x - vmin) / max(1e-6, vmax - vmin)).clamp(0.0, 1.0)
    else:
        norm = (x / max(1e-6, scale)).clamp(0.0, 1.0)
    # Piecewise thermal colormap: black -> blue -> cyan -> yellow -> red -> white
    r = torch.clamp(2.2 * norm - 0.55, 0.0, 1.0)
    g = torch.clamp(2.4 * norm - 0.95, 0.0, 1.0) * 0.85 + 0.35 * torch.sin(math.pi * norm)
    b = torch.clamp(1.0 - 1.8 * (norm - 0.25).abs(), 0.0, 1.0) * (1.0 - 0.65 * norm)
    return torch.stack([r, g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)], dim=0)


def tensor_chw_to_pil(img_chw: torch.Tensor) -> Image.Image:
    arr = (img_chw.detach().float().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


def pil_to_comfy(pil_img: Image.Image) -> torch.Tensor:
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).contiguous()


def draw_label_banner(pil_img: Image.Image, title: str, bg_color: Tuple[int, int, int] = (24, 28, 36)) -> Image.Image:
    w, h = pil_img.size
    bar_h = 28
    out = Image.new("RGB", (w, h + bar_h), bg_color)
    out.paste(pil_img, (0, bar_h))
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()
    draw.text((8, 7), title, fill=(240, 244, 250), font=font)
    return out


def find_capillary_patch(gt_chw: torch.Tensor, tv_2d: torch.Tensor, patch: int = 56) -> Tuple[int, int]:
    g = ForensicKernelCache.grad_mag(gt_chw.unsqueeze(0))[0, 0] * (tv_2d > 0.5).float()
    _, h, w = gt_chw.shape
    score = F.avg_pool2d(g.unsqueeze(0).unsqueeze(0), kernel_size=patch, stride=8)[0, 0]
    tv_ok = F.avg_pool2d((tv_2d > 0.5).float().unsqueeze(0).unsqueeze(0), kernel_size=patch, stride=8)[0, 0] > 0.90
    if bool(tv_ok.any()):
        score = torch.where(tv_ok, score, torch.full_like(score, -1.0))
    idx = int(torch.argmax(score).item())
    pw = score.shape[1]
    ry, rx = (idx // pw) * 8, (idx % pw) * 8
    ry = min(max(0, ry), max(0, h - patch))
    rx = min(max(0, rx), max(0, w - patch))
    return rx, ry


def render_metrics_card(title: str, metrics: Dict[str, float], has_gt: bool = True) -> torch.Tensor:
    img = Image.new("RGB", (512, 256), (18, 22, 30))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    draw.rectangle([0, 0, 511, 36], fill=(34, 42, 58))
    draw.text((14, 12), title, fill=(255, 220, 120), font=font)
    if not has_gt:
        lines = [
            "Mode: Real / Unpaired Input (No Ground Truth)",
            f"Mean Gradient Sharpness (gmag): {metrics.get('gmag', 0.0):.5f}",
            "To measure PSNR / SSIM / edge_mse, enable apply_endo_sim",
            "or use DeepLook_RealEndoSuiteLoader.",
        ]
    else:
        lines = [
            f"PSNR      : {metrics['PSNR']:.4f} dB       SSIM   : {metrics['SSIM']:.4f}",
            f"Luminance : L = {metrics['L']:.4f}        Contrast C = {metrics['C']:.4f}   Struct S = {metrics['S']:.4f}",
            f"Edge MSE  : {metrics['edge_mse']:.3f} (x1e-4)  Smooth : {metrics['smth_mse']:.3f}",
            f"Grad Mag  : {metrics['gmag']:.5f}",
            f"Radial    : r_in = {metrics['r_in']:.3f} dB  |  r_out = {metrics['r_out']:.3f} dB",
            f"Lum Bias  : b_in = {metrics['b_in']:+.5f} |  b_out = {metrics['b_out']:+.5f}",
        ]
    y_pos = 54
    for ln in lines:
        draw.text((16, y_pos), ln, fill=(225, 232, 240), font=font)
        y_pos += 30
    return pil_to_comfy(img)


def render_side_by_side_board(
    batch: Dict[str, Any],
    base_bchw: torch.Tensor,
    opt_bchw: torch.Tensor,
    baseline_label: str,
    option_a_label: str,
    zoom_scale: int = 4,
) -> Tuple[torch.Tensor, str]:
    """Render 2x4 comparison plate: Full views + zoomed capillary ROI & error maps."""
    device = base_bchw.device
    tv = batch["target_valid"].to(device)
    if tv.ndim == 3:
        tv = tv.unsqueeze(1)
    y_s = batch["y"].to(device)
    p_t2s = batch["p_t2s"].to(device)
    rect = (F.grid_sample(y_s, p_t2s, mode="bilinear", padding_mode="zeros", align_corners=False) * tv).clamp(0.0, 1.0)
    base_m = (base_bchw * tv).clamp(0.0, 1.0)
    opt_m = (opt_bchw * tv).clamp(0.0, 1.0)
    has_gt = bool(batch.get("has_gt", True))

    if has_gt:
        gt = batch["x_gt"].to(device)
        if gt.ndim == 3:
            gt = gt.unsqueeze(0)
        gt_m = (gt * tv).clamp(0.0, 1.0)
        m_ref = compute_single_forensic(rect, batch)
        m_base = compute_single_forensic(base_m, batch)
        m_opt = compute_single_forensic(opt_m, batch)
        d_psnr = m_opt["PSNR"] - m_base["PSNR"]
        d_ssim = m_opt["SSIM"] - m_base["SSIM"]
        d_edge = m_opt["edge_mse"] - m_base["edge_mse"]
        roi_ref = gt_m[0]
    else:
        gt_m = rect
        m_ref = m_base = m_opt = None
        d_psnr = d_ssim = d_edge = 0.0
        roi_ref = opt_m[0]

    patch_sz = max(32, min(64, 256 // max(2, int(zoom_scale))))
    rx, ry = find_capillary_patch(roi_ref, tv[0, 0], patch=patch_sz)

    def _tile_with_box(t_chw: torch.Tensor, label: str, header_col: Tuple[int, int, int]) -> Image.Image:
        im = tensor_chw_to_pil(t_chw)
        d = ImageDraw.Draw(im)
        d.rectangle([rx, ry, rx + patch_sz, ry + patch_sz], outline=(255, 59, 48), width=2)
        return draw_label_banner(im, label, bg_color=header_col)

    def _crop_zoom(t_chw: torch.Tensor, label: str, header_col: Tuple[int, int, int]) -> Image.Image:
        crop = tensor_chw_to_pil(t_chw[:, ry : ry + patch_sz, rx : rx + patch_sz]).resize(
            (256, 256), Image.Resampling.NEAREST
        )
        return draw_label_banner(crop, label, bg_color=header_col)

    if has_gt:
        t1_lbl = f"Rectify | {m_ref['PSNR']:.2f}dB / {m_ref['SSIM']:.3f}"
        t2_lbl = f"Baseline | {m_base['PSNR']:.2f}dB / {m_base['SSIM']:.3f}"
        t3_lbl = f"Option A | {m_opt['PSNR']:.2f}dB ({d_psnr:+.2f}) / {m_opt['SSIM']:.3f}"
        t4_lbl = f"GT | {batch.get('suite_name', 'Suite')} #{int(batch.get('case_idx', 0))}"

        err_base = make_false_color_map((base_m[0] - gt_m[0]).abs().mean(dim=0, keepdim=True), scale=0.18)
        err_opt = make_false_color_map((opt_m[0] - gt_m[0]).abs().mean(dim=0, keepdim=True), scale=0.18)
        b1 = _crop_zoom(gt_m[0], f"GT Capillary ROI ({patch_sz}x{patch_sz})", (38, 46, 56))
        b2 = _crop_zoom(base_m[0], f"Baseline Zoom | edge={m_base['edge_mse']:.1f}", (110, 62, 24))
        b3 = _crop_zoom(opt_m[0], f"Option A Zoom | edge={m_opt['edge_mse']:.1f} ({d_edge:+.1f})", (24, 96, 56))
        # Split error comparison: left=|Base-GT|, right=|OptA-GT|
        eb_im = tensor_chw_to_pil(err_base)
        eo_im = tensor_chw_to_pil(err_opt)
        err_pair = Image.new("RGB", (256, 256), (12, 14, 18))
        err_pair.paste(eb_im.resize((126, 256), Image.Resampling.BILINEAR), (0, 0))
        err_pair.paste(eo_im.resize((126, 256), Image.Resampling.BILINEAR), (130, 0))
        b4 = draw_label_banner(err_pair, "|Base-GT| (L) vs |OptA-GT| (R)", bg_color=(45, 48, 60))
    else:
        t1_lbl = "Rectify Input (Bilinear)"
        t2_lbl = f"{baseline_label}"
        t3_lbl = f"{option_a_label}"
        t4_lbl = "M0 Photometric Clean (2x)"
        b1 = _crop_zoom(rect[0], "Rectify ROI Zoom", (38, 46, 56))
        b2 = _crop_zoom(base_m[0], "Baseline ROI Zoom", (110, 62, 24))
        b3 = _crop_zoom(opt_m[0], "Option A ROI Zoom", (24, 96, 56))
        diff_im = make_false_color_map((opt_m[0] - base_m[0]).abs().mean(dim=0, keepdim=True), scale=0.15)
        b4 = draw_label_banner(tensor_chw_to_pil(diff_im), "|Option A - Baseline| Diff", bg_color=(45, 48, 60))
        gt_m = rect

    top_tiles = [
        _tile_with_box(rect[0], t1_lbl, (38, 46, 56)),
        _tile_with_box(base_m[0], t2_lbl, (110, 62, 24)),
        _tile_with_box(opt_m[0], t3_lbl, (24, 96, 56)),
        _tile_with_box(gt_m[0], t4_lbl, (32, 66, 108)),
    ]
    bot_tiles = [b1, b2, b3, b4]

    pad = 8
    tw, th = top_tiles[0].size
    board_w = 4 * tw + 5 * pad
    board_h = 2 * th + 3 * pad
    board = Image.new("RGB", (board_w, board_h), (16, 18, 24))
    for c_i, tile in enumerate(top_tiles):
        board.paste(tile, (pad + c_i * (tw + pad), pad))
    for c_i, tile in enumerate(bot_tiles):
        board.paste(tile, (pad + c_i * (tw + pad), 2 * pad + th))

    if has_gt:
        summary = (
            f"Suite={batch.get('suite_name', 'Suite')} #{int(batch.get('case_idx', 0))} (tau={float(batch['tau'].item()):.2f})\n"
            f"{baseline_label}: PSNR={m_base['PSNR']:.4f} dB, SSIM={m_base['SSIM']:.4f}, L={m_base['L']:.4f}, "
            f"S={m_base['S']:.4f}, edge_mse={m_base['edge_mse']:.3f}\n"
            f"{option_a_label}: PSNR={m_opt['PSNR']:.4f} dB ({d_psnr:+.4f}), SSIM={m_opt['SSIM']:.4f} ({d_ssim:+.4f}), "
            f"L={m_opt['L']:.4f}, S={m_opt['S']:.4f}, edge_mse={m_opt['edge_mse']:.3f} ({d_edge:+.3f})"
        )
    else:
        summary = f"Custom Real Photo Comparison: {baseline_label} vs {option_a_label} (No Ground Truth)"

    return pil_to_comfy(board), summary
