"""RealEndo-Challenge Co-Benchmark: Train & Evaluate V13 Aurora-EGS vs Predecessors & V3 LightguideCam.

Uses strictly identical RealEndoConfig splits/seeds/batches (sim_real_endo.py) and Haar-HF loss,
measuring Parseval-exact Low-Freq (<0.25) and High-Freq (>=0.25) PSNR alongside Full/Periph PSNR,
SSIM, Sobel EdgeRed, PSF_Red, and Warmed B=8 Latency.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
V3_DIR = ROOT.parent / "coupled_unroll_v3"


def _load_module_from(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _haar_dwt2(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x00 = x[:, :, 0::2, 0::2]
    x01 = x[:, :, 0::2, 1::2]
    x10 = x[:, :, 1::2, 0::2]
    x11 = x[:, :, 1::2, 1::2]
    ll = 0.5 * (x00 + x01 + x10 + x11)
    hl = 0.5 * (x00 - x01 + x10 - x11)
    lh = 0.5 * (x00 + x01 - x10 - x11)
    hh = 0.5 * (x00 - x01 - x10 + x11)
    return ll, hl, lh, hh


def _sobel_grad(x: torch.Tensor) -> torch.Tensor:
    kx = x.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).view(1, 1, 3, 3) / 4.0
    ky = x.new_tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]).view(1, 1, 3, 3) / 4.0
    b, c, h, w = x.shape
    xf = x.reshape(b * c, 1, h, w)
    return torch.cat([F.conv2d(xf, kx, padding=1), F.conv2d(xf, ky, padding=1)], dim=1).reshape(b, 2 * c, h, w)


def _compute_ssim_masked(x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> float:
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    w = torch.ones((3, 1, 11, 11), device=x.device, dtype=x.dtype) / 121.0
    mu_x = F.conv2d(x, w, padding=5, groups=3)
    mu_y = F.conv2d(y, w, padding=5, groups=3)
    sig_x = F.conv2d(x * x, w, padding=5, groups=3) - mu_x * mu_x
    sig_y = F.conv2d(y * y, w, padding=5, groups=3) - mu_y * mu_y
    sig_xy = F.conv2d(x * y, w, padding=5, groups=3) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x + sig_y + c2).clamp_min(1e-8)
    )
    m = mask.unsqueeze(1) if mask.ndim == 3 else mask
    return float((ssim_map * m).sum() / (m.sum() * 3.0).clamp_min(1.0))


def _ssim_loss_masked(x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    w = torch.ones((3, 1, 11, 11), device=x.device, dtype=x.dtype) / 121.0
    mu_x = F.conv2d(x, w, padding=5, groups=3)
    mu_y = F.conv2d(y, w, padding=5, groups=3)
    sig_x = (F.conv2d(x * x, w, padding=5, groups=3) - mu_x * mu_x).clamp_min(0.0)
    sig_y = (F.conv2d(y * y, w, padding=5, groups=3) - mu_y * mu_y).clamp_min(0.0)
    sig_xy = F.conv2d(x * y, w, padding=5, groups=3) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x + sig_y + c2).clamp_min(1e-8)
    )
    return 1.0 - (ssim_map * mask).sum() / (mask.sum() * 3.0).clamp_min(1.0)


def _haar_hf_image_loss(x_pred: torch.Tensor, x_gt: torch.Tensor, m: torch.Tensor, denom: torch.Tensor) -> torch.Tensor:
    diff = x_pred - x_gt
    mse_loss = (diff * diff * m).sum() / denom
    charb = (torch.sqrt(diff * diff + 1e-6) * m).sum() / denom
    grad_l1 = ((_sobel_grad(x_pred) - _sobel_grad(x_gt)).abs() * m).sum() / (denom * 2.0)
    _, hl_p, lh_p, hh_p = _haar_dwt2(x_pred)
    _, hl_g, lh_g, hh_g = _haar_dwt2(x_gt)
    m_lr = (F.avg_pool2d(m, 2) > 0.99).to(m.dtype)
    denom_lr = (m_lr.sum() * 9.0).clamp_min(1.0)
    hf_diff = torch.cat([hl_p - hl_g, lh_p - lh_g, hh_p - hh_g], dim=1)
    hf_charb = (torch.sqrt(hf_diff * hf_diff + 1e-6) * m_lr).sum() / denom_lr
    ssim_l = _ssim_loss_masked(x_pred, x_gt, m)
    return 20.0 * mse_loss + 0.35 * charb + 0.15 * grad_l1 + 0.40 * hf_charb + 0.025 * ssim_l


class _LocalLossNamespace:
    sobel_grad = staticmethod(_sobel_grad)
    compute_ssim_masked = staticmethod(_compute_ssim_masked)
    haar_dwt2 = staticmethod(_haar_dwt2)

    @staticmethod
    def _image_loss(x_pred, x_gt, m, denom, loss_mode="haar_hf"):
        return _haar_hf_image_loss(x_pred, x_gt, m, denom)


def _get_shared_helpers(worker: str):
    """Import RealEndo simulator cleanly; only load v6 train_eval.build_model in v6 worker."""
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
    sl = _load_module_from("v6_sim_liquid_lens", ROOT / "sim_liquid_lens.py")
    sre = _load_module_from("v6_sim_real_endo", ROOT / "sim_real_endo.py")
    te = _load_module_from("v6_train_eval_helpers", ROOT / "train_eval.py") if worker == "v6" else _LocalLossNamespace()
    return sl, sre, te


def compute_spectral_band_mse(diff_masked: torch.Tensor, valid_pixels_ch: float) -> Tuple[float, float, float, float]:
    """Parseval-exact ortho FFT2 decomposition into Low (<0.15), Mid+High (>=0.15), and Strict-High (>=0.25) MSE."""
    _, _, h, w = diff_masked.shape
    fy = torch.fft.fftshift(torch.fft.fftfreq(h, device=diff_masked.device))
    fx = torch.fft.fftshift(torch.fft.fftfreq(w, device=diff_masked.device))
    yy, xx = torch.meshgrid(fy, fx, indexing="ij")
    fr = torch.sqrt(yy * yy + xx * xx)
    low_mask = (fr < 0.15).to(diff_masked.dtype)[None, None, :, :]
    high_mask = 1.0 - low_mask
    high25_mask = (fr >= 0.25).to(diff_masked.dtype)[None, None, :, :]

    D = torch.fft.fftshift(torch.fft.fft2(diff_masked, norm="ortho"), dim=(-2, -1))
    p = (D.real * D.real + D.imag * D.imag)
    mse_total = float((diff_masked * diff_masked).sum().item() / valid_pixels_ch)
    mse_low = float((p * low_mask).sum().item() / valid_pixels_ch)
    mse_high = float((p * high_mask).sum().item() / valid_pixels_ch)
    mse_high25 = float((p * high25_mask).sum().item() / valid_pixels_ch)
    assert abs(mse_total - (mse_low + mse_high)) < 1e-5 * max(1.0, mse_total), (
        f"Parseval mismatch: total={mse_total}, sum={mse_low + mse_high}"
    )
    return mse_total, mse_low, mse_high, mse_high25


@torch.no_grad()
def evaluate_real_endo_draft(cases: List[Dict[str, torch.Tensor]], sobel_grad, compute_ssim_masked, haar_dwt2, device: torch.device) -> Dict[str, float]:
    psnrs, low_psnrs, high_psnrs, h25_psnrs, cen_psnrs, per_psnrs = [], [], [], [], [], []
    edges, ssims, haar_hfs = [], [], []
    for c in cases:
        y = c["y"].unsqueeze(0).to(device)
        p = c["p_t2s"].unsqueeze(0).to(device)
        xgt = c["x_gt"].unsqueeze(0).to(device)
        m = c["target_valid"].to(device)
        r_t = c["target_meta"][0].to(device)
        d = F.grid_sample(y, p, mode="bilinear", padding_mode="zeros", align_corners=False) * m
        diff = (d[0] - xgt[0]) * m
        denom = float((m.sum() * 3.0).clamp_min(1.0).item())
        mse_t, mse_l, mse_h, mse_h25 = compute_spectral_band_mse(diff.unsqueeze(0), denom)
        psnrs.append(-10.0 * math.log10(max(mse_t, 1e-10)))
        low_psnrs.append(-10.0 * math.log10(max(mse_l, 1e-10)))
        high_psnrs.append(-10.0 * math.log10(max(mse_h, 1e-10)))
        h25_psnrs.append(-10.0 * math.log10(max(mse_h25, 1e-10)))

        mc = m * (r_t <= 0.45).float()
        mp = m * (r_t > 0.45).float()
        cen_mse = float(((diff ** 2).mean(dim=0) * mc).sum() / mc.sum().clamp_min(1.0))
        per_mse = float(((diff ** 2).mean(dim=0) * mp).sum() / mp.sum().clamp_min(1.0))
        cen_psnrs.append(-10.0 * math.log10(max(cen_mse, 1e-10)))
        per_psnrs.append(-10.0 * math.log10(max(per_mse, 1e-10)))

        edges.append(float((((sobel_grad(d) - sobel_grad(xgt)).abs().mean(dim=1)[0]) * m).sum() / m.sum().clamp_min(1.0)))
        ssims.append(compute_ssim_masked(d, xgt, m.unsqueeze(0)))

        _, hl_p, lh_p, hh_p = haar_dwt2(d)
        _, hl_g, lh_g, hh_g = haar_dwt2(xgt)
        m_lr = (F.avg_pool2d(m[None, None], 2) > 0.99).to(m.dtype)
        hf_err = (torch.cat([hl_p - hl_g, lh_p - lh_g, hh_p - hh_g], dim=1).abs() * m_lr).sum() / (m_lr.sum() * 9.0).clamp_min(1.0)
        haar_hfs.append(float(hf_err.item()))

    return {
        "psnr": float(np.mean(psnrs)),
        "psnr_low": float(np.mean(low_psnrs)),
        "psnr_high": float(np.mean(high_psnrs)),
        "psnr_high25": float(np.mean(h25_psnrs)),
        "center_psnr": float(np.mean(cen_psnrs)),
        "periph_psnr": float(np.mean(per_psnrs)),
        "edge_l1": float(np.mean(edges)),
        "ssim": float(np.mean(ssims)),
        "haar_hf_l1": float(np.mean(haar_hfs)),
    }


@torch.no_grad()
def evaluate_real_endo_model(
    model: nn.Module,
    cases: List[Dict[str, torch.Tensor]],
    draft_ref: Dict[str, float],
    sobel_grad,
    compute_ssim_masked,
    haar_dwt2,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    psnrs, low_psnrs, high_psnrs, h25_psnrs, cen_psnrs, per_psnrs = [], [], [], [], [], []
    edges, ssims, haar_hfs, psf_reds = [], [], [], []
    for c in cases:
        batch = {k: v.unsqueeze(0).to(device) for k, v in c.items()}
        out = model(batch)
        xhat = out["x_hat"].clamp(0.0, 1.0)
        xgt = batch["x_gt"]
        m = batch["target_valid"][0]
        r_t = batch["target_meta"][0, 0]

        diff = (xhat[0] - xgt[0]) * m
        denom = float((m.sum() * 3.0).clamp_min(1.0).item())
        mse_t, mse_l, mse_h, mse_h25 = compute_spectral_band_mse(diff.unsqueeze(0), denom)
        psnrs.append(-10.0 * math.log10(max(mse_t, 1e-10)))
        low_psnrs.append(-10.0 * math.log10(max(mse_l, 1e-10)))
        high_psnrs.append(-10.0 * math.log10(max(mse_h, 1e-10)))
        h25_psnrs.append(-10.0 * math.log10(max(mse_h25, 1e-10)))

        mc = m * (r_t <= 0.45).float()
        mp = m * (r_t > 0.45).float()
        cen_mse = float(((diff ** 2).mean(dim=0) * mc).sum() / mc.sum().clamp_min(1.0))
        per_mse = float(((diff ** 2).mean(dim=0) * mp).sum() / mp.sum().clamp_min(1.0))
        cen_psnrs.append(-10.0 * math.log10(max(cen_mse, 1e-10)))
        per_psnrs.append(-10.0 * math.log10(max(per_mse, 1e-10)))

        edges.append(float((((sobel_grad(xhat) - sobel_grad(xgt)).abs().mean(dim=1)[0]) * m).sum() / m.sum().clamp_min(1.0)))
        ssims.append(compute_ssim_masked(xhat, xgt, m.unsqueeze(0)))

        _, hl_p, lh_p, hh_p = haar_dwt2(xhat)
        _, hl_g, lh_g, hh_g = haar_dwt2(xgt)
        m_lr = (F.avg_pool2d(m[None, None], 2) > 0.99).to(m.dtype)
        hf_err = (torch.cat([hl_p - hl_g, lh_p - lh_g, hh_p - hh_g], dim=1).abs() * m_lr).sum() / (m_lr.sum() * 9.0).clamp_min(1.0)
        haar_hfs.append(float(hf_err.item()))

        if "H_final" in out:
            H0 = batch["H_0"]
            Htrue = batch["H_true_5_ref"]
            Hfin = out["H_final"]
            sv = batch["sensor_valid"]
            psf_l1_0 = float(((H0 - Htrue).abs().mean(dim=(1, 2)) * sv).sum() / sv.sum().clamp_min(1.0))
            psf_l1_f = float(((Hfin - Htrue).abs().mean(dim=(1, 2)) * sv).sum() / sv.sum().clamp_min(1.0))
            psf_reds.append(100.0 * (psf_l1_0 - psf_l1_f) / max(psf_l1_0, 1e-8))

    edge_mean = float(np.mean(edges))
    return {
        "psnr": float(np.mean(psnrs)),
        "psnr_low": float(np.mean(low_psnrs)),
        "psnr_high": float(np.mean(high_psnrs)),
        "psnr_high25": float(np.mean(h25_psnrs)),
        "center_psnr": float(np.mean(cen_psnrs)),
        "periph_psnr": float(np.mean(per_psnrs)),
        "edge_l1": edge_mean,
        "edge_red_pct": 100.0 * (draft_ref["edge_l1"] - edge_mean) / max(draft_ref["edge_l1"], 1e-8),
        "ssim": float(np.mean(ssims)),
        "haar_hf_l1": float(np.mean(haar_hfs)),
        "psf_red_pct": float(np.mean(psf_reds)) if psf_reds else 0.0,
    }


@torch.no_grad()
def measure_warmed_latency_ms(model: nn.Module, cases: List[Dict[str, torch.Tensor]], batch_size: int, device: torch.device) -> float:
    model.eval()
    sub = cases[:batch_size]
    if len(sub) < batch_size:
        sub = (cases * ((batch_size // max(1, len(cases))) + 1))[:batch_size]
    batch = {k: torch.stack([c[k] for c in sub], dim=0).to(device) for k in sub[0].keys()}
    for _ in range(8):
        _ = model(batch)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_iter = 20
    for _ in range(n_iter):
        _ = model(batch)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return 1000.0 * dt / (n_iter * batch_size)


def train_one_model(
    model_name: str,
    model: nn.Module,
    train_paths: List[str],
    val_cases: List[Dict[str, torch.Tensor]],
    test_cases: List[Dict[str, torch.Tensor]],
    draft_test: Dict[str, float],
    rcfg,
    sre,
    te,
    out_dir: Path,
    steps: int,
    batch_size: int,
    lr: float,
    eval_every: int,
    seed: int,
    device: torch.device,
) -> Dict:
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== [RealEndo] Training {model_name} (params={n_params:,}, steps={steps}, lr={lr}) ===", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    rng = np.random.default_rng(seed)

    mdir = out_dir / model_name
    mdir.mkdir(parents=True, exist_ok=True)
    best_val = -1e9
    best_step = 0
    best_ckpt = mdir / "best.pt"
    draft_val = evaluate_real_endo_draft(val_cases, te.sobel_grad, te.compute_ssim_masked, te.haar_dwt2, device)
    decay_horizon = max(1, int(0.65 * steps))

    t_start = time.perf_counter()
    for step in range(1, steps + 1):
        model.train()
        batch = sre.sample_real_endo_batch(train_paths, batch_size, rcfg, rng, device)
        out = model(batch)
        x_gt = batch["x_gt"]
        m = batch["target_valid"].unsqueeze(1)
        denom = (m.sum() * 3.0).clamp_min(1.0)
        loss = te._image_loss(out["x_hat"], x_gt, m, denom, loss_mode="haar_hf")

        # Decayed intermediate-stage supervision (matched to train_eval.py decay_horizon=0.65*steps)
        inter_preds = out.get("x_stages", [])
        if len(inter_preds) > 1:
            prog = min(1.0, float(step - 1) / float(decay_horizon))
            cur_inter = 0.06 * 0.5 * (1.0 + math.cos(math.pi * prog))
            if cur_inter > 1e-6:
                w_inter = cur_inter / (len(inter_preds) - 1)
                for xs in inter_preds[:-1]:
                    loss = loss + w_inter * te._image_loss(xs, x_gt, m, denom, loss_mode="haar_hf")

        # Coupled optical-geometric forward consistency supervision ||A(u_s, H_s) x_gt - y_target||
        if hasattr(model, "op") and (getattr(model, "learn_psf", False) or getattr(model, "learn_warp", False)):
            s_in = out["s_inbounds"]
            s_denom = (s_in.sum() * 3.0).clamp_min(1.0)
            u_stages = out["u_stages"] if "u_stages" in out else [out["u_final"]]
            H_stages = out["H_stages"] if "H_stages" in out else [out["H_final"]]
            weights = [0.25] * max(0, len(H_stages) - 1) + [1.0]
            y_target = out.get("y_calib", batch["y"])
            phys_total = x_gt.new_zeros(())
            for w_s, u_s, h_s in zip(weights, u_stages, H_stages):
                y_phys = model.op.forward_op(x_gt.float(), u_s.float(), h_s.float(), s_in.float())
                p_diff = y_phys - y_target
                phys_l1 = (p_diff.abs() * s_in).sum() / s_denom
                phys_mse = ((p_diff * p_diff) * s_in).sum() / s_denom
                phys_total = phys_total + w_s * (1.5 * phys_l1 + 15.0 * phys_mse)
            loss = loss + phys_total + out.get("reg_opt", 0.0)
        else:
            loss = loss + out.get("reg_opt", 0.0)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % eval_every == 0 or step == steps:
            val_m = evaluate_real_endo_model(
                model, val_cases, draft_val, te.sobel_grad, te.compute_ssim_masked, te.haar_dwt2, device
            )
            dt_s = time.perf_counter() - t_start
            if val_m["psnr"] > best_val:
                best_val = val_m["psnr"]
                best_step = step
                torch.save({"model": model.state_dict(), "step": step, "val": val_m}, best_ckpt)
            print(
                f"[{model_name}] step {step:4d}/{steps} | loss={float(loss.item()):.4f} | "
                f"val={val_m['psnr']:.3f} (L={val_m['psnr_low']:.3f}, H={val_m['psnr_high']:.3f}, "
                f"SSIM={val_m['ssim']:.4f}) | {dt_s:.1f}s",
                flush=True,
            )

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test_m = evaluate_real_endo_model(
        model, test_cases, draft_test, te.sobel_grad, te.compute_ssim_masked, te.haar_dwt2, device
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()
    lat_ms = measure_warmed_latency_ms(model, test_cases, 8, device)

    res = {
        "model": model_name,
        "params": n_params,
        "best_step": best_step,
        "best_val_psnr": round(best_val, 4),
        "test": {k: round(float(v), 5) for k, v in test_m.items()},
        "latency_b8_ms": round(lat_ms, 3),
        "train_time_s": round(time.perf_counter() - t_start, 1),
    }
    # Save normalized predictions for visual gallery on the first 2 test cases
    vis_dir = mdir / "vis"
    vis_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    with torch.no_grad():
        for vi in range(min(2, len(test_cases))):
            vb = {k: v.unsqueeze(0).to(device) for k, v in test_cases[vi].items()}
            vp = model(vb)["x_hat"].clamp(0.0, 1.0)[0].cpu().numpy()
            np.save(vis_dir / f"pred_{vi}.npy", vp)
    (mdir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"--> {model_name} BEST@{best_step} | Test Full={test_m['psnr']:.3f} | "
        f"Low={test_m['psnr_low']:.3f} | High={test_m['psnr_high']:.3f} | "
        f"Periph={test_m['periph_psnr']:.3f} | EdgeRed={test_m['edge_red_pct']:+.2f}% | "
        f"PSFRed={test_m['psf_red_pct']:+.1f}% | SSIM={test_m['ssim']:.4f} | Lat={lat_ms:.2f} ms/img",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default=os.environ.get("HSCMU_DATA_ROOT", "./data/HS-CMU"))
    ap.add_argument("--out_dir", type=str, default=str(ROOT / "runs" / "real_endo_600"))
    ap.add_argument("--models", nargs="+", default=["V8_GS", "Polaris_EGS", "Aurora_EGS"])
    ap.add_argument("--include_v3_lightguide", action="store_true")
    ap.add_argument("--worker", type=str, default="v6", choices=["v6", "v3"])
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--n_val", type=int, default=24)
    ap.add_argument("--n_test", type=int, default=40)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # If running LightguideCam_MWNet in isolated v3 worker, insert deeplook root + v3_dir BEFORE importing v3.models
    v3_models_mod = None
    if args.worker == "v3":
        if str(ROOT.parent.parent) not in sys.path:
            sys.path.append(str(ROOT.parent.parent))
        if str(V3_DIR) not in sys.path:
            sys.path.insert(0, str(V3_DIR))
        v3_models_mod = _load_module_from("v3_models_iso", V3_DIR / "models.py")

    sl, sre, te = _get_shared_helpers(args.worker)
    rcfg = sre.RealEndoConfig()
    splits = sl.load_splits()

    val_cases = sre.build_real_endo_eval_suite(
        splits["val"], rcfg, taus=(0.35, 0.65, 0.90), n_cases=args.n_val, seed=9100, device=device
    )
    test_cases = sre.build_real_endo_eval_suite(
        splits["test"], rcfg, taus=(0.40, 0.65, 0.85, 0.96), n_cases=args.n_test, seed=9201, device=device
    )
    # Move fixed eval suites to CPU to save VRAM while training
    val_cases = [{k: v.detach().cpu() for k, v in c.items()} for c in val_cases]
    test_cases = [{k: v.detach().cpu() for k, v in c.items()} for c in test_cases]

    draft_test = evaluate_real_endo_draft(test_cases, te.sobel_grad, te.compute_ssim_masked, te.haar_dwt2, device)
    if args.worker == "v6":
        vref_dir = out_dir / "vis_ref"
        vref_dir.mkdir(parents=True, exist_ok=True)
        for vi in range(min(2, len(test_cases))):
            vc = test_cases[vi]
            yb = vc["y"].unsqueeze(0).to(device)
            pb = vc["p_t2s"].unsqueeze(0).to(device)
            mv = vc["target_valid"].to(device)
            dr = (F.grid_sample(yb, pb, mode="bilinear", padding_mode="zeros", align_corners=False) * mv)[0].cpu().numpy()
            np.savez(
                vref_dir / f"case_{vi}.npz",
                y=vc["y"].numpy(),
                draft=dr,
                x_gt=vc["x_gt"].numpy(),
                target_valid=vc["target_valid"].numpy(),
                tau=float(vc["tau"].item()),
            )
    print(
        f"[RealEndo-Test Draft Baseline] Full={draft_test['psnr']:.3f} | "
        f"Low={draft_test['psnr_low']:.3f} | High15={draft_test['psnr_high']:.3f} | "
        f"High25={draft_test['psnr_high25']:.3f} | Periph={draft_test['periph_psnr']:.3f} | SSIM={draft_test['ssim']:.4f}",
        flush=True,
    )

    results: Dict[str, Dict] = {"Draft": {"model": "Draft", "params": 0, "test": draft_test}}

    for name in args.models:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        if args.worker == "v3":
            assert v3_models_mod is not None
            if name == "LightguideCam_MWNet":
                m = v3_models_mod.LightguideCamMWNet(rcfg.base.sensor_hw, num_wiener=4, hr_dim=56, num_blocks=8).to(device)
            elif name == "MetaScope_Repro":
                m = v3_models_mod.MetaScopeRepro(dim=48, n_experts=4).to(device)
            elif name == "CascadeWarpSR":
                m = v3_models_mod.CascadeWarpSR(hr_dim=64, num_blocks=10).to(device)
            else:
                raise ValueError(f"Unknown v3 model: {name}")
        else:
            m = te.build_model(name, rcfg.base, device)

        res = train_one_model(
            name, m, splits["train"], val_cases, test_cases, draft_test,
            rcfg, sre, te, out_dir, args.steps, args.batch_size, args.lr,
            args.eval_every, args.seed, device,
        )
        results[name] = res
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.worker == "v6" and args.include_v3_lightguide:
        print("\n>>> Spawning isolated v3 worker for LightguideCam_MWNet on identical RealEndo-Challenge...", flush=True)
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--worker", "v3",
            "--models", "LightguideCam_MWNet",
            "--data_root", args.data_root,
            "--out_dir", str(out_dir),
            "--steps", str(args.steps),
            "--batch_size", str(args.batch_size),
            "--lr", str(args.lr),
            "--eval_every", str(args.eval_every),
            "--n_val", str(args.n_val),
            "--n_test", str(args.n_test),
            "--seed", str(args.seed),
        ]
        subprocess.run(cmd, check=True)
        lg_json = out_dir / "LightguideCam_MWNet" / "metrics.json"
        if lg_json.exists():
            results["LightguideCam_MWNet"] = json.loads(lg_json.read_text(encoding="utf-8"))

    if args.worker == "v6":
        for p_m in sorted(out_dir.glob("*/metrics.json")):
            mname = p_m.parent.name
            if mname not in results:
                results[mname] = json.loads(p_m.read_text(encoding="utf-8"))
        summary_path = out_dir / "summary_all.json"
        summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print("\n=== RealEndo-Challenge Summary ===", flush=True)
        for k, v in results.items():
            t = v["test"]
            print(
                f"{k:22s} | P={v.get('params', 0):7d} | Full={t['psnr']:6.3f} | "
                f"Low={t['psnr_low']:6.3f} | H15={t['psnr_high']:6.3f} | H25={t.get('psnr_high25', 0.0):6.3f} | "
                f"Periph={t['periph_psnr']:6.3f} | EdgeRed={t.get('edge_red_pct', 0.0):+6.2f}% | "
                f"SSIM={t['ssim']:.4f} | Lat={v.get('latency_b8_ms', 0.0):5.2f}ms",
                flush=True,
            )


if __name__ == "__main__":
    main()
