"""Portable Colab/Local L4 Training, Probe, and Full Evaluation Suite for DGUNet-X.

Supports 4 architectures under identical Pure-Real-HS-CMU optical physics & loss protocol:
  - dgunet_x_pro    : DGUNetX(preset="pro", poly_gamma_init=-2.5)   (~7.34M)
  - shared_control  : DGUNetSharedControl()                          (~7.57M, equal-param ablation)
  - official_dgunet : Unmodified CVPR 2022 DGUNet + bilinear rectify (17.33M)
  - moce_ir_s       : CVPR 2025 MoCE-IR + bilinear rectify           (~11.5M external SOTA baseline)

Modes:
  - probe : Calibrates Step-0 PSNR, loss finiteness, sec/step, Peak VRAM at 128->256 & 256->512,
            and verifies 256->512 weight hot-starting cleanly.
  - train : Trains one model with periodic val-split milestones (never touching test split),
            full resume state saving, and best/final checkpoints.
  - eval  : Runs full forensic + LPIPS evaluation on test=591 ID + 8 OOD stress suites.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import math
import os
import random
import subprocess
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt
from PIL import Image

HERE = Path(__file__).resolve().parent


def _setup_sys_path() -> None:
    candidates = [
        HERE,
        HERE.parent / "src",
        HERE / "dgunet_ref",
        HERE / "moce_ref",
        HERE.parent / "third_party" / "DGUNet" / "Deblurring",
        HERE.parent / "third_party" / "MoCE-IR" / "src" / "net",
    ]
    for env_key in ("DGUNET_REF_DIR", "MOCE_REF_DIR"):
        val = os.environ.get(env_key, "").strip()
        if val:
            candidates.append(Path(val))
    for p in reversed(candidates):
        if p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


_setup_sys_path()

import sim_liquid_lens as sl  # noqa: E402
from DGUNet import DGUNet  # noqa: E402
from losses import CharbonnierLoss, EdgeLoss  # noqa: E402
try:
    import fvcore.nn  # noqa: F401
except ImportError:
    _fv = types.ModuleType("fvcore")
    _fvn = types.ModuleType("fvcore.nn")
    _fvn.FlopCountAnalysis = None  # type: ignore[attr-defined]
    _fvn.flop_count_table = None  # type: ignore[attr-defined]
    _fv.nn = _fvn  # type: ignore[attr-defined]
    sys.modules.setdefault("fvcore", _fv)
    sys.modules.setdefault("fvcore.nn", _fvn)
from moce_ir import FFTAttention, MoCEIR  # noqa: E402
from model_dgunet_x import DGUNetSharedControl, DGUNetX  # noqa: E402
from model_pureomni_gs import _target_polar_frame  # noqa: E402
from operator_coupled import precompute_nominal_taps  # noqa: E402
from sim_real_endo import RealEndoConfig, add_physiological_vessels  # noqa: E402
from train_real_endo import _compute_ssim_masked  # noqa: E402


# Thread-safe, resolution-aware clean canvas cache
_CANVAS_LOCK = threading.Lock()
_PORTABLE_CANVAS_CACHE: Dict[Tuple[str, int, int], np.ndarray] = {}


def clear_canvas_cache() -> None:
    with _CANVAS_LOCK:
        _PORTABLE_CANVAS_CACHE.clear()


def load_portable_splits(splits_json: Path, data_root: Path) -> Dict[str, List[str]]:
    raw = json.loads(splits_json.read_text(encoding="utf-8"))
    resolved: Dict[str, List[str]] = {}
    for k, paths in raw.items():
        out_list: List[str] = []
        for p_str in paths:
            p = Path(p_str)
            if p.is_absolute() and p.exists():
                out_list.append(str(p))
            else:
                rel = Path(p_str.replace("\\", "/"))
                candidate = data_root / rel
                out_list.append(str(candidate))
        resolved[k] = out_list
    return resolved


def _sample_clean_canvas_portable(
    img_path: Path,
    canvas_hw: Tuple[int, int],
    rng: np.random.Generator,
    deterministic_center: bool = False,
) -> np.ndarray:
    hc, wc = canvas_hw
    key = (str(img_path), hc, wc)
    with _CANVAS_LOCK:
        base_u8 = _PORTABLE_CANVAS_CACHE.get(key)

    if base_u8 is None:
        with Image.open(img_path) as im:
            arr_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
        y0, y1, x0, x1 = sl.compute_active_bbox(arr_u8)
        region = arr_u8[y0:y1, x0:x1]
        rh, rw = region.shape[:2]
        side = min(rh, rw)
        cy = (rh - side) // 2
        cx = (rw - side) // 2
        sq = region[cy : cy + side, cx : cx + side]
        base_u8 = np.asarray(Image.fromarray(sq).resize((wc, hc), Image.BICUBIC), dtype=np.uint8)
        with _CANVAS_LOCK:
            if len(_PORTABLE_CANVAS_CACHE) < 6000:
                _PORTABLE_CANVAS_CACHE[key] = base_u8

    arr = base_u8.astype(np.float32) / 255.0
    if not deterministic_center:
        if rng.random() < 0.5:
            arr = arr[:, ::-1, :]
        if rng.random() < 0.5:
            arr = arr[::-1, :, :]
        arr = np.ascontiguousarray(arr)
    return np.moveaxis(arr, -1, 0)


def _sample_real_endo_case_portable(
    img_path: str,
    tau_base: float,
    rcfg: RealEndoConfig,
    rng: np.random.Generator,
    device: torch.device,
    deterministic_center: bool = False,
) -> Dict[str, torch.Tensor]:
    """Fixes hardcoded (384, 384) canvas bug in sim_real_endo.py by honoring cfg.canvas_hw."""
    cfg = rcfg.base
    c_np = _sample_clean_canvas_portable(Path(img_path), cfg.canvas_hw, rng, deterministic_center=deterministic_center)
    if rcfg.phys_vessel_prob > 0.0 and rng.random() < rcfg.phys_vessel_prob:
        c_np = add_physiological_vessels(c_np, rng)
    canvas = torch.from_numpy(c_np).to(device)

    optics = sl.sample_liquid_lens_optics(tau_base, rng, cfg, device)

    if rcfg.local_tau_amp > 0:
        hs, ws = cfg.sensor_hw
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, hs, device=device),
            torch.linspace(-1, 1, ws, device=device),
            indexing="ij",
        )
        ang = float(rng.uniform(0, 2 * math.pi))
        tilt = (0.5 + 0.5 * (math.cos(ang) * xx + math.sin(ang) * yy)).clamp(0.0, 1.0)
        off = torch.arange(-3, 4, device=device, dtype=torch.float32)
        oy, ox = torch.meshgrid(off, off, indexing="ij")
        sig_d = 0.85 + 2.5 * rcfg.local_tau_amp
        g_extra = torch.exp(-0.5 * (ox * ox + oy * oy) / (sig_d * sig_d))
        g_extra = g_extra / g_extra.sum()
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

    hs, ws = cfg.sensor_hw
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, hs, device=device),
        torch.linspace(-1, 1, ws, device=device),
        indexing="ij",
    )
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


def build_real_endo_eval_suite_portable(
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
        cases.append(_sample_real_endo_case_portable(p, tau, rcfg, rng, device, deterministic_center=True))
    return cases


def sample_real_endo_batch_seeded(
    image_paths: List[str],
    batch_size: int,
    rcfg: RealEndoConfig,
    batch_seed: int,
) -> Dict[str, torch.Tensor]:
    rng = np.random.default_rng(batch_seed)
    cpu = torch.device("cpu")
    items = []
    for _ in range(batch_size):
        p = image_paths[int(rng.integers(0, len(image_paths)))]
        tau = float(rng.uniform(rcfg.tau_min, rcfg.tau_max))
        items.append(_sample_real_endo_case_portable(p, tau, rcfg, rng, cpu, deterministic_center=False))
    return {k: torch.stack([it[k] for it in items], dim=0) for k in items[0].keys()}


def make_real_endo_cfg(res: int, phys_vessel_prob: float = 0.0, **overrides: Any) -> RealEndoConfig:
    assert res % 2 == 0
    base_overrides = overrides.pop("base_overrides", {})
    base_cfg = dataclasses.replace(
        sl.LiquidLensConfig(
            target_hw=(res, res),
            sensor_hw=(res // 2, res // 2),
            hidden_dev_max=0.016,
            k_bias_rel=0.10,
            center_bias=0.004,
            add_vessels=False,
        ),
        **base_overrides,
    )
    return RealEndoConfig(base=base_cfg, phys_vessel_prob=phys_vessel_prob, **overrides)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class RectifiedDGUNetBaseline(nn.Module):
    """Official unmodified CVPR 2022 DGUNet preceded by fixed bilinear rectification p_t2s."""

    def __init__(self, grad_checkpoint: bool = False) -> None:
        super().__init__()
        self.net = DGUNet()
        self.grad_checkpoint = grad_checkpoint

    def _stage1_ckpt(self, x_in: torch.Tensor):
        net = self.net
        phixsy_1 = net.phi_0(x_in) - x_in
        x1_img = x_in - net.r0 * net.phit_0(phixsy_1)
        x1 = net.shallow_feat1(x1_img)
        feat1, feat_fin1 = net.stage1_encoder(x1)
        res1 = net.stage1_decoder(feat_fin1, feat1)
        x2_samfeats, stage1_img = net.sam12(res1[-1], x1_img)
        return (stage1_img, x2_samfeats, *feat1, *res1)

    def _basic_ckpt(
        self,
        x_in: torch.Tensor,
        stage1_img: torch.Tensor,
        x2_samfeats: torch.Tensor,
        f0: torch.Tensor, f1: torch.Tensor, f2: torch.Tensor,
        r0: torch.Tensor, r1: torch.Tensor, r2: torch.Tensor,
    ):
        x3_samfeats, stage2_img, feat2, res2 = self.net.basic(
            x_in, stage1_img, [f0, f1, f2], [r0, r1, r2], x2_samfeats
        )
        return (stage2_img, x3_samfeats, *feat2, *res2)

    def _stage7_ckpt(self, x_in: torch.Tensor, stage1_img: torch.Tensor, x2_samfeats: torch.Tensor):
        net = self.net
        phixsy_7 = net.phi_6(stage1_img) - x_in
        x7_img = stage1_img - net.r6 * net.phit_6(phixsy_7)
        x7 = net.shallow_feat7(x7_img)
        x7_cat = net.concat67(torch.cat([x7, x2_samfeats], 1))
        return net.tail(x7_cat) + x_in

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        tv = batch["target_valid"].unsqueeze(1)
        x_in = F.grid_sample(batch["y"], batch["p_t2s"], mode="bilinear", padding_mode="zeros", align_corners=False) * tv
        if self.grad_checkpoint and self.training:
            res: List[torch.Tensor] = []
            out1 = grad_ckpt(self._stage1_ckpt, x_in, use_reentrant=False)
            stage1_img, x2_samfeats = out1[0], out1[1]
            f0, f1, f2, r0, r1, r2 = out1[2], out1[3], out1[4], out1[5], out1[6], out1[7]
            res.append(stage1_img)
            for _ in range(self.net.depth):
                outb = grad_ckpt(
                    self._basic_ckpt, x_in, stage1_img, x2_samfeats, f0, f1, f2, r0, r1, r2, use_reentrant=False
                )
                stage1_img, x2_samfeats = outb[0], outb[1]
                f0, f1, f2, r0, r1, r2 = outb[2], outb[3], outb[4], outb[5], outb[6], outb[7]
                res.append(stage1_img)
            stage7_img = grad_ckpt(self._stage7_ckpt, x_in, stage1_img, x2_samfeats, use_reentrant=False)
            res.append(stage7_img)
            stages = res[::-1]
        else:
            stages = self.net(x_in)
        stages_m = [s * tv for s in stages]
        return {
            "x_hat": stages_m[0].clamp(0.0, 1.0),
            "x_stages": stages_m,
        }


class RectifiedDGUNetCalibBaseline(nn.Module):
    """Fair calibration-conditioned Official DGUNet receiving [RGB, r_t, er_t, sr0_t, st0_t, log_jdet]."""

    def __init__(self, grad_checkpoint: bool = False) -> None:
        super().__init__()
        self.net = DGUNet()
        self.grad_checkpoint = grad_checkpoint
        n_feat = self.net.shallow_feat1[0].out_channels
        self.net.shallow_feat1[0] = nn.Conv2d(9, n_feat, kernel_size=3, padding=1, bias=False)
        self.net.basic.shallow_feat2[0] = nn.Conv2d(9, n_feat, kernel_size=3, padding=1, bias=False)
        self.net.shallow_feat7[0] = nn.Conv2d(9, n_feat, kernel_size=3, padding=1, bias=False)
        self._er_cache: Dict[Tuple[int, int, str, torch.dtype], torch.Tensor] = {}

    def _get_er_t(self, ht: int, wt: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (ht, wt, str(device), dtype)
        t = self._er_cache.get(key)
        if t is None:
            _, t, _ = _target_polar_frame(ht, wt, device, dtype)
            self._er_cache[key] = t
        return t

    def _build_calib_t(self, batch: Dict[str, torch.Tensor], tv: torch.Tensor) -> torch.Tensor:
        p_t2s = batch["p_t2s"]
        er_s = batch["er_s"].permute(0, 3, 1, 2) if batch["er_s"].shape[-1] == 2 else batch["er_s"]
        _, sr0, st0 = DGUNetX._unpack_nominal_h0(batch["H_0"], er_s)
        sr0_t = F.grid_sample(sr0, p_t2s, mode="bilinear", padding_mode="border", align_corners=False) * tv
        st0_t = F.grid_sample(st0, p_t2s, mode="bilinear", padding_mode="border", align_corners=False) * tv
        b, _, ht, wt = tv.shape
        r_t = batch["target_meta"][:, 0:1] * tv
        log_jdet = batch["target_meta"][:, 7:8].clamp(-4.0, 4.0) * tv
        er_t = self._get_er_t(ht, wt, tv.device, tv.dtype).expand(b, -1, -1, -1) * tv
        return torch.cat([r_t, er_t, sr0_t, st0_t, log_jdet], dim=1)

    def _stage1_ckpt(self, x_in: torch.Tensor, calib_t: torch.Tensor):
        net = self.net
        phixsy_1 = net.phi_0(x_in) - x_in
        x1_img = x_in - net.r0 * net.phit_0(phixsy_1)
        x1 = net.shallow_feat1(torch.cat([x1_img, calib_t], dim=1))
        feat1, feat_fin1 = net.stage1_encoder(x1)
        res1 = net.stage1_decoder(feat_fin1, feat1)
        x2_samfeats, stage1_img = net.sam12(res1[-1], x1_img)
        return (stage1_img, x2_samfeats, *feat1, *res1)

    def _basic_ckpt(
        self,
        x_in: torch.Tensor,
        calib_t: torch.Tensor,
        stage1_img: torch.Tensor,
        x2_samfeats: torch.Tensor,
        f0: torch.Tensor, f1: torch.Tensor, f2: torch.Tensor,
        r0: torch.Tensor, r1: torch.Tensor, r2: torch.Tensor,
    ):
        net = self.net
        phixsy_2 = net.basic.phi_1(stage1_img) - x_in
        x2_img = stage1_img - net.basic.r1 * net.basic.phit_1(phixsy_2)
        x2 = net.basic.shallow_feat2(torch.cat([x2_img, calib_t], dim=1))
        x2_cat = net.basic.merge12(x2, x2_samfeats)
        feat2, feat_fin2 = net.basic.stage2_encoder(x2_cat, [f0, f1, f2], [r0, r1, r2])
        res2 = net.basic.stage2_decoder(feat_fin2, feat2)
        x3_samfeats, stage2_img = net.basic.sam23(res2[-1], x2_img)
        return (stage2_img, x3_samfeats, *feat2, *res2)

    def _stage7_ckpt(
        self, x_in: torch.Tensor, calib_t: torch.Tensor, stage1_img: torch.Tensor, x2_samfeats: torch.Tensor
    ):
        net = self.net
        phixsy_7 = net.phi_6(stage1_img) - x_in
        x7_img = stage1_img - net.r6 * net.phit_6(phixsy_7)
        x7 = net.shallow_feat7(torch.cat([x7_img, calib_t], dim=1))
        x7_cat = net.concat67(torch.cat([x7, x2_samfeats], 1))
        return net.tail(x7_cat) + x_in

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        tv = batch["target_valid"].unsqueeze(1)
        x_in = F.grid_sample(batch["y"], batch["p_t2s"], mode="bilinear", padding_mode="zeros", align_corners=False) * tv
        calib_t = self._build_calib_t(batch, tv)

        res: List[torch.Tensor] = []
        net = self.net
        if self.grad_checkpoint and self.training:
            out1 = grad_ckpt(self._stage1_ckpt, x_in, calib_t, use_reentrant=False)
            stage1_img, x2_samfeats = out1[0], out1[1]
            f0, f1, f2, r0, r1, r2 = out1[2], out1[3], out1[4], out1[5], out1[6], out1[7]
            res.append(stage1_img)
            for _ in range(net.depth):
                outb = grad_ckpt(
                    self._basic_ckpt, x_in, calib_t, stage1_img, x2_samfeats,
                    f0, f1, f2, r0, r1, r2, use_reentrant=False,
                )
                stage1_img, x2_samfeats = outb[0], outb[1]
                f0, f1, f2, r0, r1, r2 = outb[2], outb[3], outb[4], outb[5], outb[6], outb[7]
                res.append(stage1_img)
            stage7_img = grad_ckpt(
                self._stage7_ckpt, x_in, calib_t, stage1_img, x2_samfeats, use_reentrant=False
            )
            res.append(stage7_img)
        else:
            out1 = self._stage1_ckpt(x_in, calib_t)
            stage1_img, x2_samfeats = out1[0], out1[1]
            f0, f1, f2, r0, r1, r2 = out1[2], out1[3], out1[4], out1[5], out1[6], out1[7]
            res.append(stage1_img)
            for _ in range(net.depth):
                outb = self._basic_ckpt(x_in, calib_t, stage1_img, x2_samfeats, f0, f1, f2, r0, r1, r2)
                stage1_img, x2_samfeats = outb[0], outb[1]
                f0, f1, f2, r0, r1, r2 = outb[2], outb[3], outb[4], outb[5], outb[6], outb[7]
                res.append(stage1_img)
            res.append(self._stage7_ckpt(x_in, calib_t, stage1_img, x2_samfeats))

        stages_m = [s * tv for s in res[::-1]]
        return {
            "x_hat": stages_m[0].clamp(0.0, 1.0),
            "x_stages": stages_m,
        }


class CheckpointedDGUNetSharedControl(DGUNetSharedControl):
    """DGUNetSharedControl with per-stage gradient checkpointing (identical state_dict keys)."""

    def _first_step_ckpt(self, t_idx: int, cur_img: torch.Tensor, x_in: torch.Tensor):
        phixsy = self.phi_k(cur_img) - x_in
        x_gdm = cur_img - self.r_k[t_idx] * self.phit_k(phixsy)
        feat_in = self.shallow(x_gdm)
        prev_enc, enc_bot = self.encoder(feat_in, None, None)
        prev_dec = self.decoder(enc_bot, prev_enc)
        top = prev_dec[-1]
        prev_sam = top + self.sam_conv1(top)
        next_img = self.sam_conv2(top) + x_gdm
        return (next_img, prev_sam, *prev_enc, *prev_dec)

    def _next_step_ckpt(
        self,
        t_idx: int,
        cur_img: torch.Tensor,
        x_in: torch.Tensor,
        prev_sam: torch.Tensor,
        f0: torch.Tensor, f1: torch.Tensor, f2: torch.Tensor,
        r0: torch.Tensor, r1: torch.Tensor, r2: torch.Tensor,
    ):
        phixsy = self.phi_k(cur_img) - x_in
        x_gdm = cur_img - self.r_k[t_idx] * self.phit_k(phixsy)
        feat_in = self.merge(self.shallow(x_gdm), prev_sam)
        prev_enc, enc_bot = self.encoder(feat_in, [f0, f1, f2], [r0, r1, r2])
        prev_dec = self.decoder(enc_bot, prev_enc)
        top = prev_dec[-1]
        prev_sam_new = top + self.sam_conv1(top)
        next_img = self.sam_conv2(top) + x_gdm
        return (next_img, prev_sam_new, *prev_enc, *prev_dec)

    def _tail_ckpt(self, cur_img: torch.Tensor, x_in: torch.Tensor, prev_sam: torch.Tensor):
        phixsy_f = self.phi_k(cur_img) - x_in
        x_f = cur_img - self.r_k[-1] * self.phit_k(phixsy_f)
        feat_f = self.shallow_tail(x_f)
        cat_f = self.concat_tail(torch.cat([feat_f, prev_sam], dim=1))
        return self.tail(cat_f) + x_in

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if not self.training:
            return super().forward(batch)
        tv = batch["target_valid"].unsqueeze(1)
        x_in = F.grid_sample(batch["y"], batch["p_t2s"], mode="bilinear", padding_mode="zeros", align_corners=False) * tv
        cur_img = x_in
        stages: List[torch.Tensor] = []

        out0 = grad_ckpt(self._first_step_ckpt, 0, cur_img, x_in, use_reentrant=False)
        cur_img = out0[0] * tv
        prev_sam = out0[1]
        f0, f1, f2, r0, r1, r2 = out0[2], out0[3], out0[4], out0[5], out0[6], out0[7]
        stages.append(cur_img)

        for t in range(1, max(1, self.n_stages - 1)):
            outt = grad_ckpt(
                self._next_step_ckpt, t, cur_img, x_in, prev_sam, f0, f1, f2, r0, r1, r2, use_reentrant=False
            )
            cur_img = outt[0] * tv
            prev_sam = outt[1]
            f0, f1, f2, r0, r1, r2 = outt[2], outt[3], outt[4], outt[5], outt[6], outt[7]
            stages.append(cur_img)

        out_final = grad_ckpt(self._tail_ckpt, cur_img, x_in, prev_sam, use_reentrant=False) * tv
        stages.append(out_final)
        return {
            "x_hat": out_final.clamp(0.0, 1.0),
            "x_stages": stages[::-1],
        }


class BlindH0Wrapper(nn.Module):
    """Evaluates DGUNet-X-Pro under strictly blind H_0 = 5x5 Dirac impulse (zero PSF prior)."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        b2 = dict(batch)
        h0 = batch["H_0"]
        dirac = h0.new_zeros((1, 1, h0.shape[2], 1, 1))
        dirac[0, 0, h0.shape[2] // 2, 0, 0] = 1.0
        b2["H_0"] = dirac.expand_as(h0)
        return self.inner(b2)


class RectifiedMoCEIRBaseline(nn.Module):
    """CVPR 2025 MoCE-IR preceded by identical bilinear rectification p_t2s and tv mask."""

    def __init__(self, grad_checkpoint: bool = False) -> None:
        super().__init__()
        self.grad_checkpoint = grad_checkpoint
        self.net = MoCEIR(
            dim=32,
            num_blocks=[4, 6, 6, 8],
            num_dec_blocks=[2, 4, 4],
            levels=4,
            num_refinement_blocks=4,
            with_complexity=True,
            complexity_scale="max",
            stage_depth=[1, 1, 1],
            depth_type="constant",
            rank_type="spread",
            num_experts=4,
            topk=1,
            expert_layer=FFTAttention,
        )

    def _forward_ckpt(self, x_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        net = self.net
        feats = net.patch_embed(x_in)
        total_loss = x_in.new_zeros(())
        enc_feats: List[torch.Tensor] = []

        for block, downsample in net.enc:
            for layer in block.layers:
                feats = grad_ckpt(layer, feats, use_reentrant=False)
            enc_feats.append(feats)
            feats = downsample(feats)

        for layer in net.latent.layers:
            feats = grad_ckpt(layer, feats, use_reentrant=False)

        freq_emb = net.freq_embed(feats)
        for upsample, fusion, block in net.dec:
            feats = upsample(feats)
            feats = fusion(torch.cat([feats, enc_feats.pop()], dim=1))
            for layer in block.layers:
                feats, blk_loss = grad_ckpt(layer, feats, freq_emb, use_reentrant=False)
                total_loss = total_loss + blk_loss

        for layer in net.refinement.layers:
            feats = grad_ckpt(layer, feats, use_reentrant=False)

        out = net.output(feats) + x_in
        total_loss = total_loss / float(sum(net.num_dec_blocks))
        return out, total_loss

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        tv = batch["target_valid"].unsqueeze(1)
        x_in = F.grid_sample(batch["y"], batch["p_t2s"], mode="bilinear", padding_mode="zeros", align_corners=False) * tv
        if self.grad_checkpoint and self.training:
            out, aux = self._forward_ckpt(x_in)
        else:
            out = self.net(x_in)
            aux = self.net.total_loss if torch.is_tensor(self.net.total_loss) else out.new_zeros(())
        out_m = out * tv
        return {
            "x_hat": out_m.clamp(0.0, 1.0),
            "x_stages": [out_m],
            "moe_aux_loss": aux,
        }


def build_model(
    model_name: str,
    res: int,
    poly_gamma_init: float = -2.5,
    grad_checkpoint: bool = False,
) -> Tuple[nn.Module, Optional[Tuple[float, ...]]]:
    if model_name == "dgunet_x_pro":
        return DGUNetX(preset="pro", target_hw=(res, res), poly_gamma_init=poly_gamma_init), (1.0, 0.4, 0.25, 0.15)
    if model_name == "shared_control":
        cls = CheckpointedDGUNetSharedControl if grad_checkpoint else DGUNetSharedControl
        return cls(), (1.0, 0.4, 0.25, 0.15)
    if model_name == "official_dgunet":
        return RectifiedDGUNetBaseline(grad_checkpoint=grad_checkpoint), None
    if model_name == "official_dgunet_calib":
        return RectifiedDGUNetCalibBaseline(grad_checkpoint=grad_checkpoint), None
    if model_name == "moce_ir_s":
        return RectifiedMoCEIRBaseline(grad_checkpoint=grad_checkpoint), None
    raise ValueError(f"Unknown model: {model_name}")


def load_hotstart_weights(model: nn.Module, ckpt_path: Path, device: torch.device) -> Tuple[int, int]:
    """Load compatible state_dict weights (safe across res=256 -> res=512 hot-start)."""
    raw = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(raw, dict) and "model" in raw:
        raw = raw["model"]
    cur = model.state_dict()
    filtered = {}
    skipped = []
    for k, v in raw.items():
        if k in cur and cur[k].shape == v.shape:
            filtered[k] = v
        else:
            skipped.append(k)
    info = model.load_state_dict(filtered, strict=False)
    return len(filtered), len(info.missing_keys) + len(skipped)


# ---------------------------------------------------------------------------
# Forensic & LPIPS Evaluation
# ---------------------------------------------------------------------------

def compute_masked_psnr(x_hat: torch.Tensor, x_gt: torch.Tensor, tv: torch.Tensor) -> float:
    mask = (tv > 0.5).expand_as(x_hat)
    mse = ((x_hat - x_gt) ** 2)[mask].mean().item()
    return float(10.0 * math.log10(1.0 / max(1e-10, mse)))


class ForensicKernelCache:
    """Reusable GPU Gaussian windows and radial mask scaled dynamically to target_hw."""

    def __init__(self, device: torch.device, hw: Tuple[int, int]) -> None:
        k1 = torch.exp(-0.5 * (torch.arange(-5, 6, dtype=torch.float32, device=device) / 1.5) ** 2)
        k1 = k1 / k1.sum()
        self.w_ssim = torch.outer(k1, k1).view(1, 1, 11, 11).expand(3, 1, 11, 11).contiguous()

        k_lf = torch.exp(-0.5 * (torch.arange(-12, 13, dtype=torch.float32, device=device) / 6.0) ** 2)
        k_lf = k_lf / k_lf.sum()
        self.w_lf = torch.outer(k_lf, k_lf).view(1, 1, 25, 25).expand(3, 1, 25, 25).contiguous()

        h, w = hw
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=device),
            torch.linspace(-1.0, 1.0, w, device=device),
            indexing="ij",
        )
        self.r_map = torch.sqrt(xx * xx + yy * yy).view(1, 1, h, w)

    def blur_11(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(F.pad(x, (5, 5, 5, 5), mode="reflect"), self.w_ssim, groups=3)

    def blur_lf(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(F.pad(x, (12, 12, 12, 12), mode="reflect"), self.w_lf, groups=3)

    @staticmethod
    def grad_mag(x: torch.Tensor) -> torch.Tensor:
        dx = x[:, :, :, 1:] - x[:, :, :, :-1]
        dy = x[:, :, 1:, :] - x[:, :, :-1, :]
        gx = F.pad(dx, (0, 1, 0, 0))
        gy = F.pad(dy, (0, 0, 0, 1))
        return torch.sqrt(gx * gx + gy * gy + 1e-8).mean(dim=1, keepdim=True)


@torch.no_grad()
def evaluate_forensic(
    model: Optional[nn.Module],
    cases: List[Dict[str, torch.Tensor]],
    device: torch.device,
    kcache: ForensicKernelCache,
    measure_lat: bool = False,
    lpips_fn: Optional[nn.Module] = None,
) -> Dict[str, object]:
    was_train = model.training if model is not None else False
    if model is not None:
        model.eval()

    lat_ms = float("nan")
    scalar_lists: Dict[str, List[float]] = {
        k: []
        for k in (
            "PSNR", "SSIM", "L", "C", "S", "LF_mse", "HF_mse", "smth_mse", "edge_mse", "gmag",
            "r_in", "r_mid", "r_out", "b_in", "b_out",
        )
    }
    if lpips_fn is not None:
        scalar_lists["LPIPS"] = []

    stage_psnr_acc: Dict[str, List[float]] = {}
    iwa_list: List[float] = []
    tfinal_list: List[float] = []
    tau_psnr: Dict[str, List[float]] = {}
    tau_ssim: Dict[str, List[float]] = {}

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    for idx, c_cpu in enumerate(cases):
        bi = {k: v.unsqueeze(0).to(device) for k, v in c_cpu.items()}
        x_gt = bi["x_gt"]
        tv = bi["target_valid"].unsqueeze(1)
        m1 = tv > 0.5
        m3 = m1.expand_as(x_gt)

        if model is None:
            xh = F.grid_sample(bi["y"], bi["p_t2s"], mode="bilinear", padding_mode="zeros", align_corners=False).clamp(0.0, 1.0) * tv
            out: Dict[str, Any] = {"x_hat": xh}
        else:
            if measure_lat and idx == 0:
                for _ in range(4):
                    _ = model(bi)
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(8):
                    _ = model(bi)
                e1.record()
                torch.cuda.synchronize()
                lat_ms = float(e0.elapsed_time(e1)) / 8.0
            out = model(bi)
            xh = out["x_hat"].clamp(0.0, 1.0) * tv

        psnr = compute_masked_psnr(xh, x_gt, tv)
        ssim = _compute_ssim_masked(xh, x_gt, tv)
        scalar_lists["PSNR"].append(psnr)
        scalar_lists["SSIM"].append(ssim)

        if lpips_fn is not None:
            xgt_m = (x_gt * tv).clamp(0.0, 1.0)
            lp_val = float(lpips_fn(xh * 2.0 - 1.0, xgt_m * 2.0 - 1.0).item())
            scalar_lists["LPIPS"].append(lp_val)

        t_key = f"{float(c_cpu['tau'].item()):.2f}"
        tau_psnr.setdefault(t_key, []).append(psnr)
        tau_ssim.setdefault(t_key, []).append(ssim)

        mu_x = kcache.blur_11(xh)
        mu_y = kcache.blur_11(x_gt)
        sxx = kcache.blur_11(xh * xh) - mu_x * mu_x
        syy = kcache.blur_11(x_gt * x_gt) - mu_y * mu_y
        sxy = kcache.blur_11(xh * x_gt) - mu_x * mu_y
        sig_x = sxx.clamp_min(0.0).sqrt()
        sig_y = syy.clamp_min(0.0).sqrt()
        scalar_lists["L"].append(float(((2 * mu_x * mu_y + C1) / (mu_x * mu_x + mu_y * mu_y + C1))[m3].mean().item()))
        scalar_lists["C"].append(float(((2 * sig_x * sig_y + C2) / (sxx.clamp_min(0.0) + syy.clamp_min(0.0) + C2))[m3].mean().item()))
        scalar_lists["S"].append(float(((sxy + 0.5 * C2) / (sig_x * sig_y + 0.5 * C2))[m3].mean().item()))

        xh_lf = kcache.blur_lf(xh)
        gt_lf = kcache.blur_lf(x_gt)
        scalar_lists["LF_mse"].append(float(((xh_lf - gt_lf) ** 2)[m3].mean().item() * 1e4))
        scalar_lists["HF_mse"].append(float((((xh - xh_lf) - (x_gt - gt_lf)) ** 2)[m3].mean().item() * 1e4))

        g_gt = kcache.grad_mag(x_gt)
        g_xh = kcache.grad_mag(xh)
        q80 = torch.quantile(g_gt[m1], 0.80)
        e_mask = ((g_gt >= q80) & m1).expand_as(x_gt)
        s_mask = ((g_gt < q80) & m1).expand_as(x_gt)
        scalar_lists["edge_mse"].append(float(((xh - x_gt) ** 2)[e_mask].mean().item() * 1e4))
        scalar_lists["smth_mse"].append(float(((xh - x_gt) ** 2)[s_mask].mean().item() * 1e4))
        scalar_lists["gmag"].append(float(g_xh[m1].mean().item()))

        m_in = ((kcache.r_map < 0.35) & m1).expand_as(x_gt)
        m_mid = ((kcache.r_map >= 0.35) & (kcache.r_map < 0.70) & m1).expand_as(x_gt)
        m_out = ((kcache.r_map >= 0.70) & m1).expand_as(x_gt)
        scalar_lists["r_in"].append(10.0 * math.log10(1.0 / max(1e-10, ((xh - x_gt) ** 2)[m_in].mean().item())))
        scalar_lists["r_mid"].append(10.0 * math.log10(1.0 / max(1e-10, ((xh - x_gt) ** 2)[m_mid].mean().item())))
        scalar_lists["r_out"].append(10.0 * math.log10(1.0 / max(1e-10, ((xh - x_gt) ** 2)[m_out].mean().item())))
        scalar_lists["b_in"].append(float((xh - x_gt)[m_in].mean().item()))
        scalar_lists["b_out"].append(float((xh - x_gt)[m_out].mean().item()))

        if "I_ewa" in out:
            iwa_list.append(compute_masked_psnr((out["I_ewa"] * tv).clamp(0.0, 1.0), x_gt, tv))
        if "stats" in out and "T_final_mean" in out["stats"]:
            tfinal_list.append(float(out["stats"]["T_final_mean"]))
        if "x_stages" in out and len(out["x_stages"]) > 1:
            for s_idx, xs_raw in enumerate(reversed(out["x_stages"]), start=1):
                xs = (xs_raw * tv).clamp(0.0, 1.0)
                stage_psnr_acc.setdefault(f"stage{s_idx}_PSNR", []).append(compute_masked_psnr(xs, x_gt, tv))

    res: Dict[str, object] = {k: round(float(np.mean(v)), 5) for k, v in scalar_lists.items()}
    if not math.isnan(lat_ms):
        res["lat_ms"] = round(lat_ms, 2)
        res["fps"] = round(1000.0 / max(1e-3, lat_ms), 2)
    res["per_tau"] = {
        tk: {"PSNR": round(float(np.mean(tau_psnr[tk])), 4), "SSIM": round(float(np.mean(tau_ssim[tk])), 4)}
        for tk in sorted(tau_psnr.keys())
    }
    if iwa_list:
        res["I_ewa_PSNR"] = round(float(np.mean(iwa_list)), 5)
    if tfinal_list:
        res["T_final_mean"] = round(float(np.mean(tfinal_list)), 5)
    for sk, sv in stage_psnr_acc.items():
        res[sk] = round(float(np.mean(sv)), 5)

    if model is not None and was_train:
        model.train()
    return res


def build_eval_suites(
    image_paths: List[str],
    res: int,
    n_id: int,
    n_ood: int,
    seed: int = 2026,
    phys_vessel_prob: float = 0.0,
) -> Dict[str, List[Dict[str, torch.Tensor]]]:
    cpu = torch.device("cpu")
    id_cfg = make_real_endo_cfg(res, phys_vessel_prob=phys_vessel_prob)
    id_cases = build_real_endo_eval_suite_portable(
        image_paths, id_cfg, taus=(0.20, 0.45, 0.70, 0.90), n_cases=n_id, seed=seed, device=cpu
    )

    ood_ref = id_cases[:n_ood]
    ood1 = build_real_endo_eval_suite_portable(
        image_paths, id_cfg, taus=(0.02, 0.98, 1.05, 1.15), n_cases=n_ood, seed=seed + 1, device=cpu
    )
    ood2_cfg = make_real_endo_cfg(
        res,
        phys_vessel_prob=phys_vessel_prob,
        local_tau_amp=0.22,
        base_overrides={"hidden_dev_max": 0.036, "k_bias_rel": 0.25, "center_bias": 0.012},
    )
    ood2 = build_real_endo_eval_suite_portable(
        image_paths, ood2_cfg, taus=(0.20, 0.45, 0.70, 0.90), n_cases=n_ood, seed=seed + 2, device=cpu
    )

    off = torch.arange(-2, 3, dtype=torch.float32)
    oy, ox = torch.meshgrid(off, off, indexing="ij")
    iso2 = torch.exp(-0.5 * (ox * ox + oy * oy) / (2.0 * 2.0))
    iso2 = (iso2 / iso2.sum()).reshape(1, 25, 1, 1)
    ood3a = []
    for c in ood_ref:
        cc = {k: v.clone() for k, v in c.items()}
        _, _, hs, ws = cc["H_0"].shape
        cc["H_0"] = iso2.expand(3, 25, hs, ws).clone()
        ood3a.append(cc)

    dirac = torch.zeros((1, 25, 1, 1), dtype=torch.float32)
    dirac[0, 12, 0, 0] = 1.0
    ood3b = []
    for c in ood_ref:
        cc = {k: v.clone() for k, v in c.items()}
        _, _, hs, ws = cc["H_0"].shape
        cc["H_0"] = dirac.expand(3, 25, hs, ws).clone()
        ood3b.append(cc)

    ood4_cfg = make_real_endo_cfg(res, phys_vessel_prob=phys_vessel_prob, shot_noise_scale=0.018, read_noise_range=(0.010, 0.018))
    ood4 = build_real_endo_eval_suite_portable(
        image_paths, ood4_cfg, taus=(0.20, 0.45, 0.70, 0.90), n_cases=n_ood, seed=seed + 4, device=cpu
    )

    ood5_cfg = make_real_endo_cfg(res, phys_vessel_prob=phys_vessel_prob, vignette_range=(0.38, 0.52), tilt_amp=0.20)
    ood5 = build_real_endo_eval_suite_portable(
        image_paths, ood5_cfg, taus=(0.20, 0.45, 0.70, 0.90), n_cases=n_ood, seed=seed + 5, device=cpu
    )

    ood6_cfg = make_real_endo_cfg(res, phys_vessel_prob=1.0)
    ood6 = build_real_endo_eval_suite_portable(
        image_paths, ood6_cfg, taus=(0.20, 0.45, 0.70, 0.90), n_cases=n_ood, seed=seed + 6, device=cpu
    )

    ood7_cfg = make_real_endo_cfg(
        res,
        phys_vessel_prob=phys_vessel_prob,
        base_overrides={"k_bounds": (3.6, 4.6)},
    )
    ood7 = build_real_endo_eval_suite_portable(
        image_paths, ood7_cfg, taus=(0.20, 0.45, 0.70, 0.90), n_cases=n_ood, seed=seed + 7, device=cpu
    )

    return {
        "ID_Standard": id_cases,
        "OOD_1_Extrapolated_Tau": ood1,
        "OOD_2_Severe_Miscalib": ood2,
        "OOD_3a_Wrong_H0_Iso2": ood3a,
        "OOD_3b_Blind_Impulse_H0": ood3b,
        "OOD_4_Extreme_Noise": ood4,
        "OOD_5_Harsh_Vignette_Tilt": ood5,
        "OOD_6_MicroVessel": ood6,
        "OOD_7_UltraWide_FOV": ood7,
    }


# ---------------------------------------------------------------------------
# Loss computation
# ---------------------------------------------------------------------------

def compute_total_loss(
    model_name: str,
    out: Dict[str, torch.Tensor],
    x_gt_m: torch.Tensor,
    tv: torch.Tensor,
    stage_weights: Optional[Tuple[float, ...]],
    charb: nn.Module,
    edge: nn.Module,
) -> torch.Tensor:
    stages = out["x_stages"]
    if stage_weights is not None:
        loss_rest = sum(
            w_st * (charb(s * tv, x_gt_m) + 0.05 * edge(s * tv, x_gt_m))
            for w_st, s in zip(stage_weights, stages)
        )
    else:
        loss_rest = sum(charb(s * tv, x_gt_m) + 0.05 * edge(s * tv, x_gt_m) for s in stages)

    loss_total = loss_rest
    if model_name == "dgunet_x_pro" and "l_cal" in out:
        loss_total = loss_total + 0.15 * out["l_cal"] + 0.02 * out["moe_bal"]
    elif model_name == "moce_ir_s" and "moe_aux_loss" in out:
        loss_total = loss_total + 0.01 * out["moe_aux_loss"]
    return loss_total


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

def run_probe_one(
    model_name: str,
    res: int,
    batch_size: int,
    n_steps: int,
    train_paths: List[str],
    val_cases: List[Dict[str, torch.Tensor]],
    device: torch.device,
    kcache: ForensicKernelCache,
    phys_vessel_prob: float,
    save_ckpt_path: Optional[Path] = None,
    init_from_ckpt: Optional[Path] = None,
    grad_checkpoint: bool = False,
) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    gc.collect()
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    model, stage_weights = build_model(model_name, res=res, poly_gamma_init=-2.5, grad_checkpoint=grad_checkpoint)
    n_params = sum(p.numel() for p in model.parameters())
    hotstart_info = None
    try:
        model = model.to(device)
        if init_from_ckpt is not None:
            loaded_n, skipped_n = load_hotstart_weights(model, init_from_ckpt, device)
            hotstart_info = {"loaded": loaded_n, "skipped_nonparam": skipped_n}

        step0_metrics = None
        if model_name == "dgunet_x_pro":
            s0 = evaluate_forensic(model, val_cases[:8], device, kcache, measure_lat=False)
            step0_metrics = {"PSNR": s0["PSNR"], "SSIM": s0["SSIM"], "edge_mse": s0["edge_mse"]}

        charb = CharbonnierLoss().to(device)
        edge = EdgeLoss().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
        rcfg = make_real_endo_cfg(res, phys_vessel_prob=phys_vessel_prob)
        rng = np.random.default_rng(1234)

        torch.cuda.reset_peak_memory_stats(device)
        model.train()

        # Pre-generate first batch out of timed loop so data sim & GPU time are measured cleanly
        batch_cpu = sample_real_endo_batch_seeded(train_paths, batch_size, rcfg, int(rng.integers(0, 2**31 - 1)))
        losses: List[float] = []
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as pool:
            for step in range(n_steps):
                if step < n_steps - 1:
                    fut = pool.submit(
                        sample_real_endo_batch_seeded,
                        train_paths,
                        batch_size,
                        rcfg,
                        int(rng.integers(0, 2**31 - 1)),
                    )
                batch = {k: v.to(device, non_blocking=True) for k, v in batch_cpu.items()}
                tv = batch["target_valid"].unsqueeze(1)
                x_gt_m = batch["x_gt"] * tv

                opt.zero_grad(set_to_none=True)
                out = model(batch)
                loss_total = compute_total_loss(model_name, out, x_gt_m, tv, stage_weights, charb, edge)
                if not torch.isfinite(loss_total):
                    raise RuntimeError(f"Non-finite loss: {loss_total.item()}")
                loss_total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(round(float(loss_total.item()), 5))

                if step < n_steps - 1:
                    batch_cpu = fut.result()

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        peak_vram = round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)), 3)

        if save_ckpt_path is not None:
            torch.save(model.state_dict(), save_ckpt_path)

        res_dict: Dict[str, Any] = {
            "status": "ok",
            "model": model_name,
            "res": res,
            "batch_size": batch_size,
            "n_steps": n_steps,
            "params": n_params,
            "params_M": round(n_params / 1e6, 4),
            "sec_per_step": round(elapsed / max(1, n_steps), 3),
            "elapsed_sec": round(elapsed, 2),
            "peak_vram_gb": peak_vram,
            "finite_loss": True,
            "losses": losses,
        }
        if step0_metrics is not None:
            res_dict["step0_val8"] = step0_metrics
        if hotstart_info is not None:
            res_dict["hotstart"] = hotstart_info
        return res_dict
    except Exception as e:
        if "out of memory" not in str(e).lower():
            raise
        return {
            "status": "oom",
            "model": model_name,
            "res": res,
            "batch_size": batch_size,
            "params": n_params,
            "error": str(e)[:200],
        }
    finally:
        try:
            del model
        except Exception:
            pass
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        gc.collect()


def _run_probe_subprocess(
    args: argparse.Namespace,
    model_name: str,
    res: int,
    batch_size: int,
    n_steps: int,
    out_json: Path,
    save_ckpt: Optional[Path] = None,
    init_from: Optional[Path] = None,
) -> Dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--mode", "probe-one",
        "--data-root", args.data_root,
        "--splits-json", args.splits_json,
        "--out-dir", args.out_dir,
        "--model", model_name,
        "--res", str(res),
        "--batch-size", str(batch_size),
        "--opt-steps", str(n_steps),
        "--phys-vessel-prob", str(args.phys_vessel_prob),
        "--poly-gamma-init", str(args.poly_gamma_init),
        "--probe-out-json", str(out_json),
    ]
    if save_ckpt is not None:
        cmd.extend(["--ckpt", str(save_ckpt)])
    if init_from is not None:
        cmd.extend(["--init-from", str(init_from)])
    if getattr(args, "grad_checkpoint", False):
        cmd.append("--grad-checkpoint")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if out_json.exists():
        return json.loads(out_json.read_text(encoding="utf-8"))
    return {
        "status": "oom" if "out of memory" in (proc.stderr + proc.stdout).lower() else "error",
        "model": model_name,
        "res": res,
        "batch_size": batch_size,
        "returncode": proc.returncode,
        "error": (proc.stderr or proc.stdout)[-400:],
    }


def mode_probe(args: argparse.Namespace, splits: Dict[str, List[str]], device: torch.device) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    probe_models = ["dgunet_x_pro", "shared_control", "official_dgunet", "official_dgunet_calib", "moce_ir_s"]
    results: Dict[str, Any] = {
        "gpu_name": torch.cuda.get_device_name(device) if torch.cuda.is_available() else "cpu",
        "cuda_capability": torch.cuda.get_device_capability(device) if torch.cuda.is_available() else None,
        "torch_version": torch.__version__,
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "phys_vessel_prob": args.phys_vessel_prob,
        "res_256": {},
        "res_512": {},
    }

    xpro_ckpt_256 = out_dir / "probe_256_x_pro.pt"
    tmp_json = out_dir / "_tmp_probe_one.json"

    for mname in probe_models:
        print(f"[PROBE res=256 B={args.probe_b256}] {mname} ...", flush=True)
        if tmp_json.exists():
            tmp_json.unlink()
        r = _run_probe_subprocess(
            args, mname, res=256, batch_size=args.probe_b256, n_steps=args.probe_steps_256,
            out_json=tmp_json, save_ckpt=(xpro_ckpt_256 if mname == "dgunet_x_pro" else None),
        )
        results["res_256"][mname] = r
        print(f"  -> {json.dumps(r)}", flush=True)

    for mname in probe_models:
        init_ckpt = xpro_ckpt_256 if (mname == "dgunet_x_pro" and xpro_ckpt_256.exists()) else None
        results["res_512"][mname] = {}
        for bs in args.probe_b512_list:
            print(f"[PROBE res=512 B={bs}] {mname} ...", flush=True)
            if tmp_json.exists():
                tmp_json.unlink()
            r = _run_probe_subprocess(
                args, mname, res=512, batch_size=bs, n_steps=args.probe_steps_512,
                out_json=tmp_json, init_from=init_ckpt,
            )
            results["res_512"][mname][f"B{bs}"] = r
            print(f"  -> {json.dumps(r)}", flush=True)

    if tmp_json.exists():
        tmp_json.unlink()

    probe_path = out_dir / "phase0_probe.json"
    probe_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved probe report -> {probe_path}", flush=True)


def mode_probe_one(args: argparse.Namespace, splits: Dict[str, List[str]], device: torch.device) -> None:
    clear_canvas_cache()
    val_n = 8 if args.res == 256 else 4
    val_cfg = make_real_endo_cfg(args.res, phys_vessel_prob=args.phys_vessel_prob)
    val_cases = build_real_endo_eval_suite_portable(
        splits["val"], val_cfg, taus=(0.20, 0.45, 0.70, 0.90), n_cases=val_n, seed=2026, device=torch.device("cpu")
    )
    kcache = ForensicKernelCache(device=device, hw=(args.res, args.res))
    r = run_probe_one(
        args.model,
        res=args.res,
        batch_size=args.batch_size,
        n_steps=args.opt_steps,
        train_paths=splits["train"],
        val_cases=val_cases,
        device=device,
        kcache=kcache,
        phys_vessel_prob=args.phys_vessel_prob,
        save_ckpt_path=(Path(args.ckpt) if args.ckpt else None),
        init_from_ckpt=(Path(args.init_from) if args.init_from else None),
        grad_checkpoint=bool(args.grad_checkpoint),
    )
    out_p = Path(args.probe_out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(r, indent=2), encoding="utf-8")


def mode_train(args: argparse.Namespace, splits: Dict[str, List[str]], device: torch.device) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clear_canvas_cache()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    model, stage_weights = build_model(
        args.model, res=args.res, poly_gamma_init=args.poly_gamma_init, grad_checkpoint=bool(args.grad_checkpoint)
    )
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())

    if args.init_from:
        loaded_n, skipped_n = load_hotstart_weights(model, Path(args.init_from), device)
        print(f"[{args.model}] Hot-started from {args.init_from} (loaded={loaded_n}, skipped_buf={skipped_n})", flush=True)

    val_cfg = make_real_endo_cfg(args.res, phys_vessel_prob=args.phys_vessel_prob)
    val_cases = build_real_endo_eval_suite_portable(
        splits["val"], val_cfg, taus=(0.20, 0.45, 0.70, 0.90), n_cases=args.val_n, seed=2026, device=torch.device("cpu")
    )
    kcache = ForensicKernelCache(device=device, hw=(args.res, args.res))

    charb = CharbonnierLoss().to(device)
    edge = EdgeLoss().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.opt_steps, eta_min=args.lr * 0.05)

    start_step = 0
    best_psnr = -1e9
    milestones: List[Dict[str, Any]] = []
    rng = np.random.default_rng(args.seed)
    resume_path = out_dir / f"{args.model}_res{args.res}_resume.pt"
    curve_path = out_dir / f"{args.model}_res{args.res}_curve.json"

    if args.resume and resume_path.exists():
        state = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        rng.bit_generator.state = state["np_rng_state"]
        start_step = int(state["step"])
        best_psnr = float(state["best_psnr"])
        milestones = list(state["milestones"])
        print(f"[{args.model}] Resumed at step {start_step}/{args.opt_steps} (best_psnr={best_psnr:.4f})", flush=True)
    else:
        s0 = evaluate_forensic(model, val_cases, device, kcache, measure_lat=False)
        milestones.append({"step": 0, "elapsed_sec": 0.0, "lr": args.lr, "peak_vram_gb": 0.0, **s0})
        print(
            f"==> [{args.model} res={args.res} Step-0] val PSNR={s0['PSNR']:.4f} | SSIM={s0['SSIM']:.4f} | edge={s0['edge_mse']:.3f}",
            flush=True,
        )

    target_end = args.opt_steps if args.stop_at_step <= 0 else min(args.opt_steps, args.stop_at_step)
    if start_step >= target_end:
        if start_step >= args.opt_steps and not (out_dir / f"{args.model}_res{args.res}_final.pt").exists():
            torch.save(model.state_dict(), out_dir / f"{args.model}_res{args.res}_final.pt")
        print(f"[{args.model}] Already at step {start_step}/{target_end} (opt_steps={args.opt_steps}).", flush=True)
        return

    prev_elapsed = float(milestones[-1]["elapsed_sec"]) if milestones else 0.0
    train_cfg = make_real_endo_cfg(args.res, phys_vessel_prob=args.phys_vessel_prob)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    model.train()
    opt.zero_grad(set_to_none=True)
    running_loss = 0.0
    steps_since_log = 0
    log_interval = max(1, min(args.log_every, args.eval_every))

    remaining_steps = target_end - start_step
    total_micro = remaining_steps * args.grad_accum

    with ThreadPoolExecutor(max_workers=4) as pool:
        first_seed = int(rng.integers(0, 2**31 - 1))
        fut = pool.submit(sample_real_endo_batch_seeded, splits["train"], args.batch_size, train_cfg, first_seed)
        for micro in range(1, total_micro + 1):
            cpu_b = fut.result()
            if micro < total_micro:
                next_seed = int(rng.integers(0, 2**31 - 1))
                fut = pool.submit(sample_real_endo_batch_seeded, splits["train"], args.batch_size, train_cfg, next_seed)

            batch = {k: v.to(device, non_blocking=True) for k, v in cpu_b.items()}
            tv = batch["target_valid"].unsqueeze(1)
            x_gt_m = batch["x_gt"] * tv

            out = model(batch)
            loss_total = compute_total_loss(args.model, out, x_gt_m, tv, stage_weights, charb, edge)
            if not torch.isfinite(loss_total):
                raise RuntimeError(f"[{args.model}] Non-finite loss at micro={micro}: {loss_total.item()}")

            (loss_total / float(args.grad_accum)).backward()
            running_loss += float(loss_total.item())

            if micro % args.grad_accum == 0:
                step = start_step + micro // args.grad_accum
                steps_since_log += 1
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

                if step % log_interval == 0 or step == target_end:
                    avg_l = running_loss / float(max(1, steps_since_log) * args.grad_accum)
                    running_loss = 0.0
                    steps_since_log = 0
                    cur_elapsed = prev_elapsed + (time.perf_counter() - t0)
                    print(
                        f"[{args.model} r={args.res}] step {step:5d}/{args.opt_steps} | loss={avg_l:.4f} | lr={sched.get_last_lr()[0]:.2e} | t={cur_elapsed:.1f}s",
                        flush=True,
                    )

                if (step % args.eval_every == 0) or (step == target_end):
                    elapsed = round(prev_elapsed + (time.perf_counter() - t0), 1)
                    peak_vram = round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)), 3)
                    m_eval = evaluate_forensic(model, val_cases, device, kcache, measure_lat=(step == args.opt_steps))
                    entry = {
                        "step": step,
                        "elapsed_sec": elapsed,
                        "lr": float(sched.get_last_lr()[0]),
                        "peak_vram_gb": peak_vram,
                        **m_eval,
                    }
                    milestones.append(entry)

                    if float(m_eval["PSNR"]) > best_psnr:
                        best_psnr = float(m_eval["PSNR"])
                        torch.save(model.state_dict(), out_dir / f"{args.model}_res{args.res}_best.pt")

                    if (step % args.save_every == 0) or (step == target_end):
                        torch.save(model.state_dict(), out_dir / f"{args.model}_res{args.res}_step{step}.pt")
                        torch.save(
                            {
                                "step": step,
                                "model": model.state_dict(),
                                "opt": opt.state_dict(),
                                "sched": sched.state_dict(),
                                "np_rng_state": rng.bit_generator.state,
                                "best_psnr": best_psnr,
                                "milestones": milestones,
                            },
                            resume_path,
                        )

                    curve_obj = {
                        "model": args.model,
                        "res": args.res,
                        "params": n_params,
                        "params_M": round(n_params / 1e6, 4),
                        "batch_size": args.batch_size,
                        "grad_accum": args.grad_accum,
                        "eff_batch": args.batch_size * args.grad_accum,
                        "opt_steps": args.opt_steps,
                        "phys_vessel_prob": args.phys_vessel_prob,
                        "best_val_psnr": best_psnr,
                        "milestones": milestones,
                    }
                    curve_path.write_text(json.dumps(curve_obj, indent=2), encoding="utf-8")
                    print(
                        f"==> [{args.model} step={step}] val PSNR={m_eval['PSNR']:.4f} | SSIM={m_eval['SSIM']:.4f} | "
                        f"L={m_eval['L']:.4f} edge={m_eval['edge_mse']:.3f} | VRAM={peak_vram:.2f}GB",
                        flush=True,
                    )

    if target_end >= args.opt_steps:
        torch.save(model.state_dict(), out_dir / f"{args.model}_res{args.res}_final.pt")
        print(f"Finished training {args.model} -> {out_dir}", flush=True)
    else:
        print(f"Paused training {args.model} at step {target_end}/{args.opt_steps} -> {resume_path}", flush=True)


def mode_eval(args: argparse.Namespace, splits: Dict[str, List[str]], device: torch.device) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clear_canvas_cache()

    lpips_fn = None
    try:
        import lpips
        lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    except ImportError:
        print("Warning: lpips not installed, skipping LPIPS metric.", flush=True)

    n_id = len(splits["test"]) if args.eval_id_n <= 0 else min(args.eval_id_n, len(splits["test"]))
    suites = build_eval_suites(
        splits["test"],
        res=args.res,
        n_id=n_id,
        n_ood=args.eval_ood_n,
        seed=args.seed,
        phys_vessel_prob=args.phys_vessel_prob,
    )
    kcache = ForensicKernelCache(device=device, hw=(args.res, args.res))

    ckpt_map: Dict[str, Optional[Path]] = {}
    if args.eval_ckpts:
        for item in args.eval_ckpts:
            name, path_s = item.split("=", 1)
            ckpt_map[name] = Path(path_s) if path_s != "none" else None
    elif args.model and args.ckpt:
        ckpt_map[args.model] = Path(args.ckpt)
    else:
        raise ValueError("Provide --eval-ckpts name=path ... or --model + --ckpt")

    summary: Dict[str, Any] = {
        "res": args.res,
        "n_id": n_id,
        "n_ood": args.eval_ood_n,
        "phys_vessel_prob": args.phys_vessel_prob,
        "suites": {},
    }

    # Always include bilinear input reference first
    models_to_eval: List[Tuple[str, Optional[Path]]] = [("Rectify_Input", None)] + list(ckpt_map.items())

    for mname, ckpt_p in models_to_eval:
        if mname == "Rectify_Input":
            mdl = None
            n_params = 0
        elif mname == "dgunet_x_pro_blind":
            inner, _ = build_model("dgunet_x_pro", res=args.res)
            n_params = sum(p.numel() for p in inner.parameters())
            inner = inner.to(device).eval()
            if ckpt_p is not None:
                load_hotstart_weights(inner, ckpt_p, device)
            mdl = BlindH0Wrapper(inner).to(device).eval()
        else:
            mdl, _ = build_model(mname, res=args.res)
            n_params = sum(p.numel() for p in mdl.parameters())
            mdl = mdl.to(device).eval()
            if ckpt_p is not None:
                load_hotstart_weights(mdl, ckpt_p, device)

        for sname, scases in suites.items():
            r = evaluate_forensic(
                mdl, scases, device, kcache,
                measure_lat=(sname == "ID_Standard" and mdl is not None),
                lpips_fn=lpips_fn,
            )
            r["params"] = n_params
            r["params_M"] = round(n_params / 1e6, 4)
            summary["suites"].setdefault(sname, {})[mname] = r
            print(
                f"[EVAL {sname}] {mname}: PSNR={r['PSNR']:.4f} | SSIM={r['SSIM']:.4f} | edge={r['edge_mse']:.2f}"
                + (f" | LPIPS={r['LPIPS']:.4f}" if "LPIPS" in r else ""),
                flush=True,
            )

        if mdl is not None:
            del mdl
            torch.cuda.empty_cache()

    eval_out = out_dir / f"eval_res{args.res}.json"
    eval_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved full evaluation report -> {eval_out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Portable DGUNet-X Colab L4 Suite")
    parser.add_argument("--mode", type=str, required=True, choices=["probe", "probe-one", "train", "eval"])
    parser.add_argument("--probe-out-json", type=str, default="")
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--splits-json", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)

    parser.add_argument(
        "--model",
        type=str,
        default="dgunet_x_pro",
        choices=["dgunet_x_pro", "shared_control", "official_dgunet", "official_dgunet_calib", "moce_ir_s"],
    )
    parser.add_argument("--res", type=int, default=256, choices=[256, 512])
    parser.add_argument("--phys-vessel-prob", type=float, default=0.0)
    parser.add_argument("--poly-gamma-init", type=float, default=-2.5)

    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--opt-steps", type=int, default=6000)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--val-n", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init-from", type=str, default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-at-step", type=int, default=0)
    parser.add_argument("--grad-checkpoint", action="store_true")

    parser.add_argument("--probe-b256", type=int, default=4)
    parser.add_argument("--probe-steps-256", type=int, default=10)
    parser.add_argument("--probe-b512-list", type=int, nargs="+", default=[2, 1])
    parser.add_argument("--probe-steps-512", type=int, default=2)

    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--eval-ckpts", type=str, nargs="*", default=[])
    parser.add_argument("--eval-id-n", type=int, default=591)
    parser.add_argument("--eval-ood-n", type=int, default=100)

    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    splits = load_portable_splits(Path(args.splits_json), Path(args.data_root))

    if args.mode == "probe":
        mode_probe(args, splits, device)
    elif args.mode == "probe-one":
        mode_probe_one(args, splits, device)
    elif args.mode == "train":
        mode_train(args, splits, device)
    elif args.mode == "eval":
        mode_eval(args, splits, device)


if __name__ == "__main__":
    main()
