"""Memory-safe streaming res=512 forensic + LPIPS evaluator for PhysDGUNet-Endo.

Preserves bit-for-bit parity with train_colab_suite.py (build_eval_suites + evaluate_forensic)
while keeping CPU RAM < 1 GB by streaming cases sequentially on 1 background producer thread
and executing all 7 model entries in a single pass per suite.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import train_colab_suite as tcs  # noqa: E402

MODEL_ORDER: Tuple[str, ...] = (
    "Rectify_Input",
    "dgunet_x_pro",
    "dgunet_x_pro_blind",
    "shared_control",
    "official_dgunet",
    "official_dgunet_calib",
    "moce_ir_s",
)

CKPT_FILENAMES: Dict[str, str] = {
    "dgunet_x_pro": "dgunet_x_pro_res512_best.pt",
    "shared_control": "shared_control_res512_best.pt",
    "official_dgunet": "official_dgunet_res512_best.pt",
    "official_dgunet_calib": "official_dgunet_calib_res512_best.pt",
    "moce_ir_s": "moce_ir_s_res512_best.pt",
}

SCALAR_KEYS: Tuple[str, ...] = (
    "PSNR", "SSIM", "L", "C", "S", "LF_mse", "HF_mse", "smth_mse", "edge_mse", "gmag",
    "r_in", "r_mid", "r_out", "b_in", "b_out",
)


def make_accumulator(n_params: int, has_lpips: bool) -> Dict[str, Any]:
    """Create a per-(suite, model) metric accumulator matching evaluate_forensic."""
    scalars: Dict[str, List[float]] = {k: [] for k in SCALAR_KEYS}
    if has_lpips:
        scalars["LPIPS"] = []
    return {
        "n_params": n_params,
        "scalars": scalars,
        "stage_psnr_acc": {},
        "iwa_list": [],
        "tfinal_list": [],
        "tau_psnr": {},
        "tau_ssim": {},
    }


def finalize_accumulator(acc: Dict[str, Any], lat_ms: Optional[float] = None) -> Dict[str, Any]:
    """Aggregate accumulated per-case metrics into the exact JSON schema of eval_res256.json."""
    res: Dict[str, Any] = {k: round(float(np.mean(v)), 5) for k, v in acc["scalars"].items()}
    if lat_ms is not None and not math.isnan(lat_ms):
        res["lat_ms"] = round(float(lat_ms), 2)
        res["fps"] = round(1000.0 / max(1e-3, float(lat_ms)), 2)
    res["per_tau"] = {
        tk: {
            "PSNR": round(float(np.mean(acc["tau_psnr"][tk])), 4),
            "SSIM": round(float(np.mean(acc["tau_ssim"][tk])), 4),
        }
        for tk in sorted(acc["tau_psnr"].keys())
    }
    if acc["iwa_list"]:
        res["I_ewa_PSNR"] = round(float(np.mean(acc["iwa_list"])), 5)
    if acc["tfinal_list"]:
        res["T_final_mean"] = round(float(np.mean(acc["tfinal_list"])), 5)
    for sk, sv in acc["stage_psnr_acc"].items():
        res[sk] = round(float(np.mean(sv)), 5)
    n_params = int(acc["n_params"])
    res["params"] = n_params
    res["params_M"] = round(n_params / 1e6, 4)
    return res


@torch.no_grad()
def accumulate_case(
    acc: Dict[str, Any],
    model: Optional[nn.Module],
    bi: Dict[str, torch.Tensor],
    x_gt: torch.Tensor,
    tv: torch.Tensor,
    m1: torch.Tensor,
    m3: torch.Tensor,
    tau_val: float,
    kcache: tcs.ForensicKernelCache,
    lpips_fn: Optional[nn.Module],
) -> None:
    """Evaluate a single GPU batch and append forensic + LPIPS metrics to acc."""
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    if model is None:
        xh = F.grid_sample(bi["y"], bi["p_t2s"], mode="bilinear", padding_mode="zeros", align_corners=False).clamp(0.0, 1.0) * tv
        out: Dict[str, Any] = {"x_hat": xh}
    else:
        out = model(bi)
        xh = out["x_hat"].clamp(0.0, 1.0) * tv

    psnr = tcs.compute_masked_psnr(xh, x_gt, tv)
    ssim = tcs._compute_ssim_masked(xh, x_gt, tv)
    scalars = acc["scalars"]
    scalars["PSNR"].append(psnr)
    scalars["SSIM"].append(ssim)

    if lpips_fn is not None:
        xgt_m = (x_gt * tv).clamp(0.0, 1.0)
        lp_val = float(lpips_fn(xh * 2.0 - 1.0, xgt_m * 2.0 - 1.0).item())
        scalars["LPIPS"].append(lp_val)

    t_key = f"{tau_val:.2f}"
    acc["tau_psnr"].setdefault(t_key, []).append(psnr)
    acc["tau_ssim"].setdefault(t_key, []).append(ssim)

    mu_x = kcache.blur_11(xh)
    mu_y = kcache.blur_11(x_gt)
    sxx = kcache.blur_11(xh * xh) - mu_x * mu_x
    syy = kcache.blur_11(x_gt * x_gt) - mu_y * mu_y
    sxy = kcache.blur_11(xh * x_gt) - mu_x * mu_y
    sig_x = sxx.clamp_min(0.0).sqrt()
    sig_y = syy.clamp_min(0.0).sqrt()
    scalars["L"].append(float(((2 * mu_x * mu_y + C1) / (mu_x * mu_x + mu_y * mu_y + C1))[m3].mean().item()))
    scalars["C"].append(float(((2 * sig_x * sig_y + C2) / (sxx.clamp_min(0.0) + syy.clamp_min(0.0) + C2))[m3].mean().item()))
    scalars["S"].append(float(((sxy + 0.5 * C2) / (sig_x * sig_y + 0.5 * C2))[m3].mean().item()))

    xh_lf = kcache.blur_lf(xh)
    gt_lf = kcache.blur_lf(x_gt)
    scalars["LF_mse"].append(float(((xh_lf - gt_lf) ** 2)[m3].mean().item() * 1e4))
    scalars["HF_mse"].append(float((((xh - xh_lf) - (x_gt - gt_lf)) ** 2)[m3].mean().item() * 1e4))

    g_gt = kcache.grad_mag(x_gt)
    g_xh = kcache.grad_mag(xh)
    q80 = torch.quantile(g_gt[m1], 0.80)
    e_mask = ((g_gt >= q80) & m1).expand_as(x_gt)
    s_mask = ((g_gt < q80) & m1).expand_as(x_gt)
    scalars["edge_mse"].append(float(((xh - x_gt) ** 2)[e_mask].mean().item() * 1e4))
    scalars["smth_mse"].append(float(((xh - x_gt) ** 2)[s_mask].mean().item() * 1e4))
    scalars["gmag"].append(float(g_xh[m1].mean().item()))

    m_in = ((kcache.r_map < 0.35) & m1).expand_as(x_gt)
    m_mid = ((kcache.r_map >= 0.35) & (kcache.r_map < 0.70) & m1).expand_as(x_gt)
    m_out = ((kcache.r_map >= 0.70) & m1).expand_as(x_gt)
    scalars["r_in"].append(10.0 * math.log10(1.0 / max(1e-10, ((xh - x_gt) ** 2)[m_in].mean().item())))
    scalars["r_mid"].append(10.0 * math.log10(1.0 / max(1e-10, ((xh - x_gt) ** 2)[m_mid].mean().item())))
    scalars["r_out"].append(10.0 * math.log10(1.0 / max(1e-10, ((xh - x_gt) ** 2)[m_out].mean().item())))
    scalars["b_in"].append(float((xh - x_gt)[m_in].mean().item()))
    scalars["b_out"].append(float((xh - x_gt)[m_out].mean().item()))

    if "I_ewa" in out:
        acc["iwa_list"].append(tcs.compute_masked_psnr((out["I_ewa"] * tv).clamp(0.0, 1.0), x_gt, tv))
    if "stats" in out and "T_final_mean" in out["stats"]:
        acc["tfinal_list"].append(float(out["stats"]["T_final_mean"]))
    if "x_stages" in out and len(out["x_stages"]) > 1:
        for s_idx, xs_raw in enumerate(reversed(out["x_stages"]), start=1):
            xs = (xs_raw * tv).clamp(0.0, 1.0)
            acc["stage_psnr_acc"].setdefault(f"stage{s_idx}_PSNR", []).append(tcs.compute_masked_psnr(xs, x_gt, tv))


@torch.no_grad()
def measure_standalone_latencies(
    test_paths: List[str],
    unique_ckpts: Dict[str, Path],
    res: int,
    seed: int,
    device: torch.device,
) -> Dict[str, float]:
    """Measure clean isolated single-model latency (ms) matching evaluate_forensic."""
    id_cfg = tcs.make_real_endo_cfg(res, phys_vessel_prob=0.0)
    rng = np.random.default_rng(seed)
    c0 = tcs._sample_real_endo_case_portable(
        test_paths[0], 0.20, id_cfg, rng, torch.device("cpu"), deterministic_center=True
    )
    bi = {k: v.unsqueeze(0).to(device) for k, v in c0.items()}

    latencies: Dict[str, float] = {}
    for mname in MODEL_ORDER:
        if mname == "Rectify_Input":
            continue
        torch.cuda.empty_cache()
        gc.collect()
        if mname == "dgunet_x_pro_blind":
            inner, _ = tcs.build_model("dgunet_x_pro", res=res)
            inner = inner.to(device).eval()
            tcs.load_hotstart_weights(inner, unique_ckpts["dgunet_x_pro"], device)
            mdl: nn.Module = tcs.BlindH0Wrapper(inner).to(device).eval()
        else:
            mdl, _ = tcs.build_model(mname, res=res)
            mdl = mdl.to(device).eval()
            tcs.load_hotstart_weights(mdl, unique_ckpts[mname], device)

        for _ in range(4):
            _ = mdl(bi)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(8):
            _ = mdl(bi)
        e1.record()
        torch.cuda.synchronize()
        lat_ms = float(e0.elapsed_time(e1)) / 8.0
        latencies[mname] = lat_ms
        print(f"[LATENCY res={res}] {mname}: {lat_ms:.2f} ms ({1000.0 / max(1e-3, lat_ms):.2f} FPS)", flush=True)
        del mdl
        torch.cuda.empty_cache()
        gc.collect()

    del bi, c0
    return latencies


def iter_suite_cases_sequential(
    image_paths: List[str],
    rcfg: tcs.RealEndoConfig,
    taus: Tuple[float, ...],
    n_cases: int,
    seed: int,
):
    """Yield cases sequentially on a single background thread so RNG order matches build_eval_suites bit-for-bit."""
    q: queue.Queue[Any] = queue.Queue(maxsize=2)
    sentinel = object()
    errors: List[BaseException] = []

    def _producer() -> None:
        try:
            rng = np.random.default_rng(seed)
            cpu = torch.device("cpu")
            for i in range(n_cases):
                p = image_paths[i % len(image_paths)]
                tau = taus[i % len(taus)]
                case = tcs._sample_real_endo_case_portable(p, tau, rcfg, rng, cpu, deterministic_center=True)
                q.put((i, case))
        except BaseException as exc:
            errors.append(exc)
        finally:
            q.put(sentinel)

    worker = threading.Thread(target=_producer, daemon=True)
    worker.start()
    while True:
        item = q.get()
        if item is sentinel:
            break
        yield item
    worker.join()
    if errors:
        raise errors[0]


def save_partial(path: Path, summary: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Streaming res=512 full evaluation for PhysDGUNet-Endo")
    parser.add_argument("--data-root", type=str, default=os.environ.get("PHYS_ENDO_DATA_ROOT", "./data"))
    parser.add_argument("--splits-json", type=str, default=os.environ.get("PHYS_ENDO_SPLITS_JSON", "./splits.json"))
    parser.add_argument("--ckpt-dir", type=str, default=os.environ.get("PHYS_ENDO_CKPT_DIR", str(HERE / "checkpoints")))
    parser.add_argument("--n-id", type=int, default=591)
    parser.add_argument("--n-ood", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-json", type=str, default=str(HERE / "eval_final" / "eval_res512.json"))
    parser.add_argument("--partial-json", type=str, default=str(HERE / "eval_final" / "eval_res512_partial.json"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    res = 512
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_path = Path(args.out_json)
    partial_path = Path(args.partial_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt_dir = Path(args.ckpt_dir)
    unique_ckpts = {m: ckpt_dir / fn for m, fn in CKPT_FILENAMES.items()}

    tcs.clear_canvas_cache()
    splits = tcs.load_portable_splits(Path(args.splits_json), Path(args.data_root))
    test_paths = splits["test"]
    n_id = min(args.n_id, len(test_paths)) if args.n_id > 0 else len(test_paths)
    n_ood = args.n_ood

    summary: Dict[str, Any] = {
        "res": res,
        "n_id": n_id,
        "n_ood": n_ood,
        "phys_vessel_prob": 0.0,
        "suites": {},
    }
    if args.resume and partial_path.exists():
        loaded = json.loads(partial_path.read_text(encoding="utf-8"))
        if loaded.get("n_id") == n_id and loaded.get("n_ood") == n_ood:
            summary = loaded
            print(f"[RESUME] Loaded partial suites: {list(summary['suites'].keys())}", flush=True)

    # 1) Standalone latency pass first (clean single-model GPU occupancy)
    latencies: Dict[str, float] = summary.get("_latencies_ms", {})
    if len(latencies) < 6 and device.type == "cuda":
        latencies = measure_standalone_latencies(test_paths, unique_ckpts, res=res, seed=args.seed, device=device)
        summary["_latencies_ms"] = latencies
        save_partial(partial_path, summary)

    # 2) Load all 5 unique models + BlindH0Wrapper + LPIPS + ForensicKernelCache
    import lpips

    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    kcache = tcs.ForensicKernelCache(device=device, hw=(res, res))

    models: Dict[str, Optional[nn.Module]] = {"Rectify_Input": None}
    params_map: Dict[str, int] = {"Rectify_Input": 0}
    for mname, ckpt_p in unique_ckpts.items():
        if not ckpt_p.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_p}")
        mdl, _ = tcs.build_model(mname, res=res)
        n_p = sum(p.numel() for p in mdl.parameters())
        mdl = mdl.to(device).eval()
        loaded_n, skipped_n = tcs.load_hotstart_weights(mdl, ckpt_p, device)
        print(f"[LOADED] {mname} from {ckpt_p.name} (params={n_p:,}, loaded={loaded_n}, skipped_buf={skipped_n})", flush=True)
        models[mname] = mdl
        params_map[mname] = n_p
        if mname == "dgunet_x_pro":
            models["dgunet_x_pro_blind"] = tcs.BlindH0Wrapper(mdl).to(device).eval()
            params_map["dgunet_x_pro_blind"] = n_p

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Prebuild OOD-3a (Iso2) & OOD-3b (Dirac) H_0 kernels on device [1, 3, 25, hs, ws]
    hs = res // 2
    off = torch.arange(-2, 3, dtype=torch.float32, device=device)
    oy, ox = torch.meshgrid(off, off, indexing="ij")
    iso2 = torch.exp(-0.5 * (ox * ox + oy * oy) / (2.0 * 2.0))
    iso2_h0 = (iso2 / iso2.sum()).reshape(1, 1, 25, 1, 1).expand(1, 3, 25, hs, hs).contiguous()
    dirac_h0 = torch.zeros((1, 1, 25, 1, 1), dtype=torch.float32, device=device)
    dirac_h0[0, 0, 12, 0, 0] = 1.0
    dirac_h0 = dirac_h0.expand(1, 3, 25, hs, hs).contiguous()

    # 3) ID_Standard + OOD_3a + OOD_3b in one streaming pass
    id_cfg = tcs.make_real_endo_cfg(res, phys_vessel_prob=0.0)
    id_triple_done = all(
        s in summary["suites"] and len(summary["suites"][s]) == len(MODEL_ORDER)
        for s in ("ID_Standard", "OOD_3a_Wrong_H0_Iso2", "OOD_3b_Blind_Impulse_H0")
    )
    if not id_triple_done:
        t_suite = time.perf_counter()
        acc_id = {m: make_accumulator(params_map[m], has_lpips=True) for m in MODEL_ORDER}
        acc_3a = {m: make_accumulator(params_map[m], has_lpips=True) for m in MODEL_ORDER}
        acc_3b = {m: make_accumulator(params_map[m], has_lpips=True) for m in MODEL_ORDER}

        for idx, c_cpu in iter_suite_cases_sequential(
            test_paths, id_cfg, taus=(0.20, 0.45, 0.70, 0.90), n_cases=n_id, seed=args.seed
        ):
            bi = {k: v.to(device, non_blocking=True).unsqueeze(0) for k, v in c_cpu.items()}
            x_gt = bi["x_gt"]
            tv = bi["target_valid"].unsqueeze(1)
            m1 = tv > 0.5
            m3 = m1.expand_as(x_gt)
            tau_val = float(c_cpu["tau"].item())

            for mname in MODEL_ORDER:
                accumulate_case(acc_id[mname], models[mname], bi, x_gt, tv, m1, m3, tau_val, kcache, lpips_fn)

            if idx < n_ood:
                bi_3a = dict(bi)
                bi_3a["H_0"] = iso2_h0
                bi_3b = dict(bi)
                bi_3b["H_0"] = dirac_h0
                for mname in MODEL_ORDER:
                    accumulate_case(acc_3a[mname], models[mname], bi_3a, x_gt, tv, m1, m3, tau_val, kcache, lpips_fn)
                    accumulate_case(acc_3b[mname], models[mname], bi_3b, x_gt, tv, m1, m3, tau_val, kcache, lpips_fn)
                del bi_3a, bi_3b

            del bi, x_gt, tv, m1, m3, c_cpu
            if (idx + 1) % 50 == 0 or (idx + 1) == n_id:
                dt = time.perf_counter() - t_suite
                print(
                    f"[ID+3a+3b] {idx + 1}/{n_id} ({dt:.1f}s) | x_pro ID_PSNR={np.mean(acc_id['dgunet_x_pro']['scalars']['PSNR']):.4f}",
                    flush=True,
                )

        summary["suites"]["ID_Standard"] = {
            m: finalize_accumulator(acc_id[m], lat_ms=(latencies.get(m) if m != "Rectify_Input" else None))
            for m in MODEL_ORDER
        }
        summary["suites"]["OOD_3a_Wrong_H0_Iso2"] = {m: finalize_accumulator(acc_3a[m]) for m in MODEL_ORDER}
        summary["suites"]["OOD_3b_Blind_Impulse_H0"] = {m: finalize_accumulator(acc_3b[m]) for m in MODEL_ORDER}
        save_partial(partial_path, summary)
        for sname in ("ID_Standard", "OOD_3a_Wrong_H0_Iso2", "OOD_3b_Blind_Impulse_H0"):
            for m in MODEL_ORDER:
                r = summary["suites"][sname][m]
                print(
                    f"[EVAL {sname}] {m}: PSNR={r['PSNR']:.4f} | SSIM={r['SSIM']:.4f} | edge={r['edge_mse']:.2f} | LPIPS={r['LPIPS']:.4f}",
                    flush=True,
                )

    # 4) Remaining 6 OOD suites
    ood_specs: List[Tuple[str, tcs.RealEndoConfig, Tuple[float, ...], int]] = [
        ("OOD_1_Extrapolated_Tau", id_cfg, (0.02, 0.98, 1.05, 1.15), args.seed + 1),
        (
            "OOD_2_Severe_Miscalib",
            tcs.make_real_endo_cfg(
                res, phys_vessel_prob=0.0, local_tau_amp=0.22,
                base_overrides={"hidden_dev_max": 0.036, "k_bias_rel": 0.25, "center_bias": 0.012},
            ),
            (0.20, 0.45, 0.70, 0.90),
            args.seed + 2,
        ),
        (
            "OOD_4_Extreme_Noise",
            tcs.make_real_endo_cfg(res, phys_vessel_prob=0.0, shot_noise_scale=0.018, read_noise_range=(0.010, 0.018)),
            (0.20, 0.45, 0.70, 0.90),
            args.seed + 4,
        ),
        (
            "OOD_5_Harsh_Vignette_Tilt",
            tcs.make_real_endo_cfg(res, phys_vessel_prob=0.0, vignette_range=(0.38, 0.52), tilt_amp=0.20),
            (0.20, 0.45, 0.70, 0.90),
            args.seed + 5,
        ),
        ("OOD_6_MicroVessel", tcs.make_real_endo_cfg(res, phys_vessel_prob=1.0), (0.20, 0.45, 0.70, 0.90), args.seed + 6),
        (
            "OOD_7_UltraWide_FOV",
            tcs.make_real_endo_cfg(res, phys_vessel_prob=0.0, base_overrides={"k_bounds": (3.6, 4.6)}),
            (0.20, 0.45, 0.70, 0.90),
            args.seed + 7,
        ),
    ]

    for sname, scfg, staus, sseed in ood_specs:
        if sname in summary["suites"] and len(summary["suites"][sname]) == len(MODEL_ORDER):
            print(f"[RESUME] Skipping finished {sname}", flush=True)
            continue
        t_suite = time.perf_counter()
        acc = {m: make_accumulator(params_map[m], has_lpips=True) for m in MODEL_ORDER}
        for idx, c_cpu in iter_suite_cases_sequential(test_paths, scfg, taus=staus, n_cases=n_ood, seed=sseed):
            bi = {k: v.to(device, non_blocking=True).unsqueeze(0) for k, v in c_cpu.items()}
            x_gt = bi["x_gt"]
            tv = bi["target_valid"].unsqueeze(1)
            m1 = tv > 0.5
            m3 = m1.expand_as(x_gt)
            tau_val = float(c_cpu["tau"].item())
            for mname in MODEL_ORDER:
                accumulate_case(acc[mname], models[mname], bi, x_gt, tv, m1, m3, tau_val, kcache, lpips_fn)
            del bi, x_gt, tv, m1, m3, c_cpu
            if (idx + 1) % 50 == 0 or (idx + 1) == n_ood:
                print(f"[{sname}] {idx + 1}/{n_ood} ({time.perf_counter() - t_suite:.1f}s)", flush=True)

        summary["suites"][sname] = {m: finalize_accumulator(acc[m]) for m in MODEL_ORDER}
        save_partial(partial_path, summary)
        for m in MODEL_ORDER:
            r = summary["suites"][sname][m]
            print(
                f"[EVAL {sname}] {m}: PSNR={r['PSNR']:.4f} | SSIM={r['SSIM']:.4f} | edge={r['edge_mse']:.2f} | LPIPS={r['LPIPS']:.4f}",
                flush=True,
            )

    if device.type == "cuda":
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(f"[MEM] Peak GPU allocated during single-pass eval: {peak_gb:.3f} GB", flush=True)

    # Order suites identically to eval_res256.json and strip internal _latencies_ms key
    ordered_suites = {}
    for sname in (
        "ID_Standard",
        "OOD_1_Extrapolated_Tau",
        "OOD_2_Severe_Miscalib",
        "OOD_3a_Wrong_H0_Iso2",
        "OOD_3b_Blind_Impulse_H0",
        "OOD_4_Extreme_Noise",
        "OOD_5_Harsh_Vignette_Tilt",
        "OOD_6_MicroVessel",
        "OOD_7_UltraWide_FOV",
    ):
        ordered_suites[sname] = summary["suites"][sname]

    final_out = {
        "res": res,
        "n_id": n_id,
        "n_ood": n_ood,
        "phys_vessel_prob": 0.0,
        "suites": ordered_suites,
    }
    out_path.write_text(json.dumps(final_out, indent=2), encoding="utf-8")
    print(f"Saved full evaluation report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
