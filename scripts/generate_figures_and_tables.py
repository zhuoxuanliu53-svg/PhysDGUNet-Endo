#!/usr/bin/env python3
"""Generate publication-grade summary tables (MD/CSV) and 300-DPI figures for PhysDGUNet-Endo."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"

DISPLAY_NAME = {
    "Rectify_Input": "Rectified Input",
    "dgunet_x_pro": "PhysDGUNet (Ours)",
    "dgunet_x_pro_blind": "PhysDGUNet (Blind)",
    "shared_control": "DGUNet-Shared (Control)",
    "official_dgunet": "DGUNet (CVPR'22)",
    "official_dgunet_calib": "DGUNet-Calib",
    "moce_ir_s": "MoCE-IR-S (CVPR'25)",
}

SHORT_NAME = {
    "Rectify_Input": "Rectified\nInput",
    "dgunet_x_pro": "PhysDGUNet\n(Ours)",
    "dgunet_x_pro_blind": "PhysDGUNet\n(Blind)",
    "shared_control": "DGUNet-\nShared",
    "official_dgunet": "DGUNet\n(CVPR'22)",
    "official_dgunet_calib": "DGUNet-\nCalib",
    "moce_ir_s": "MoCE-IR-S\n(CVPR'25)",
}

MODEL_COLORS = {
    "Rectify_Input": "#7f8c8d",
    "dgunet_x_pro": "#c0392b",
    "dgunet_x_pro_blind": "#e67e22",
    "shared_control": "#2980b9",
    "official_dgunet": "#16a085",
    "official_dgunet_calib": "#8e44ad",
    "moce_ir_s": "#2c3e50",
}

TRAIN_MODELS = [
    "dgunet_x_pro",
    "shared_control",
    "official_dgunet",
    "official_dgunet_calib",
    "moce_ir_s",
]

EVAL_MODELS = [
    "Rectify_Input",
    "dgunet_x_pro",
    "dgunet_x_pro_blind",
    "shared_control",
    "official_dgunet",
    "official_dgunet_calib",
    "moce_ir_s",
]

OOD_SUITES = [
    ("OOD_1_Extrapolated_Tau", "OOD-1\nExtrap. Tau"),
    ("OOD_2_Severe_Miscalib", "OOD-2\nSevere Miscalib"),
    ("OOD_3a_Wrong_H0_Iso2", "OOD-3a\nWrong H0 (Iso)"),
    ("OOD_3b_Blind_Impulse_H0", "OOD-3b\nBlind Impulse H0"),
    ("OOD_4_Extreme_Noise", "OOD-4\nExtreme Noise"),
    ("OOD_5_Harsh_Vignette_Tilt", "OOD-5\nHarsh Vignette"),
    ("OOD_6_MicroVessel", "OOD-6\nMicro-Vessel"),
    ("OOD_7_UltraWide_FOV", "OOD-7\nUltraWide FOV"),
]


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def setup_mpl() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 150,
        "savefig.dpi": 300,
    })


def generate_tables(
    eval256: Dict[str, Any],
    p1_curves: Dict[str, Dict[str, Any]],
    p2_curves: Dict[str, Dict[str, Any]],
    phase0: Dict[str, Any],
) -> None:
    # ------------------------------------------------------------------
    # 1. res=256 Tables (MD + CSV)
    # ------------------------------------------------------------------
    id_suite = eval256["suites"]["ID_Standard"]
    train_vram = {}
    for m in TRAIN_MODELS:
        ms = [x.get("peak_vram_gb", 0.0) for x in p1_curves[m]["milestones"] if x.get("step", 0) > 0]
        train_vram[m] = max(ms) if ms else None
    train_vram["dgunet_x_pro_blind"] = train_vram["dgunet_x_pro"]
    train_vram["Rectify_Input"] = 0.0

    # Find #1 best among learned models (excluding Rectify_Input)
    learned = [m for m in EVAL_MODELS if m != "Rectify_Input"]
    best_id = {
        "PSNR": max(id_suite[m]["PSNR"] for m in learned),
        "SSIM": max(id_suite[m]["SSIM"] for m in learned),
        "edge_mse": min(id_suite[m]["edge_mse"] for m in learned),
        "LPIPS": min(id_suite[m]["LPIPS"] for m in learned),
        "fps": max(id_suite[m]["fps"] for m in learned),
    }

    md_lines: List[str] = [
        "# Complete Quantitative Benchmark at `res=256` (`test=591` ID + 8 Zero-Shot OOD Suites)",
        "",
        "> All numbers are auto-extracted from `results/eval_res256.json` and `results/runs_p1_256/*_res256_curve.json`.",
        "> Latency & FPS were measured on RTX 4060 Laptop GPU (`eval_res256.json`); Training Peak VRAM was recorded on Google Colab L4 (`B=2, accum=2`).",
        "",
        "## Table 1: Unseen Clinical Test Set (`ID_Standard`, `n=591`)",
        "",
        "| Model | Code Key | Params (M) | Train VRAM (GB) | PSNR (dB) ↑ | SSIM ↑ | Edge-MSE ↓ | LPIPS ↓ | r_in / r_mid / r_out (dB) | b_in / b_out | Lat (ms) ↓ | FPS ↑ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    csv_rows: List[List[Any]] = [[
        "suite", "model_display", "code_key", "params_M", "train_vram_gb",
        "PSNR", "SSIM", "edge_mse", "LPIPS", "r_in", "r_mid", "r_out", "b_in", "b_out", "lat_ms", "fps"
    ]]

    def fmt_bold(val: float, best_val: float, fmt: str) -> str:
        s = format(val, fmt)
        return f"**{s}**" if abs(val - best_val) < 1e-7 else s

    for m in EVAL_MODELS:
        d = id_suite[m]
        vram_s = "-" if m == "Rectify_Input" else f"{train_vram[m]:.2f}"
        lat_s = "-" if d.get("lat_ms") is None else f"{d['lat_ms']:.2f}"
        fps_s = "-" if d.get("fps") is None else fmt_bold(d["fps"], best_id["fps"], ".2f")
        psnr_s = f"{d['PSNR']:.4f}" if m == "Rectify_Input" else fmt_bold(d["PSNR"], best_id["PSNR"], ".4f")
        ssim_s = f"{d['SSIM']:.4f}" if m == "Rectify_Input" else fmt_bold(d["SSIM"], best_id["SSIM"], ".4f")
        edge_s = f"{d['edge_mse']:.2f}" if m == "Rectify_Input" else fmt_bold(d["edge_mse"], best_id["edge_mse"], ".2f")
        lpips_s = f"{d['LPIPS']:.4f}" if m == "Rectify_Input" else fmt_bold(d["LPIPS"], best_id["LPIPS"], ".4f")
        rings = f"{d['r_in']:.2f} / {d['r_mid']:.2f} / {d['r_out']:.2f}"
        bias = f"{d['b_in']:+.4f} / {d['b_out']:+.4f}"
        md_lines.append(
            f"| {DISPLAY_NAME[m]} | `{m}` | {d['params_M']:.2f} | {vram_s} | {psnr_s} | {ssim_s} | {edge_s} | {lpips_s} | {rings} | {bias} | {lat_s} | {fps_s} |"
        )
        csv_rows.append([
            "ID_Standard", DISPLAY_NAME[m], m, d["params_M"], train_vram[m],
            d["PSNR"], d["SSIM"], d["edge_mse"], d["LPIPS"],
            d["r_in"], d["r_mid"], d["r_out"], d["b_in"], d["b_out"], d.get("lat_ms"), d.get("fps"),
        ])

    # Table 2: Per-tau on ID_Standard
    md_lines += [
        "",
        "## Table 2: Per-Defocus State (`tau`) Performance on `ID_Standard` (`n=591`)",
        "",
        "| Model | tau=0.20 PSNR / SSIM | tau=0.45 PSNR / SSIM | tau=0.70 PSNR / SSIM | tau=0.90 PSNR / SSIM |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    taus = ["0.20", "0.45", "0.70", "0.90"]
    for m in EVAL_MODELS:
        pt = id_suite[m]["per_tau"]
        cells = [f"{pt[t]['PSNR']:.2f} / {pt[t]['SSIM']:.4f}" for t in taus]
        md_lines.append(f"| {DISPLAY_NAME[m]} | " + " | ".join(cells) + " |")

    # Table 3: All 8 Zero-Shot OOD Stress Suites
    md_lines += [
        "",
        "## Table 3: Zero-Shot OOD Stress-Test Matrix (`n=100` per suite, `PSNR ↑ / SSIM ↑ / Edge-MSE ↓ / LPIPS ↓`)",
        "",
    ]
    header = "| Suite | " + " | ".join(DISPLAY_NAME[m] for m in EVAL_MODELS) + " |"
    sep = "| :--- | " + " | ".join(":---:" for _ in EVAL_MODELS) + " |"
    md_lines.extend([header, sep])

    for skey, slabel in OOD_SUITES:
        sd = eval256["suites"][skey]
        best_p = max(sd[m]["PSNR"] for m in learned)
        best_l = min(sd[m]["LPIPS"] for m in learned)
        row_cells = []
        for m in EVAL_MODELS:
            d = sd[m]
            p_str = f"{d['PSNR']:.2f}" if (m == "Rectify_Input" or abs(d["PSNR"] - best_p) > 1e-6) else f"**{d['PSNR']:.2f}**"
            l_str = f"{d['LPIPS']:.4f}" if (m == "Rectify_Input" or abs(d["LPIPS"] - best_l) > 1e-6) else f"**{d['LPIPS']:.4f}**"
            row_cells.append(f"{p_str} / {d['SSIM']:.4f} / {d['edge_mse']:.2f} / {l_str}")
            csv_rows.append([
                skey, DISPLAY_NAME[m], m, d["params_M"], train_vram[m],
                d["PSNR"], d["SSIM"], d["edge_mse"], d["LPIPS"],
                d["r_in"], d["r_mid"], d["r_out"], d["b_in"], d["b_out"], d.get("lat_ms"), d.get("fps"),
            ])
        clean_label = slabel.replace("\n", " ")
        md_lines.append(f"| {clean_label} (`{skey}`) | " + " | ".join(row_cells) + " |")

    (RESULTS_DIR / "tables_res256.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    with open(RESULTS_DIR / "tables_res256.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(csv_rows)

    # ------------------------------------------------------------------
    # 2. res=512 Partial Progress Table (MD + CSV)
    # ------------------------------------------------------------------
    p0_512 = phase0.get("res_512", {})
    md512 = [
        "# High-Resolution (`res=512`) Cross-Resolution & Training Progress (v1 Snapshot)",
        "",
        "> Generated from `results/phase0_probe_t4.json` and `results/runs_p2_512/*_res512_curve.json`.",
        "> **Transparency Note on VRAM (`B=1, grad_accum=4`)**: `PhysDGUNet` (`7.93 GB`) and `DGUNet-Shared` (`13.35 GB`) run **natively** without activation checkpointing at `res=512`. `DGUNet (CVPR'22)`, `DGUNet-Calib`, and `MoCE-IR-S` OOM natively on 15 GB T4 (`MoCE-IR-S` even OOMs natively at `>22.03 GiB` on 24 GB L4), so their L4 training runs enabled `--grad-checkpoint` (trading ~2.5x–3x compute time for lower VRAM).",
        "",
        "| Model | Code Key | Status | T4 Native Probe | L4 Train VRAM (Mode) | Step-0 (`256→512` Zero-Shot) PSNR / SSIM / Edge | Latest Step | Latest Val PSNR / SSIM / Edge | tau=0.90 PSNR | L4 Speed (FPS) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    csv512 = [[
        "model_display", "code_key", "status", "t4_native_status", "l4_vram_gb", "vram_mode",
        "step0_psnr", "step0_ssim", "step0_edge_mse",
        "latest_step", "latest_psnr", "latest_ssim", "latest_edge_mse", "latest_tau090_psnr", "l4_fps"
    ]]

    t4_map = {
        "dgunet_x_pro": "OK (7.79 GB)",
        "shared_control": "cuSOLVER err (13.35 GB L4 native)",
        "official_dgunet": "OOM (>14.56 GiB)",
        "official_dgunet_calib": "OOM (>14.56 GiB)",
        "moce_ir_s": "OOM (>14.56 GiB T4 / >22.03 GiB L4)",
    }
    vram_mode_map = {
        "dgunet_x_pro": "Native",
        "shared_control": "Native",
        "official_dgunet": "Grad-Ckpt (OOM Native)",
        "official_dgunet_calib": "Grad-Ckpt (OOM Native)",
        "moce_ir_s": "Grad-Ckpt (OOM Native)",
    }

    for m in TRAIN_MODELS:
        d = p2_curves[m]
        ms = d["milestones"]
        s0 = ms[0]
        sl = ms[-1]
        step_num = sl["step"]
        status = "DONE (3000/3000)" if step_num >= 3000 else f"RUNNING ({step_num}/3000)"
        vram_val = max(x.get("peak_vram_gb", 0.0) for x in ms if x.get("step", 0) > 0)
        fps_val = sl.get("fps")
        fps_s = f"{fps_val:.2f}" if fps_val is not None else "Pending"
        t90_0 = s0.get("per_tau", {}).get("0.90", {}).get("PSNR")
        t90_l = sl.get("per_tau", {}).get("0.90", {}).get("PSNR")
        md512.append(
            f"| {DISPLAY_NAME[m]} | `{m}` | {status} | {t4_map[m]} | {vram_val:.2f} GB ({vram_mode_map[m]}) | "
            f"{s0['PSNR']:.2f} / {s0['SSIM']:.4f} / {s0['edge_mse']:.2f} | {step_num} | "
            f"{sl['PSNR']:.2f} / {sl['SSIM']:.4f} / {sl['edge_mse']:.2f} | {t90_l:.2f} | {fps_s} |"
        )
        csv512.append([
            DISPLAY_NAME[m], m, status, t4_map[m], vram_val, vram_mode_map[m],
            s0["PSNR"], s0["SSIM"], s0["edge_mse"],
            step_num, sl["PSNR"], sl["SSIM"], sl["edge_mse"], t90_l, fps_val,
        ])

    (RESULTS_DIR / "tables_res512_partial.md").write_text("\n".join(md512) + "\n", encoding="utf-8")
    with open(RESULTS_DIR / "tables_res512_partial.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(csv512)


def plot_fig1_convergence(p1_curves: Dict[str, Dict[str, Any]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    styles = {
        "dgunet_x_pro": dict(lw=2.6, marker="o", ms=5.5, ls="-", zorder=5),
        "shared_control": dict(lw=1.8, marker="s", ms=4.5, ls="--", zorder=3),
        "official_dgunet": dict(lw=1.8, marker="^", ms=4.8, ls="-.", zorder=3),
        "official_dgunet_calib": dict(lw=1.8, marker="D", ms=4.3, ls=":", zorder=4),
        "moce_ir_s": dict(lw=1.9, marker="v", ms=4.8, ls="-", zorder=3),
    }
    for m in TRAIN_MODELS:
        ms = p1_curves[m]["milestones"]
        steps = [x["step"] for x in ms]
        psnr = [x["PSNR"] for x in ms]
        edge = [x["edge_mse"] for x in ms]
        st = styles[m]
        axes[0].plot(steps, psnr, color=MODEL_COLORS[m], label=f"{DISPLAY_NAME[m]} ({p1_curves[m]['params_M']:.2f}M)", **st)
        axes[1].plot(steps, edge, color=MODEL_COLORS[m], label=DISPLAY_NAME[m], **st)

    axes[0].set_title("Validation PSNR Convergence (res=256)")
    axes[0].set_xlabel("Optimizer Step")
    axes[0].set_ylabel("Masked Validation PSNR (dB) ↑")
    axes[0].set_ylim(24.0, 34.8)
    axes[0].legend(loc="lower right", frameon=True, framealpha=0.92)

    axes[1].set_title("High-Frequency Edge MSE Convergence (res=256)")
    axes[1].set_xlabel("Optimizer Step")
    axes[1].set_ylabel("Sobel Edge MSE ↓ (log scale)")
    axes[1].set_yscale("log")
    axes[1].legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.suptitle("Phase 1 Training Dynamics on HS-CMU Clinical Validation Set (n=697)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_res256_convergence.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_pareto(eval256: Dict[str, Any], p1_curves: Dict[str, Dict[str, Any]]) -> None:
    id_s = eval256["suites"]["ID_Standard"]
    train_vram = {m: max(x.get("peak_vram_gb", 0.0) for x in p1_curves[m]["milestones"] if x.get("step", 0) > 0) for m in TRAIN_MODELS}
    train_vram["dgunet_x_pro_blind"] = train_vram["dgunet_x_pro"]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7))
    learned = [m for m in EVAL_MODELS if m != "Rectify_Input"]

    # Panel A: PSNR vs Peak VRAM (size ~ params_M)
    for m in learned:
        d = id_s[m]
        vx = train_vram[m]
        vy = d["PSNR"]
        sz = d["params_M"] * 22.0
        marker = "*" if m == "dgunet_x_pro" else ("P" if m == "dgunet_x_pro_blind" else "o")
        axes[0].scatter(vx, vy, s=sz * (1.8 if m == "dgunet_x_pro" else 1.0), color=MODEL_COLORS[m], marker=marker, edgecolors="white", linewidth=1.2, zorder=5)
        offsets = {
            "dgunet_x_pro": (0.35, 0.045),
            "dgunet_x_pro_blind": (0.35, -0.075),
            "shared_control": (0.35, 0.01),
            "official_dgunet": (-2.4, -0.06),
            "official_dgunet_calib": (-2.5, 0.025),
            "moce_ir_s": (-2.6, 0.03),
        }
        dx, dy = offsets[m]
        axes[0].annotate(f"{DISPLAY_NAME[m]}\n({d['params_M']:.2f}M)", (vx, vy), xytext=(vx + dx, vy + dy), fontsize=8.3, fontweight="bold" if "dgunet_x" in m else "normal", color=MODEL_COLORS[m])

    axes[0].axhline(id_s["Rectify_Input"]["PSNR"], color="#95a5a6", ls=":", lw=1.2)
    axes[0].set_title("Fidelity vs. Training Memory (Ideal: Top-Left)")
    axes[0].set_xlabel("Training Peak VRAM at res=256 (GB) ↓")
    axes[0].set_ylabel("Unseen Test PSNR (dB) ↑")
    axes[0].set_xlim(3.0, 12.6)
    axes[0].set_ylim(32.15, 32.85)

    # Panel B: LPIPS vs RTX 4060 FPS
    for m in learned:
        d = id_s[m]
        fx = d["fps"]
        fy = d["LPIPS"]
        sz = d["params_M"] * 22.0
        marker = "*" if m == "dgunet_x_pro" else ("P" if m == "dgunet_x_pro_blind" else "o")
        axes[1].scatter(fx, fy, s=sz * (1.8 if m == "dgunet_x_pro" else 1.0), color=MODEL_COLORS[m], marker=marker, edgecolors="white", linewidth=1.2, zorder=5)
        offsets_r = {
            "dgunet_x_pro": (-3.0, -0.0028),
            "dgunet_x_pro_blind": (-1.3, 0.0028),
            "shared_control": (0.5, -0.0010),
            "official_dgunet": (0.6, 0.0004),
            "official_dgunet_calib": (0.6, -0.0018),
            "moce_ir_s": (-1.5, 0.0028),
        }
        dx, dy = offsets_r[m]
        axes[1].annotate(f"{DISPLAY_NAME[m]}\n({fx:.1f} FPS)", (fx, fy), xytext=(fx + dx, fy + dy), fontsize=8.3, fontweight="bold" if "dgunet_x" in m else "normal", color=MODEL_COLORS[m])

    axes[1].axhline(id_s["Rectify_Input"]["LPIPS"], color="#95a5a6", ls=":", lw=1.2, label="Rectified Input LPIPS")
    axes[1].set_title("Perceptual Quality vs. RTX 4060 Speed (Ideal: Bottom-Right)")
    axes[1].set_xlabel("RTX 4060 Inference Throughput (FPS) ↑")
    axes[1].set_ylabel("Perceptual Distance LPIPS (Alex) ↓")
    axes[1].set_xlim(1.5, 19.5)
    axes[1].set_ylim(0.150, 0.181)
    axes[1].legend(loc="upper right", frameon=True)

    fig.suptitle("Pareto Efficiency Frontier on Unseen Test Set (test=591, bubble area ~ Params M)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_res256_pareto_efficiency.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_ood(eval256: Dict[str, Any]) -> None:
    models = ["dgunet_x_pro", "dgunet_x_pro_blind", "shared_control", "official_dgunet", "official_dgunet_calib", "moce_ir_s"]
    x = np.arange(len(OOD_SUITES))
    width = 0.135

    fig, ax = plt.subplots(figsize=(13.5, 5.2))
    for i, m in enumerate(models):
        vals = [eval256["suites"][skey][m]["PSNR"] for skey, _ in OOD_SUITES]
        offset = (i - (len(models) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width, label=DISPLAY_NAME[m], color=MODEL_COLORS[m], edgecolor="white", linewidth=0.5, alpha=0.93)
        if m == "dgunet_x_pro":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=MODEL_COLORS[m], rotation=90)

    # Highlight DGUNet-Calib collapse on OOD-3b
    calib_idx = models.index("official_dgunet_calib")
    ood3b_x = 3 + (calib_idx - (len(models) - 1) / 2.0) * width
    calib_3b = eval256["suites"]["OOD_3b_Blind_Impulse_H0"]["official_dgunet_calib"]["PSNR"]
    ours_3b = eval256["suites"]["OOD_3b_Blind_Impulse_H0"]["dgunet_x_pro"]["PSNR"]
    ax.annotate(
        f"DGUNet-Calib Collapse\n{calib_3b:.2f} dB (-{ours_3b - calib_3b:.2f} dB)",
        xy=(ood3b_x, calib_3b),
        xytext=(3.25, 28.1),
        arrowprops=dict(arrowstyle="->", color="#8e44ad", lw=1.4),
        fontsize=8.3,
        fontweight="bold",
        color="#8e44ad",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f5eef8", ec="#8e44ad", lw=0.8),
    )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in OOD_SUITES])
    ax.set_ylim(25.0, 35.8)
    ax.set_ylabel("Zero-Shot Masked PSNR (dB) ↑")
    ax.set_title("Zero-Shot Out-of-Distribution (OOD) Stress-Test Matrix across 8 Clinical & Optical Perturbations (n=100 each)")
    ax.legend(loc="lower left", ncol=3, frameon=True, framealpha=0.94)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_res256_ood_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_512_and_vram(p2_curves: Dict[str, Dict[str, Any]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    x = np.arange(len(TRAIN_MODELS))
    w = 0.35

    step0_vals = [p2_curves[m]["milestones"][0]["PSNR"] for m in TRAIN_MODELS]
    latest_vals = [p2_curves[m]["milestones"][-1]["PSNR"] for m in TRAIN_MODELS]
    latest_steps = [p2_curves[m]["milestones"][-1]["step"] for m in TRAIN_MODELS]

    b0 = axes[0].bar(x - w / 2, step0_vals, w, label="Step-0 Zero-Shot (256→512)", color="#5dade2", edgecolor="white")
    b1 = axes[0].bar(x + w / 2, latest_vals, w, label="Fine-Tuned at res=512 (Step 3000 / 2000*)", color="#c0392b", edgecolor="white")

    for i, (rect, v) in enumerate(zip(b0, step0_vals)):
        axes[0].text(rect.get_x() + rect.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, color="#1b4f72")
    for i, (rect, v, st) in enumerate(zip(b1, latest_vals, latest_steps)):
        tag = f"{v:.2f}*" if st < 3000 else f"{v:.2f}"
        axes[0].text(rect.get_x() + rect.get_width() / 2, v + 0.08, tag, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#78281f")

    axes[0].set_xticks(x)
    axes[0].set_xticklabels([SHORT_NAME[m] for m in TRAIN_MODELS])
    axes[0].set_ylim(30.0, 35.8)
    axes[0].set_ylabel("Validation PSNR (dB) ↑")
    axes[0].set_title("256→512 Generalization & Fine-Tuning (*Step 2000)")
    axes[0].legend(loc="lower right", frameon=True)

    # Panel B: Native vs Grad-Ckpt VRAM at res=512 (B=1)
    # Show native VRAM (or OOM cap) alongside actual grad-ckpt VRAM where applicable
    native_bars = [
        7.927,   # PhysDGUNet native
        13.354,  # DGUNet-Shared native
        14.56,   # DGUNet T4 OOM (>14.56)
        14.56,   # DGUNet-Calib T4 OOM (>14.56)
        22.03,   # MoCE-IR-S L4 OOM (>22.03)
    ]
    native_oom = [False, False, True, True, True]
    ckpt_bars = [
        None,
        None,
        max(m.get("peak_vram_gb", 0) for m in p2_curves["official_dgunet"]["milestones"] if m["step"] > 0),
        max(m.get("peak_vram_gb", 0) for m in p2_curves["official_dgunet_calib"]["milestones"] if m["step"] > 0),
        max(m.get("peak_vram_gb", 0) for m in p2_curves["moce_ir_s"]["milestones"] if m["step"] > 0),
    ]

    for i, (nv, is_oom, cv) in enumerate(zip(native_bars, native_oom, ckpt_bars)):
        if not is_oom:
            axes[1].bar(i, nv, 0.48, color="#27ae60" if i == 0 else "#2980b9", edgecolor="white", label="Native 512 (No Grad-Ckpt)" if i == 0 else "")
            lbl_y = nv + 0.35 if i == 0 else nv - 2.35
            lbl_c = "#1e8449" if i == 0 else "white"
            axes[1].text(i, lbl_y, f"{nv:.2f} GB\n(Native)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=lbl_c)
        else:
            axes[1].bar(i - 0.16, nv, 0.30, color="#e74c3c", alpha=0.35, edgecolor="#c0392b", hatch="//", label="Native Mode OOM Floor" if i == 2 else "")
            oom_lbl = ">22.0 GB\nL4 OOM" if i == 4 else ">14.6 GB\nT4 OOM"
            axes[1].text(i - 0.16, nv + 0.40, oom_lbl, ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#c0392b")
            axes[1].bar(i + 0.16, cv, 0.30, color="#7f8c8d", edgecolor="white", label="With --grad-checkpoint" if i == 2 else "")
            axes[1].text(i + 0.16, cv + 0.35, f"{cv:.2f} GB\n(Ckpt)", ha="center", va="bottom", fontsize=7.4, color="#2c3e50")

    axes[1].axhline(14.56, color="#d35400", ls="--", lw=1.3, label="Tesla T4 Limit (14.56 GiB)")
    axes[1].axhline(22.03, color="#8e44ad", ls=":", lw=1.4, label="NVIDIA L4 Usable (22.03 GiB)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([SHORT_NAME[m] for m in TRAIN_MODELS])
    axes[1].set_ylim(0, 26.8)
    axes[1].set_ylabel("Peak Training VRAM at res=512, B=1 (GB) ↓")
    axes[1].set_title("res=512 Memory: Native vs. OOM Baselines")
    axes[1].legend(loc="upper left", fontsize=8.0, frameon=True)

    fig.suptitle("High-Resolution Scaling (res=256 → res=512)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(FIGURES_DIR / "fig4_zero_shot_256_to_512_and_vram.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig5_diagnostics(eval256: Dict[str, Any], p2_curves: Dict[str, Dict[str, Any]]) -> None:
    id_s = eval256["suites"]["ID_Standard"]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))

    # Panel A: Radial ring PSNR (r_in -> r_mid -> r_out)
    rings = ["r_in", "r_mid", "r_out"]
    ring_labels = ["Center\n(r_in)", "Mid-Field\n(r_mid)", "Peripheral\n(r_out)"]
    rx = np.arange(3)
    for m in EVAL_MODELS:
        vals = [id_s[m][r] for r in rings]
        lw = 2.6 if m == "dgunet_x_pro" else (1.8 if m != "Rectify_Input" else 1.6)
        ls = ":" if m == "Rectify_Input" else ("--" if m == "dgunet_x_pro_blind" else "-")
        axes[0].plot(rx, vals, marker="o", ms=5.5, lw=lw, ls=ls, color=MODEL_COLORS[m], label=DISPLAY_NAME[m])

    axes[0].set_xticks(rx)
    axes[0].set_xticklabels(ring_labels)
    axes[0].set_ylabel("Masked PSNR (dB) ↑")
    axes[0].set_title("Spatially-Varying Radial Restoration (test=591)")
    axes[0].legend(loc="lower left", fontsize=8.1, frameon=True)

    # Panel B: 4-Stage Monotonic Unrolling Trace of PhysDGUNet
    stages_x = np.arange(5)
    stage_labels = ["I_ewa\n(M0 + EWA)", "Stage 1", "Stage 2", "Stage 3", "Stage 4\n(+2DGS)"]

    p256_test = id_s["dgunet_x_pro"]
    trace_256 = [
        p256_test["I_ewa_PSNR"],
        p256_test["stage1_PSNR"],
        p256_test["stage2_PSNR"],
        p256_test["stage3_PSNR"],
        p256_test["stage4_PSNR"],
    ]
    p512_val = p2_curves["dgunet_x_pro"]["milestones"][-1]
    trace_512 = [
        p512_val["I_ewa_PSNR"],
        p512_val["stage1_PSNR"],
        p512_val["stage2_PSNR"],
        p512_val["stage3_PSNR"],
        p512_val["stage4_PSNR"],
    ]

    axes[1].plot(stages_x, trace_256, marker="o", ms=6.5, lw=2.4, color="#c0392b", label="PhysDGUNet res=256 (test=591)")
    axes[1].plot(stages_x, trace_512, marker="s", ms=6.0, lw=2.4, ls="--", color="#2980b9", label="PhysDGUNet res=512 (val Step-3000)")
    for xi, v in zip(stages_x, trace_256):
        axes[1].text(xi, v - 0.14, f"{v:.2f}", ha="center", va="top", fontsize=8.2, fontweight="bold", color="#c0392b")
    for xi, v in zip(stages_x, trace_512):
        axes[1].text(xi, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#2980b9")

    axes[1].set_xticks(stages_x)
    axes[1].set_xticklabels(stage_labels)
    axes[1].set_ylim(31.0, 34.5)
    axes[1].set_ylabel("Stage Output PSNR (dB) ↑")
    axes[1].set_title("Monotonic Physics-Coupled Unrolling Trace (4 Stages)")
    axes[1].legend(loc="lower right", frameon=True)

    fig.suptitle("Physical Diagnostics: Radial Center-to-Periphery Consistency & Unrolling Trajectory", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_radial_and_stage_trace.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    setup_mpl()
    eval256 = load_json(RESULTS_DIR / "eval_res256.json")
    phase0 = load_json(RESULTS_DIR / "phase0_probe_t4.json")
    p1_curves = {m: load_json(RESULTS_DIR / "runs_p1_256" / f"{m}_res256_curve.json") for m in TRAIN_MODELS}
    p2_curves = {m: load_json(RESULTS_DIR / "runs_p2_512" / f"{m}_res512_curve.json") for m in TRAIN_MODELS}

    generate_tables(eval256, p1_curves, p2_curves, phase0)
    plot_fig1_convergence(p1_curves)
    plot_fig2_pareto(eval256, p1_curves)
    plot_fig3_ood(eval256)
    plot_fig4_512_and_vram(p2_curves)
    plot_fig5_diagnostics(eval256, p2_curves)
    print("Generated tables and 5 figures successfully.")


if __name__ == "__main__":
    main()
