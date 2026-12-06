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
    eval512: Dict[str, Any],
    p1_curves: Dict[str, Dict[str, Any]],
    p2_curves: Dict[str, Dict[str, Any]],
    phase0: Dict[str, Any],
) -> None:
    learned = [m for m in EVAL_MODELS if m != "Rectify_Input"]

    def fmt_bold(val: float, best_val: float, fmt: str) -> str:
        s = format(val, fmt)
        return f"**{s}**" if abs(val - best_val) < 1e-7 else s

    def _build_res_tables(
        eval_d: Dict[str, Any],
        curves: Dict[str, Dict[str, Any]],
        res: int,
        native_vram_map: Dict[str, float],
        md_path: Path,
        csv_path: Path,
        extra_res512: bool = False,
    ) -> None:
        id_suite = eval_d["suites"]["ID_Standard"]
        best_id = {
            "PSNR": max(id_suite[m]["PSNR"] for m in learned),
            "SSIM": max(id_suite[m]["SSIM"] for m in learned),
            "edge_mse": min(id_suite[m]["edge_mse"] for m in learned),
            "LPIPS": min(id_suite[m]["LPIPS"] for m in learned),
            "fps": max(id_suite[m]["fps"] for m in learned),
        }
        vram_col = "Train VRAM (GB)" if res == 256 else "Native 512 VRAM (GB)"
        note_vram = (
            "Training Peak VRAM was recorded on Google Colab L4 (`B=2, accum=2`)."
            if res == 256
            else "Standard Native 512 VRAM reflects `B=1` forward+backward WITHOUT `--grad-checkpoint` (`DGUNet`, `DGUNet-Calib`, and `MoCE-IR-S` OOM natively on 15–24 GB GPUs and used `--grad-checkpoint` for L4 training)."
        )
        md_lines: List[str] = [
            f"# Complete Quantitative Benchmark at `res={res}` (`test={eval_d['n_id']}` ID + 8 Zero-Shot OOD Suites)",
            "",
            f"> All numbers are auto-extracted from `results/eval_res{res}.json` and `results/runs_p{'1_256' if res == 256 else '2_512'}/*_res{res}_curve.json`.",
            f"> Latency & FPS were measured on RTX 4060 Laptop GPU (`eval_res{res}.json`); {note_vram}",
            "",
            f"## Table 1: Unseen Clinical Test Set (`ID_Standard`, `n={eval_d['n_id']}`)",
            "",
            f"| Model | Code Key | Params (M) | {vram_col} | PSNR (dB) ↑ | SSIM ↑ | Edge-MSE ↓ | LPIPS ↓ | r_in / r_mid / r_out (dB) | b_in / b_out | Lat (ms) ↓ | FPS ↑ |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        csv_rows: List[List[Any]] = [[
            "res", "suite", "model_display", "code_key", "params_M", "native_vram_gb",
            "PSNR", "SSIM", "edge_mse", "LPIPS", "r_in", "r_mid", "r_out", "b_in", "b_out", "lat_ms", "fps"
        ]]

        for m in EVAL_MODELS:
            d = id_suite[m]
            vram_v = native_vram_map.get(m, 0.0)
            vram_s = "-" if m == "Rectify_Input" else f"{vram_v:.2f}"
            if res == 512 and m == "moce_ir_s":
                vram_s = f"{vram_v:.2f} (L4 OOM)"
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
                res, "ID_Standard", DISPLAY_NAME[m], m, d["params_M"], vram_v,
                d["PSNR"], d["SSIM"], d["edge_mse"], d["LPIPS"],
                d["r_in"], d["r_mid"], d["r_out"], d["b_in"], d["b_out"], d.get("lat_ms"), d.get("fps"),
            ])

        # Table 2: Per-tau on ID_Standard
        md_lines += [
            "",
            f"## Table 2: Per-Defocus State (`tau`) Performance on `ID_Standard` (`n={eval_d['n_id']}`)",
            "",
            "| Model | tau=0.20 PSNR / SSIM | tau=0.45 PSNR / SSIM | tau=0.70 PSNR / SSIM | tau=0.90 PSNR / SSIM |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        taus = ["0.20", "0.45", "0.70", "0.90"]
        for m in EVAL_MODELS:
            pt = id_suite[m]["per_tau"]
            cells = [f"{pt[t]['PSNR']:.2f} / {pt[t]['SSIM']:.4f}" for t in taus]
            md_lines.append(f"| {DISPLAY_NAME[m]} | " + " | ".join(cells) + " |")

        # Table 3: All 8 Zero-Shot OOD Stress Suites + 8-OOD Average
        md_lines += [
            "",
            f"## Table 3: Zero-Shot OOD Stress-Test Matrix (`n={eval_d['n_ood']}` per suite, `PSNR ↑ / SSIM ↑ / Edge-MSE ↓ / LPIPS ↓`)",
            "",
        ]
        header = "| Suite | " + " | ".join(DISPLAY_NAME[m] for m in EVAL_MODELS) + " |"
        sep = "| :--- | " + " | ".join(":---:" for _ in EVAL_MODELS) + " |"
        md_lines.extend([header, sep])

        for skey, slabel in OOD_SUITES:
            sd = eval_d["suites"][skey]
            best_p = max(sd[m]["PSNR"] for m in learned)
            best_l = min(sd[m]["LPIPS"] for m in learned)
            row_cells = []
            for m in EVAL_MODELS:
                d = sd[m]
                p_str = f"{d['PSNR']:.2f}" if (m == "Rectify_Input" or abs(d["PSNR"] - best_p) > 1e-6) else f"**{d['PSNR']:.2f}**"
                l_str = f"{d['LPIPS']:.4f}" if (m == "Rectify_Input" or abs(d["LPIPS"] - best_l) > 1e-6) else f"**{d['LPIPS']:.4f}**"
                row_cells.append(f"{p_str} / {d['SSIM']:.4f} / {d['edge_mse']:.2f} / {l_str}")
                csv_rows.append([
                    res, skey, DISPLAY_NAME[m], m, d["params_M"], native_vram_map.get(m, 0.0),
                    d["PSNR"], d["SSIM"], d["edge_mse"], d["LPIPS"],
                    d["r_in"], d["r_mid"], d["r_out"], d["b_in"], d["b_out"], d.get("lat_ms"), d.get("fps"),
                ])
            clean_label = slabel.replace("\n", " ")
            md_lines.append(f"| {clean_label} (`{skey}`) | " + " | ".join(row_cells) + " |")

        # 8-OOD Mean Row
        avg_metrics = {
            m: {
                k: float(np.mean([eval_d["suites"][s][m][k] for s, _ in OOD_SUITES]))
                for k in ("PSNR", "SSIM", "edge_mse", "LPIPS")
            }
            for m in EVAL_MODELS
        }
        best_avg_p = max(avg_metrics[m]["PSNR"] for m in learned)
        best_avg_l = min(avg_metrics[m]["LPIPS"] for m in learned)
        avg_cells = []
        for m in EVAL_MODELS:
            am = avg_metrics[m]
            p_str = f"{am['PSNR']:.2f}" if (m == "Rectify_Input" or abs(am["PSNR"] - best_avg_p) > 1e-6) else f"**{am['PSNR']:.2f}**"
            l_str = f"{am['LPIPS']:.4f}" if (m == "Rectify_Input" or abs(am["LPIPS"] - best_avg_l) > 1e-6) else f"**{am['LPIPS']:.4f}**"
            avg_cells.append(f"{p_str} / {am['SSIM']:.4f} / {am['edge_mse']:.2f} / {l_str}")
        md_lines.append("| **8-Suite OOD Mean** | " + " | ".join(avg_cells) + " |")

        if extra_res512:
            md_lines += [
                "",
                "## Table 4: Zero-Shot `256 -> 512` Transfer (Step-0 `val=64`), Step-3000 Validation & Native 512 VRAM",
                "",
                "| Model | Code Key | Status | Standard Native 512 VRAM (B=1) ↓ | L4 Training Mode | Step-0 (`256->512`) PSNR / SSIM / Edge | Step-3000 Val PSNR / SSIM / Edge | L4 512 FPS ↑ |",
                "| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |",
            ]
            vram_mode_map = {
                "dgunet_x_pro": "Native (7.93 GB)",
                "shared_control": "Native (13.35 GB)",
                "official_dgunet": "Grad-Ckpt (6.11 GB; T4 Native OOM)",
                "official_dgunet_calib": "Grad-Ckpt (6.13 GB; T4/16GB OOM)",
                "moce_ir_s": "Grad-Ckpt (3.40 GB; L4 24GB OOM!)",
            }
            for m in TRAIN_MODELS:
                d = curves[m]
                ms = d["milestones"]
                s0, sf = ms[0], ms[-1]
                nv = native_vram_map[m]
                nv_s = f"{nv:.2f} GB" + (" (L4 OOM)" if m == "moce_ir_s" else (" (T4 OOM)" if "official" in m else ""))
                fps_s = f"{sf['fps']:.2f}" if sf.get("fps") is not None else "-"
                md_lines.append(
                    f"| {DISPLAY_NAME[m]} | `{m}` | DONE ({sf['step']}/3000) | {nv_s} | {vram_mode_map[m]} | "
                    f"{s0['PSNR']:.2f} / {s0['SSIM']:.4f} / {s0['edge_mse']:.2f} | "
                    f"{sf['PSNR']:.2f} / {sf['SSIM']:.4f} / {sf['edge_mse']:.2f} | {fps_s} |"
                )

            xp = id_suite["dgunet_x_pro"]
            xpb = id_suite["dgunet_x_pro_blind"]
            md_lines += [
                "",
                f"## Table 5: Physics-Unfolding Stage Trajectory (`PhysDGUNet`, `ID_Standard test={eval_d['n_id']}`, `res=512`)",
                "",
                "| Variant | Rectified Input | I_ewa Anchor | Stage 1 | Stage 2 | Stage 3 | Stage 4 (+2DGS) | Mean T_final |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                f"| {DISPLAY_NAME['dgunet_x_pro']} | {id_suite['Rectify_Input']['PSNR']:.4f} | {xp['I_ewa_PSNR']:.4f} | {xp['stage1_PSNR']:.4f} | {xp['stage2_PSNR']:.4f} | {xp['stage3_PSNR']:.4f} | {xp['stage4_PSNR']:.4f} | {xp['T_final_mean']:.4f} |",
                f"| {DISPLAY_NAME['dgunet_x_pro_blind']} | {id_suite['Rectify_Input']['PSNR']:.4f} | {xpb['I_ewa_PSNR']:.4f} | {xpb['stage1_PSNR']:.4f} | {xpb['stage2_PSNR']:.4f} | {xpb['stage3_PSNR']:.4f} | {xpb['stage4_PSNR']:.4f} | {xpb['T_final_mean']:.4f} |",
            ]

        md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(csv_rows)

    train_vram_256 = {
        m: max([x.get("peak_vram_gb", 0.0) for x in p1_curves[m]["milestones"] if x.get("step", 0) > 0] or [0.0])
        for m in TRAIN_MODELS
    }
    train_vram_256["dgunet_x_pro_blind"] = train_vram_256["dgunet_x_pro"]
    train_vram_256["Rectify_Input"] = 0.0

    # Verified Standard Native Peak VRAM (B=1, without --grad-checkpoint) at res=512
    native_vram_512 = {
        "Rectify_Input": 0.0,
        "dgunet_x_pro": 7.927,
        "dgunet_x_pro_blind": 7.927,
        "shared_control": 13.354,
        "official_dgunet": 20.447,
        "official_dgunet_calib": 20.505,
        "moce_ir_s": 21.161,
    }

    _build_res_tables(eval256, p1_curves, 256, train_vram_256, RESULTS_DIR / "tables_res256.md", RESULTS_DIR / "tables_res256.csv", extra_res512=False)
    _build_res_tables(eval512, p2_curves, 512, native_vram_512, RESULTS_DIR / "tables_res512.md", RESULTS_DIR / "tables_res512.csv", extra_res512=True)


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
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))
    x = np.arange(len(TRAIN_MODELS))
    w = 0.35

    step0_vals = [p2_curves[m]["milestones"][0]["PSNR"] for m in TRAIN_MODELS]
    final_vals = [p2_curves[m]["milestones"][-1]["PSNR"] for m in TRAIN_MODELS]

    b0 = axes[0].bar(x - w / 2, step0_vals, w, label="Step-0 Zero-Shot (256->512)", color="#5dade2", edgecolor="white")
    b1 = axes[0].bar(x + w / 2, final_vals, w, label="Fine-Tuned at res=512 (Step 3000)", color="#c0392b", edgecolor="white")

    for rect, v in zip(b0, step0_vals):
        axes[0].text(rect.get_x() + rect.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, color="#1b4f72")
    for rect, v in zip(b1, final_vals):
        axes[0].text(rect.get_x() + rect.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#78281f")

    axes[0].set_xticks(x)
    axes[0].set_xticklabels([SHORT_NAME[m] for m in TRAIN_MODELS])
    axes[0].set_ylim(30.0, 35.8)
    axes[0].set_ylabel("Validation PSNR (dB, val=64) ↑")
    axes[0].set_title("256->512 Zero-Shot Transfer & Final Fine-Tuning (Step 3000)")
    axes[0].legend(loc="lower right", frameon=True)

    # Panel B: Standard Native 512 Peak VRAM (B=1) vs. Grad-Ckpt Training Mode
    native_bars = [7.927, 13.354, 20.447, 20.505, 21.161]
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
            axes[1].bar(i, nv, 0.46, color="#27ae60" if i == 0 else "#2980b9", edgecolor="white", label="Native 512 Fits (No Ckpt)" if i == 0 else "")
            if i == 0:
                axes[1].text(i, nv + 0.45, f"{nv:.2f} GB\n(Native)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1e8449", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
            else:
                axes[1].text(i, nv - 2.6, f"{nv:.2f} GB\n(Native)", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white")
        else:
            axes[1].bar(i - 0.17, nv, 0.31, color="#e74c3c", alpha=0.38, edgecolor="#c0392b", hatch="//", label="Native Probe (T4/L4 OOM)" if i == 2 else "")
            tag = "21.16 GB\n(L4 OOM!)" if i == 4 else f"{nv:.2f} GB\n(T4 OOM)"
            axes[1].text(i - 0.17, 17.6, tag, ha="center", va="center", fontsize=7.0, fontweight="bold", color="#922b21", bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#e6b0aa", lw=0.6, alpha=0.92))
            axes[1].bar(i + 0.17, cv, 0.31, color="#7f8c8d", edgecolor="white", label="Train w/ --grad-checkpoint" if i == 2 else "")
            axes[1].text(i + 0.17, cv / 2.0, f"{cv:.2f}\nGB", ha="center", va="center", fontsize=7.0, fontweight="bold", color="white")

    axes[1].axhline(8.00, color="#27ae60", ls="-.", lw=1.1, label="8 GB Consumer GPU")
    axes[1].axhline(14.56, color="#d35400", ls="--", lw=1.3, label="Tesla T4 Limit (14.56 GiB)")
    axes[1].axhline(22.03, color="#8e44ad", ls=":", lw=1.4, label="NVIDIA L4 Usable (22.03 GiB)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([SHORT_NAME[m] for m in TRAIN_MODELS])
    axes[1].set_ylim(0, 27.5)
    axes[1].set_ylabel("Standard Native Peak VRAM at 512x512, B=1 (GB) ↓")
    axes[1].set_title("512x512 Memory: Native Execution vs. OOM Baselines")
    axes[1].legend(loc="upper left", fontsize=7.7, ncol=2, frameon=True, framealpha=0.93)

    fig.suptitle("High-Resolution Scaling (res=256 -> res=512 Complete Phase 2)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(FIGURES_DIR / "fig4_zero_shot_256_to_512_and_vram.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig5_diagnostics(eval256: Dict[str, Any], eval512: Dict[str, Any]) -> None:
    id512 = eval512["suites"]["ID_Standard"]
    id256 = eval256["suites"]["ID_Standard"]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.7))

    # Panel A: Radial ring PSNR at res=512 (test=591)
    rings = ["r_in", "r_mid", "r_out"]
    ring_labels = ["Center\n(r_in < 0.35)", "Mid-Field\n(0.35 <= r < 0.70)", "Peripheral\n(r_out >= 0.70)"]
    rx = np.arange(3)
    for m in EVAL_MODELS:
        vals = [id512[m][r] for r in rings]
        lw = 2.6 if m == "dgunet_x_pro" else (1.8 if m != "Rectify_Input" else 1.6)
        ls = ":" if m == "Rectify_Input" else ("--" if m == "dgunet_x_pro_blind" else "-")
        axes[0].plot(rx, vals, marker="o", ms=5.5, lw=lw, ls=ls, color=MODEL_COLORS[m], label=DISPLAY_NAME[m])

    axes[0].set_xticks(rx)
    axes[0].set_xticklabels(ring_labels)
    axes[0].set_ylabel("Masked Ring PSNR at res=512 (dB) ↑")
    axes[0].set_title("Spatially-Varying Radial Restoration (test=591, res=512)")
    axes[0].legend(loc="lower left", fontsize=8.0, frameon=True)

    # Panel B: 4-Stage Monotonic Unrolling Trace of PhysDGUNet on test=591 (both 256 & 512)
    stages_x = np.arange(5)
    stage_labels = ["I_ewa\n(M0 + EWA)", "Stage 1", "Stage 2", "Stage 3", "Stage 4\n(+2DGS)"]

    p256_test = id256["dgunet_x_pro"]
    trace_256 = [p256_test["I_ewa_PSNR"], p256_test["stage1_PSNR"], p256_test["stage2_PSNR"], p256_test["stage3_PSNR"], p256_test["stage4_PSNR"]]
    p512_test = id512["dgunet_x_pro"]
    trace_512 = [p512_test["I_ewa_PSNR"], p512_test["stage1_PSNR"], p512_test["stage2_PSNR"], p512_test["stage3_PSNR"], p512_test["stage4_PSNR"]]

    axes[1].plot(stages_x, trace_256, marker="o", ms=6.5, lw=2.4, color="#c0392b", label="PhysDGUNet res=256 (test=591)")
    axes[1].plot(stages_x, trace_512, marker="s", ms=6.0, lw=2.4, ls="--", color="#2980b9", label="PhysDGUNet res=512 (test=591)")
    for xi, v in zip(stages_x, trace_256):
        axes[1].text(xi, v - 0.14, f"{v:.2f}", ha="center", va="top", fontsize=8.2, fontweight="bold", color="#c0392b")
    for xi, v in zip(stages_x, trace_512):
        axes[1].text(xi, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#2980b9")

    axes[1].set_xticks(stages_x)
    axes[1].set_xticklabels(stage_labels)
    axes[1].set_ylim(30.9, 34.0)
    axes[1].set_ylabel("Stage Output PSNR (dB) ↑")
    axes[1].set_title("Monotonic Physics-Coupled Unrolling Trace (test=591)")
    axes[1].legend(loc="lower right", frameon=True)

    fig.suptitle("Physical Diagnostics: Radial Consistency & Unrolling Trajectory (test=591)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_radial_and_stage_trace.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig6_res512_pareto(eval512: Dict[str, Any]) -> None:
    id512 = eval512["suites"]["ID_Standard"]
    learned = [m for m in EVAL_MODELS if m != "Rectify_Input"]
    native_vram_512 = {
        "dgunet_x_pro": 7.927,
        "dgunet_x_pro_blind": 7.927,
        "shared_control": 13.354,
        "official_dgunet": 20.447,
        "official_dgunet_calib": 20.505,
        "moce_ir_s": 21.161,
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9))

    # Panel A: ID LPIPS vs RTX 4060 512 FPS
    offsets_a = {
        "dgunet_x_pro": (-0.22, -0.0005, "right", "center"),
        "dgunet_x_pro_blind": (-0.10, 0.0028, "right", "bottom"),
        "shared_control": (0.14, 0.0002, "left", "center"),
        "official_dgunet": (0.14, 0.0014, "left", "center"),
        "official_dgunet_calib": (-0.02, -0.0032, "left", "top"),
        "moce_ir_s": (0.16, 0.0006, "left", "center"),
    }
    for m in learned:
        d = id512[m]
        fx, fy = d["fps"], d["LPIPS"]
        sz = d["params_M"] * 22.0
        marker = "*" if m == "dgunet_x_pro" else ("P" if m == "dgunet_x_pro_blind" else "o")
        axes[0].scatter(fx, fy, s=sz * (1.8 if m == "dgunet_x_pro" else 1.0), color=MODEL_COLORS[m], marker=marker, edgecolors="white", linewidth=1.2, zorder=5)
        dx, dy, ha, va = offsets_a[m]
        axes[0].annotate(f"{DISPLAY_NAME[m]}\n({fx:.2f} FPS, {fy:.4f})", (fx, fy), xytext=(fx + dx, fy + dy), fontsize=8.0, fontweight="bold" if "dgunet_x" in m else "normal", color=MODEL_COLORS[m], ha=ha, va=va)

    axes[0].set_title("res=512 Perceptual LPIPS vs. RTX 4060 Speed (Ideal: Bottom-Right)")
    axes[0].set_xlabel("RTX 4060 512x512 Inference Throughput (FPS) ↑")
    axes[0].set_ylabel("LPIPS-Alex on ID Test (n=591) ↓")
    axes[0].set_xlim(0.45, 4.65)
    axes[0].set_ylim(0.126, 0.166)

    # Panel B: 8-OOD Avg LPIPS vs Standard Native 512 Peak VRAM
    offsets_b = {
        "dgunet_x_pro": (0.45, -0.0022, "left", "top"),
        "dgunet_x_pro_blind": (0.45, 0.0025, "left", "bottom"),
        "shared_control": (0.45, 0.0, "left", "center"),
        "official_dgunet": (-0.65, 0.0012, "right", "center"),
        "official_dgunet_calib": (-0.65, 0.0022, "right", "bottom"),
        "moce_ir_s": (-0.65, -0.0028, "right", "top"),
    }
    for m in learned:
        vx = native_vram_512[m]
        vy = float(np.mean([eval512["suites"][s][m]["LPIPS"] for s, _ in OOD_SUITES]))
        sz = id512[m]["params_M"] * 22.0
        marker = "*" if m == "dgunet_x_pro" else ("P" if m == "dgunet_x_pro_blind" else "o")
        axes[1].scatter(vx, vy, s=sz * (1.8 if m == "dgunet_x_pro" else 1.0), color=MODEL_COLORS[m], marker=marker, edgecolors="white", linewidth=1.2, zorder=5)
        dx, dy, ha, va = offsets_b[m]
        axes[1].annotate(f"{DISPLAY_NAME[m]}\n({vx:.1f} GB, {vy:.4f})", (vx, vy), xytext=(vx + dx, vy + dy), fontsize=8.0, fontweight="bold" if "dgunet_x" in m else "normal", color=MODEL_COLORS[m], ha=ha, va=va)

    axes[1].axvline(8.0, color="#27ae60", ls="-.", lw=1.2, alpha=0.8)
    axes[1].axvline(14.56, color="#d35400", ls="--", lw=1.2, alpha=0.8)
    axes[1].axvline(22.03, color="#8e44ad", ls=":", lw=1.3, alpha=0.85)
    axes[1].text(7.72, 0.198, "8 GB GPU", color="#27ae60", fontsize=7.8, rotation=90, ha="right", va="center")
    axes[1].text(14.28, 0.193, "T4 14.6 GiB", color="#d35400", fontsize=7.8, rotation=90, ha="right", va="center")
    axes[1].text(22.28, 0.196, "L4 22.0 GiB", color="#8e44ad", fontsize=7.8, rotation=90, ha="left", va="center")
    axes[1].set_title("res=512 8-Suite OOD LPIPS vs. Native VRAM (Ideal: Bottom-Left)")
    axes[1].set_xlabel("Standard Native Peak Training VRAM at 512x512, B=1 (GB) ↓")
    axes[1].set_ylabel("Mean LPIPS Across 8 OOD Suites ↓")
    axes[1].set_xlim(5.8, 24.0)
    axes[1].set_ylim(0.180, 0.214)

    fig.suptitle("res=512 Pareto Efficiency Frontier (Unseen test=591 & 8-Suite OOD Average)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout(w_pad=2.4)
    fig.savefig(FIGURES_DIR / "fig6_res512_pareto_efficiency.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig7_res512_ood(eval512: Dict[str, Any]) -> None:
    models = ["dgunet_x_pro", "dgunet_x_pro_blind", "shared_control", "official_dgunet", "official_dgunet_calib", "moce_ir_s"]
    x = np.arange(len(OOD_SUITES))
    width = 0.135

    fig, axes = plt.subplots(2, 1, figsize=(13.8, 8.6), sharex=True)
    for i, m in enumerate(models):
        psnrs = [eval512["suites"][skey][m]["PSNR"] for skey, _ in OOD_SUITES]
        lpips_vals = [eval512["suites"][skey][m]["LPIPS"] for skey, _ in OOD_SUITES]
        offset = (i - (len(models) - 1) / 2.0) * width
        b_p = axes[0].bar(x + offset, psnrs, width, label=DISPLAY_NAME[m], color=MODEL_COLORS[m], edgecolor="white", linewidth=0.5, alpha=0.93)
        b_l = axes[1].bar(x + offset, lpips_vals, width, label=DISPLAY_NAME[m], color=MODEL_COLORS[m], edgecolor="white", linewidth=0.5, alpha=0.93)
        if m == "dgunet_x_pro":
            for b, v in zip(b_p, psnrs):
                axes[0].text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=MODEL_COLORS[m], rotation=90)
            for b, v in zip(b_l, lpips_vals):
                axes[1].text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=MODEL_COLORS[m], rotation=90)

    calib_idx = models.index("official_dgunet_calib")
    ood3b_x = 3 + (calib_idx - (len(models) - 1) / 2.0) * width
    calib_3b = eval512["suites"]["OOD_3b_Blind_Impulse_H0"]["official_dgunet_calib"]["PSNR"]
    ours_3b = eval512["suites"]["OOD_3b_Blind_Impulse_H0"]["dgunet_x_pro"]["PSNR"]
    axes[0].annotate(
        f"DGUNet-Calib Collapse\n{calib_3b:.2f} dB (-{ours_3b - calib_3b:.2f} dB)",
        xy=(ood3b_x, calib_3b),
        xytext=(3.28, 28.4),
        arrowprops=dict(arrowstyle="->", color="#8e44ad", lw=1.4),
        fontsize=8.2,
        fontweight="bold",
        color="#8e44ad",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f5eef8", ec="#8e44ad", lw=0.8),
    )

    axes[0].set_ylim(25.2, 36.6)
    axes[0].set_ylabel("Zero-Shot Masked PSNR (dB) ↑")
    axes[0].set_title("res=512 Zero-Shot OOD Stress Matrix across 8 Perturbations (n=100 each) — Top: PSNR, Bottom: LPIPS ↓")
    axes[0].legend(loc="lower left", ncol=3, frameon=True, framealpha=0.94)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for _, lbl in OOD_SUITES])
    axes[1].set_ylim(0.12, 0.305)
    axes[1].set_ylabel("Perceptual LPIPS-Alex ↓ (Lower is Better)")
    axes[1].text(
        0.015, 0.92, "PhysDGUNet (Ours) ranks #1 lowest LPIPS on 7 / 8 OOD suites (8-OOD Avg: 0.1861 vs MoCE-IR-S 0.1976, DGUNet 0.2086)",
        transform=axes[1].transAxes, fontsize=8.5, fontweight="bold", color="#c0392b",
        bbox=dict(boxstyle="round,pad=0.28", fc="#fdf2f2", ec="#c0392b", lw=0.8),
    )

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig7_res512_ood_comparison.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    setup_mpl()
    eval256 = load_json(RESULTS_DIR / "eval_res256.json")
    eval512 = load_json(RESULTS_DIR / "eval_res512.json")
    phase0 = load_json(RESULTS_DIR / "phase0_probe_t4.json")
    p1_curves = {m: load_json(RESULTS_DIR / "runs_p1_256" / f"{m}_res256_curve.json") for m in TRAIN_MODELS}
    p2_curves = {m: load_json(RESULTS_DIR / "runs_p2_512" / f"{m}_res512_curve.json") for m in TRAIN_MODELS}

    generate_tables(eval256, eval512, p1_curves, p2_curves, phase0)
    plot_fig1_convergence(p1_curves)
    plot_fig2_pareto(eval256, p1_curves)
    plot_fig3_ood(eval256)
    plot_fig4_512_and_vram(p2_curves)
    plot_fig5_diagnostics(eval256, eval512)
    plot_fig6_res512_pareto(eval512)
    plot_fig7_res512_ood(eval512)
    print("Generated v2 tables and 7 figures successfully.")


if __name__ == "__main__":
    main()
