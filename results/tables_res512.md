# Complete Quantitative Benchmark at `res=512` (`test=591` ID + 8 Zero-Shot OOD Suites)

> All numbers are auto-extracted from `results/eval_res512.json` and `results/runs_p2_512/*_res512_curve.json`.
> Latency & FPS were measured on RTX 4060 Laptop GPU (`eval_res512.json`); Standard Native 512 VRAM reflects `B=1` forward+backward WITHOUT `--grad-checkpoint` (`DGUNet`, `DGUNet-Calib`, and `MoCE-IR-S` OOM natively on 15–24 GB GPUs and used `--grad-checkpoint` for L4 training).

## Table 1: Unseen Clinical Test Set (`ID_Standard`, `n=591`)

| Model | Code Key | Params (M) | Native 512 VRAM (GB) | PSNR (dB) ↑ | SSIM ↑ | Edge-MSE ↓ | LPIPS ↓ | r_in / r_mid / r_out (dB) | b_in / b_out | Lat (ms) ↓ | FPS ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Rectified Input | `Rectify_Input` | 0.00 | - | 25.2884 | 0.8462 | 36.81 | 0.1901 | 31.98 / 28.74 / 23.05 | +0.0176 / -0.0624 | - | - |
| PhysDGUNet (Ours) | `dgunet_x_pro` | 7.34 | 7.93 | 33.3152 | 0.8827 | 7.61 | **0.1317** | 38.29 / 34.31 / 32.02 | -0.0001 / -0.0007 | 260.51 | 3.84 |
| PhysDGUNet (Blind) | `dgunet_x_pro_blind` | 7.34 | 7.93 | 33.1894 | 0.8797 | 8.02 | 0.1347 | 37.96 / 34.19 / 31.90 | -0.0007 / -0.0003 | 239.64 | **4.17** |
| DGUNet-Shared (Control) | `shared_control` | 7.57 | 13.35 | 33.1953 | 0.8810 | 8.01 | 0.1613 | 38.14 / 34.26 / 31.87 | -0.0011 / -0.0004 | 478.58 | 2.09 |
| DGUNet (CVPR'22) | `official_dgunet` | 17.33 | 20.45 | 33.3682 | 0.8827 | 7.76 | 0.1593 | 38.57 / 34.42 / 32.04 | -0.0003 / +0.0001 | 1060.61 | 0.94 |
| DGUNet-Calib | `official_dgunet_calib` | 17.34 | 20.50 | **33.8199** | **0.8861** | **6.70** | 0.1550 | 38.91 / 34.98 / 32.42 | +0.0000 / +0.0012 | 1077.19 | 0.93 |
| MoCE-IR-S (CVPR'25) | `moce_ir_s` | 11.48 | 21.16 (L4 OOM) | 33.4630 | 0.8786 | 7.68 | 0.1522 | 38.18 / 34.45 / 32.19 | -0.0003 / -0.0006 | 737.60 | 1.36 |

## Table 2: Per-Defocus State (`tau`) Performance on `ID_Standard` (`n=591`)

| Model | tau=0.20 PSNR / SSIM | tau=0.45 PSNR / SSIM | tau=0.70 PSNR / SSIM | tau=0.90 PSNR / SSIM |
| :--- | :---: | :---: | :---: | :---: |
| Rectified Input | 26.74 / 0.8624 | 25.54 / 0.8505 | 24.60 / 0.8390 | 24.27 / 0.8328 |
| PhysDGUNet (Ours) | 34.08 / 0.8879 | 33.52 / 0.8852 | 33.12 / 0.8818 | 32.54 / 0.8759 |
| PhysDGUNet (Blind) | 34.00 / 0.8864 | 33.49 / 0.8842 | 32.99 / 0.8788 | 32.27 / 0.8693 |
| DGUNet-Shared (Control) | 33.32 / 0.8855 | 33.58 / 0.8854 | 33.31 / 0.8806 | 32.56 / 0.8725 |
| DGUNet (CVPR'22) | 33.40 / 0.8865 | 33.82 / 0.8875 | 33.58 / 0.8825 | 32.67 / 0.8740 |
| DGUNet-Calib | 34.45 / 0.8915 | 33.96 / 0.8879 | 33.77 / 0.8850 | 33.09 / 0.8801 |
| MoCE-IR-S (CVPR'25) | 33.48 / 0.8825 | 34.06 / 0.8836 | 33.50 / 0.8783 | 32.80 / 0.8697 |

## Table 3: Zero-Shot OOD Stress-Test Matrix (`n=100` per suite, `PSNR ↑ / SSIM ↑ / Edge-MSE ↓ / LPIPS ↓`)

| Suite | Rectified Input | PhysDGUNet (Ours) | PhysDGUNet (Blind) | DGUNet-Shared (Control) | DGUNet (CVPR'22) | DGUNet-Calib | MoCE-IR-S (CVPR'25) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| OOD-1 Extrap. Tau (`OOD_1_Extrapolated_Tau`) | 26.33 / 0.8474 / 43.11 / 0.2119 | 33.09 / 0.8727 / 9.98 / **0.1645** | 32.90 / 0.8673 / 10.71 / 0.1699 | 32.30 / 0.8692 / 11.37 / 0.1878 | 32.61 / 0.8717 / 10.74 / 0.1951 | **33.75** / 0.8772 / 7.98 / 0.1888 | 32.73 / 0.8682 / 10.76 / 0.1859 |
| OOD-2 Severe Miscalib (`OOD_2_Severe_Miscalib`) | 26.52 / 0.8246 / 44.60 / 0.2136 | 30.76 / 0.8222 / 23.97 / **0.1683** | 30.76 / 0.8227 / 24.15 / 0.1736 | 30.63 / 0.8278 / 22.82 / 0.1922 | 30.69 / 0.8310 / 22.82 / 0.1988 | **31.00** / 0.8282 / 22.41 / 0.1920 | 30.84 / 0.8290 / 22.37 / 0.1896 |
| OOD-3a Wrong H0 (Iso) (`OOD_3a_Wrong_H0_Iso2`) | 26.76 / 0.8573 / 35.66 / 0.2074 | 33.94 / 0.8794 / 7.50 / 0.1636 | 33.90 / 0.8787 / 7.59 / **0.1627** | 33.81 / 0.8798 / 7.40 / 0.1824 | 34.05 / 0.8824 / 7.10 / 0.1875 | 34.34 / 0.8812 / 6.59 / 0.1859 | **34.36** / 0.8790 / 6.86 / 0.1803 |
| OOD-3b Blind Impulse H0 (`OOD_3b_Blind_Impulse_H0`) | 26.76 / 0.8573 / 35.66 / 0.2074 | 33.90 / 0.8787 / 7.59 / **0.1627** | 33.90 / 0.8787 / 7.59 / **0.1627** | 33.81 / 0.8798 / 7.40 / 0.1824 | 34.05 / 0.8824 / 7.10 / 0.1875 | 30.72 / 0.8657 / 16.42 / 0.1728 | **34.36** / 0.8790 / 6.86 / 0.1803 |
| OOD-4 Extreme Noise (`OOD_4_Extreme_Noise`) | 26.42 / 0.7738 / 37.66 / 0.2263 | 30.54 / 0.6782 / 12.59 / 0.2650 | 30.96 / 0.7012 / 11.87 / 0.2445 | 30.84 / 0.7452 / 12.28 / 0.2306 | 29.86 / 0.7112 / 16.01 / 0.2550 | **32.07** / 0.7695 / 9.52 / 0.2230 | 31.52 / 0.7544 / 11.30 / **0.2112** |
| OOD-5 Harsh Vignette (`OOD_5_Harsh_Vignette_Tilt`) | 22.35 / 0.8384 / 99.86 / 0.2218 | 27.14 / 0.8742 / 36.89 / **0.1645** | 27.12 / 0.8721 / 36.86 / 0.1700 | 27.75 / 0.8719 / 32.14 / 0.1870 | **27.90** / 0.8755 / 30.84 / 0.1955 | 27.67 / 0.8774 / 31.02 / 0.1897 | 27.70 / 0.8723 / 31.98 / 0.1876 |
| OOD-6 Micro-Vessel (`OOD_6_MicroVessel`) | 24.25 / 0.7606 / 82.63 / 0.3155 | 28.91 / 0.8041 / 43.90 / **0.2410** | 28.78 / 0.7992 / 45.85 / 0.2472 | 28.55 / 0.7961 / 47.41 / 0.2638 | 28.76 / 0.8010 / 46.37 / 0.2633 | **29.10** / 0.8049 / 43.25 / 0.2613 | 28.71 / 0.7948 / 47.24 / 0.2661 |
| OOD-7 UltraWide FOV (`OOD_7_UltraWide_FOV`) | 25.31 / 0.8522 / 47.69 / 0.2081 | 33.04 / 0.8732 / 9.24 / **0.1591** | 32.93 / 0.8703 / 9.40 / 0.1625 | 32.44 / 0.8746 / 10.77 / 0.1820 | 32.74 / 0.8781 / 10.17 / 0.1859 | **33.14** / 0.8713 / 8.95 / 0.1847 | 32.88 / 0.8751 / 9.74 / 0.1799 |
| **8-Suite OOD Mean** | 25.59 / 0.8264 / 53.36 / 0.2265 | 31.41 / 0.8353 / 18.96 / **0.1861** | 31.41 / 0.8363 / 19.25 / 0.1866 | 31.27 / 0.8431 / 18.95 / 0.2010 | 31.33 / 0.8417 / 18.89 / 0.2086 | 31.47 / 0.8469 / 18.27 / 0.1998 | **31.64** / 0.8440 / 18.39 / 0.1976 |

## Table 4: Zero-Shot `256 -> 512` Transfer (Step-0 `val=64`), Step-3000 Validation & Native 512 VRAM

| Model | Code Key | Status | Standard Native 512 VRAM (B=1) ↓ | L4 Training Mode | Step-0 (`256->512`) PSNR / SSIM / Edge | Step-3000 Val PSNR / SSIM / Edge | L4 512 FPS ↑ |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| PhysDGUNet (Ours) | `dgunet_x_pro` | DONE (3000/3000) | 7.93 GB | Native (7.93 GB) | 33.50 / 0.9055 / 6.84 | 34.12 / 0.9099 / 5.78 | 4.81 |
| DGUNet-Shared (Control) | `shared_control` | DONE (3000/3000) | 13.35 GB | Native (13.35 GB) | 31.39 / 0.8986 / 10.29 | 34.23 / 0.9126 / 5.84 | 2.50 |
| DGUNet (CVPR'22) | `official_dgunet` | DONE (3000/3000) | 20.45 GB (T4 OOM) | Grad-Ckpt (6.11 GB; T4 Native OOM) | 32.24 / 0.9034 / 8.83 | 34.76 / 0.9143 / 5.25 | 1.23 |
| DGUNet-Calib | `official_dgunet_calib` | DONE (3000/3000) | 20.50 GB (T4 OOM) | Grad-Ckpt (6.13 GB; T4/16GB OOM) | 34.16 / 0.8990 / 6.14 | 34.93 / 0.9129 / 4.68 | 1.23 |
| MoCE-IR-S (CVPR'25) | `moce_ir_s` | DONE (3000/3000) | 21.16 GB (L4 OOM) | Grad-Ckpt (3.40 GB; L4 24GB OOM!) | 31.68 / 0.8888 / 10.19 | 34.70 / 0.9104 / 5.35 | 4.28 |

## Table 5: Physics-Unfolding Stage Trajectory (`PhysDGUNet`, `ID_Standard test=591`, `res=512`)

| Variant | Rectified Input | I_ewa Anchor | Stage 1 | Stage 2 | Stage 3 | Stage 4 (+2DGS) | Mean T_final |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PhysDGUNet (Ours) | 25.2884 | 32.1501 | 32.9160 | 33.2509 | 33.3490 | 33.3152 | 0.3590 |
| PhysDGUNet (Blind) | 25.2884 | 32.1358 | 32.8638 | 33.0951 | 33.1646 | 33.1894 | 0.3557 |
