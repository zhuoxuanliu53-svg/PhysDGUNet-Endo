# High-Resolution (`res=512`) Cross-Resolution & Training Progress (v1 Snapshot)

> Generated from `results/phase0_probe_t4.json` and `results/runs_p2_512/*_res512_curve.json`.
> **Transparency Note on VRAM (`B=1, grad_accum=4`)**: `PhysDGUNet` (`7.93 GB`) and `DGUNet-Shared` (`13.35 GB`) run **natively** without activation checkpointing at `res=512`. `DGUNet (CVPR'22)`, `DGUNet-Calib`, and `MoCE-IR-S` OOM natively on 15 GB T4 (`MoCE-IR-S` even OOMs natively at `>22.03 GiB` on 24 GB L4), so their L4 training runs enabled `--grad-checkpoint` (trading ~2.5x–3x compute time for lower VRAM).

| Model | Code Key | Status | T4 Native Probe | L4 Train VRAM (Mode) | Step-0 (`256→512` Zero-Shot) PSNR / SSIM / Edge | Latest Step | Latest Val PSNR / SSIM / Edge | tau=0.90 PSNR | L4 Speed (FPS) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PhysDGUNet (Ours) | `dgunet_x_pro` | DONE (3000/3000) | OK (7.79 GB) | 7.93 GB (Native) | 33.50 / 0.9055 / 6.84 | 3000 | 34.12 / 0.9099 / 5.78 | 33.15 | 4.81 |
| DGUNet-Shared (Control) | `shared_control` | DONE (3000/3000) | cuSOLVER err (13.35 GB L4 native) | 13.35 GB (Native) | 31.39 / 0.8986 / 10.29 | 3000 | 34.23 / 0.9126 / 5.84 | 32.68 | 2.50 |
| DGUNet (CVPR'22) | `official_dgunet` | RUNNING (2000/3000) | OOM (>14.56 GiB) | 6.11 GB (Grad-Ckpt (OOM Native)) | 32.24 / 0.9034 / 8.83 | 2000 | 33.82 / 0.9112 / 6.52 | 32.32 | Pending |
| DGUNet-Calib | `official_dgunet_calib` | DONE (3000/3000) | OOM (>14.56 GiB) | 6.13 GB (Grad-Ckpt (OOM Native)) | 34.16 / 0.8990 / 6.14 | 3000 | 34.93 / 0.9129 / 4.68 | 33.71 | 1.23 |
| MoCE-IR-S (CVPR'25) | `moce_ir_s` | DONE (3000/3000) | OOM (>14.56 GiB T4 / >22.03 GiB L4) | 3.40 GB (Grad-Ckpt (OOM Native)) | 31.68 / 0.8888 / 10.19 | 3000 | 34.70 / 0.9104 / 5.35 | 33.02 | 4.28 |
