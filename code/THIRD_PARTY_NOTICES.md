# Third-Party Notices & Dataset Attribution (`PhysDGUNet-Endo`)

## 1. Upstream Open-Source Baselines Referenced (Not Redistributed Here)
To respect third-party licensing and keep this repository clean and lightweight, full third-party baseline codebases are **not** redistributed verbatim in `PhysDGUNet-Endo`. Our benchmark driver (`code/core/train_colab_suite.py`) imports them externally via `DGUNET_REF_DIR` / `MOCE_REF_DIR` or `code/third_party/`:

1. **DGUNet (CVPR 2022)** — *Deep Generalized Unfolding Networks for Image Restoration*
   - Chong Mou, Qian Wang, Jian Zhang
   - Upstream repo: https://github.com/MC-E/Deep-Generalized-Unfolding-Networks-for-Image-Restoration
   - Used as baseline (`DGUNet (CVPR'22)` / code key `official_dgunet`, and PSF-informed control `DGUNet-Calib` / code key `official_dgunet_calib`, 7 stages, 17.33M / 17.34M params) and architectural parent for `PhysDGUNet` (code key `dgunet_x_pro`).

2. **MoCE-IR (CVPR 2025)** — *Complexity Experts are Task-Discriminative Learners for Any Image Restoration*
   - Eduard Zamfir, Zongwei Wu, Nancy Mehta, Yulun Zhang, Radu Timofte
   - Upstream repo: https://github.com/eduardzamfir/MoCE-IR
   - Used as external modern SOTA all-in-one baseline (`MoCE-IR-S (CVPR'25)` / code key `moce_ir_s`, ~11.48M params).

## 2. Clinical Dataset & Ethics Notice (Withheld)
- **HS-CMU** clinical hysteroscopy dataset (5,790 real endoscopic images; deterministic split: `4,502` train / `697` val / `591` unseen test; Ethics Approval: Beijing Chaoyang Hospital, Capital Medical University, IRB `2023-S-454`).
- **Strictly excluded** from this public repository to protect patient privacy and hospital data governance agreements.

## 3. Model Weights Notice (Temporarily Withheld)
- Pretrained checkpoints (`*.pt`) are excluded in this v1 defense handoff repository as requested by the project team.
