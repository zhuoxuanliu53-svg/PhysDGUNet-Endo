# PhysDGUNet-Endo — 广角变焦液态透镜内窥镜物理耦合深度展开复原系统（答辩完整交付版 v2）

> **致同组答辩同学（Quick Start）**：本仓库已整理好答辩 PPT、大创结题报告及论文投稿所需的全部**方法原理、实验协议、双分辨率（`256×256` & `512×512`）完整定量结果（CSV/MD/JSON）、7 张 300-DPI 高清实验统计图、核心源码及答辩 Q&A 速查**。所有 `512` 训练与盲测已全部收官，直接按下方导航表取用即可。  
> **导师对接与论文公开审阅仓**：[`zhuoxuanliu53-svg/PhysDGUNet-Advisor-Brief`](https://github.com/zhuoxuanliu53-svg/PhysDGUNet-Advisor-Brief)（含 IRB `2023-S-454` 脱敏公开版中/英文论文 PDF、5–10 分钟汇报提纲与待拍板清单）。

---

## 一、交付版本状态（v2 完整收官）

| 交付阶段 | 状态 | 包含内容 |
| :--- | :---: | :--- |
| **v1 (`res=256` 主实验)** | **已完成** | `5/5` 模型 `6,000` 步完整收敛、`test=591` 临床测试集 + 8 项 Zero-Shot OOD（`n=100`/项）+ RTX 4060 FPS + LPIPS-Alex（[tables_res256.md](results/tables_res256.md)） |
| **v2 (`res=512` 完整收官)** | **已完成** | `5/5` 模型全部跑满 `3,000` 步、`eval_res512.json` 全量 `test=591` + 8 项 OOD + RTX 4060 实测 FPS + LPIPS-Alex（[tables_res512.md](results/tables_res512.md)）、新增 `fig6` & `fig7` 共 **7 张 300-DPI 矢量统计图**（`figures/`）、以及全部脱敏源码与答辩文档更新 |

> [!NOTE]
> **隐私、伦理与权重说明**：本公开仓库**严格不含**任何模型权重文件（`*.pt`）、任何原始或配准临床宫腔镜影像（`HS-CMU` 数据集涉及首都医科大学附属北京朝阳医院伦理审批 `2023-S-454`，含视觉对比拼图在内均仅保留于本地交付目录），亦无任何个人主机路径与密钥。

---

## 二、PPT 与结题报告编写导航

| 你的 PPT / 报告章节 | 建议直接打开的文件 | 推荐配图 |
| :--- | :--- | :--- |
| **1. 研究背景与痛点（鱼眼+变焦像差耦合）** | [方法与架构详解](docs/METHOD_AND_ARCHITECTURE.md#一问题建模广角鱼眼与液态透镜动态像差的耦合退化) | [径向环带与4阶段展开图](figures/fig5_radial_and_stage_trace.png) |
| **2. 核心技术创新与网络框图** | [方法与架构详解](docs/METHOD_AND_ARCHITECTURE.md#二physdgunet-总体架构与核心组件与-cvpr22-dgunet-1-对-1-对照) | [径向环带与4阶段展开图](figures/fig5_radial_and_stage_trace.png) |
| **3. 实验设置、数据集与公平性控制** | [实验协议说明](docs/EXPERIMENT_PROTOCOL.md) | — |
| **4. `res=256` 主实验（全面胜出两大 SOTA）** | [res=256 完整汇总表](results/tables_res256.md) | [收敛曲线](figures/fig1_res256_convergence.png) · [256 Pareto 前沿](figures/fig2_res256_pareto_efficiency.png) |
| **5. `res=512` 高分全量对比（LPIPS 断层第 1 + 显存）** | [res=512 完整汇总表](results/tables_res512.md) | [256→512 与原生显存](figures/fig4_zero_shot_256_to_512_and_vram.png) · [512 Pareto 前沿](figures/fig6_res512_pareto_efficiency.png) |
| **6. 双分辨率 8 项 OOD 鲁棒性（含 `DGUNet-Calib` 塌缩）** | [256 OOD 矩阵](results/tables_res256.md#table-3-zero-shot-ood-stress-test-matrix-n100-per-suite-psnr--ssim--edge-mse--lpips) · [512 OOD 矩阵](results/tables_res512.md#table-3-zero-shot-ood-stress-test-matrix-n100-per-suite-psnr--ssim--edge-mse--lpips) | [256 OOD](figures/fig3_res256_ood_comparison.png) · [512 OOD (PSNR+LPIPS)](figures/fig7_res512_ood_comparison.png) |
| **7. 学术创新定位与参考文献引用** | [文献谱系与创新边界](docs/PRIOR_ART_AND_LINEAGE.md) · [第三方致谢](code/THIRD_PARTY_NOTICES.md) | — |
| **8. 答辩评委尖锐提问预案** | [答辩 Q&A 速查手册](docs/DEFENSE_QA_CHEATSHEET.md) | — |

---

## 三、核心实验结论一览（`256` & `512` 双分辨率 `test=591` + 8 OOD）

### 3.1 `res=256` 临床未见测试集（`ID_Standard, n=591`）

| 模型（学术命名） | 代码 Key | 参数量 | 训练峰值显存 | PSNR (dB) ↑ | SSIM ↑ | Edge-MSE ↓ | LPIPS ↓ | RTX 4060 FPS ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Rectified Input（几何校正输入） | `Rectify_Input` | — | — | 24.9656 | 0.7796 | 40.08 | 0.1784 | — |
| **PhysDGUNet (Ours)** | `dgunet_x_pro` | **7.34M** | **4.11 GB** | 32.6675 | **0.8223** | **9.56** | **0.1548** | **17.42 FPS** |
| **PhysDGUNet (Blind, 无 PSF 先验)** | `dgunet_x_pro_blind` | **7.34M** | **4.11 GB** | 32.6271 | 0.8212 | 9.72 | 0.1557 | 13.81 FPS |
| DGUNet-Shared (同参对照) | `shared_control` | 7.57M | 6.85 GB | 32.2780 | 0.8195 | 10.59 | 0.1709 | 9.40 FPS |
| DGUNet (CVPR'22) | `official_dgunet` | 17.33M | 10.30 GB | 32.4628 | 0.8222 | 10.28 | 0.1724 | 3.83 FPS |
| DGUNet-Calib (强喂先验对照) | `official_dgunet_calib` | 17.34M | 10.32 GB | **32.7244** | 0.8209 | 9.69 | 0.1678 | 3.22 FPS |
| MoCE-IR-S (CVPR'25) | `moce_ir_s` | 11.48M | 11.34 GB | 32.5291 | 0.8191 | 10.13 | 0.1601 | 6.02 FPS |

### 3.2 `res=512` 临床未见测试集与 OOD 总览（`ID_Standard n=591` + 8 OOD `n=100`/项）

| 模型（学术命名） | 代码 Key | 原生 512 显存 (`B=1`) ↓ | L4 实训模式 | `test=591` PSNR ↑ | `test=591` SSIM ↑ | `test=591` Edge-MSE ↓ | `test=591` **LPIPS** ↓ | RTX 4060 **FPS** ↑ | 8-OOD Avg **LPIPS** ↓ | `OOD-3b` Blind H0 PSNR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Rectified Input | `Rectify_Input` | — | — | 25.2884 | 0.8462 | 36.81 | 0.1901 | — | 0.2265 | 26.76 |
| **PhysDGUNet (Ours)** | `dgunet_x_pro` | **7.93 GB** | **Native** | 33.3152 | 0.8827 | 7.61 | **0.1317** | 3.84 | **0.1861** | 33.90 |
| **PhysDGUNet (Blind)** | `dgunet_x_pro_blind` | **7.93 GB** | Eval-wrapper | 33.1894 | 0.8797 | 8.02 | 0.1347 | **4.17** | 0.1866 | 33.90 |
| DGUNet-Shared (Control) | `shared_control` | 13.35 GB | Native | 33.1953 | 0.8810 | 8.01 | 0.1613 | 2.09 | 0.2010 | 33.81 |
| DGUNet (CVPR'22) | `official_dgunet` | 20.45 GB (T4 OOM) | Grad-Ckpt (6.11 GB) | 33.3682 | 0.8827 | 7.76 | 0.1593 | 0.94 | 0.2086 | 34.05 |
| DGUNet-Calib | `official_dgunet_calib` | 20.51 GB (16G OOM) | Grad-Ckpt (6.13 GB) | **33.8199** | **0.8861** | **6.70** | 0.1550 | 0.93 | 0.1998 | **30.72 (-3.18 dB!)** |
| MoCE-IR-S (CVPR'25) | `moce_ir_s` | 21.16 GB (**L4 OOM!**) | Grad-Ckpt (3.40 GB) | 33.4630 | 0.8786 | 7.68 | 0.1522 | 1.36 | 0.1976 | **34.36** |

> **双分辨率关键结论**：
> - **感知清晰度（`LPIPS-Alex`）全分辨率断层领先**：在 `512` `test=591` 上，`PhysDGUNet (Ours)` 取得 **`0.1317`** 的最低 LPIPS（比 `MoCE-IR-S` `0.1522` 低 **13.5%**，比 `DGUNet (CVPR'22)` `0.1593` 低 **17.3%**），且在 `512` 全部 **9 个评测集中的 8 个**（`ID_Standard` + 7 项 OOD）排名 LPIPS 第 1（8-OOD 均值 **`0.1861`**）。
> - **原生 512 显存与端侧速度 Pareto 最优**：仅 `7.34M` 参数、`7.93 GB` 原生 `512` 显存（可直接上消费级 8 GB / T4 15 GB）；而 `MoCE-IR-S`（`21.16 GB` → 实训爆破 24 GB L4）与 `DGUNet`（`20.45 GB`）原生全部 OOM。RTX 4060 实测 `PhysDGUNet` 在 `256` 达 **`17.42 FPS`**（vs `DGUNet` `3.83 FPS`、`MoCE-IR-S` `6.02 FPS`），在 `512` 达 **`3.84 FPS`**（`Blind` 模式 `4.17 FPS`，vs `DGUNet` `0.94 FPS` 提速 **4.1×**）。
> - **`256→512` 零样本迁移领先全场 + 盲先验零塌缩**：热启动至 `512` Step-0 即达 **`33.50 dB`**（领先 `DGUNet-Shared` `+2.11 dB`、`MoCE-IR-S` `+1.83 dB`、`DGUNet (CVPR'22)` `+1.26 dB`）；在 `OOD-3b` 缺失 $H_0$ 先验下，强拼接黑盒 `DGUNet-Calib` 在 `256` 和 `512` 分别崩盘 **`-3.32 dB`（30.23）** 和 **`-3.18 dB`（30.72）**，而 `PhysDGUNet` 稳居 **`33.55 dB`** / **`33.90 dB`**。

---

## 四、可视化图表预览（7 张 300-DPI 统计图）

| Phase 1 (`res=256`) 训练收敛动态 | `res=256` (`test=591`) Pareto 效率前沿 |
| :---: | :---: |
| ![Phase 1 Convergence](figures/fig1_res256_convergence.png) | ![Pareto Frontier 256](figures/fig2_res256_pareto_efficiency.png) |

| `res=256` 8 项 Zero-Shot OOD 对比 | `256→512` 泛化与原生显存瓶颈（Phase 2 完结） |
| :---: | :---: |
| ![OOD Stress Tests 256](figures/fig3_res256_ood_comparison.png) | ![512 Scaling & VRAM](figures/fig4_zero_shot_256_to_512_and_vram.png) |

| `res=512` (`test=591`) Pareto 前沿 | `res=512` 径向环带与 4 阶段展开轨迹 |
| :---: | :---: |
| ![Pareto Frontier 512](figures/fig6_res512_pareto_efficiency.png) | ![Radial & Stage Trace](figures/fig5_radial_and_stage_trace.png) |

![OOD Stress Tests 512 (PSNR & LPIPS)](figures/fig7_res512_ood_comparison.png)

---

## 五、仓库结构说明

```text
PhysDGUNet-Endo/
├── README.md                              # 总览、双分辨率结果汇总与答辩编写导航
├── docs/
│   ├── METHOD_AND_ARCHITECTURE.md         # 物理退化模型、PhysDGUNet 架构与数学公式详解
│   ├── EXPERIMENT_PROTOCOL.md             # HS-CMU 划分、5 模型公平协议与 8 项 OOD 规范
│   ├── DEFENSE_QA_CHEATSHEET.md           # 答辩高频尖锐问题与双分辨率实测数据应答预案
│   └── PRIOR_ART_AND_LINEAGE.md           # 学术演化谱系、文献对比与创新边界界定
├── results/
│   ├── eval_res256.json                   # res=256 test=591 + 8 OOD 完整评测原始 JSON
│   ├── eval_res512.json                   # res=512 test=591 + 8 OOD 完整评测原始 JSON
│   ├── phase0_probe_t4.json               # Tesla T4 原生显存与跨分辨率热启动探针数据
│   ├── tables_res256.{md,csv}             # 自动汇总的 res=256 主表、OOD 矩阵与均值
│   ├── tables_res512.{md,csv}             # 自动汇总的 res=512 全量表、OOD 均值与阶段轨迹
│   ├── runs_p1_256/                       # res=256 五模型全里程碑训练曲线 JSON
│   └── runs_p2_512/                       # res=512 五模型完整 3000 步训练曲线 JSON
├── figures/                               # 7 张 300-DPI 高清统计图（不含任何临床影像）
├── scripts/
│   └── generate_figures_and_tables.py     # 一键复现所有统计表与 7 张图表的脚本
└── code/
    ├── src/geometry.py                    # 广角鱼眼与径向-切向连续光学几何先验
    ├── core/                              # PhysDGUNet 网络、耦合算子、流式 512 评测与仿真套件
    ├── comfyui_plugin/                    # ComfyUI 交互式复原演示节点（PhysDGUNet_512 预设）
    ├── requirements.txt                   # Python 依赖声明
    └── THIRD_PARTY_NOTICES.md             # 开源基线引用、伦理声明与无权重/无原图说明
```
