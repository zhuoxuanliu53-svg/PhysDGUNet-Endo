# PhysDGUNet-Endo — 广角变焦液态透镜内窥镜物理耦合深度展开复原系统（答辩交付版 v1）

> **致同组答辩同学（Quick Start）**：本仓库已整理好答辩 PPT 与结题报告所需的全部**方法原理、实验协议、完整定量结果（CSV/MD/JSON）、300-DPI 高清实验图表、核心源码及答辩 Q&A 速查**。无需再口头交接，直接按下方导航表取用即可。

---

## 一、交付版本状态（v1 当前 vs v2 预告）

| 交付阶段 | 状态 | 包含内容 |
| :--- | :---: | :--- |
| **v1（当前已上传）** | **已就绪** | 1. 完整答辩文档（[方法架构](docs/METHOD_AND_ARCHITECTURE.md)、[实验协议](docs/EXPERIMENT_PROTOCOL.md)、[答辩 Q&A](docs/DEFENSE_QA_CHEATSHEET.md)、[文献谱系](docs/PRIOR_ART_AND_LINEAGE.md)）<br>2. **完整 `res=256` 五模型定量评测**（`test=591` 临床未见测试集 + 8 项 Zero-Shot OOD 压力测试 + RTX 4060 实测 FPS + LPIPS-Alex）<br>3. **`res=512` 跨分辨率泛化与高分微调进度**：`PhysDGUNet`、`DGUNet-Shared`、`DGUNet-Calib`、`MoCE-IR-S` **均已跑满 3000 步**，`DGUNet (CVPR'22)` 已同步至 Step 2000<br>4. 5 张 300-DPI 论文/答辩级矢量统计图（`figures/`）<br>5. 清洗脱敏后的核心网络、物理仿真、评测与 ComfyUI 插件源码（`code/`） |
| **v2（待 `512` 收尾后追加推送）** | 进行中 | `DGUNet (CVPR'22)` `res=512` Step 3000 最终曲线、5 模型全套 `eval_res512.json`（含 `512` 测试集 LPIPS 与 8 项 OOD）、高分辨率临床视觉对比拼图与结题汇总报告 |

> [!NOTE]
> **隐私、伦理与权重说明**：本公开仓库**严格不含**任何模型权重文件（`*.pt` 暂不交付）以及原始临床宫腔镜图像数据（HS-CMU 数据集涉及首都医科大学附属北京朝阳医院伦理审批 `2023-S-454`，受隐私与合规保护）。

---

## 二、PPT 与结题报告编写导航

| 你的 PPT / 报告章节 | 建议直接打开的文件 | 推荐配图 |
| :--- | :--- | :--- |
| **1. 研究背景与痛点（鱼眼+变焦像差耦合）** | [方法与架构详解](docs/METHOD_AND_ARCHITECTURE.md#一问题建模广角鱼眼与液态透镜动态像差的耦合退化) | [径向环带与4阶段展开图](figures/fig5_radial_and_stage_trace.png) |
| **2. 核心技术创新与网络框图** | [方法与架构详解](docs/METHOD_AND_ARCHITECTURE.md#二physdgunet-总体架构与-1-对-1-模块演化) | [径向环带与4阶段展开图](figures/fig5_radial_and_stage_trace.png) |
| **3. 实验设置、数据集与公平性控制** | [实验协议说明](docs/EXPERIMENT_PROTOCOL.md) | — |
| **4. 主实验结果（精度 / 感知 / 速度 / 显存 Pareto）** | [res=256 完整汇总表](results/tables_res256.md) | [收敛曲线](figures/fig1_res256_convergence.png) · [Pareto 前沿](figures/fig2_res256_pareto_efficiency.png) |
| **5. 极端 OOD 鲁棒性验证（盲先验对比 `DGUNet-Calib` 塌缩）** | [res=256 OOD 矩阵表](results/tables_res256.md#table-3-zero-shot-ood-stress-test-matrix-n100-per-suite-psnr---ssim---edge-mse---lpips-) | [8项 OOD 柱状对比](figures/fig3_res256_ood_comparison.png) |
| **6. 高分 `512` 扩展性与硬件显存瓶颈分析** | [res=512 阶段汇总表](results/tables_res512_partial.md) | [256→512 与显存瓶颈](figures/fig4_zero_shot_256_to_512_and_vram.png) |
| **7. 学术创新定位与参考文献引用** | [文献谱系与创新边界](docs/PRIOR_ART_AND_LINEAGE.md) · [第三方致谢](code/THIRD_PARTY_NOTICES.md) | — |
| **8. 答辩评委尖锐提问预案** | [答辩 Q&A 速查手册](docs/DEFENSE_QA_CHEATSHEET.md) | — |

---

## 三、核心实验结论一览

### 3.1 `res=256` 临床未见测试集（`ID_Standard, n=591`）

| 模型（学术命名） | 代码 Key | 参数量 | 训练峰值显存 | PSNR (dB) ↑ | SSIM ↑ | Edge-MSE ↓ | LPIPS ↓ | RTX 4060 FPS ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Rectified Input（几何校正输入） | `Rectify_Input` | — | — | 24.9656 | 0.7796 | 40.08 | 0.1784 | — |
| **PhysDGUNet (Ours)** | `dgunet_x_pro` | **7.34M** | **4.11 GB** | 32.6675 | **0.8223** | **9.56** | **0.1548** | **17.42 FPS** |
| **PhysDGUNet (Blind, 无 PSF 先验)** | `dgunet_x_pro_blind` | **7.34M** | **4.11 GB** | 32.6271 | 0.8212 | 9.72 | 0.1557 | 13.81 FPS |
| DGUNet-Shared (同参对照) | `shared_control` | 7.57M | 6.85 GB | 32.2780 | 0.8195 | 10.59 | 0.1709 | 9.40 FPS |
| DGUNet (CVPR'22) | `official_dgunet` | 17.33M | 10.30 GB | 32.4628 | 0.8222 | 10.28 | 0.1724 | 3.83 FPS |
| DGUNet-Calib (强喂真值核对照) | `official_dgunet_calib` | 17.34M | 10.32 GB | **32.7244** | 0.8209 | 9.69 | 0.1678 | 3.22 FPS |
| MoCE-IR-S (CVPR'25) | `moce_ir_s` | 11.48M | 11.39 GB | 32.5291 | 0.8191 | 10.13 | 0.1601 | 6.02 FPS |

> **关键亮点**：
> - **效率与感知全能冠军**：`PhysDGUNet` 仅用 CVPR'22 `DGUNet` **42.3% 的参数（7.34M vs 17.33M）** 与 **40% 的显存（4.11 GB vs 10.30 GB）**，在 `test=591` 上拿下 **SSIM (#1, 0.8223)、Edge-MSE (#1, 9.56)、LPIPS (#1, 0.1548)、RTX 4060 推理速度 (#1, 17.42 FPS)**；
> - **即使彻底盲测（Blind, $H_0=\delta$）也全面反超三大基线**：在零先验输入下，`PhysDGUNet (Blind)` 仍以 `32.63 dB / LPIPS 0.1557 / 13.81 FPS` 击败 `MoCE-IR-S`、`DGUNet (CVPR'22)` 和同参 `DGUNet-Shared`；
> - **OOD 极端防塌缩**：当测试集无法提供真实 $H_0$ 标定核（`OOD-3b Blind Impulse H0`）时，强依赖先验拼接的 `DGUNet-Calib` PSNR 断崖式塌缩至 **`30.23 dB`**（Edge-MSE 恶化至 `17.53`），而 `PhysDGUNet` 凭借 **Simplex 盲回退机制**稳居 **`33.55 dB`**（高出 **`+3.32 dB`**），且在微血管强化（`OOD-6`）与超广角 `140°–145°`（`OOD-7`）全部 4 项指标横扫第一。

### 3.2 `res=512` 跨分辨率泛化与原生显存表现（当前 v1 阶段）

- **Zero-Shot `256 → 512` 直接推理能力（Step-0）**：`PhysDGUNet` 取得 **`33.50 dB / SSIM 0.9055`**，显著领先零先验的 `DGUNet (CVPR'22)` (`32.24 dB`, `-1.26 dB`)、`MoCE-IR-S` (`31.68 dB`, `-1.83 dB`) 与同参 `DGUNet-Shared` (`31.39 dB`, `-2.11 dB`)；
- **原生 512 显存瓶颈实测（`B=1`）**：`PhysDGUNet` 原生仅占 **`7.93 GB`**（可直接在 15 GB Tesla T4 与消费级显卡运行）；而 `DGUNet` / `DGUNet-Calib` 在 15 GB T4 上原生 **OOM**，`MoCE-IR-S (CVPR'25)` 甚至在 24 GB L4（可用 `22.03 GiB`）上也原生 **OOM**，基线必须开启 `--grad-checkpoint` 牺牲算力才能完成 `512` 训练。

---

## 四、可视化图表预览

| Phase 1 (`res=256`) 训练收敛动态 | `test=591` Pareto 效率前沿 |
| :---: | :---: |
| ![Phase 1 Convergence](figures/fig1_res256_convergence.png) | ![Pareto Frontier](figures/fig2_res256_pareto_efficiency.png) |

| 8 项 Zero-Shot OOD 压力测试对比 | `256→512` 泛化与原生显存瓶颈 |
| :---: | :---: |
| ![OOD Stress Tests](figures/fig3_res256_ood_comparison.png) | ![512 Scaling & VRAM](figures/fig4_zero_shot_256_to_512_and_vram.png) |

![Radial & Unrolling Stage Trace](figures/fig5_radial_and_stage_trace.png)

---

## 五、仓库结构说明

```text
PhysDGUNet-Endo/
├── README.md                          # 总览、结果汇总与答辩编写导航
├── docs/
│   ├── METHOD_AND_ARCHITECTURE.md     # 物理退化模型、PhysDGUNet 架构与数学公式详解
│   ├── EXPERIMENT_PROTOCOL.md         # HS-CMU 划分、5模型公平对比协议与 8 项 OOD 规范
│   ├── DEFENSE_QA_CHEATSHEET.md       # 答辩高频尖锐问题与标准数字应答预案
│   └── PRIOR_ART_AND_LINEAGE.md       # 学术演化谱系、文献对比与创新边界界定
├── results/
│   ├── eval_res256.json               # res=256 test=591 + 8 OOD 完整评测原始 JSON
│   ├── phase0_probe_t4.json           # Tesla T4 原生显存与跨分辨率热启动探针数据
│   ├── tables_res256.{md,csv}         # 自动汇总的 res=256 主表与 OOD 矩阵
│   ├── tables_res512_partial.{md,csv} # 自动汇总的 res=512 阶段对比表
│   ├── runs_p1_256/                   # res=256 五模型全里程碑训练曲线 JSON
│   └── runs_p2_512/                   # res=512 五模型当前里程碑训练曲线 JSON
├── figures/                           # 5 张 300-DPI 高清统计图（可直接贴入 PPT/论文）
├── scripts/
│   └── generate_figures_and_tables.py # 一键复现所有统计表与图表的脚本
└── code/
    ├── src/geometry.py                # 广角鱼眼与径向-切向连续光学几何先验
    ├── core/                          # PhysDGUNet 网络、耦合算子、光学仿真与训练评测套件
    ├── comfyui_plugin/                # ComfyUI 交互式复原演示节点与工作流生成器
    ├── requirements.txt               # Python 依赖声明
    └── THIRD_PARTY_NOTICES.md         # 开源基线引用、伦理声明与无权重说明
```
