# 实验协议、评测矩阵与公平性控制说明

> 本文件详细记录实验数据集划分、5 个参比模型设计、训练/评测硬件与超参数协议、以及 8 项 Zero-Shot OOD 压力测试定义，供论文 Experiment 章节与答辩 PPT 直接引用。

---

## 一、模型命名与代码 Key 映射表

为保证代码可追溯性与论文/答辩表述规范性，文档图表统一使用学术命名，对应源码及 `results/*.json` 中的 Key 如下：

| 论文/答辩展示名称 | 源码与 JSON Key | 参数量 | 角色定位与结构说明 |
| :--- | :--- | :---: | :--- |
| **Rectified Input** | `Rectify_Input` | — | 纯几何去畸变（双线性重采样）下界参考 |
| **PhysDGUNet (Ours)** | `dgunet_x_pro` | **7.34M** | 本文核心模型：`M0 + Multi-Wiener HQS + ReparamGH-CSFF + 2DGS Head`（接收标称 $H_0$） |
| **PhysDGUNet (Blind)** | `dgunet_x_pro_blind` | **7.34M** | 同一 `PhysDGUNet` 权重，推理时**强制零核先验**（$H_0=\delta$），检验盲复原能力 |
| **DGUNet-Shared (Control)** | `shared_control` | 7.57M | **诚实同参去冗对照组**：同样减为 4 阶段共享 + `ReparamGH-CSFF`，但**不含 M0 / Multi-Wiener / 2DGS** |
| **DGUNet (CVPR'22)** | `official_dgunet` | 17.33M | 原版 CVPR 2022 `DGUNet`（7 阶段全参数 + 双线性去畸变，不接收 $H_0$） |
| **DGUNet-Calib** | `official_dgunet_calib` | 17.34M | **最强物理输入公平对照**：原版 `DGUNet`（17.34M）前置显式拼接与 `PhysDGUNet` 相同的标称核 $H_0$ 特征 |
| **MoCE-IR-S (CVPR'25)** | `moce_ir_s` | 11.48M | CVPR 2025 通用复杂专家多退化 SOTA 基线（+ 双线性去畸变） |

---

## 二、数据集划分与零泄漏防作弊规范

1. **临床基底来源**：**HS-CMU** 真实临床宫腔镜图像数据集（共 5,790 张高清晰临床视野图像，北京朝阳医院伦理审批 `2023-S-454`）。
2. **严格隔离的确定性划分**：
   - 训练集（`train`）：**4,502 张**
   - 验证集（`val`）：**697 张**（仅用于训练过程里程碑监控与最佳权重筛选）
   - 未见临床测试集（`test`）：**591 张**（训练全程完全隔离，仅在最终评测阶段一次性运行）
3. **无人工增强干扰（`phys_vessel_prob = 0.0`）**：
   - 在 Phase 1（`res=256`）与 Phase 2（`res=512`）主实验及 `ID_Standard` 测试中，**完全关闭**合成血管叠加（`phys_vessel_prob=0.0`），确保模型 100% 在真实临床黏膜纹理上学习复原；仅在独立的高难度 OOD 测试 `OOD_6_MicroVessel` 中零样本检验模型对微米级血管边界的泛化迁移能力。
4. **完全一致的物理生成参数与损失函数**：
   - 训练损失 100% 沿用 `DGUNet` 官方标准：`CharbonnierLoss + 0.05 * EdgeLoss`；
   - 测试与验证阶段覆盖 4 档典型变焦离焦状态 $\tau \in \{0.20, 0.45, 0.70, 0.90\}$（涵盖弱像差到强边缘散焦）。

---

## 三、两阶段训练协议与显存透明披露

### 3.1 Phase 1：`res=256` 主训练与全量评测
- **训练设置**：在 **NVIDIA L4 (24 GB)** 上统一从头训练 **6,000 optimizer steps**（有效批大小 `eff_batch = 4`, `batch_size = 2, grad_accum = 2`），所有 5 个模型均在相同步数与相同验证集下完整收敛（全部 `results/runs_p1_256/*_res256_curve.json` 已收齐）。
- **推理速度评测**：在 **NVIDIA RTX 4060 Laptop GPU** 上统一热身并测量单帧延迟（`lat_ms`）与吞吐率（`fps`），同时计算 `LPIPS (AlexNet)`、`Edge-MSE`、分环带指标（`r_in`, `r_mid`, `r_out`）及径向亮度偏置（`b_in`, `b_out`）。

### 3.2 Phase 2：`res=512` 跨分辨率泛化、微调与全量盲测（全部收官）
- **热启动与流式评测协议**：从 Phase 1 `res=256` 最佳权重零修改直接加载至 `res=512`，首先记录 **Step-0 零样本跨分辨率表现（`256 → 512`）**，随后继续微调 **3,000 optimizer steps**（`batch_size = 1, grad_accum = 4`，学习率 `1e-4` 余弦衰减）。5 个模型全部跑满 3,000 步后，使用内存流式评测脚本 `code/core/eval_res512_streaming.py` 在未见测试集 `test=591` 与 8 项 OOD（每项 `n=100`）上逐例完成完整精度、LPIPS-Alex 与 RTX 4060 单卡延迟实测。
- **显存对比实事求是披露（`phase0_probe_t4.json` + L4 探针与 `runs_p2_512/`）**：
  - 在 `res=512, B=1` 未开启 `--grad-checkpoint` 的标准原生前向/反向传播模式下：
    - `PhysDGUNet` 峰值显存仅 **`7.93 GB`**（在 15 GB Tesla T4 探针中为 **`7.79 GB` 稳定通过**），原生直接完成 L4 `3000` 步训练（Colab L4 实测 **`4.81 FPS`**、RTX 4060 实测 **`3.84 FPS`**，全场最快）；
    - `DGUNet-Shared (Control)` 在 T4 原生触发 cuSOLVER 异常，在 L4 上原生占用 **`13.35 GB`** 完成 `3000` 步（L4 **`2.50 FPS`** / RTX 4060 **`2.09 FPS`**）；
    - `DGUNet (CVPR'22)` 与 `DGUNet-Calib` 原生分别需要 **`20.45 GB`** 与 **`20.51 GB`**，在 15 GB T4 与 16 GB 显卡上原生 **OOM**；
    - `MoCE-IR-S (CVPR'25)` 原生探测达 **`21.16 GB`**，真实训练时显存膨胀突破 **24 GB NVIDIA L4 上限（`22.02 / 22.03 GiB` OOM）**；
  - 因此，为了让上述三个 OOM 基线完成 `512` 精度对照，我们在 L4 训练脚本中对其开启了 `--grad-checkpoint`（激活重计算将显存压至 `3.40–6.13 GB`，代价是更慢的反向重计算时间）。本文所有对比表严格区分**标准原生峰值显存**与**训练期梯度检查点显存**，绝不混淆对比。

---

## 四、8 项 Zero-Shot OOD 压力测试集规范（`n=100` / 项）

所有 8 项 OOD 测试均**完全未在训练集中出现过**，分别在 **`res=256`** 与 **`res=512`** 两个分辨率的最佳权重上零样本运行：

1. **`OOD_1_Extrapolated_Tau`**：液态透镜驱动参数 $\tau$ 超出常规区间的外推强离焦；
2. **`OOD_2_Severe_Miscalib`**：镜头装配严重偏心与 PSF 核标定大幅错配（验证先验容错力）；
3. **`OOD_3a_Wrong_H0_Iso2`**：输入错误的各向同性固定模糊核 $H_0$ 干扰；
4. **`OOD_3b_Blind_Impulse_H0`**：彻底不提供 PSF 先验（$H_0 = \delta$ 单位脉冲核）的纯盲测情景；
5. **`OOD_4_Extreme_Noise`**：极端低照度强散粒/高斯混合噪声；
6. **`OOD_5_Harsh_Vignette_Tilt`**：剧烈渐晕（强暗角）叠加非对称倾斜退化；
7. **`OOD_6_MicroVessel`**：高密度微米级细血管结构恢复迁移能力；
8. **`OOD_7_UltraWide_FOV`**：超广角视场外推测试（视场角扩展至 `140°–145°`）。
