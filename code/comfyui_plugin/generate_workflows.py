"""Generate intuitive Left-to-Right 3-Band ComfyUI workflows with shared backbone reuse & MarkdownNotes."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple


COMFY_ROOT = Path(os.environ.get("COMFY_ROOT", "."))
WORKFLOW_DIRS = (
    COMFY_ROOT / "user" / "default" / "workflows",
    COMFY_ROOT / "workflows",
)


class GraphBuilder:
    def __init__(self) -> None:
        self.nodes: List[Dict[str, Any]] = []
        self.links: List[List[Any]] = []
        self.groups: List[Dict[str, Any]] = []
        self._next_node_id = 1
        self._next_link_id = 1
        self._node_map: Dict[int, Dict[str, Any]] = {}

    def add_node(
        self,
        node_type: str,
        title: str,
        pos: Tuple[int, int],
        size: Tuple[int, int],
        inputs_spec: List[Tuple[str, str]],
        outputs_spec: List[Tuple[str, str]],
        widgets_values: List[Any],
        color: str | None = None,
        bgcolor: str | None = None,
    ) -> int:
        nid = self._next_node_id
        self._next_node_id += 1
        node: Dict[str, Any] = {
            "id": nid,
            "type": node_type,
            "title": title,
            "pos": [pos[0], pos[1]],
            "size": [size[0], size[1]],
            "flags": {},
            "order": nid - 1,
            "mode": 0,
            "inputs": [{"name": n, "type": t, "link": None} for n, t in inputs_spec],
            "outputs": [
                {"name": n, "type": t, "links": [], "slot_index": i}
                for i, (n, t) in enumerate(outputs_spec)
            ],
            "properties": {"Node name for S&R": node_type},
            "widgets_values": list(widgets_values),
        }
        if color is not None:
            node["color"] = color
        if bgcolor is not None:
            node["bgcolor"] = bgcolor
        self.nodes.append(node)
        self._node_map[nid] = node
        return nid

    def add_markdown_note(
        self,
        title: str,
        pos: Tuple[int, int],
        size: Tuple[int, int],
        text: str,
        color: str = "#223344",
        bgcolor: str = "#11161f",
    ) -> int:
        nid = self._next_node_id
        self._next_node_id += 1
        node: Dict[str, Any] = {
            "id": nid,
            "type": "MarkdownNote",
            "title": title,
            "pos": [pos[0], pos[1]],
            "size": [size[0], size[1]],
            "flags": {},
            "order": nid - 1,
            "mode": 0,
            "inputs": [],
            "outputs": [],
            "properties": {},
            "widgets_values": [text],
            "color": color,
            "bgcolor": bgcolor,
        }
        self.nodes.append(node)
        self._node_map[nid] = node
        return nid

    def connect(self, src_id: int, src_slot: int, dst_id: int, dst_slot: int) -> int:
        src_node = self._node_map[src_id]
        dst_node = self._node_map[dst_id]
        src_type = src_node["outputs"][src_slot]["type"]
        dst_type = dst_node["inputs"][dst_slot]["type"]
        if src_type != dst_type:
            raise TypeError(f"Socket mismatch: {src_type} -> {dst_type}")
        lid = self._next_link_id
        self._next_link_id += 1
        src_node["outputs"][src_slot]["links"].append(lid)
        dst_node["inputs"][dst_slot]["link"] = lid
        self.links.append([lid, src_id, src_slot, dst_id, dst_slot, src_type])
        return lid

    def add_group(self, title: str, bounding: Tuple[int, int, int, int], color: str) -> None:
        self.groups.append({
            "title": title,
            "bounding": list(bounding),
            "color": color,
            "font_size": 22,
            "flags": {},
        })

    def to_dict(self) -> Dict[str, Any]:
        return {
            "last_node_id": self._next_node_id - 1,
            "last_link_id": self._next_link_id - 1,
            "nodes": self.nodes,
            "links": self.links,
            "groups": self.groups,
            "config": {},
            "extra": {"ds": {"scale": 0.45, "offset": [40, 40]}},
            "version": 0.4,
        }


# Colors: Blue = Universal/Shared, Orange = Baseline Replaced, Green = Option A Surgery, Slate = Guide/Eval
COL_SHARED = ("#2b4c7e", "#172742")
COL_BASE = ("#9a4d18", "#47230a")
COL_OPTA = ("#1f6f4a", "#0f3825")
COL_NOTE = ("#3b4252", "#161b24")
COL_EVAL = ("#374151", "#1d2430")


# ==============================================================================
# Rich Chinese Principle + 2020-2026 Novelty Audit Markdown Texts
# ==============================================================================

MD_OVERVIEW = """### 🗺️ 蓝橙绿配色与“尽可能复用”总图谱
- **🔵 蓝色节点（公共复用）**：输入数据集、模型加载、**4-Scale HIN+CAB U-Net 主干（Baseline 与 Option A 运行同一个节点类）**、展开续跑器与评测对比板。
- **🟠 橙色节点（原版被替换部分）**：双线性直接拉直、`FGDM` 黑盒梯度卷积、自由 `3×3 CSFF (3.29M)`、`Stage 7 ORNet`。
- **🟢 绿色节点（方案 A 外科手术）**：一步一节点拆解 `M0 -> r²隔离路由 -> 单纯形盲PSF -> Multi-Wiener HQS -> 12基零直流GH -> 2DGS + σ=12直流锁`。

**1,000 步 RealEndo-v5 实测战绩**：
- 参数：`7.34M`（原版 `17.33M` 的 **42.3%**） | 显存：`2.15 GB`（**-60.4%**）
- 耗时：`33.1 min`（vs `74.0 min`）
- **7/7 全测试集毛细血管 `edge_mse` 全部第 1**；`OOD_4` 极噪 SSIM `0.5951`（vs `0.5704`）"""

MD_COL2_A = """### 📖 入口手术 1a–1b：物理平场 + 反直觉坐标隔离
1. **1a `M0` 4-DOF 对数平场 & Haar 盲噪**
   - 直接在线性空间加减残差容易跟边缘纹理混在一起；在对数域用闭式加权最小二乘拟合 `[1, x, y, r²]` 一次剥离暗角/倾斜光照，并用 `2×2 Haar HH1` 亚带做 Donoho MAD 噪声底 `σ_calib` 估计 + 镜面反光掩码 `m_spec`。
   - *🚦 查新边界*：**🔴 不可称算法首创**（多项式平场与 MAD 属经典信号处理），其角色是“免学习物理锚点”。

2. **1b `r²` 严格隔离 `16×16` Top-2 光学路由（`148p`）**
   - 仅将 `r²` 喂给轻量路由打分，**严格禁止 `r²` 泄漏进 U-Net 与专家**。
   - *🚦 查新裁定*：**🟢 绿灯（高价值反直觉科学发现）**！业界 `CoordConv / FOV-aware` 默认拼坐标进骨干，但我们实测发现暗角变化下喂 `r²` 会诱发 **3× 径向亮度碗系统偏差**，隔离后根治。"""

MD_COL2_B = """### 📖 入口手术 1c–1d：防锁死盲 PSF 回退 + 特征 Wiener Stem
3. **1c 概率单纯形盲 PSF 回退 + `±0.045` 微畸变校准**
   - 原版在盲冲激核下 `log(h_nom + 1e-5) = -11.51` 会数学锁死。方案 A 改为概率单纯形凸融合 `h_m = (1-α)h_nom + αh_blind`，训练期加 **15% `H_0` 置空 Dropout** 与**无真值分组卷积重投影闭环 `l_cal`**（推理零开销），同时微调几何场生成锚点 `I_ewa`。
   - *🚦 查新裁定*：**🟢 绿灯（机制独特）**！区别于需要海量仿真镜头库和 VQ 码本的 **OmniLens++ / FoundCAC (2025/2026)**，实现无 LensLib 的在线失配回退。

4. **1d RGB Multi-Wiener 预览 + 12 通道 GH Stem**
   - 在 `128×128` 传感器域先做一次保直流维纳预去模糊，把清晰度残差连同盲噪/各向异性特征一起送入 80 通道特征域展开起点 `F_y`。"""

MD_COL3_UNFOLD = """### 📖 Col 3：主干真复用 vs 数据步与 CSFF 手术
仔细看上下两条连线：**🔵 `【公共复用·主干】4-Scale HIN+CAB U-Net`** 在 Baseline 和 Option A 里是**同一个可复用蓝节点**——证明我们保留了 `DGUNet` 稳定的 4 尺度 `HIN + CAB + SAM` 先验躯干，真正替换的只是：
1. **`FGDM 黑盒卷积` ➔ `保直流 144² FFT Multi-Wiener HQS`**
   - 用 `Haar σ_calib` 实时驱动正则 `ρ_t`，并满足 **`Gain(0) ≡ 1`（绝不破坏低频平场直流）** 与 `180°` `_psf2otf` 非对称彗差精确对齐。
   - *🚦 查新🔴红灯预警*：**MultiWienerNet (2022)、MetaFormer/MAFG、DAWNet (Applied Optics 2025)** 已将多维纳嵌入网络！绝不可吹“首创 Multi-Wiener 像差校正”，只能强调 **PSF 失配单纯形回退 + 保直流 HQS 数据步**。
2. **`自由 3×3 CSFF (3.29M)` ➔ `12基零直流 ReparamGH-CSFF`**
   - *🚦 查新🟡黄灯预警*：**Fu et al. (2024–2025)** 已将旋转等变解析基放入深度展开近端算子，**2DGH** 也使用了 Gaussian-Hermite。故必须收窄为“**Gram-Schmidt 零直流 12 基重参数化，定向替换 `DGUNet` 臃肿的 `3.29M` CSFF，兼顾直流解耦与单次 cuDNN 卷积融合**”。"""

MD_COL4_LOOP = """### 📖 Col 4：多阶段共享循环 (`Shared Loop`)
- **Baseline**：6 阶段独立权重依次跑完（`17.33M` 体积膨胀的主要元凶），Stage 2..6 靠自由 `3×3` CSFF 跨阶段传递。
- **Option A**：`K=4` 阶段共享同一套 `DGUNetXStage` 权重 + `Stage FiLM` 时间步调制 + `SafeMergeBlock`（`float32` Tikhonov 求逆硬化防 `NaN`）。
- **📌 Reviewer #2 防踩雷必补对照**：只拿 `7.34M` 方案 A 对标 `17.33M` 原版会被质疑“是不是单纯减参防过拟合”。已准备 `DGUNetSharedControl (7.57M)`，需补跑同 7-Suite 对照证伪“纯减参假说”。"""

MD_COL5_HEAD = """### 📖 Col 5：末端重建头 — 从像素堆叠到物理连续渲染
- **🟠 Baseline (`Stage 7 ORNet`)**：上采样后用全分辨率像素卷积硬堆边缘，面对鱼眼边缘非线性拉伸缺乏尺度感知。
- **🟢 Option A (`3a 鱼眼雅可比 2DGS` + `3b σ=12 正交直流锁`)**：
  1. 在 `128² -> 256²` 单次 `3×3 unfold` 双层非交换 2DGS 光栅化中，显式喂入亚像素小数偏移 `frac_xy`、鱼眼逆映射雅可比 **`J_t2s = [log|det J|, J00-J11, J01+J10]`**、极坐标 `SO(2)` 基底 `er` 与 `s_mip=0.35`；
  2. 最后严格执行 **`σ=12` 正交高通直流锁 `x_hat = I_ewa + O_rgb_hp`**，强迫 2DGS 只恢复毛细血管高频细节，低频亮度永不漂移。
- **🚦 查新🟢绿灯（2024–2026 最硬空白点）**：**GaussianSR / GSASR / ContinuousSR** 只做干净双三次超分；**Fisheye-GS / Endo-2DTAM / EndoDGS** 只做多视角 3D 优化。**“单帧前馈光学展开 + 鱼眼雅可比 2DGS 复原超分”** 目前全网未见撞车！"""

MD_COL6_EVAL = """### 🏆 Col 6：评测战绩与防拒稿 4 件套
- **观察右侧 2×4 对比板**：重点看第二排 **4× 毛细血管红框放大** 与右下角 **`|Base-GT|` vs `|OptA-GT|`** 误差热力图。
- **投稿档位匹配**：最稳冲击 **IEEE TMI / MedIA / MICCAI / IEEE TCI / Optica / BOE**；冲 CV 顶会需补齐以下 4 项：
  1. 跑 `DGUNetSharedControl (7.57M)` 等参纯共享消融对照；
  2. 微调 `poly_gamma_init`（如 `-2.5`）并训满收敛步数，抹平 `ID` 整体 PSNR 仅落后 `-0.02 dB` 的微弱亮度差；
  3. 补充 `MultiWienerNet / UABCNet / NAFNet / Restormer` 基线；
  4. 补充 HyperKvasir / EndoVis 真实内窥镜无参考测试 + `r²` 亮度碗对照图。"""


def build_compare_3band(custom_photo: bool = False) -> Dict[str, Any]:
    g = GraphBuilder()

    # -------------------- Col 1: Shared Input & Checkpoints --------------------
    if custom_photo:
        n_img = g.add_node(
            "LoadImage",
            "【通用·读图】加载本地内窥镜照片",
            (40, 220),
            (360, 290),
            [],
            [("IMAGE", "IMAGE"), ("MASK", "MASK")],
            ["sample_endo_gt_clean.png", "image"],
            *COL_SHARED,
        )
        n_in = g.add_node(
            "DeepLook_CustomImageToBatch",
            "【通用·输入】自定义照片转光学Batch",
            (40, 540),
            (360, 210),
            [("image", "IMAGE")],
            [
                ("batch", "DL_BATCH"),
                ("sensor_y", "IMAGE"),
                ("rectified_input", "IMAGE"),
                ("ground_truth", "IMAGE"),
                ("case_info", "STRING"),
            ],
            [0.45, 1.2, True, 2026],
            *COL_SHARED,
        )
        g.connect(n_img, 0, n_in, 0)
        y_prev_in = 780
    else:
        n_in = g.add_node(
            "DeepLook_RealEndoSuiteLoader",
            "【通用·输入】RealEndo 7套压测集加载",
            (40, 260),
            (360, 210),
            [],
            [
                ("batch", "DL_BATCH"),
                ("sensor_y", "IMAGE"),
                ("rectified_input", "IMAGE"),
                ("ground_truth", "IMAGE"),
                ("case_info", "STRING"),
            ],
            ["ID_Standard", 0, 24, 2026],
            *COL_SHARED,
        )
        y_prev_in = 510

    n_prev_sensor = g.add_node(
        "PreviewImage",
        "原始传感器观测 y (128x128)",
        (40, y_prev_in),
        (360, 230),
        [("images", "IMAGE")],
        [],
        [],
        *COL_SHARED,
    )
    g.connect(n_in, 1, n_prev_sensor, 0)

    n_ckpt_base = g.add_node(
        "DeepLook_ModelLoader",
        "【通用·权重】Official DGUNet (17.33M)",
        (40, 50),
        (360, 140),
        [],
        [("model_bundle", "DL_MODEL"), ("model_summary", "STRING")],
        ["Official_DGUNet_1000", "auto_cuda", ""],
        *COL_BASE,
    )
    n_ckpt_opta = g.add_node(
        "DeepLook_ModelLoader",
        "【通用·权重】DGUNet-X-Pro (7.34M)",
        (40, 1060),
        (360, 140),
        [],
        [("model_bundle", "DL_MODEL"), ("model_summary", "STRING")],
        ["DGUNet_X_Pro_1000", "auto_cuda", ""],
        *COL_OPTA,
    )

    if not custom_photo:
        g.add_markdown_note("🗺️ 总览与复用地图", (40, 770), (360, 260), MD_OVERVIEW, "#2b4c7e", "#101722")
    else:
        g.add_markdown_note("🗺️ 总览与复用地图", (40, 1230), (360, 260), MD_OVERVIEW, "#2b4c7e", "#101722")

    # -------------------- TOP BAND: BASELINE (y = 50..380) --------------------
    # Col 2: Baseline Entry (1 simple node)
    n_b_entry = g.add_node(
        "DeepLook_Entry_BilinearRectify",
        "【原版·入口】双线性直接拉直 (无平场/无盲噪)",
        (980, 60),
        (360, 120),
        [("batch", "DL_BATCH"), ("model_bundle", "DL_MODEL")],
        [("state", "DL_STATE"), ("entry_preview", "IMAGE")],
        [],
        *COL_BASE,
    )
    n_b_entry_vis = g.add_node(
        "PreviewImage",
        "原版入口图 x_in (暗角/噪声直入骨干)",
        (1380, 50),
        (290, 230),
        [("images", "IMAGE")],
        [],
        [],
        *COL_BASE,
    )
    g.connect(n_in, 0, n_b_entry, 0)
    g.connect(n_ckpt_base, 0, n_b_entry, 1)
    g.connect(n_b_entry, 1, n_b_entry_vis, 0)

    # Col 3: Baseline Stage 1 (Orange FGDM + Orange CSFF -> BLUE SHARED U-NET)
    n_b_fgdm = g.add_node(
        "DeepLook_DataStep_OfficialFGDM",
        "【原版·数据步】FGDM 黑盒卷积 (Phi, Phi^T, r)",
        (1980, 55),
        (340, 125),
        [("state", "DL_STATE")],
        [("state", "DL_STATE"), ("data_step_vis", "IMAGE")],
        [0],
        *COL_BASE,
    )
    n_b_csff = g.add_node(
        "DeepLook_CSFF_OfficialFree3x3",
        "【原版·CSFF插件】自由 3x3 CSFF (3.29M)",
        (1980, 225),
        (340, 80),
        [],
        [("csff_plugin", "DL_CSFF")],
        [],
        *COL_BASE,
    )
    n_b_shared_unet = g.add_node(
        "DeepLook_Shared_HINUNet_PriorStep",
        "【公共复用·主干】4-Scale HIN+CAB U-Net + Merge + SAM",
        (2370, 55),
        (370, 125),
        [("state", "DL_STATE"), ("csff_plugin", "DL_CSFF")],
        [("state", "DL_STATE"), ("stage_preview", "IMAGE")],
        [],
        *COL_SHARED,
    )
    g.connect(n_b_entry, 0, n_b_fgdm, 0)
    g.connect(n_b_fgdm, 0, n_b_shared_unet, 0)
    g.connect(n_b_csff, 0, n_b_shared_unet, 1)

    # Col 4: Shared Loop Remaining Stages (S2..6)
    n_b_loop = g.add_node(
        "DeepLook_Shared_RemainingStagesLoop",
        "【公共复用·续跑】循环剩余展开阶段 (Base S2..6)",
        (2810, 55),
        (380, 125),
        [("state", "DL_STATE"), ("csff_plugin", "DL_CSFF")],
        [("state", "DL_STATE"), ("stage_progression", "IMAGE")],
        [],
        *COL_SHARED,
    )
    n_b_prog = g.add_node(
        "PreviewImage",
        "原版阶段演化图 (Stage 1 -> 3 -> 6)",
        (2810, 210),
        (420, 175),
        [("images", "IMAGE")],
        [],
        [],
        *COL_BASE,
    )
    g.connect(n_b_shared_unet, 0, n_b_loop, 0)
    g.connect(n_b_csff, 0, n_b_loop, 1)
    g.connect(n_b_loop, 1, n_b_prog, 0)

    # Col 5: Baseline Head (ORNet)
    n_b_head = g.add_node(
        "DeepLook_Head_OfficialStage7ORNet",
        "【原版·末端】Stage 7 ORNet 全分辨率像素尾",
        (3410, 55),
        (370, 125),
        [("state", "DL_STATE")],
        [("restored_image", "IMAGE"), ("state", "DL_STATE"), ("residual_vis", "IMAGE")],
        [],
        *COL_BASE,
    )
    n_b_res = g.add_node(
        "PreviewImage",
        "原版末端残差 3x(x_hat - x_in)",
        (3410, 210),
        (300, 175),
        [("images", "IMAGE")],
        [],
        [],
        *COL_BASE,
    )
    g.connect(n_b_loop, 0, n_b_head, 0)
    g.connect(n_b_head, 2, n_b_res, 0)

    # -------------------- MIDDLE BAND: GUIDES & NOVELTY CARDS (y = 420..840) --------------------
    g.add_markdown_note("📖 Col 2a：M0平场 + r²隔离路由【🚦 创新校验】", (480, 420), (690, 420), MD_COL2_A, *COL_NOTE)
    g.add_markdown_note("📖 Col 2b：盲PSF回退 + RGB多维纳【🚦 创新校验】", (1200, 420), (720, 420), MD_COL2_B, *COL_NOTE)
    g.add_markdown_note("📖 Col 3：主干真复用 vs 数据/CSFF手术【🚦 红黄灯】", (1980, 420), (760, 420), MD_COL3_UNFOLD, *COL_NOTE)
    g.add_markdown_note("📖 Col 4：多阶段共享循环 & 防踩雷【🚦 必补对照】", (2800, 420), (440, 420), MD_COL4_LOOP, *COL_NOTE)
    g.add_markdown_note("📖 Col 5：末端 2DGS + 正交直流锁【🚦 核心空白绿灯】", (3280, 420), (730, 420), MD_COL5_HEAD, *COL_NOTE)

    # -------------------- BOTTOM BAND: OPTION A SURGERY (y = 900..1460) --------------------
    # Col 2: 4 Fine-Grained Entry Steps (aligned under Col 2a & Col 2b cards!)
    n_a_1a = g.add_node(
        "DeepLook_OpA_M0_Photometric",
        "【手术1a·平场盲噪】M0 4-DOF对数平场 & Haar MAD",
        (480, 910),
        (330, 125),
        [("batch", "DL_BATCH"), ("model_bundle", "DL_MODEL")],
        [("state", "DL_STATE"), ("y_clean_preview", "IMAGE"), ("noise_glint_vis", "IMAGE")],
        [],
        *COL_OPTA,
    )
    n_a_1b = g.add_node(
        "DeepLook_OpA_R2IsolatedRouter",
        "【手术1b·路由隔离】r^2隔离 16x16 Top-2 光学路由",
        (845, 910),
        (330, 125),
        [("state", "DL_STATE")],
        [("state", "DL_STATE"), ("router_regime_vis", "IMAGE")],
        [],
        *COL_OPTA,
    )
    n_a_1c = g.add_node(
        "DeepLook_OpA_SimplexPSF_Warp",
        "【手术1c·盲核校准】单纯形盲PSF回退 + 微畸变 I_ewa",
        (1210, 910),
        (345, 125),
        [("state", "DL_STATE")],
        [("state", "DL_STATE"), ("i_ewa_anchor", "IMAGE")],
        [],
        *COL_OPTA,
    )
    n_a_1d = g.add_node(
        "DeepLook_OpA_MultiWienerStem",
        "【手术1d·特征入口】RGB多维纳预览 & GH特征Stem",
        (1590, 910),
        (330, 125),
        [("state", "DL_STATE")],
        [("state", "DL_STATE"), ("wiener_preview", "IMAGE")],
        [],
        *COL_OPTA,
    )
    g.connect(n_in, 0, n_a_1a, 0)
    g.connect(n_ckpt_opta, 0, n_a_1a, 1)
    g.connect(n_a_1a, 0, n_a_1b, 0)
    g.connect(n_a_1b, 0, n_a_1c, 0)
    g.connect(n_a_1c, 0, n_a_1d, 0)

    # Previews aligned directly underneath 1a..1d
    p_1a_clean = g.add_node("PreviewImage", "1a输出: M0对数平场去暗角图", (480, 1080), (330, 195), [("images", "IMAGE")], [], [], *COL_OPTA)
    p_1a_diag = g.add_node("PreviewImage", "1a诊断: Haar盲噪 + 镜面高光", (480, 1300), (330, 185), [("images", "IMAGE")], [], [], *COL_OPTA)
    p_1b_router = g.add_node("PreviewImage", "1b诊断: r^2隔离路由分布图", (845, 1080), (330, 210), [("images", "IMAGE")], [], [], *COL_OPTA)
    p_1c_iewa = g.add_node("PreviewImage", "1c锚点: 低频校准锚点 I_ewa", (1210, 1080), (345, 215), [("images", "IMAGE")], [], [], *COL_OPTA)
    p_1d_mw = g.add_node("PreviewImage", "1d预览: RGB多维纳预去模糊", (1590, 1080), (330, 215), [("images", "IMAGE")], [], [], *COL_OPTA)
    g.connect(n_a_1a, 1, p_1a_clean, 0)
    g.connect(n_a_1a, 2, p_1a_diag, 0)
    g.connect(n_a_1b, 1, p_1b_router, 0)
    g.connect(n_a_1c, 1, p_1c_iewa, 0)
    g.connect(n_a_1d, 1, p_1d_mw, 0)

    # Col 3: Option A Stage 1 Unfold (Green MW-HQS + Green GH CSFF -> BLUE SHARED U-NET!)
    n_a_mw = g.add_node(
        "DeepLook_DataStep_MultiWienerHQS",
        "【手术2a·数据步】保直流 144^2 FFT Multi-Wiener HQS",
        (1980, 910),
        (340, 125),
        [("state", "DL_STATE")],
        [("state", "DL_STATE")],
        [0],
        *COL_OPTA,
    )
    n_a_csff = g.add_node(
        "DeepLook_CSFF_ReparamGH12",
        "【手术2b·CSFF插件】12基零直流 ReparamGH-CSFF",
        (1980, 1080),
        (340, 80),
        [],
        [("csff_plugin", "DL_CSFF")],
        [],
        *COL_OPTA,
    )
    n_a_shared_unet = g.add_node(
        "DeepLook_Shared_HINUNet_PriorStep",
        "【公共复用·主干】4-Scale HIN+CAB U-Net + Merge + SAM",
        (2370, 910),
        (370, 125),
        [("state", "DL_STATE"), ("csff_plugin", "DL_CSFF")],
        [("state", "DL_STATE"), ("stage_preview", "IMAGE")],
        [],
        *COL_SHARED,
    )
    g.connect(n_a_1d, 0, n_a_mw, 0)
    g.connect(n_a_mw, 0, n_a_shared_unet, 0)
    g.connect(n_a_csff, 0, n_a_shared_unet, 1)

    # Col 4: Shared Loop Remaining Stages (S2..4)
    n_a_loop = g.add_node(
        "DeepLook_Shared_RemainingStagesLoop",
        "【公共复用·续跑】循环剩余展开阶段 (OptA S2..4)",
        (2810, 910),
        (380, 125),
        [("state", "DL_STATE"), ("csff_plugin", "DL_CSFF")],
        [("state", "DL_STATE"), ("stage_progression", "IMAGE")],
        [],
        *COL_SHARED,
    )
    n_a_prog = g.add_node(
        "PreviewImage",
        "方案A阶段演化图 (Stage 1 -> 2 -> 3)",
        (2810, 1080),
        (420, 200),
        [("images", "IMAGE")],
        [],
        [],
        *COL_OPTA,
    )
    g.connect(n_a_shared_unet, 0, n_a_loop, 0)
    g.connect(n_a_csff, 0, n_a_loop, 1)
    g.connect(n_a_loop, 1, n_a_prog, 0)

    # Col 5: Option A Head dissected (3a 2DGS Splat + 3b Orthogonal DC Lock)
    n_a_3a = g.add_node(
        "DeepLook_OpA_Head_2DGSSplat",
        "【手术3a·渲染头】鱼眼雅可比 SO(2) 单次 2DGS 渲染",
        (3280, 910),
        (350, 125),
        [("state", "DL_STATE")],
        [("state", "DL_STATE"), ("gs_highpass_vis", "IMAGE")],
        [],
        *COL_OPTA,
    )
    n_a_3b = g.add_node(
        "DeepLook_OpA_Head_OrthogonalDCLock",
        "【手术3b·直流锁】sigma=12 正交直流锚定 (I_ewa + O_hp)",
        (3665, 910),
        (350, 125),
        [("state", "DL_STATE")],
        [("restored_image", "IMAGE"), ("state", "DL_STATE")],
        [],
        *COL_OPTA,
    )
    p_3a_hp = g.add_node("PreviewImage", "3a输出: 2DGS 独立恢复的高频毛细血管纹理 O_rgb_hp", (3280, 1080), (410, 220), [("images", "IMAGE")], [], [], *COL_OPTA)
    g.connect(n_a_loop, 0, n_a_3a, 0)
    g.connect(n_a_3a, 0, n_a_3b, 0)
    g.connect(n_a_3a, 1, p_3a_hp, 0)

    # -------------------- Col 6: Shared Evaluation & Comparison Sink --------------------
    n_eval_b = g.add_node(
        "DeepLook_ForensicEvaluator",
        "【通用·评测】Baseline 光学法医指标",
        (4080, 45),
        (340, 130),
        [("restored_image", "IMAGE"), ("batch", "DL_BATCH")],
        [("error_heatmap", "IMAGE"), ("metrics_card", "IMAGE"), ("metrics_text", "STRING")],
        ["Official DGUNet (Baseline)"],
        *COL_EVAL,
    )
    n_board = g.add_node(
        "DeepLook_SideBySideBoard",
        "【通用·对比板】2x4 毛细血管 4x 放大对比板",
        (4080, 320),
        (360, 190),
        [("batch", "DL_BATCH"), ("baseline_image", "IMAGE"), ("option_a_image", "IMAGE")],
        [("comparison_board", "IMAGE"), ("summary_text", "STRING")],
        ["Official DGUNet (17.33M)", "DGUNet-X-Pro (7.34M)", 4],
        *COL_SHARED,
    )
    n_eval_a = g.add_node(
        "DeepLook_ForensicEvaluator",
        "【通用·评测】Option A 光学法医指标",
        (4080, 720),
        (340, 130),
        [("restored_image", "IMAGE"), ("batch", "DL_BATCH")],
        [("error_heatmap", "IMAGE"), ("metrics_card", "IMAGE"), ("metrics_text", "STRING")],
        ["DGUNet-X-Pro (Option A)"],
        *COL_EVAL,
    )
    g.connect(n_b_head, 0, n_eval_b, 0)
    g.connect(n_in, 0, n_eval_b, 1)
    g.connect(n_in, 0, n_board, 0)
    g.connect(n_b_head, 0, n_board, 1)
    g.connect(n_a_3b, 0, n_board, 2)
    g.connect(n_a_3b, 0, n_eval_a, 0)
    g.connect(n_in, 0, n_eval_a, 1)

    p_card_b = g.add_node("PreviewImage", "指标卡: Baseline (17.33M)", (4480, 35), (360, 210), [("images", "IMAGE")], [], [], *COL_BASE)
    p_board = g.add_node("PreviewImage", "FINAL 2x4 对比板 (全图 + 4x 毛细血管放大 + 误差图)", (4480, 270), (700, 440), [("images", "IMAGE")], [], [], *COL_SHARED)
    p_card_a = g.add_node("PreviewImage", "指标卡: Option A (7.34M)", (4480, 735), (360, 210), [("images", "IMAGE")], [], [], *COL_OPTA)
    g.connect(n_eval_b, 1, p_card_b, 0)
    g.connect(n_board, 0, p_board, 0)
    g.connect(n_eval_a, 1, p_card_a, 0)

    g.add_markdown_note("🏆 Col 6：评测战绩与防拒稿补实验清单", (4080, 975), (1090, 330), MD_COL6_EVAL, *COL_NOTE)

    # Color Groups framing the 3-Band Sandwich
    g.add_group("Col 1 · 🔵 通用输入 & 权重加载", (20, 10, 405, 1485), "#2b4c7e")
    g.add_group("TOP BAND · 🟠 原版 Baseline (Official DGUNet) [橙=被替换 / 蓝=公共复用U-Net骨架]", (455, 10, 3575, 390), "#9a4d18")
    g.add_group("MIDDLE BAND · 📖 原理手术深度讲解 + 🚦 2020-2026 学术创新性校验", (455, 390, 3575, 470), "#4c566a")
    g.add_group("BOTTOM BAND · 🟢 方案 A 手术全拆解 (DGUNet-X-Pro) [绿=外科手术 / 蓝=与上路完全同一套U-Net骨架]", (455, 870, 3575, 625), "#1f6f4a")
    g.add_group("Col 6 · 🔵 通用光学法医评测 & 4x 毛细血管对比板", (4055, 10, 1145, 1320), "#2b4c7e")
    return g.to_dict()


def build_single_template(is_option_a: bool) -> Dict[str, Any]:
    """Single-lane Left-to-Right template sharing exact same Col 1, Shared U-Net, Shared Loop & Eval."""
    g = GraphBuilder()
    branch_col = COL_OPTA if is_option_a else COL_BASE
    preset = "DGUNet_X_Pro_1000" if is_option_a else "Official_DGUNet_1000"
    tag = "Option A (DGUNet-X-Pro, 7.34M)" if is_option_a else "Baseline (Official DGUNet, 17.33M)"

    # Col 1 Shared
    n_in = g.add_node(
        "DeepLook_RealEndoSuiteLoader",
        "【通用·输入】RealEndo 7套压测集加载",
        (40, 100),
        (360, 210),
        [],
        [
            ("batch", "DL_BATCH"),
            ("sensor_y", "IMAGE"),
            ("rectified_input", "IMAGE"),
            ("ground_truth", "IMAGE"),
            ("case_info", "STRING"),
        ],
        ["ID_Standard", 0, 24, 2026],
        *COL_SHARED,
    )
    n_ckpt = g.add_node(
        "DeepLook_ModelLoader",
        f"【通用·权重】{preset}",
        (40, 350),
        (360, 140),
        [],
        [("model_bundle", "DL_MODEL"), ("model_summary", "STRING")],
        [preset, "auto_cuda", ""],
        *COL_SHARED,
    )

    if is_option_a:
        n_1a = g.add_node(
            "DeepLook_OpA_M0_Photometric",
            "【手术1a】M0 4-DOF对数平场 & Haar MAD",
            (470, 110),
            (330, 125),
            [("batch", "DL_BATCH"), ("model_bundle", "DL_MODEL")],
            [("state", "DL_STATE"), ("y_clean_preview", "IMAGE"), ("noise_glint_vis", "IMAGE")],
            [],
            *COL_OPTA,
        )
        n_1b = g.add_node(
            "DeepLook_OpA_R2IsolatedRouter",
            "【手术1b】r^2隔离 16x16 Top-2 路由",
            (835, 110),
            (320, 125),
            [("state", "DL_STATE")],
            [("state", "DL_STATE"), ("router_regime_vis", "IMAGE")],
            [],
            *COL_OPTA,
        )
        n_1c = g.add_node(
            "DeepLook_OpA_SimplexPSF_Warp",
            "【手术1c】单纯形盲PSF + 微畸变 I_ewa",
            (1190, 110),
            (330, 125),
            [("state", "DL_STATE")],
            [("state", "DL_STATE"), ("i_ewa_anchor", "IMAGE")],
            [],
            *COL_OPTA,
        )
        n_1d = g.add_node(
            "DeepLook_OpA_MultiWienerStem",
            "【手术1d】RGB多维纳 & GH特征Stem",
            (1555, 110),
            (320, 125),
            [("state", "DL_STATE")],
            [("state", "DL_STATE"), ("wiener_preview", "IMAGE")],
            [],
            *COL_OPTA,
        )
        g.connect(n_in, 0, n_1a, 0)
        g.connect(n_ckpt, 0, n_1a, 1)
        g.connect(n_1a, 0, n_1b, 0)
        g.connect(n_1b, 0, n_1c, 0)
        g.connect(n_1c, 0, n_1d, 0)

        n_data = g.add_node(
            "DeepLook_DataStep_MultiWienerHQS",
            "【手术2a·数据步】保直流 FFT Multi-Wiener",
            (1930, 110),
            (340, 125),
            [("state", "DL_STATE")],
            [("state", "DL_STATE")],
            [0],
            *COL_OPTA,
        )
        n_csff = g.add_node(
            "DeepLook_CSFF_ReparamGH12",
            "【手术2b·CSFF插件】12基零直流 ReparamGH",
            (1930, 270),
            (340, 80),
            [],
            [("csff_plugin", "DL_CSFF")],
            [],
            *COL_OPTA,
        )
        g.connect(n_1d, 0, n_data, 0)
    else:
        n_entry = g.add_node(
            "DeepLook_Entry_BilinearRectify",
            "【原版·入口】双线性直接拉直",
            (980, 110),
            (360, 125),
            [("batch", "DL_BATCH"), ("model_bundle", "DL_MODEL")],
            [("state", "DL_STATE"), ("entry_preview", "IMAGE")],
            [],
            *COL_BASE,
        )
        g.connect(n_in, 0, n_entry, 0)
        g.connect(n_ckpt, 0, n_entry, 1)

        n_data = g.add_node(
            "DeepLook_DataStep_OfficialFGDM",
            "【原版·数据步】FGDM 黑盒卷积步",
            (1930, 110),
            (340, 125),
            [("state", "DL_STATE")],
            [("state", "DL_STATE"), ("data_step_vis", "IMAGE")],
            [0],
            *COL_BASE,
        )
        n_csff = g.add_node(
            "DeepLook_CSFF_OfficialFree3x3",
            "【原版·CSFF插件】自由 3x3 CSFF (3.29M)",
            (1930, 270),
            (340, 80),
            [],
            [("csff_plugin", "DL_CSFF")],
            [],
            *COL_BASE,
        )
        g.connect(n_entry, 0, n_data, 0)

    # Shared Col 3 + Col 4 Backbone (IDENTICAL in 02 and 03!)
    n_shared_unet = g.add_node(
        "DeepLook_Shared_HINUNet_PriorStep",
        "【公共复用·主干】4-Scale HIN+CAB U-Net + Merge + SAM",
        (2320, 110),
        (370, 125),
        [("state", "DL_STATE"), ("csff_plugin", "DL_CSFF")],
        [("state", "DL_STATE"), ("stage_preview", "IMAGE")],
        [],
        *COL_SHARED,
    )
    n_shared_loop = g.add_node(
        "DeepLook_Shared_RemainingStagesLoop",
        "【公共复用·续跑】循环执行剩余展开阶段",
        (2740, 110),
        (370, 125),
        [("state", "DL_STATE"), ("csff_plugin", "DL_CSFF")],
        [("state", "DL_STATE"), ("stage_progression", "IMAGE")],
        [],
        *COL_SHARED,
    )
    g.connect(n_data, 0, n_shared_unet, 0)
    g.connect(n_csff, 0, n_shared_unet, 1)
    g.connect(n_shared_unet, 0, n_shared_loop, 0)
    g.connect(n_csff, 0, n_shared_loop, 1)

    if is_option_a:
        n_h1 = g.add_node(
            "DeepLook_OpA_Head_2DGSSplat",
            "【手术3a】鱼眼雅可比 SO(2) 单次 2DGS",
            (3170, 110),
            (340, 125),
            [("state", "DL_STATE")],
            [("state", "DL_STATE"), ("gs_highpass_vis", "IMAGE")],
            [],
            *COL_OPTA,
        )
        n_h2 = g.add_node(
            "DeepLook_OpA_Head_OrthogonalDCLock",
            "【手术3b】sigma=12 正交直流锁",
            (3545, 110),
            (340, 125),
            [("state", "DL_STATE")],
            [("restored_image", "IMAGE"), ("state", "DL_STATE")],
            [],
            *COL_OPTA,
        )
        g.connect(n_shared_loop, 0, n_h1, 0)
        g.connect(n_h1, 0, n_h2, 0)
        out_head = n_h2
    else:
        n_head = g.add_node(
            "DeepLook_Head_OfficialStage7ORNet",
            "【原版·末端】Stage 7 ORNet 像素尾",
            (3280, 110),
            (360, 125),
            [("state", "DL_STATE")],
            [("restored_image", "IMAGE"), ("state", "DL_STATE"), ("residual_vis", "IMAGE")],
            [],
            *COL_BASE,
        )
        g.connect(n_shared_loop, 0, n_head, 0)
        out_head = n_head

    # Shared Eval Sink
    n_eval = g.add_node(
        "DeepLook_ForensicEvaluator",
        "【通用·评测】光学法医指标卡片",
        (3950, 110),
        (340, 130),
        [("restored_image", "IMAGE"), ("batch", "DL_BATCH")],
        [("error_heatmap", "IMAGE"), ("metrics_card", "IMAGE"), ("metrics_text", "STRING")],
        [tag],
        *COL_SHARED,
    )
    g.connect(out_head, 0, n_eval, 0)
    g.connect(n_in, 0, n_eval, 1)

    p_out = g.add_node("PreviewImage", "最终复原图 (256x256)", (4340, 40), (340, 310), [("images", "IMAGE")], [], [], *COL_SHARED)
    p_card = g.add_node("PreviewImage", "法医指标卡", (3950, 290), (360, 220), [("images", "IMAGE")], [], [], *COL_SHARED)
    p_err = g.add_node("PreviewImage", "误差热力图 |Pred-GT|", (4340, 380), (340, 290), [("images", "IMAGE")], [], [], *COL_SHARED)
    p_prog = g.add_node("PreviewImage", "多阶段展开演化图", (2740, 290), (420, 210), [("images", "IMAGE")], [], [], *branch_col)

    g.connect(out_head, 0, p_out, 0)
    g.connect(n_eval, 1, p_card, 0)
    g.connect(n_eval, 0, p_err, 0)
    g.connect(n_shared_loop, 1, p_prog, 0)

    # Bottom Explanation Strip
    g.add_markdown_note("📖 Col 2 入口说明 & 创新边界", (470, 540), (1400, 310), MD_COL2_A + "\n---\n" + MD_COL2_B, *COL_NOTE)
    g.add_markdown_note("📖 Col 3-4 主干复用与手术红黄灯", (1930, 540), (1180, 310), MD_COL3_UNFOLD, *COL_NOTE)
    g.add_markdown_note("📖 Col 5 末端头 & 核心绿灯创新", (3170, 540), (740, 310), MD_COL5_HEAD, *COL_NOTE)

    g.add_group("Col 1 · 🔵 通用输入 & 权重", (20, 40, 405, 480), "#2b4c7e")
    g.add_group(f"中间流水线 · {tag}（🔵=完全共用U-Net，{'🟢' if is_option_a else '🟠'}=可替换槽位）", (450, 40, 3470, 470), "#1f6f4a" if is_option_a else "#9a4d18")
    g.add_group("Col 6 · 🔵 通用评测 & 预览", (3930, 10, 770, 680), "#2b4c7e")
    return g.to_dict()


def main() -> None:
    workflows = {
        "01_Compare_Baseline_vs_OptionA_Unified.json": build_compare_3band(custom_photo=False),
        "02_Template_Baseline_Official_DGUNet.json": build_single_template(is_option_a=False),
        "03_Template_OptionA_DGUNet_X_Pro.json": build_single_template(is_option_a=True),
        "04_Custom_Photo_Compare_Baseline_vs_OptionA.json": build_compare_3band(custom_photo=True),
    }
    for d in WORKFLOW_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        for fname, wf in workflows.items():
            (d / fname).write_text(json.dumps(wf, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Wrote {d / fname}")


if __name__ == "__main__":
    main()
