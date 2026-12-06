"""Modular ComfyUI Nodes for DeepLook: Maximally Reusable Shared Backbone + Swappable Surgery Slots."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image

from .deeplook_bridge import (
    MODEL_PRESETS,
    SUITE_NAMES,
    batch_to_device,
    chw_to_comfy,
    comfy_to_bchw,
    compute_single_forensic,
    draw_label_banner,
    ensure_batched_case,
    get_cached_suites,
    load_model_bundle,
    make_custom_endo_batch,
    make_false_color_map,
    pil_to_comfy,
    render_metrics_card,
    render_side_by_side_board,
    tensor_chw_to_pil,
)

from model_pureomni_gs import _separable_blur_2d  # noqa: E402
from model_pureomni_gs_v5 import (  # noqa: E402
    _multi_wiener_hqs_step,
    _multi_wiener_rgb,
    _psf2otf,
)


def _strip_from_tensors(
    tensors_bchw: List[torch.Tensor],
    titles: List[str],
    target_hw: Tuple[int, int] = (256, 256),
) -> torch.Tensor:
    """Arrange multiple [1, 3, H, W] tensors into a horizontal labeled preview strip."""
    tiles: List[Image.Image] = []
    th, tw = target_hw
    for t, title in zip(tensors_bchw, titles):
        if t.shape[-2:] != (th, tw):
            t_rs = F.interpolate(t.detach().float().cpu(), size=(th, tw), mode="bilinear", align_corners=False)
        else:
            t_rs = t.detach().float().cpu()
        im = tensor_chw_to_pil(t_rs[0])
        tiles.append(draw_label_banner(im, title))
    pad = 6
    w_tot = sum(im.size[0] for im in tiles) + pad * (len(tiles) + 1)
    h_tot = max(im.size[1] for im in tiles) + 2 * pad
    canvas = Image.new("RGB", (w_tot, h_tot), (16, 18, 24))
    x = pad
    for im in tiles:
        canvas.paste(im, (x, pad))
        x += im.size[0] + pad
    return pil_to_comfy(canvas)


# ==============================================================================
# 1. COMMON INPUT NODES (100% Shared Across Baseline & Option A)
# ==============================================================================

class DeepLook_RealEndoSuiteLoader:
    """Universal loader for RealEndo-v5 ID + 6 OOD benchmark suites (cached)."""

    CATEGORY = "DeepLook/1_Common_Input"
    RETURN_TYPES = ("DL_BATCH", "IMAGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("batch", "sensor_y", "rectified_input", "ground_truth", "case_info")
    FUNCTION = "load_case"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "suite_name": (list(SUITE_NAMES), {"default": "ID_Standard"}),
                "case_idx": ("INT", {"default": 0, "min": 0, "max": 23, "step": 1}),
                "n_cases": ("INT", {"default": 24, "min": 1, "max": 24, "step": 1}),
                "dataset_seed": ("INT", {"default": 2026, "min": 0, "max": 999999, "step": 1}),
            }
        }

    @torch.no_grad()
    def load_case(self, suite_name: str, case_idx: int, n_cases: int, dataset_seed: int):
        suites = get_cached_suites(n_cases=n_cases, dataset_seed=dataset_seed)
        cases = suites[suite_name]
        idx = min(max(0, int(case_idx)), len(cases) - 1)
        case = dict(cases[idx])
        case["suite_name"] = suite_name
        case["case_idx"] = idx
        case["has_gt"] = True
        batched = ensure_batched_case(case)

        y = batched["y"]
        tv = batched["target_valid"].unsqueeze(1)
        rect = (F.grid_sample(y, batched["p_t2s"], mode="bilinear", padding_mode="zeros", align_corners=False) * tv).clamp(0.0, 1.0)
        gt = (batched["x_gt"] * tv).clamp(0.0, 1.0)

        tau_v = float(batched["tau"].item())
        info = f"Suite={suite_name} | case={idx}/{len(cases)-1} | tau={tau_v:.2f} | sensor=128x128 -> target=256x256"
        return (batched, chw_to_comfy(y), chw_to_comfy(rect), chw_to_comfy(gt), info)


class DeepLook_CustomImageToBatch:
    """Convert any ComfyUI IMAGE into a DeepLook DL_BATCH (Real Photo or Simulated Optics)."""

    CATEGORY = "DeepLook/1_Common_Input"
    RETURN_TYPES = ("DL_BATCH", "IMAGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("batch", "sensor_y", "rectified_input", "ground_truth", "case_info")
    FUNCTION = "convert"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE",),
                "tau_defocus": ("FLOAT", {"default": 0.45, "min": 0.12, "max": 0.96, "step": 0.02}),
                "fisheye_k": ("FLOAT", {"default": 1.20, "min": 0.05, "max": 2.50, "step": 0.05}),
                "apply_endo_sim": ("BOOLEAN", {"default": True}),
                "sim_seed": ("INT", {"default": 2026, "min": 0, "max": 999999, "step": 1}),
            }
        }

    @torch.no_grad()
    def convert(self, image: torch.Tensor, tau_defocus: float, fisheye_k: float, apply_endo_sim: bool, sim_seed: int):
        batched = make_custom_endo_batch(
            image_bhwc=image,
            tau_defocus=float(tau_defocus),
            fisheye_k=float(fisheye_k),
            apply_endo_sim=bool(apply_endo_sim),
            custom_seed=int(sim_seed),
        )
        y = batched["y"]
        tv = batched["target_valid"].unsqueeze(1)
        rect = (F.grid_sample(y, batched["p_t2s"], mode="bilinear", padding_mode="zeros", align_corners=False) * tv).clamp(0.0, 1.0)
        gt = (batched["x_gt"] * tv).clamp(0.0, 1.0)
        mode_str = "Simulated RealEndo Optics (GT available)" if apply_endo_sim else "Raw Distorted Photo (No GT)"
        info = f"Mode={mode_str} | tau={tau_defocus:.2f} | fisheye_k={fisheye_k:.2f}"
        return (batched, chw_to_comfy(y), chw_to_comfy(rect), chw_to_comfy(gt), info)


# ==============================================================================
# 2. COMMON MODEL LOADER (100% Shared)
# ==============================================================================

class DeepLook_ModelLoader:
    """Load & cache trained checkpoints (Baseline Official DGUNet vs Option A DGUNet-X-Pro)."""

    CATEGORY = "DeepLook/2_Common_Model"
    RETURN_TYPES = ("DL_MODEL", "STRING")
    RETURN_NAMES = ("model_bundle", "model_summary")
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "model_preset": (list(MODEL_PRESETS.keys()), {"default": "DGUNet_X_Pro_1000"}),
                "device_mode": (["auto_cuda", "cpu"], {"default": "auto_cuda"}),
                "custom_ckpt_path": ("STRING", {"default": "", "multiline": False}),
            }
        }

    def load(self, model_preset: str, device_mode: str, custom_ckpt_path: str):
        bundle = load_model_bundle(model_preset, device_mode=device_mode, custom_ckpt_path=custom_ckpt_path)
        summary = (
            f"{bundle['preset']} | arch={bundle['arch']} | "
            f"params={bundle['n_params']:,} ({bundle['params_m']:.2f}M) | "
            f"device={bundle['device']} | ckpt={bundle['ckpt_path']}"
        )
        return (bundle, summary)


# ==============================================================================
# 3. TRULY SHARED UNFOLDING BACKBONE NODES (Used identically by BOTH Baseline & Option A!)
# ==============================================================================

class DeepLook_Shared_HINUNet_PriorStep:
    """[Shared Backbone] 4-Scale HIN+CAB U-Net + Merge + SAM + Pluggable CSFF prior step."""

    CATEGORY = "DeepLook/3_Shared_Backbone"
    RETURN_TYPES = ("DL_STATE", "IMAGE")
    RETURN_NAMES = ("state", "stage_preview")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "state": ("DL_STATE",),
                "csff_plugin": ("DL_CSFF",),
            }
        }

    @torch.no_grad()
    def run(self, state: Dict[str, Any], csff_plugin: Dict[str, Any]):
        arch = state["arch"]
        new_state = dict(state)
        s_idx = int(state.get("stage_idx", 0))

        if arch == "official_dgunet":
            if csff_plugin["mode"] != "official_free_3x3":
                raise ValueError(
                    f"Official DGUNet expects 'DeepLook_CSFF_OfficialFree3x3', got '{csff_plugin['mode']}'."
                )
            net = state["model_bundle"]["model"].net
            tv = state["tv"]
            x_data = state["x_data"]
            stages = list(state.get("stages", []))

            if s_idx == 0:
                x1 = net.shallow_feat1(x_data)
                feat1, feat_fin1 = net.stage1_encoder(x1)
                res1 = net.stage1_decoder(feat_fin1, feat1)
                x2_samfeats, stage1_img = net.sam12(res1[-1], x_data)
            else:
                x2 = net.basic.shallow_feat2(x_data)
                x2_cat = net.basic.merge12(x2, state["x2_samfeats"])
                feat1, feat_fin1 = net.basic.stage2_encoder(x2_cat, state["feat1"], state["res1"])
                res1 = net.basic.stage2_decoder(feat_fin1, feat1)
                x2_samfeats, stage1_img = net.basic.sam23(res1[-1], x_data)

            stages.append(stage1_img)
            new_state["feat1"] = feat1
            new_state["res1"] = res1
            new_state["x2_samfeats"] = x2_samfeats
            new_state["stage1_img"] = stage1_img
            new_state["cur_img"] = stage1_img
            new_state["stages"] = stages
            new_state["next_stage_idx"] = s_idx + 1
            return (new_state, chw_to_comfy((stage1_img * tv).clamp(0.0, 1.0)))

        if arch == "dgunet_x_pro":
            if csff_plugin["mode"] != "reparam_gh_12":
                raise ValueError(
                    f"DGUNet-X-Pro expects 'DeepLook_CSFF_ReparamGH12', got '{csff_plugin['mode']}'."
                )
            model = state["model_bundle"]["model"]
            X_data = state["x_data"]
            delta_Z, sam_feats, prev_enc, prev_dec = model.stage(
                X_data, s_idx, state.get("prev_sam"), state.get("prev_enc"), state.get("prev_dec")
            )
            Z = X_data + delta_Z
            aux_imgs = list(state.get("aux_imgs", []))
            sv = state["sv"]
            tv = state["tv"]
            if s_idx < model.n_stages - 1:
                d_rgb_s = 0.45 * torch.tanh(model.aux_heads[s_idx](Z))
                d_rgb_s_hp = d_rgb_s - _separable_blur_2d(d_rgb_s, sigma=6.0, radius=8)
                x_s_t = (state["y_clean"] + d_rgb_s_hp).clamp(0.0, 1.25) * sv
                x_t = (
                    F.grid_sample(x_s_t, state["p_t2s_cal"], mode="bilinear", padding_mode="zeros", align_corners=False).clamp(0.0, 1.0)
                    * tv
                )
                aux_imgs.append(x_t)
                prev_vis = x_t
            else:
                prev_vis = state["I_ewa"]

            new_state["Z"] = Z
            new_state["sam_feats"] = sam_feats
            new_state["prev_sam"] = sam_feats
            new_state["prev_enc"] = prev_enc
            new_state["prev_dec"] = prev_dec
            new_state["aux_imgs"] = aux_imgs
            new_state["next_stage_idx"] = s_idx + 1
            return (new_state, chw_to_comfy(prev_vis))

        raise ValueError(f"Unsupported arch '{arch}' in DeepLook_Shared_HINUNet_PriorStep.")


class DeepLook_Shared_RemainingStagesLoop:
    """[Shared Backbone] Loop remaining unfolding stages (Baseline S2..6 / Option A S2..4)."""

    CATEGORY = "DeepLook/3_Shared_Backbone"
    RETURN_TYPES = ("DL_STATE", "IMAGE")
    RETURN_NAMES = ("state", "stage_progression")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "state": ("DL_STATE",),
                "csff_plugin": ("DL_CSFF",),
            }
        }

    @torch.no_grad()
    def run(self, state: Dict[str, Any], csff_plugin: Dict[str, Any]):
        arch = state["arch"]
        new_state = dict(state)

        if arch == "official_dgunet":
            if csff_plugin["mode"] != "official_free_3x3":
                raise ValueError(
                    f"Official DGUNet expects 'DeepLook_CSFF_OfficialFree3x3', got '{csff_plugin['mode']}'."
                )
            net = state["model_bundle"]["model"].net
            img = state["x_in"]
            tv = state["tv"]
            start_s = int(state.get("next_stage_idx", 0))
            stages = list(state.get("stages", []))
            feat1 = state.get("feat1")
            res1 = state.get("res1")
            x2_samfeats = state.get("x2_samfeats")
            stage1_img = state.get("stage1_img")

            for s in range(start_s, net.depth + 1):
                if s == 0:
                    phixsy_1 = net.phi_0(img) - img
                    x1_img = img - net.r0 * net.phit_0(phixsy_1)
                    x1 = net.shallow_feat1(x1_img)
                    feat1, feat_fin1 = net.stage1_encoder(x1)
                    res1 = net.stage1_decoder(feat_fin1, feat1)
                    x2_samfeats, stage1_img = net.sam12(res1[-1], x1_img)
                else:
                    x2_samfeats, stage1_img, feat1, res1 = net.basic(img, stage1_img, feat1, res1, x2_samfeats)
                stages.append(stage1_img)

            picks = [stages[0], stages[min(2, len(stages) - 1)], stages[-1]]
            prog = _strip_from_tensors(
                [(p * tv).clamp(0.0, 1.0) for p in picks],
                ["Stage 1 (FGDM+HIN)", "Stage 3 (Free CSFF)", f"Stage {len(stages)} (Pre-ORNet)"],
                target_hw=(256, 256),
            )
            new_state["feat1"] = feat1
            new_state["res1"] = res1
            new_state["x2_samfeats"] = x2_samfeats
            new_state["stage1_img"] = stage1_img
            new_state["cur_img"] = stage1_img
            new_state["stages"] = stages
            new_state["next_stage_idx"] = net.depth + 1
            return (new_state, prog)

        if arch == "dgunet_x_pro":
            if csff_plugin["mode"] != "reparam_gh_12":
                raise ValueError(
                    f"DGUNet-X-Pro expects 'DeepLook_CSFF_ReparamGH12', got '{csff_plugin['mode']}'."
                )
            model = state["model_bundle"]["model"]
            start_t = int(state.get("next_stage_idx", 0))
            Z = state["Z"]
            prev_sam = state.get("prev_sam")
            prev_enc = state.get("prev_enc")
            prev_dec = state.get("prev_dec")
            sam_feats = state.get("sam_feats", Z)
            aux_imgs = list(state.get("aux_imgs", []))

            F_y_fft = state["F_y_fft"]
            H_otf = state["H_otf"]
            w_m_s = state["w_m_s"]
            sig_bar_norm = state["sig_bar_norm"]
            pad_w = state["pad_w"]
            y_clean = state["y_clean"]
            sv = state["sv"]
            tv = state["tv"]
            p_t2s_cal = state["p_t2s_cal"]

            for t in range(start_t, model.n_stages):
                rho_t = (
                    F.softplus(model.mu_param[t]) + F.softplus(model.lam_param[t]) * sig_bar_norm.unsqueeze(1)
                ).clamp_min(1e-3)
                X_data = _multi_wiener_hqs_step(Z, F_y_fft, H_otf, w_m_s, rho_t, pad=pad_w)
                delta_Z, sam_feats, prev_enc, prev_dec = model.stage(X_data, t, prev_sam, prev_enc, prev_dec)
                prev_sam = sam_feats
                Z = X_data + delta_Z
                if t < model.n_stages - 1:
                    d_rgb_s = 0.45 * torch.tanh(model.aux_heads[t](Z))
                    d_rgb_s_hp = d_rgb_s - _separable_blur_2d(d_rgb_s, sigma=6.0, radius=8)
                    x_s_t = (y_clean + d_rgb_s_hp).clamp(0.0, 1.25) * sv
                    x_t = (
                        F.grid_sample(x_s_t, p_t2s_cal, mode="bilinear", padding_mode="zeros", align_corners=False).clamp(0.0, 1.0)
                        * tv
                    )
                    aux_imgs.append(x_t)

            show_imgs = aux_imgs[:3] if aux_imgs else [state["I_ewa"]]
            prog = _strip_from_tensors(
                show_imgs,
                [f"Stage {i+1} (MW-HQS+GH)" for i in range(len(show_imgs))],
                target_hw=(256, 256),
            )
            new_state["Z"] = Z
            new_state["sam_feats"] = sam_feats
            new_state["prev_sam"] = prev_sam
            new_state["prev_enc"] = prev_enc
            new_state["prev_dec"] = prev_dec
            new_state["aux_imgs"] = aux_imgs
            new_state["next_stage_idx"] = model.n_stages
            return (new_state, prog)

        raise ValueError(f"Unsupported arch '{arch}' in DeepLook_Shared_RemainingStagesLoop.")


# ==============================================================================
# 4. BASELINE SWAPPABLE NODES (Orange - Replaced by Option A)
# ==============================================================================

class DeepLook_Entry_BilinearRectify:
    """[Baseline Slot A] Fixed bilinear fisheye rectification + target mask."""

    CATEGORY = "DeepLook/4_Baseline_Swappable"
    RETURN_TYPES = ("DL_STATE", "IMAGE")
    RETURN_NAMES = ("state", "entry_preview")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "batch": ("DL_BATCH",),
                "model_bundle": ("DL_MODEL",),
            }
        }

    @torch.no_grad()
    def run(self, batch: Dict[str, Any], model_bundle: Dict[str, Any]):
        if model_bundle["arch"] != "official_dgunet":
            raise ValueError(
                f"Baseline Entry expects arch='official_dgunet', got '{model_bundle['arch']}'. "
                "Select 'Official_DGUNet_1000' in DeepLook_ModelLoader."
            )
        device = model_bundle["device"]
        bi = batch_to_device(batch, device)
        tv = bi["target_valid"]
        if tv.ndim == 3:
            tv = tv.unsqueeze(1)
        x_in = F.grid_sample(bi["y"], bi["p_t2s"], mode="bilinear", padding_mode="zeros", align_corners=False) * tv
        state = {
            "arch": "official_dgunet",
            "model_bundle": model_bundle,
            "bi": bi,
            "tv": tv,
            "x_in": x_in,
            "cur_img": x_in,
            "stages": [],
            "next_stage_idx": 0,
        }
        return (state, chw_to_comfy(x_in))


class DeepLook_DataStep_OfficialFGDM:
    """[Baseline Data Step] Official DGUNet black-box convolutional FGDM (Phi, Phi^T, r)."""

    CATEGORY = "DeepLook/4_Baseline_Swappable"
    RETURN_TYPES = ("DL_STATE", "IMAGE")
    RETURN_NAMES = ("state", "data_step_vis")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "state": ("DL_STATE",),
                "stage_idx": ("INT", {"default": 0, "min": 0, "max": 5, "step": 1}),
            }
        }

    @torch.no_grad()
    def run(self, state: Dict[str, Any], stage_idx: int):
        if state["arch"] != "official_dgunet":
            raise ValueError(f"Expected Official DGUNet state, got '{state['arch']}'.")
        net = state["model_bundle"]["model"].net
        img = state["x_in"]
        tv = state["tv"]
        s_idx = int(stage_idx)
        if s_idx == 0:
            phixsy = net.phi_0(img) - img
            x_data = img - net.r0 * net.phit_0(phixsy)
        else:
            prev_img = state["stage1_img"]
            phixsy = net.basic.phi_1(prev_img) - img
            x_data = prev_img - net.basic.r1 * net.basic.phit_1(phixsy)

        new_state = dict(state)
        new_state["x_data"] = x_data
        new_state["stage_idx"] = s_idx
        return (new_state, chw_to_comfy((x_data * tv).clamp(0.0, 1.0)))


class DeepLook_CSFF_OfficialFree3x3:
    """[Baseline CSFF Plugin] Selects Official DGUNet Free 3x3 CSFF (3.29M)."""

    CATEGORY = "DeepLook/4_Baseline_Swappable"
    RETURN_TYPES = ("DL_CSFF",)
    RETURN_NAMES = ("csff_plugin",)
    FUNCTION = "select"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {"required": {}}

    def select(self):
        return ({"mode": "official_free_3x3", "label": "Official Free 3x3 CSFF (3.29M)"},)


class DeepLook_Head_OfficialStage7ORNet:
    """[Baseline Slot C] Official DGUNet Stage 7 ORNet pixel tail."""

    CATEGORY = "DeepLook/4_Baseline_Swappable"
    RETURN_TYPES = ("IMAGE", "DL_STATE", "IMAGE")
    RETURN_NAMES = ("restored_image", "state", "residual_vis")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {"required": {"state": ("DL_STATE",)}}

    @torch.no_grad()
    def run(self, state: Dict[str, Any]):
        if state["arch"] != "official_dgunet":
            raise ValueError(f"Expected state from Official DGUNet Unfold, got '{state['arch']}'.")
        net = state["model_bundle"]["model"].net
        img = state["x_in"]
        tv = state["tv"]
        stage1_img = state["stage1_img"]
        x2_samfeats = state["x2_samfeats"]

        phixsy_7 = net.phi_6(stage1_img) - img
        x7_img = stage1_img - net.r6 * net.phit_6(phixsy_7)
        x7 = net.shallow_feat7(x7_img)
        x7_cat = net.concat67(torch.cat([x7, x2_samfeats], 1))
        stage7_img = net.tail(x7_cat) + img
        x_hat = (stage7_img * tv).clamp(0.0, 1.0)

        res_vis = ((0.5 + 3.0 * (x_hat - img)) * tv).clamp(0.0, 1.0)
        new_state = dict(state)
        new_state["x_hat"] = x_hat
        return (chw_to_comfy(x_hat), new_state, chw_to_comfy(res_vis))


# ==============================================================================
# 5. OPTION A FINE-GRAINED SURGERY NODES (Green - Step-by-Step Dissection)
# ==============================================================================

class DeepLook_OpA_M0_Photometric:
    """[Option A Step 1a] Closed-form 4-DOF Log-Polynomial Flat-Field + 2x2 Haar MAD + Glint Mask."""

    CATEGORY = "DeepLook/5_OptionA_Surgery"
    RETURN_TYPES = ("DL_STATE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("state", "y_clean_preview", "noise_glint_vis")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "batch": ("DL_BATCH",),
                "model_bundle": ("DL_MODEL",),
            }
        }

    @torch.no_grad()
    def run(self, batch: Dict[str, Any], model_bundle: Dict[str, Any]):
        if model_bundle["arch"] != "dgunet_x_pro":
            raise ValueError(
                f"Option A M0 expects arch='dgunet_x_pro', got '{model_bundle['arch']}'. "
                "Select 'DGUNet_X_Pro_1000' in DeepLook_ModelLoader."
            )
        device = model_bundle["device"]
        model = model_bundle["model"]
        bi = batch_to_device(batch, device)

        y_raw = bi["y"]
        er_s_in = bi["er_s"]
        er_s = er_s_in.permute(0, 3, 1, 2) if er_s_in.shape[-1] == 2 else er_s_in
        r_s_1 = bi["r_s"].unsqueeze(1) if bi["r_s"].ndim == 3 else bi["r_s"]
        sv = bi["sensor_valid"].unsqueeze(1) if bi["sensor_valid"].ndim == 3 else bi["sensor_valid"]
        tv = bi["target_valid"].unsqueeze(1) if bi["target_valid"].ndim == 3 else bi["target_valid"]
        _, _, hs, ws = y_raw.shape
        ht, wt = tv.shape[-2:]

        m0 = model.module0(y_raw, sv, r_s_1)
        y_clean = m0["y_clean"]
        w_sat = m0["w_sat"]
        sigma_calib = m0["sigma_calib"]
        m_spec = m0["m_spec"]

        sig_vis = make_false_color_map(sigma_calib[0], scale=0.04).unsqueeze(0)
        spec_vis = make_false_color_map(m_spec[0], scale=1.0).unsqueeze(0)
        diag_vis = _strip_from_tensors(
            [sig_vis, spec_vis],
            ["Haar MAD sigma_calib", "Specular Glint m_spec"],
            target_hw=(192, 192),
        )

        state = {
            "arch": "dgunet_x_pro",
            "model_bundle": model_bundle,
            "bi": bi,
            "hs": hs,
            "ws": ws,
            "ht": ht,
            "wt": wt,
            "y_raw": y_raw,
            "H_0": bi["H_0"],
            "p_t2s": bi["p_t2s"],
            "u_s2t": bi["u_s2t"],
            "er_s_in": er_s_in,
            "er_s": er_s,
            "r_s_1": r_s_1,
            "sv": sv,
            "tv": tv,
            "y_clean": y_clean,
            "w_sat": w_sat,
            "sigma_calib": sigma_calib,
            "m_spec": m_spec,
        }
        return (state, chw_to_comfy(y_clean), diag_vis)


class DeepLook_OpA_R2IsolatedRouter:
    """[Option A Step 1b] r^2-Isolated 16x16 Top-2 Feathered Optical Regime Router."""

    CATEGORY = "DeepLook/5_OptionA_Surgery"
    RETURN_TYPES = ("DL_STATE", "IMAGE")
    RETURN_NAMES = ("state", "router_regime_vis")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {"required": {"state": ("DL_STATE",)}}

    @torch.no_grad()
    def run(self, state: Dict[str, Any]):
        if state["arch"] != "dgunet_x_pro":
            raise ValueError(f"Expected DGUNet-X-Pro state, got '{state['arch']}'.")
        model = state["model_bundle"]["model"]
        hs, ws = state["hs"], state["ws"]
        r_s_1 = state["r_s_1"]
        sigma_calib = state["sigma_calib"]
        m_spec = state["m_spec"]

        h0_lum, sr0, st0 = model._unpack_nominal_h0(state["H_0"], state["er_s_in"])
        inv_map = torch.cat([
            r_s_1 * r_s_1,
            torch.log((sr0 / st0.clamp_min(1e-3)).clamp(0.2, 5.0)),
            torch.log10((sigma_calib + 1e-4).reciprocal().clamp(1.0, 500.0)),
            m_spec,
        ], dim=1)
        tile_inv = F.avg_pool2d(inv_map, 8)
        logits = model.tile_router(tile_inv.permute(0, 2, 3, 1))
        probs = F.softmax(logits, dim=-1)
        _, top2_idx = torch.topk(probs, k=2, dim=-1)
        hard_mask = torch.zeros_like(probs).scatter_(-1, top2_idx, 1.0)
        sparse_w = probs * hard_mask
        sparse_w = sparse_w / sparse_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        w_grid = sparse_w.permute(0, 3, 1, 2)
        w_m_s = F.interpolate(w_grid, size=(hs, ws), mode="bilinear", align_corners=False).unsqueeze(2)

        top_reg = torch.argmax(w_m_s[0, :, 0], dim=0, keepdim=True).float() / 3.0
        reg_vis = make_false_color_map(top_reg, scale=1.0).unsqueeze(0)
        reg_card = _strip_from_tensors([reg_vis], ["r^2-Isolated Top-2 Regime Map"], target_hw=(192, 192))

        new_state = dict(state)
        new_state["h0_lum"] = h0_lum
        new_state["sr0"] = sr0
        new_state["st0"] = st0
        new_state["w_m_s"] = w_m_s
        return (new_state, reg_card)


class DeepLook_OpA_SimplexPSF_Warp:
    """[Option A Step 1c] Simplex Blind-Fallback PSF (1-a)*h_nom + a*h_blind + +/-0.045 Warp + I_ewa."""

    CATEGORY = "DeepLook/5_OptionA_Surgery"
    RETURN_TYPES = ("DL_STATE", "IMAGE")
    RETURN_NAMES = ("state", "i_ewa_anchor")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {"required": {"state": ("DL_STATE",)}}

    @torch.no_grad()
    def run(self, state: Dict[str, Any]):
        if state["arch"] != "dgunet_x_pro":
            raise ValueError(f"Expected DGUNet-X-Pro state, got '{state['arch']}'.")
        model = state["model_bundle"]["model"]
        b = state["y_raw"].shape[0]
        hs, ws = state["hs"], state["ws"]
        sv, tv = state["sv"], state["tv"]
        w_m_s = state["w_m_s"]
        y_clean = state["y_clean"]
        sr0, st0 = state["sr0"], state["st0"]
        sigma_calib = state["sigma_calib"]
        m_spec = state["m_spec"]
        p_t2s, u_s2t = state["p_t2s"], state["u_s2t"]

        w_sv = w_m_s * sv.unsqueeze(1)
        w_den = w_sv.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-5)
        h_nom = (w_sv * state["h0_lum"].unsqueeze(1)).sum(dim=(-2, -1)) / w_den.squeeze(-1).squeeze(-1)

        y_hf = y_clean - _separable_blur_2d(y_clean, sigma=1.5, radius=3)
        y_hf_abs = y_hf.abs().mean(dim=1, keepdim=True)
        y_mf_abs = (y_clean - _separable_blur_2d(y_clean, sigma=3.0, radius=5)).abs().mean(dim=1, keepdim=True)
        sharp_ratio = (y_hf_abs / (y_mf_abs + 1e-4)).clamp(0.0, 2.0)

        psf_ctx = torch.cat([y_clean, y_hf_abs, y_mf_abs, sharp_ratio, sigma_calib, sr0, st0], dim=1)
        psf_stats = (w_sv * psf_ctx.unsqueeze(1)).sum(dim=(-2, -1)) / w_den.squeeze(-1).squeeze(-1)
        psf_in = torch.cat([psf_stats, h_nom[:, :, 12:13]], dim=-1)
        h_blind = F.softmax(
            model.base_gauss_logits.to(dtype=y_clean.dtype) + 2.5 * torch.tanh(model.psf_blind_mlp(psf_in)),
            dim=-1,
        )
        alpha_mix = torch.sigmoid(model.psf_mix_mlp(psf_in))
        h_m = ((1.0 - alpha_mix) * h_nom + alpha_mix * h_blind).view(b, 4, 5, 5)

        warp_in = torch.cat([sr0, st0, state["r_s_1"], sigma_calib, m_spec, y_clean, y_hf], dim=1)
        dw_s = _separable_blur_2d(model.warp_net(warp_in), sigma=3.0, radius=4)
        dw_t = F.grid_sample(dw_s, p_t2s, mode="bilinear", padding_mode="border", align_corners=False)
        p_t2s_cal = (p_t2s + 0.045 * torch.tanh(dw_t).permute(0, 2, 3, 1)).clamp(-1.05, 1.05)
        u_s2t_cal = (u_s2t - 0.045 * torch.tanh(dw_s).permute(0, 2, 3, 1)).clamp(-1.05, 1.05)

        I_ewa = F.grid_sample(y_clean, p_t2s_cal, mode="bilinear", padding_mode="zeros", align_corners=False).clamp(0.0, 1.25) * tv

        pad_w = 8
        hp, wp = hs + 2 * pad_w, ws + 2 * pad_w
        H_otf = _psf2otf(h_m, (hp, wp))

        new_state = dict(state)
        new_state["h_m"] = h_m
        new_state["alpha_mix"] = alpha_mix
        new_state["p_t2s_cal"] = p_t2s_cal
        new_state["u_s2t_cal"] = u_s2t_cal
        new_state["I_ewa"] = I_ewa
        new_state["pad_w"] = pad_w
        new_state["H_otf"] = H_otf
        return (new_state, chw_to_comfy(I_ewa))


class DeepLook_OpA_MultiWienerStem:
    """[Option A Step 1d] RGB Multi-Wiener Preview + 12-ch Sensor Feature ReparamGH Stem."""

    CATEGORY = "DeepLook/5_OptionA_Surgery"
    RETURN_TYPES = ("DL_STATE", "IMAGE")
    RETURN_NAMES = ("state", "wiener_preview")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {"required": {"state": ("DL_STATE",)}}

    @torch.no_grad()
    def run(self, state: Dict[str, Any]):
        if state["arch"] != "dgunet_x_pro":
            raise ValueError(f"Expected DGUNet-X-Pro state, got '{state['arch']}'.")
        model = state["model_bundle"]["model"]
        sv = state["sv"]
        sigma_calib = state["sigma_calib"]
        y_clean = state["y_clean"]
        H_otf = state["H_otf"]
        w_m_s = state["w_m_s"]
        pad_w = state["pad_w"]

        sig_bar_norm = (
            (sigma_calib * sv).sum(dim=(2, 3), keepdim=True) / sv.sum(dim=(2, 3), keepdim=True).clamp_min(1.0) / 0.01
        ).clamp(0.05, 10.0)
        rho_rgb = F.softplus(model.rgb_rho_mu) + F.softplus(model.rgb_rho_lam) * sig_bar_norm.unsqueeze(1)
        y_wiener = _multi_wiener_rgb(y_clean, H_otf, w_m_s, rho_rgb, pad=pad_w) * sv
        y_w_res = (y_wiener - y_clean) * sv

        stem_in_map = torch.cat([y_clean, y_w_res, sigma_calib, state["m_spec"], state["sr0"], state["st0"], state["er_s"]], dim=1)
        F_y = model.stem_out(model.stem_gh(model.stem_in(stem_in_map)))
        F_y_fft = torch.fft.rfft2(F.pad(F_y.float(), (pad_w, pad_w, pad_w, pad_w), mode="reflect")).unsqueeze(1)

        new_state = dict(state)
        new_state["sig_bar_norm"] = sig_bar_norm
        new_state["y_wiener"] = y_wiener
        new_state["y_w_res"] = y_w_res
        new_state["F_y"] = F_y
        new_state["F_y_fft"] = F_y_fft
        new_state["Z"] = F_y
        new_state["sam_feats"] = F_y
        new_state["prev_sam"] = None
        new_state["prev_enc"] = None
        new_state["prev_dec"] = None
        new_state["aux_imgs"] = []
        new_state["next_stage_idx"] = 0
        return (new_state, chw_to_comfy(y_wiener))


class DeepLook_DataStep_MultiWienerHQS:
    """[Option A Data Step] DC-Preserving (Gain(0)=1) 144^2 rfft2 Multi-Wiener HQS Subproblem."""

    CATEGORY = "DeepLook/5_OptionA_Surgery"
    RETURN_TYPES = ("DL_STATE",)
    RETURN_NAMES = ("state",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "state": ("DL_STATE",),
                "stage_idx": ("INT", {"default": 0, "min": 0, "max": 3, "step": 1}),
            }
        }

    @torch.no_grad()
    def run(self, state: Dict[str, Any], stage_idx: int):
        if state["arch"] != "dgunet_x_pro":
            raise ValueError(f"Expected DGUNet-X-Pro state, got '{state['arch']}'.")
        model = state["model_bundle"]["model"]
        t = int(stage_idx)
        rho_t = (
            F.softplus(model.mu_param[t]) + F.softplus(model.lam_param[t]) * state["sig_bar_norm"].unsqueeze(1)
        ).clamp_min(1e-3)
        X_data = _multi_wiener_hqs_step(
            state["Z"], state["F_y_fft"], state["H_otf"], state["w_m_s"], rho_t, pad=state["pad_w"]
        )
        new_state = dict(state)
        new_state["x_data"] = X_data
        new_state["stage_idx"] = t
        return (new_state,)


class DeepLook_CSFF_ReparamGH12:
    """[Option A CSFF Plugin] Selects 12-Basis Zero-DC ReparamGH-CSFF + SafeMerge/FiLM."""

    CATEGORY = "DeepLook/5_OptionA_Surgery"
    RETURN_TYPES = ("DL_CSFF",)
    RETURN_NAMES = ("csff_plugin",)
    FUNCTION = "select"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {"required": {}}

    def select(self):
        return ({"mode": "reparam_gh_12", "label": "12-Basis Zero-DC ReparamGH-CSFF + FiLM/SafeMerge"},)


class DeepLook_OpA_Head_2DGSSplat:
    """[Option A Step 3a] Single-Render Fisheye-Jacobian J_t2s + Polar SO(2) Continuous 2DGS Splat."""

    CATEGORY = "DeepLook/5_OptionA_Surgery"
    RETURN_TYPES = ("DL_STATE", "IMAGE")
    RETURN_NAMES = ("state", "gs_highpass_vis")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {"required": {"state": ("DL_STATE",)}}

    @torch.no_grad()
    def run(self, state: Dict[str, Any]):
        if state["arch"] != "dgunet_x_pro":
            raise ValueError(f"Expected DGUNet-X-Pro state, got '{state['arch']}'.")
        model = state["model_bundle"]["model"]
        hs, ws = state["hs"], state["ws"]
        ht, wt = state["ht"], state["wt"]
        tv = state["tv"]
        p_t2s_cal = state["p_t2s_cal"]
        Z = state["Z"]
        b = Z.shape[0]

        er_1x, er_2x = model._get_target_polar(ht, wt, Z.device, Z.dtype)
        sig_t = F.grid_sample(state["sigma_calib"], p_t2s_cal, mode="bilinear", padding_mode="border", align_corners=False)
        mspec_t = F.grid_sample(state["m_spec"], p_t2s_cal, mode="bilinear", padding_mode="zeros", align_corners=False)

        Z_out = Z + model.sam_out_scale * state["sam_feats"]
        O_rgb_hp, T_final = model.gs_head(
            Z_out, state["y_w_res"], p_t2s_cal, er_1x.expand(b, -1, -1, -1), er_2x.expand(b, -1, -1, -1), sig_t, mspec_t, (hs, ws)
        )
        hp_vis = ((0.5 + 3.0 * O_rgb_hp) * tv).clamp(0.0, 1.0)

        new_state = dict(state)
        new_state["O_rgb_hp"] = O_rgb_hp
        new_state["T_final_mean"] = float(((T_final * tv).sum() / tv.sum().clamp_min(1.0)).item())
        return (new_state, chw_to_comfy(hp_vis))


class DeepLook_OpA_Head_OrthogonalDCLock:
    """[Option A Step 3b] Terminal Orthogonal sigma=12 DC Lock: x_hat = clamp((I_ewa + O_rgb_hp) * tv)."""

    CATEGORY = "DeepLook/5_OptionA_Surgery"
    RETURN_TYPES = ("IMAGE", "DL_STATE")
    RETURN_NAMES = ("restored_image", "state")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {"required": {"state": ("DL_STATE",)}}

    @torch.no_grad()
    def run(self, state: Dict[str, Any]):
        if state["arch"] != "dgunet_x_pro":
            raise ValueError(f"Expected DGUNet-X-Pro state, got '{state['arch']}'.")
        tv = state["tv"]
        x_hat = ((state["I_ewa"] + state["O_rgb_hp"]) * tv).clamp(0.0, 1.0)
        new_state = dict(state)
        new_state["x_hat"] = x_hat
        return (chw_to_comfy(x_hat), new_state)


# ==============================================================================
# 6. BACKWARD-COMPATIBLE COARSE NODES (Kept for existing scripts/graphs)
# ==============================================================================

class DeepLook_Entry_LogPhotometricM0:
    """[Option A Coarse Entry] Combined M0 + Router + Simplex PSF + Wiener Stem."""

    CATEGORY = "DeepLook/5_OptionA_Surgery"
    RETURN_TYPES = ("DL_STATE", "IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("state", "m0_flatfield_clean", "m0_i_ewa_anchor", "m0_wiener_preview", "m0_diagnostics_vis")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {"required": {"batch": ("DL_BATCH",), "model_bundle": ("DL_MODEL",)}}

    @torch.no_grad()
    def run(self, batch: Dict[str, Any], model_bundle: Dict[str, Any]):
        st, y_cl, ng_vis = DeepLook_OpA_M0_Photometric().run(batch, model_bundle)
        st, r_vis = DeepLook_OpA_R2IsolatedRouter().run(st)
        st, i_ewa = DeepLook_OpA_SimplexPSF_Warp().run(st)
        st, wiener = DeepLook_OpA_MultiWienerStem().run(st)
        diag = _strip_from_tensors(
            [
                make_false_color_map(st["sigma_calib"][0], scale=0.04).unsqueeze(0),
                make_false_color_map(st["m_spec"][0], scale=1.0).unsqueeze(0),
                make_false_color_map((torch.argmax(st["w_m_s"][0, :, 0], dim=0, keepdim=True).float() / 3.0), scale=1.0).unsqueeze(0),
            ],
            ["Haar MAD sigma_calib", "Specular m_spec", f"Top-2 Router (alpha={float(st['alpha_mix'].mean().item()):.2f})"],
            target_hw=(256, 256),
        )
        return (st, y_cl, i_ewa, wiener, diag)


class DeepLook_Unfold_OfficialDGUNet:
    """[Baseline Coarse Unfold] Official DGUNet Stages 1..6."""

    CATEGORY = "DeepLook/4_Baseline_Swappable"
    RETURN_TYPES = ("DL_STATE", "IMAGE")
    RETURN_NAMES = ("state", "stage_progression")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {"required": {"state": ("DL_STATE",)}}

    @torch.no_grad()
    def run(self, state: Dict[str, Any]):
        csff = DeepLook_CSFF_OfficialFree3x3().select()[0]
        return DeepLook_Shared_RemainingStagesLoop().run(state, csff)


class DeepLook_Unfold_DGUNetX_MultiWienerGH:
    """[Option A Coarse Unfold] K=4 Multi-Wiener HQS + Shared DGUNetXStage."""

    CATEGORY = "DeepLook/5_OptionA_Surgery"
    RETURN_TYPES = ("DL_STATE", "IMAGE")
    RETURN_NAMES = ("state", "stage_progression")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {"required": {"state": ("DL_STATE",)}}

    @torch.no_grad()
    def run(self, state: Dict[str, Any]):
        csff = DeepLook_CSFF_ReparamGH12().select()[0]
        return DeepLook_Shared_RemainingStagesLoop().run(state, csff)


class DeepLook_Head_Continuous2DGS:
    """[Option A Coarse Head] 2DGS Splat + Orthogonal DC Lock."""

    CATEGORY = "DeepLook/5_OptionA_Surgery"
    RETURN_TYPES = ("IMAGE", "DL_STATE", "IMAGE")
    RETURN_NAMES = ("restored_image", "state", "gs_highpass_vis")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {"required": {"state": ("DL_STATE",)}}

    @torch.no_grad()
    def run(self, state: Dict[str, Any]):
        st, hp_vis = DeepLook_OpA_Head_2DGSSplat().run(state)
        out_img, st = DeepLook_OpA_Head_OrthogonalDCLock().run(st)
        return (out_img, st, hp_vis)


# ==============================================================================
# 7. COMMON RUNNER & EVALUATION SINK (100% Shared)
# ==============================================================================

class DeepLook_UnifiedRunner:
    """One-node universal runner supporting Official_DGUNet, DGUNet-X-Pro, and PureOmni-GS v5.1."""

    CATEGORY = "DeepLook/6_Common_Eval"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("restored_image", "run_info")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {"required": {"batch": ("DL_BATCH",), "model_bundle": ("DL_MODEL",)}}

    @torch.no_grad()
    def run(self, batch: Dict[str, Any], model_bundle: Dict[str, Any]):
        device = model_bundle["device"]
        model = model_bundle["model"]
        bi = batch_to_device(batch, device)
        out = model(bi)
        tv = bi["target_valid"]
        if tv.ndim == 3:
            tv = tv.unsqueeze(1)
        x_hat = (out["x_hat"] * tv).clamp(0.0, 1.0)
        info = f"Preset={model_bundle['preset']} | arch={model_bundle['arch']} | params={model_bundle['params_m']:.2f}M"
        return (chw_to_comfy(x_hat), info)


class DeepLook_ForensicEvaluator:
    """Universal forensic evaluator (PSNR, SSIM, L/C/S, edge_mse, radial bias, error map)."""

    CATEGORY = "DeepLook/6_Common_Eval"
    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("error_heatmap", "metrics_card", "metrics_text")
    FUNCTION = "evaluate"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "restored_image": ("IMAGE",),
                "batch": ("DL_BATCH",),
                "label": ("STRING", {"default": "Model", "multiline": False}),
            }
        }

    @torch.no_grad()
    def evaluate(self, restored_image: torch.Tensor, batch: Dict[str, Any], label: str):
        pred_bchw = comfy_to_bchw(restored_image[:1], torch.device("cpu"))
        has_gt = bool(batch.get("has_gt", True))
        metrics = compute_single_forensic(pred_bchw, batch)

        tv = batch["target_valid"].cpu()
        if tv.ndim == 3:
            tv = tv.unsqueeze(1)
        gt = batch["x_gt"].cpu()
        if gt.ndim == 3:
            gt = gt.unsqueeze(0)
        err_1hw = ((pred_bchw[0] - gt[0]).abs().mean(dim=0, keepdim=True) * tv[0])
        err_rgb = make_false_color_map(err_1hw, scale=0.18)
        err_vis = pil_to_comfy(draw_label_banner(tensor_chw_to_pil(err_rgb), f"{label} |Pred-GT| (0..0.18)"))
        card = render_metrics_card(
            f"{label} | {batch.get('suite_name', 'Suite')} #{int(batch.get('case_idx', 0))}",
            metrics,
            has_gt=has_gt,
        )

        if has_gt:
            txt = (
                f"[{label}] Suite={batch.get('suite_name', 'Suite')} #{int(batch.get('case_idx', 0))} | "
                f"PSNR={metrics['PSNR']:.4f} dB | SSIM={metrics['SSIM']:.4f} | "
                f"L={metrics['L']:.4f}, C={metrics['C']:.4f}, S={metrics['S']:.4f} | "
                f"edge_mse={metrics['edge_mse']:.3f} | smth_mse={metrics['smth_mse']:.3f} | "
                f"r_in={metrics['r_in']:.3f}, r_out={metrics['r_out']:.3f}, b_in={metrics['b_in']:+.5f}, b_out={metrics['b_out']:+.5f}"
            )
        else:
            txt = f"[{label}] Real Photo Mode (No GT) | gmag={metrics['gmag']:.5f}"
        return (err_vis, card, txt)


class DeepLook_SideBySideBoard:
    """Universal 2x4 side-by-side comparison plate with zoomed capillary ROIs & error maps."""

    CATEGORY = "DeepLook/6_Common_Eval"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("comparison_board", "summary_text")
    FUNCTION = "render"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "batch": ("DL_BATCH",),
                "baseline_image": ("IMAGE",),
                "option_a_image": ("IMAGE",),
                "baseline_label": ("STRING", {"default": "Official DGUNet (17.33M)", "multiline": False}),
                "option_a_label": ("STRING", {"default": "DGUNet-X-Pro (7.34M)", "multiline": False}),
                "zoom_scale": ("INT", {"default": 4, "min": 2, "max": 6, "step": 1}),
            }
        }

    @torch.no_grad()
    def render(
        self,
        batch: Dict[str, Any],
        baseline_image: torch.Tensor,
        option_a_image: torch.Tensor,
        baseline_label: str,
        option_a_label: str,
        zoom_scale: int,
    ):
        base_bchw = comfy_to_bchw(baseline_image[:1], torch.device("cpu"))
        opt_bchw = comfy_to_bchw(option_a_image[:1], torch.device("cpu"))
        return render_side_by_side_board(
            batch=batch,
            base_bchw=base_bchw,
            opt_bchw=opt_bchw,
            baseline_label=baseline_label,
            option_a_label=option_a_label,
            zoom_scale=int(zoom_scale),
        )


NODE_CLASS_MAPPINGS = {
    "DeepLook_RealEndoSuiteLoader": DeepLook_RealEndoSuiteLoader,
    "DeepLook_CustomImageToBatch": DeepLook_CustomImageToBatch,
    "DeepLook_ModelLoader": DeepLook_ModelLoader,
    "DeepLook_Shared_HINUNet_PriorStep": DeepLook_Shared_HINUNet_PriorStep,
    "DeepLook_Shared_RemainingStagesLoop": DeepLook_Shared_RemainingStagesLoop,
    "DeepLook_Entry_BilinearRectify": DeepLook_Entry_BilinearRectify,
    "DeepLook_DataStep_OfficialFGDM": DeepLook_DataStep_OfficialFGDM,
    "DeepLook_CSFF_OfficialFree3x3": DeepLook_CSFF_OfficialFree3x3,
    "DeepLook_Head_OfficialStage7ORNet": DeepLook_Head_OfficialStage7ORNet,
    "DeepLook_OpA_M0_Photometric": DeepLook_OpA_M0_Photometric,
    "DeepLook_OpA_R2IsolatedRouter": DeepLook_OpA_R2IsolatedRouter,
    "DeepLook_OpA_SimplexPSF_Warp": DeepLook_OpA_SimplexPSF_Warp,
    "DeepLook_OpA_MultiWienerStem": DeepLook_OpA_MultiWienerStem,
    "DeepLook_DataStep_MultiWienerHQS": DeepLook_DataStep_MultiWienerHQS,
    "DeepLook_CSFF_ReparamGH12": DeepLook_CSFF_ReparamGH12,
    "DeepLook_OpA_Head_2DGSSplat": DeepLook_OpA_Head_2DGSSplat,
    "DeepLook_OpA_Head_OrthogonalDCLock": DeepLook_OpA_Head_OrthogonalDCLock,
    "DeepLook_Entry_LogPhotometricM0": DeepLook_Entry_LogPhotometricM0,
    "DeepLook_Unfold_OfficialDGUNet": DeepLook_Unfold_OfficialDGUNet,
    "DeepLook_Unfold_DGUNetX_MultiWienerGH": DeepLook_Unfold_DGUNetX_MultiWienerGH,
    "DeepLook_Head_Continuous2DGS": DeepLook_Head_Continuous2DGS,
    "DeepLook_UnifiedRunner": DeepLook_UnifiedRunner,
    "DeepLook_ForensicEvaluator": DeepLook_ForensicEvaluator,
    "DeepLook_SideBySideBoard": DeepLook_SideBySideBoard,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DeepLook_RealEndoSuiteLoader": "【通用·输入】RealEndo 7套压测集加载 (Suite Loader)",
    "DeepLook_CustomImageToBatch": "【通用·输入】自定义照片转光学Batch (Custom Image)",
    "DeepLook_ModelLoader": "【通用·权重】模型权重加载器 (Checkpoint Loader)",
    "DeepLook_Shared_HINUNet_PriorStep": "【公共复用·主干】4-Scale HIN+CAB U-Net + Merge + SAM 先验步",
    "DeepLook_Shared_RemainingStagesLoop": "【公共复用·续跑】循环执行剩余展开阶段 (Base S2..6 / OptA S2..4)",
    "DeepLook_Entry_BilinearRectify": "【原版·入口】双线性直接拉直 (无平场/无盲噪)",
    "DeepLook_DataStep_OfficialFGDM": "【原版·数据步】FGDM 黑盒卷积梯度步 (Phi, Phi^T, r)",
    "DeepLook_CSFF_OfficialFree3x3": "【原版·CSFF插件】自由 3x3 卷积融合 (3.29M)",
    "DeepLook_Head_OfficialStage7ORNet": "【原版·末端】Stage 7 ORNet 全分辨率像素尾",
    "DeepLook_OpA_M0_Photometric": "【手术1a·平场盲噪】M0 4-DOF对数平场 & Haar MAD",
    "DeepLook_OpA_R2IsolatedRouter": "【手术1b·路由隔离】r^2隔离 16x16 Top-2 光学路由",
    "DeepLook_OpA_SimplexPSF_Warp": "【手术1c·盲核校准】单纯形盲PSF回退 + 微畸变 I_ewa",
    "DeepLook_OpA_MultiWienerStem": "【手术1d·特征入口】RGB多维纳预览 & GH特征Stem",
    "DeepLook_DataStep_MultiWienerHQS": "【手术2a·数据步】保直流 144^2 FFT Multi-Wiener HQS",
    "DeepLook_CSFF_ReparamGH12": "【手术2b·CSFF插件】12基零直流 ReparamGH-CSFF + FiLM/SafeMerge",
    "DeepLook_OpA_Head_2DGSSplat": "【手术3a·渲染头】鱼眼雅可比 SO(2) 单次 2DGS 渲染",
    "DeepLook_OpA_Head_OrthogonalDCLock": "【手术3b·直流锁】sigma=12 正交直流锚定 (I_ewa + O_rgb_hp)",
    "DeepLook_Entry_LogPhotometricM0": "[Compat] LogPhotometric M0 Coarse Entry",
    "DeepLook_Unfold_OfficialDGUNet": "[Compat] Official DGUNet Coarse Unfold",
    "DeepLook_Unfold_DGUNetX_MultiWienerGH": "[Compat] DGUNet-X Coarse Unfold",
    "DeepLook_Head_Continuous2DGS": "[Compat] Continuous 2DGS Coarse Head",
    "DeepLook_UnifiedRunner": "【通用·单节点】一键切换对比模型运行器",
    "DeepLook_ForensicEvaluator": "【通用·评测】光学法医指标卡片 & 误差热力图",
    "DeepLook_SideBySideBoard": "【通用·对比板】2x4 毛细血管4x放大对比板",
}
