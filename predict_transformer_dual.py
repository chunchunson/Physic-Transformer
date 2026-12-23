# -*- coding: utf-8 -*-
"""
predict_transformer_dual.py — 双速率 c/t 双通道整文件预测（2 秒稳态段）

支持三种评测协议：
  - tf:         常规 5 ms 在线跟踪（每块刷新 150 ms 实测力 + 实时振动）
  - rollout:    固定起点多步自回归滚动（锁定起点实测锚点，50 块 = 250 ms，持续输入实时振动）
  - cold_start: 无历史力冷启动（全程 force_valid=False，仅工艺参数 + 实时振动，含纯物理先验对照）
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import numpy as np
import torch

import config
from data_loader_dual import (
    crop_to_steady_2s,
    expand_vib_to_model_ratio,
    infer_ratio,
    load_dual_channels,
    load_dual_split,
)
from data_utils import load_cutting_parameters, strip_abnormal_mark
from formulas import solve_process_refs
from model_transformer_dual import PINN_Transformer_Dual
from scaler import FeatureScaler

Mode = Literal["tf", "rollout", "cold_start"]
ROLLOUT_STEPS: int = 50
ROLLOUT_LEADS: tuple[int, ...] = (1, 5, 10, 20, 50)
_REPO_ROOT = Path(__file__).parent


def _default_checkpoint() -> Path:
    return config.get_checkpoint_dir(_REPO_ROOT) / "best.pt"


def _channel_metrics(
    tgt_eval: np.ndarray,
    pred_eval: np.ndarray,
    persist_eval: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    diff = pred_eval - tgt_eval
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mape = float(np.mean(np.abs(diff / (np.abs(tgt_eval) + 1e-8))) * 100.0)
    bias = float(np.mean(diff))
    centered_diff = (pred_eval - np.mean(pred_eval)) - (tgt_eval - np.mean(tgt_eval))
    centered_rmse = float(np.sqrt(np.mean(centered_diff ** 2)))
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((tgt_eval - np.mean(tgt_eval)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    out = {
        "rmse": rmse,
        "mape": mape,
        "r2": r2,
        "bias": bias,
        "centered_rmse": centered_rmse,
        "persist_r2": float("nan"),
        "delta_r2": float("nan"),
        "rmse_persist": float("nan"),
    }
    if persist_eval is not None:
        ss_res_p = float(np.sum((tgt_eval - persist_eval) ** 2))
        persist_r2 = float(1.0 - ss_res_p / ss_tot) if ss_tot > 0 else float("nan")
        delta_r2 = float(r2 - persist_r2) if np.isfinite(r2) and np.isfinite(persist_r2) else float("nan")
        rmse_persist = float(np.sqrt(np.mean((persist_eval - tgt_eval) ** 2)))
        out.update({
            "persist_r2": persist_r2,
            "delta_r2": delta_r2,
            "rmse_persist": rmse_persist,
        })
    return out


class DualPredictor:
    def __init__(
        self,
        checkpoint_path: Path | str,
        *,
        expected_ablation: Optional[str] = None,
        expected_train_fraction: Optional[float] = None,
        expected_subset_seed: Optional[int] = None,
    ) -> None:
        self.device = config.device
        self.checkpoint_path = Path(checkpoint_path)
        self.expected_ablation = expected_ablation
        self.expected_train_fraction = expected_train_fraction
        self.expected_subset_seed = expected_subset_seed
        self.scaler: FeatureScaler | None = None
        self.ckpt_meta: Dict[str, Any] = {}
        self.physics_calibration: Optional[Dict[str, Any]] = None
        self._ckpt = None
        self.cl = config.CONTEXT_LEN_FC
        self.pl = config.PRED_LEN_FC
        self.stride = self.pl
        self.vib_r = config.VIB_RATIO_MODEL
        self.data_dir = config.DUAL_DATA_DIR
        self.model = self._build_model()
        self._load_checkpoint()

    def _read_ckpt(self) -> dict:
        if self._ckpt is None:
            if not self.checkpoint_path.exists():
                raise FileNotFoundError(f"检查点不存在：{self.checkpoint_path}")
            self._ckpt = torch.load(
                self.checkpoint_path, map_location=self.device, weights_only=False
            )
        return self._ckpt

    def _build_model(self) -> PINN_Transformer_Dual:
        ckpt = self._read_ckpt()
        dual_meta = ckpt.get("dual") if isinstance(ckpt.get("dual"), dict) else None
        if dual_meta is None:
            raise ValueError("checkpoint 缺少 dual 元数据字典（拒绝加载旧版未版本化权重）")

        schema_ver = dual_meta.get("schema_version")
        if schema_ver != config.DUAL_SCHEMA_VERSION:
            raise ValueError(
                f"checkpoint dual.schema_version={schema_ver!r}，期望 {config.DUAL_SCHEMA_VERSION!r}；"
                "疑似旧版权重，请用当前 M0–M2 版本重新训练后再预测"
            )
        decoder_mode = dual_meta.get("decoder_mode")
        if decoder_mode != "residual_anchor":
            raise ValueError(
                f"checkpoint dual.decoder_mode={decoder_mode!r}，期望 'residual_anchor'"
            )
        ckpt_ablation = dual_meta.get("ablation_mode")
        if ckpt_ablation not in config.ABLATION_SPECS:
            raise ValueError(f"checkpoint 缺少或包含非法 dual.ablation_mode={ckpt_ablation!r}")
        if self.expected_ablation is not None and ckpt_ablation != self.expected_ablation:
            raise ValueError(
                f"CLI 指定的消融档位 {self.expected_ablation!r} 与 checkpoint 档位 {ckpt_ablation!r} 冲突"
            )

        raw_frac = dual_meta.get("train_fraction")
        if raw_frac is None:
            raw_frac = 1.0
        if isinstance(raw_frac, bool) or not isinstance(raw_frac, (int, float)) or not 0.0 < raw_frac <= 1.0:
            raise ValueError(f"checkpoint dual.train_fraction={raw_frac!r} must be finite and in (0, 1]")
        ckpt_frac = 1.0 if raw_frac >= 1.0 - 1e-12 else float(raw_frac)

        raw_seed = dual_meta.get("subset_seed")
        if raw_seed is None:
            raw_seed = config.SUBSET_SEED
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int) or raw_seed < 0:
            raise ValueError(f"checkpoint dual.subset_seed={raw_seed!r} must be a non-negative int")
        ckpt_seed = raw_seed

        if self.expected_train_fraction is not None:
            exp_frac = self.expected_train_fraction
            if isinstance(exp_frac, bool) or not isinstance(exp_frac, (int, float)) or not 0.0 < exp_frac <= 1.0:
                raise ValueError(f"expected train_fraction={exp_frac!r} must be finite and in (0, 1]")
            exp_frac = 1.0 if exp_frac >= 1.0 - 1e-12 else float(exp_frac)
            if abs(exp_frac - ckpt_frac) > 1e-12:
                raise ValueError(f"train_fraction mismatch: expected {exp_frac!r}, checkpoint has {ckpt_frac!r}")
        if self.expected_subset_seed is not None:
            exp_seed = self.expected_subset_seed
            if isinstance(exp_seed, bool) or not isinstance(exp_seed, int) or exp_seed < 0:
                raise ValueError(f"expected subset_seed={exp_seed!r} must be a non-negative int")
            if ckpt_frac < 1.0 and exp_seed != ckpt_seed:
                raise ValueError(f"subset_seed mismatch: expected {exp_seed!r}, checkpoint has {ckpt_seed!r}")

        spec = config.get_ablation_spec(ckpt_ablation)
        for key in (
            "pe_kind", "anchor_kind",
            "force_in_channels", "use_phys_ctx", "use_phys_heads",
        ):
            if key in dual_meta and dual_meta[key] != spec[key]:
                raise ValueError(
                    f"checkpoint dual.{key}={dual_meta[key]!r} 与 {ckpt_ablation} 规范 {spec[key]!r} 不一致"
                )

        if bool(dual_meta.get("detach_phys_heads", False)) != bool(spec.get("detach_phys_heads", False)):
            raise ValueError(
                f"checkpoint dual.detach_phys_heads={dual_meta.get('detach_phys_heads', False)!r} "
                f"与 {ckpt_ablation} 规范 {spec.get('detach_phys_heads', False)!r} 不一致"
            )

        need_dual_cal = spec["use_phys_loss"] or (ckpt_frac < 1.0)
        cal_copy = None
        if need_dual_cal:
            cal = dual_meta.get("physics_calibration")
            if not isinstance(cal, dict) or not all(
                k in cal for k in ("c_s_fc", "k_p_fc", "c_s_ft", "k_p_ft")
            ):
                raise ValueError(
                    f"checkpoint ({ckpt_ablation}) 缺少完整的双分量 dual.physics_calibration，"
                    "拒绝静默回退默认物理系数"
                )
            cal_copy = dict(cal)
            cal_copy.setdefault("schema", "dual_v1")

        expected_meta = {
            "arch": config.MODEL_ARCH,
            "context_len": config.CONTEXT_LEN_FC,
            "pred_len": config.PRED_LEN_FC,
            "patch_size_fc": config.PATCH_SIZE_FC,
            "spindle_harmonics": config.SPINDLE_HARMONICS,
            "d_model": config.D_MODEL,
        }
        for key, expected in expected_meta.items():
            if dual_meta.get(key) != expected:
                raise ValueError(f"checkpoint dual.{key}={dual_meta.get(key)!r}，期望 {expected!r}")

        sd = ckpt.get("model_state_dict")
        if not isinstance(sd, dict):
            raise ValueError("checkpoint 缺少 model_state_dict 权重字典")
        required = (
            "force_patch_c.patch_conv.weight", "force_patch_t.patch_conv.weight",
            "vib_patch_c.env_proj.weight", "vib_patch_t.env_proj.weight",
            "vib_fusion_c.gate_proj.weight", "vib_fusion_t.gate_proj.weight",
            "head_force.2.weight",
        )
        missing = [k for k in required if k not in sd]
        if missing:
            raise ValueError(f"checkpoint 缺少 {config.MODEL_ARCH} 权重 {missing}")
        if any(k.startswith("head_edot.") for k in sd):
            raise ValueError("checkpoint 含已移除的 head_edot 权重，与当前版本不兼容")
        in_ch_shape = int(sd["force_patch_c.patch_conv.weight"].shape[1])
        if in_ch_shape != spec["force_in_channels"]:
            raise ValueError(
                f"checkpoint force_patch_c 输入通道为 {in_ch_shape}，期望 {spec['force_in_channels']}"
            )
        head_shape = tuple(sd["head_force.2.weight"].shape)
        expected_shape = (2, config.D_MODEL // 2)
        if head_shape != expected_shape:
            raise ValueError(f"checkpoint head_force.2.weight 维度为 {head_shape}，期望 {expected_shape}")

        config.set_ablation_mode(ckpt_ablation)
        config.set_train_subset(ckpt_frac, ckpt_seed)
        config.set_dual_physics_calibration(cal_copy)
        self.physics_calibration = dict(cal_copy) if cal_copy is not None else None
        if ckpt_frac == 1.0 and cal_copy is not None:
            config.set_dual_physics_calibration(None)
        if "force_mask_p" in dual_meta and dual_meta["force_mask_p"] is not None:
            config.HYPERPARAMS["force_mask_p"] = float(dual_meta["force_mask_p"])
        return PINN_Transformer_Dual(ablation_mode=ckpt_ablation).to(self.device)

    def _load_checkpoint(self) -> None:
        ckpt = self._read_ckpt()
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.model.eval()
        dual_meta = ckpt["dual"]
        self.ckpt_meta = {
            "epoch": ckpt.get("epoch"),
            "val_loss_data": ckpt.get("val_loss_data", ckpt.get("val_loss")),
            "training_mode": ckpt.get("training_mode"),
            "ablation_mode": dual_meta.get("ablation_mode"),
            "train_fraction": config.train_fraction(),
            "subset_seed": config.subset_seed(),
            "schema_version": dual_meta.get("schema_version"),
            "force_mask_p": dual_meta.get("force_mask_p"),
            "select_from_epoch": ckpt.get("select_from_epoch"),
            "decoder_mode": dual_meta.get("decoder_mode"),
            "arch": dual_meta.get("arch"),
            "run_name": ckpt.get("run_name"),
        }
        if "scaler" not in ckpt:
            raise ValueError("checkpoint 缺少训练集 scaler，拒绝在推理文件上重算或回退")
        self.scaler = FeatureScaler.from_dict(ckpt["scaler"])
        print(
            f"已加载 [{self.model.ablation_mode}] epoch={ckpt.get('epoch')} "
            f"val_data={self.ckpt_meta.get('val_loss_data')} | "
            f"Fc=[{self.scaler.force_min['Fc']:.4f}, {self.scaler.force_max['Fc']:.4f}] "
            f"Ft=[{self.scaler.force_min['Ft']:.4f}, {self.scaler.force_max['Ft']:.4f}] N"
        )

    def _ensure_scaler(self) -> FeatureScaler:
        if self.scaler is None:
            raise RuntimeError("scaler 尚未从 checkpoint 加载")
        return self.scaler

    def _file_process_refs(
        self,
        alpha_p_um: float,
        n_rpm: float,
        v_f_mm_min: float,
        scaler: FeatureScaler,
    ) -> Dict[str, Any]:
        cal = self.physics_calibration or config.get_dual_physics_calibration()
        refs = solve_process_refs(alpha_p_um, n_rpm, v_f_mm_min, calibration=cal)
        eps_u = float(config.eps_unit_from_phys(refs["eps_ref"]))
        temp_k = float(refs["T_ref_K"])
        temp_u = float(config.temp_unit_from_phys(temp_k))
        edot_kin = float(refs["edot_kin"])
        p_mech_n = np.array([[refs["Fc_mech_N"], refs["Ft_mech_N"]]], dtype=np.float32)
        p_mech_norm = scaler.normalize_force(p_mech_n).astype(np.float32)
        return {
            "eps_u": eps_u,
            "temp_u": temp_u,
            "temp_k": temp_k,
            "edot_kin": edot_kin,
            "p_mech_n": p_mech_n[0].astype(np.float64),
            "p_mech_norm": p_mech_norm,  # [1, 2]
            "temp_saturated": bool(refs["temp_saturated"]),
        }

    def _extract_vib_window(
        self,
        vib: np.ndarray,
        t_vib: np.ndarray,
        t_start: float,
        ratio: int,
        scaler: FeatureScaler,
    ) -> Optional[np.ndarray]:
        """严格因果窗口：按上下文起点 t_start 取 cl*ratio 个振动点（全部位于预测边界 t 之前）。"""
        vib_i0 = int(np.searchsorted(t_vib, t_start, side="left"))
        vib_i1 = vib_i0 + self.cl * ratio
        if vib_i0 < 0 or vib_i1 > len(vib):
            return None
        vib_seg = scaler.normalize_vib(vib[vib_i0:vib_i1])
        return expand_vib_to_model_ratio(vib_seg, ratio, self.vib_r)

    def _make_model_batch(
        self,
        ctx_force_norm: np.ndarray,
        vib_model: np.ndarray,
        proc: Dict[str, Any],
        *,
        alpha_p_norm: float,
        alpha_p_um: float,
        n_rpm: float,
        n_rpm_norm: float,
        v_f_norm: float,
        v_f_mm_min: float,
        fs_fc: float,
        fs_vib: float,
        dt_fc: float,
        ratio: int,
        force_valid: bool = True,
        anchor_override: Optional[torch.Tensor] = None,
    ) -> dict:
        """纯模型输入构造（绝不切片或接触未来真实力）。"""
        batch: dict[str, Any] = {
            "force_ctx": torch.from_numpy(np.asarray(ctx_force_norm, dtype=np.float32)).unsqueeze(0).to(self.device),
            "vib_ctx": torch.from_numpy(np.asarray(vib_model, dtype=np.float32)).unsqueeze(0).to(self.device),
            "eps_ctx": torch.full((1, self.cl), proc["eps_u"], dtype=torch.float32, device=self.device),
            "T_ctx": torch.full((1, self.cl), proc["temp_u"], dtype=torch.float32, device=self.device),
            "T_ref_K": torch.tensor([[proc["temp_k"]]], dtype=torch.float32, device=self.device),
            "P_mech_norm": torch.from_numpy(proc["p_mech_norm"]).unsqueeze(0).to(self.device),
            "edot_kin": torch.tensor([proc["edot_kin"]], dtype=torch.float32, device=self.device),
            "alpha_p": torch.tensor([[alpha_p_norm]], dtype=torch.float32, device=self.device),
            "alpha_p_um": torch.tensor([[alpha_p_um]], dtype=torch.float32, device=self.device),
            "n_rpm": torch.tensor([[n_rpm]], dtype=torch.float32, device=self.device),
            "n_rpm_norm": torch.tensor([[n_rpm_norm]], dtype=torch.float32, device=self.device),
            "v_f": torch.tensor([[v_f_norm]], dtype=torch.float32, device=self.device),
            "v_f_mm_min": torch.tensor([[v_f_mm_min]], dtype=torch.float32, device=self.device),
            "dt": torch.tensor([[dt_fc]], dtype=torch.float32, device=self.device),
            "fs_fc": torch.tensor([[fs_fc]], dtype=torch.float32, device=self.device),
            "fs_vib": torch.tensor([[fs_vib]], dtype=torch.float32, device=self.device),
            "vib_ratio": torch.tensor([[ratio]], dtype=torch.int64, device=self.device),
            "vib_ratio_model": torch.tensor([[self.vib_r]], dtype=torch.int64, device=self.device),
            "force_valid": torch.tensor([[[bool(force_valid)]]], dtype=torch.bool, device=self.device),
        }
        if anchor_override is not None:
            batch["anchor_override"] = anchor_override.to(device=self.device, dtype=torch.float32)
        return batch

    def _compute_origin_anchor(
        self,
        ctx_force_norm: np.ndarray,
        n_rpm: float,
        fs_fc: float,
    ) -> tuple[torch.Tensor, int]:
        """按档位规范计算起点实测锚点（M0: 150ms 均值；M1–M2: 尾段 1 圈均值，超长截断到 1500）。"""
        ctx_t = torch.from_numpy(np.asarray(ctx_force_norm, dtype=np.float32)).unsqueeze(0).to(self.device)
        if self.model.anchor_kind == "window_mean":
            return ctx_t.mean(dim=1, keepdim=True), int(self.cl)
        rev_pts = int(np.clip(round(60.0 * fs_fc / max(n_rpm, 1e-6)), 1, self.cl))
        return ctx_t[:, -rev_pts:, :].mean(dim=1, keepdim=True), rev_pts

    def _predict_tf_or_cold(
        self,
        *,
        mode: Literal["tf", "cold_start"],
        file_name: str,
        t_fc: np.ndarray,
        force: np.ndarray,
        t_vib: np.ndarray,
        vib: np.ndarray,
        dur_s: float,
        fs_fc: float,
        fs_vib: float,
        ratio: int,
        alpha_p_um: float,
        n_rpm: float,
        v_f_mm_min: float,
        alpha_p_norm: float,
        n_rpm_norm: float,
        v_f_norm: float,
        dt_fc: float,
        scaler: FeatureScaler,
        proc: Dict[str, Any],
        save_path: Optional[Path],
    ) -> Optional[Dict[str, Any]]:
        n_fc, n_vib = len(t_fc), len(t_vib)
        total = self.cl + self.pl
        max_start = min(n_fc - total, (n_vib // ratio) - self.cl)
        if n_fc < total or max_start < 0:
            print("  文件过短或振动覆盖不足")
            return None

        use_force = mode == "tf"
        zero_ctx = np.zeros((self.cl, 2), dtype=np.float32)
        accum_pred = np.zeros((n_fc, 2), dtype=np.float64)
        accum_weight = np.zeros(n_fc, dtype=np.float64)
        has_phys = bool(self.model.use_phys_heads)
        accum_eps = np.zeros(n_fc, dtype=np.float64) if has_phys else None
        accum_T = np.zeros(n_fc, dtype=np.float64) if has_phys else None
        accum_edot = np.zeros(n_fc, dtype=np.float64) if has_phys else None
        accum_T_ref = np.zeros(n_fc, dtype=np.float64) if has_phys else None
        starts_used: list[int] = []

        for start in range(0, max_start + 1, self.stride):
            vib_model = self._extract_vib_window(vib, t_vib, float(t_fc[start]), ratio, scaler)
            if vib_model is None:
                continue
            if use_force:
                ctx_force_norm = scaler.normalize_force(force[start : start + self.cl]).astype(np.float32)
            else:
                ctx_force_norm = zero_ctx
            batch = self._make_model_batch(
                ctx_force_norm, vib_model, proc,
                alpha_p_norm=alpha_p_norm, alpha_p_um=alpha_p_um,
                n_rpm=n_rpm, n_rpm_norm=n_rpm_norm,
                v_f_norm=v_f_norm, v_f_mm_min=v_f_mm_min,
                fs_fc=fs_fc, fs_vib=fs_vib, dt_fc=dt_fc, ratio=ratio,
                force_valid=use_force,
            )
            force_p, eps_p, T_p, edot_p = self.model.forward(batch)
            sl = slice(start + self.cl, start + total)
            accum_pred[sl] += force_p.squeeze(0).cpu().numpy()
            accum_weight[sl] += 1.0
            if has_phys and eps_p is not None and T_p is not None and edot_p is not None:
                accum_eps[sl] += eps_p.squeeze(0).cpu().numpy()
                accum_T[sl] += T_p.squeeze(0).cpu().numpy()
                accum_edot[sl] += float(edot_p.reshape(-1)[0].cpu())
                accum_T_ref[sl] += float(proc["temp_k"])
            starts_used.append(start)

        n_blocks = len(starts_used)
        if n_blocks == 0:
            print("  没有可用窗口")
            return None

        valid = accum_weight > 0
        out_force_norm = np.full((n_fc, 2), np.nan, dtype=np.float64)
        out_force_norm[valid] = accum_pred[valid] / accum_weight[valid, None]
        out_force = scaler.denormalize_force(out_force_norm)
        out_Fc, out_Ft = out_force[:, 0], out_force[:, 1]
        tgt_Fc, tgt_Ft = force[:, 0], force[:, 1]

        persist_Fc = np.full(n_fc, np.nan, dtype=np.float64)
        persist_Ft = np.full(n_fc, np.nan, dtype=np.float64)
        if use_force:
            for start in starts_used:
                persist_Fc[start + self.cl : start + total] = force[start + self.cl - 1, 0]
                persist_Ft[start + self.cl : start + total] = force[start + self.cl - 1, 1]
            m_fc = _channel_metrics(tgt_Fc[valid], out_Fc[valid], persist_Fc[valid])
            m_ft = _channel_metrics(tgt_Ft[valid], out_Ft[valid], persist_Ft[valid])
        else:
            m_fc = _channel_metrics(tgt_Fc[valid], out_Fc[valid], None)
            m_ft = _channel_metrics(tgt_Ft[valid], out_Ft[valid], None)

        p_fc_arr = np.full(int(np.sum(valid)), float(proc["p_mech_n"][0]), dtype=np.float64)
        p_ft_arr = np.full(int(np.sum(valid)), float(proc["p_mech_n"][1]), dtype=np.float64)
        prior_fc = _channel_metrics(tgt_Fc[valid], p_fc_arr, None)
        prior_ft = _channel_metrics(tgt_Ft[valid], p_ft_arr, None)

        rmse = float(0.5 * (m_fc["rmse"] + m_ft["rmse"]))
        mape = float(0.5 * (m_fc["mape"] + m_ft["mape"]))
        r2 = float(np.nanmean([m_fc["r2"], m_ft["r2"]]))
        persist_r2 = float(np.nanmean([m_fc["persist_r2"], m_ft["persist_r2"]])) if use_force else float("nan")
        delta_r2 = float(r2 - persist_r2) if np.isfinite(r2) and np.isfinite(persist_r2) else float("nan")
        rmse_persist = float(0.5 * (m_fc["rmse_persist"] + m_ft["rmse_persist"])) if use_force else float("nan")

        if save_path is None:
            save_dir = config.get_predictions_dir(_REPO_ROOT)
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / f"{file_name}_pred_dual_{mode}.npz"
        save_path = Path(save_path)

        payload: Dict[str, Any] = dict(
            Fc_pred=out_Fc,
            Fc_target=tgt_Fc,
            Ft_pred=out_Ft,
            Ft_target=tgt_Ft,
            Fc_prior=np.float64(proc["p_mech_n"][0]),
            Ft_prior=np.float64(proc["p_mech_n"][1]),
            time=t_fc,
            eval_mask=valid,
            alpha_p=np.float32(alpha_p_um),
            file_name=np.asarray(file_name, dtype=object),
            mode=np.asarray(mode, dtype=object),
            protocol=np.asarray(
                "online_5ms_tf" if use_force else "force_blind_with_ongoing_vib", dtype=object
            ),
            ablation_mode=np.asarray(self.model.ablation_mode, dtype=object),
            training_mode=np.asarray(config.training_mode(), dtype=object),
            run_name=np.asarray(config.get_run_name(), dtype=object),
            force_mask_p=np.float32(self.ckpt_meta.get("force_mask_p", config.FORCE_MASK_P)),
            context_len=np.int32(self.cl),
            pred_len=np.int32(self.pl),
            infer_stride=np.int32(self.stride),
            vib_ratio=np.int32(ratio),
            vib_ratio_model=np.int32(self.vib_r),
            n_blocks=np.int32(n_blocks),
            segment=np.asarray("steady_2s", dtype=object),
            segment_duration_s=np.float32(dur_s),
            rmse=np.float32(rmse),
            mape=np.float32(mape),
            r2=np.float32(r2),
            rmse_Fc=np.float32(m_fc["rmse"]),
            mape_Fc=np.float32(m_fc["mape"]),
            r2_Fc=np.float32(m_fc["r2"]),
            bias_Fc=np.float32(m_fc["bias"]),
            centered_rmse_Fc=np.float32(m_fc["centered_rmse"]),
            rmse_Ft=np.float32(m_ft["rmse"]),
            mape_Ft=np.float32(m_ft["mape"]),
            r2_Ft=np.float32(m_ft["r2"]),
            bias_Ft=np.float32(m_ft["bias"]),
            centered_rmse_Ft=np.float32(m_ft["centered_rmse"]),
            prior_rmse_Fc=np.float32(prior_fc["rmse"]),
            prior_rmse_Ft=np.float32(prior_ft["rmse"]),
            prior_bias_Fc=np.float32(prior_fc["bias"]),
            prior_bias_Ft=np.float32(prior_ft["bias"]),
            temp_saturated=np.bool_(proc["temp_saturated"]),
        )
        if use_force:
            payload.update(
                Fc_persist=persist_Fc,
                Ft_persist=persist_Ft,
                persist_r2=np.float32(persist_r2),
                delta_r2_vs_persist=np.float32(delta_r2),
                rmse_persist=np.float32(rmse_persist),
                rmse_h005=np.float32(rmse),
                rmse_persist_h005=np.float32(rmse_persist),
                persist_r2_Fc=np.float32(m_fc["persist_r2"]),
                delta_r2_Fc=np.float32(m_fc["delta_r2"]),
                rmse_persist_Fc=np.float32(m_fc["rmse_persist"]),
                persist_r2_Ft=np.float32(m_ft["persist_r2"]),
                delta_r2_Ft=np.float32(m_ft["delta_r2"]),
                rmse_persist_Ft=np.float32(m_ft["rmse_persist"]),
            )
        if has_phys and accum_eps is not None and accum_T is not None and accum_edot is not None and accum_T_ref is not None:
            out_eps_n = np.full(n_fc, np.nan, dtype=np.float64)
            out_T_n = np.full(n_fc, np.nan, dtype=np.float64)
            out_edot = np.full(n_fc, np.nan, dtype=np.float64)
            out_T_ref = np.full(n_fc, np.nan, dtype=np.float64)
            out_eps_n[valid] = accum_eps[valid] / accum_weight[valid]
            out_T_n[valid] = accum_T[valid] / accum_weight[valid]
            out_edot[valid] = accum_edot[valid] / accum_weight[valid]
            out_T_ref[valid] = accum_T_ref[valid] / accum_weight[valid]
            payload.update(
                eps_pred=config.eps_phys_from_unit(out_eps_n),
                T_pred=config.temp_phys_from_unit(out_T_n),
                T_ref_K=out_T_ref,
                epsilon_dot=out_edot,
                edot_source=np.asarray("kinematic", dtype=object),
            )

        np.savez(save_path, **payload)

        n_eval = int(np.sum(valid))
        if use_force:
            print(
                f"  块数={n_blocks}，可评估点={n_eval} | "
                f"Fc: RMSE={m_fc['rmse']:.4f} N (persist={m_fc['rmse_persist']:.4f}), R²={m_fc['r2']:.4f} | "
                f"Ft: RMSE={m_ft['rmse']:.4f} N (persist={m_ft['rmse_persist']:.4f}), R²={m_ft['r2']:.4f}"
            )
        else:
            print(
                f"  块数={n_blocks}，可评估点={n_eval} | "
                f"Fc: RMSE={m_fc['rmse']:.4f} N (centered={m_fc['centered_rmse']:.4f}, prior={prior_fc['rmse']:.4f}, bias={m_fc['bias']:+.4f}) | "
                f"Ft: RMSE={m_ft['rmse']:.4f} N (centered={m_ft['centered_rmse']:.4f}, prior={prior_ft['rmse']:.4f}, bias={m_ft['bias']:+.4f})"
            )
        print(f"  已保存：{save_path}")
        return {
            "file_name": file_name,
            "mode": mode,
            "rmse": rmse,
            "rmse_Fc": m_fc["rmse"],
            "rmse_Ft": m_ft["rmse"],
            "bias_Fc": m_fc["bias"],
            "bias_Ft": m_ft["bias"],
            "centered_rmse_Fc": m_fc["centered_rmse"],
            "centered_rmse_Ft": m_ft["centered_rmse"],
            "prior_rmse_Fc": prior_fc["rmse"],
            "prior_rmse_Ft": prior_ft["rmse"],
            "mape": mape,
            "r2": r2,
            "r2_Fc": m_fc["r2"],
            "r2_Ft": m_ft["r2"],
            "persist_r2": persist_r2,
            "delta_r2_vs_persist": delta_r2,
            "save_path": str(save_path),
            "n_eval": n_eval,
        }

    def _predict_rollout(
        self,
        *,
        file_name: str,
        t_fc: np.ndarray,
        force: np.ndarray,
        t_vib: np.ndarray,
        vib: np.ndarray,
        dur_s: float,
        fs_fc: float,
        fs_vib: float,
        ratio: int,
        alpha_p_um: float,
        n_rpm: float,
        v_f_mm_min: float,
        alpha_p_norm: float,
        n_rpm_norm: float,
        v_f_norm: float,
        dt_fc: float,
        scaler: FeatureScaler,
        proc: Dict[str, Any],
        save_path: Optional[Path],
    ) -> Optional[Dict[str, Any]]:
        """独立非重叠多步滚动（锁定起点实测锚点，50 块 = 250 ms，仅按步长汇总指标）。"""
        n_fc = len(t_fc)
        horizon = ROLLOUT_STEPS * self.pl
        if n_fc < self.cl + horizon:
            print("  文件过短，无法完成 250 ms 滚动")
            return None

        origins: list[int] = []
        pred_list: list[np.ndarray] = []
        tgt_list: list[np.ndarray] = []
        persist_anchor_list: list[np.ndarray] = []
        persist_last_list: list[np.ndarray] = []
        rev_samples_used = int(self.cl)

        for origin in range(0, n_fc - self.cl - horizon + 1, horizon):
            # 先确认该起点 50 块滚动所需因果振动窗口全部完整，避免半截丢弃
            vib_windows: list[np.ndarray] = []
            ok = True
            for step_i in range(ROLLOUT_STEPS):
                block_start = origin + step_i * self.pl
                vm = self._extract_vib_window(vib, t_vib, float(t_fc[block_start]), ratio, scaler)
                if vm is None:
                    ok = False
                    break
                vib_windows.append(vm)
            if not ok:
                continue

            buf_norm = scaler.normalize_force(force[origin : origin + self.cl]).astype(np.float32)
            origin_anchor_norm, rev_samples_used = self._compute_origin_anchor(buf_norm, n_rpm, fs_fc)
            origin_anchor_n = scaler.denormalize_force(
                origin_anchor_norm.squeeze(0).cpu().numpy()
            ).reshape(2).astype(np.float64)
            origin_last_n = force[origin + self.cl - 1].astype(np.float64)

            origin_preds_n = np.zeros((ROLLOUT_STEPS, self.pl, 2), dtype=np.float64)
            origin_tgts_n = np.zeros((ROLLOUT_STEPS, self.pl, 2), dtype=np.float64)
            for step_i in range(ROLLOUT_STEPS):
                batch = self._make_model_batch(
                    buf_norm, vib_windows[step_i], proc,
                    alpha_p_norm=alpha_p_norm, alpha_p_um=alpha_p_um,
                    n_rpm=n_rpm, n_rpm_norm=n_rpm_norm,
                    v_f_norm=v_f_norm, v_f_mm_min=v_f_mm_min,
                    fs_fc=fs_fc, fs_vib=fs_vib, dt_fc=dt_fc, ratio=ratio,
                    force_valid=True,
                    anchor_override=origin_anchor_norm,
                )
                force_p_norm = self.model.forward(batch)[0].squeeze(0).cpu().numpy().astype(np.float32)
                buf_norm = np.concatenate([buf_norm[self.pl :], force_p_norm], axis=0)
                origin_preds_n[step_i] = scaler.denormalize_force(force_p_norm)
                sl = slice(origin + self.cl + step_i * self.pl, origin + self.cl + (step_i + 1) * self.pl)
                origin_tgts_n[step_i] = force[sl]

            origins.append(origin)
            pred_list.append(origin_preds_n)
            tgt_list.append(origin_tgts_n)
            persist_anchor_list.append(np.broadcast_to(origin_anchor_n, (ROLLOUT_STEPS, self.pl, 2)).copy())
            persist_last_list.append(np.broadcast_to(origin_last_n, (ROLLOUT_STEPS, self.pl, 2)).copy())

        if not origins:
            print("  没有可用滚动起点")
            return None

        pred_blocks = np.stack(pred_list, axis=0)            # [O, 50, 50, 2]
        tgt_blocks = np.stack(tgt_list, axis=0)              # [O, 50, 50, 2]
        persist_anchor_blocks = np.stack(persist_anchor_list, axis=0)
        persist_last_blocks = np.stack(persist_last_list, axis=0)

        lead_summary: Dict[int, Dict[str, float]] = {}
        lead_arrays: Dict[str, Any] = {}
        for lead in ROLLOUT_LEADS:
            idx = lead - 1
            for ch_i, ch in enumerate(("Fc", "Ft")):
                yt = tgt_blocks[:, idx, :, ch_i].reshape(-1)
                yp = pred_blocks[:, idx, :, ch_i].reshape(-1)
                pa = persist_anchor_blocks[:, idx, :, ch_i].reshape(-1)
                pl_arr = persist_last_blocks[:, idx, :, ch_i].reshape(-1)
                m_anc = _channel_metrics(yt, yp, pa)
                m_lst = _channel_metrics(yt, yp, pl_arr)
                lead_arrays[f"lead{lead}_rmse_{ch}"] = np.float32(m_anc["rmse"])
                lead_arrays[f"lead{lead}_r2_{ch}"] = np.float32(m_anc["r2"])
                lead_arrays[f"lead{lead}_bias_{ch}"] = np.float32(m_anc["bias"])
                lead_arrays[f"lead{lead}_persist_anchor_rmse_{ch}"] = np.float32(m_anc["rmse_persist"])
                lead_arrays[f"lead{lead}_persist_last_rmse_{ch}"] = np.float32(m_lst["rmse_persist"])
            lead_summary[lead] = {
                "rmse_Fc": float(lead_arrays[f"lead{lead}_rmse_Fc"]),
                "rmse_Ft": float(lead_arrays[f"lead{lead}_rmse_Ft"]),
                "persist_anchor_Fc": float(lead_arrays[f"lead{lead}_persist_anchor_rmse_Fc"]),
                "persist_anchor_Ft": float(lead_arrays[f"lead{lead}_persist_anchor_rmse_Ft"]),
            }

        if save_path is None:
            save_dir = config.get_predictions_dir(_REPO_ROOT)
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / f"{file_name}_pred_dual_rollout.npz"
        save_path = Path(save_path)

        np.savez(
            save_path,
            pred_blocks=pred_blocks,
            target_blocks=tgt_blocks,
            persist_anchor_blocks=persist_anchor_blocks,
            persist_last_blocks=persist_last_blocks,
            origins=np.asarray(origins, dtype=np.int64),
            lead_blocks=np.asarray(ROLLOUT_LEADS, dtype=np.int32),
            lead_ms=np.asarray([b * 5 for b in ROLLOUT_LEADS], dtype=np.int32),
            alpha_p=np.float32(alpha_p_um),
            file_name=np.asarray(file_name, dtype=object),
            mode=np.asarray("rollout", dtype=object),
            protocol=np.asarray("force_dropout_with_ongoing_vib_frozen_origin_anchor", dtype=object),
            ablation_mode=np.asarray(self.model.ablation_mode, dtype=object),
            training_mode=np.asarray(config.training_mode(), dtype=object),
            run_name=np.asarray(config.get_run_name(), dtype=object),
            force_mask_p=np.float32(self.ckpt_meta.get("force_mask_p", config.FORCE_MASK_P)),
            context_len=np.int32(self.cl),
            pred_len=np.int32(self.pl),
            rollout_steps=np.int32(ROLLOUT_STEPS),
            rev_samples_used=np.int32(rev_samples_used),
            segment=np.asarray("steady_2s", dtype=object),
            segment_duration_s=np.float32(dur_s),
            **lead_arrays,
        )

        msg = " | ".join(
            f"{b * 5}ms: Fc={lead_summary[b]['rmse_Fc']:.4f} Ft={lead_summary[b]['rmse_Ft']:.4f}"
            for b in ROLLOUT_LEADS
        )
        print(f"  滚动起点={len(origins)}（锁定起点锚点，每段 250 ms）| {msg}")
        print(f"  已保存：{save_path}")
        return {
            "file_name": file_name,
            "mode": "rollout",
            "n_origins": len(origins),
            "leads": lead_summary,
            "save_path": str(save_path),
        }

    @torch.no_grad()
    def predict_file(
        self,
        file_name: str,
        mode: Mode = "tf",
        save_path: Optional[Path] = None,
    ) -> Optional[Dict[str, Any]]:
        print(f"\n预测：{file_name}（ablation={self.model.ablation_mode}, mode={mode}）")
        scaler = self._ensure_scaler()
        t_fc, force, t_vib, vib, fs_fc, fs_vib = load_dual_channels(self.data_dir, file_name)
        t_fc, force, t_vib, vib, dur_s = crop_to_steady_2s(file_name, t_fc, force, t_vib, vib)
        n_fc, n_vib = len(t_fc), len(t_vib)
        print(f"  2s稳态段 dur={dur_s:.4f}s, n_fc={n_fc}, n_vib={n_vib}")

        ratio = infer_ratio(fs_fc, fs_vib, n_fc, n_vib)
        cutting_params = load_cutting_parameters(Path(config.CUTTING_PARAMS_FILE))
        key = file_name if file_name in cutting_params else strip_abnormal_mark(file_name)
        alpha_p_um = float(cutting_params[key]["alpha_p"])
        n_rpm = float(cutting_params[key]["n"])
        v_f_mm_min = float(cutting_params[key]["v_f"])
        alpha_p_norm = float(scaler.normalize_alpha_p(alpha_p_um))
        n_rpm_norm = float(scaler.normalize_n_rpm(n_rpm))
        v_f_norm = float(scaler.normalize_v_f(v_f_mm_min))
        dt_fc = float(np.median(np.diff(t_fc))) if n_fc > 1 else 1.0 / fs_fc
        proc = self._file_process_refs(alpha_p_um, n_rpm, v_f_mm_min, scaler)

        common = dict(
            file_name=file_name, t_fc=t_fc, force=force, t_vib=t_vib, vib=vib,
            dur_s=dur_s, fs_fc=fs_fc, fs_vib=fs_vib, ratio=ratio,
            alpha_p_um=alpha_p_um, n_rpm=n_rpm, v_f_mm_min=v_f_mm_min,
            alpha_p_norm=alpha_p_norm, n_rpm_norm=n_rpm_norm, v_f_norm=v_f_norm,
            dt_fc=dt_fc, scaler=scaler, proc=proc, save_path=save_path,
        )
        if mode in ("tf", "cold_start"):
            return self._predict_tf_or_cold(mode=mode, **common)
        if mode == "rollout":
            return self._predict_rollout(**common)
        raise ValueError(f"未知预测模式: {mode!r}")

    def predict_split(self, split_name: str, mode: Mode = "tf") -> list[Dict[str, Any]]:
        split = load_dual_split()
        if split_name not in split:
            raise KeyError(f"未知划分: {split_name}")
        results = [r for fn in split[split_name] if (r := self.predict_file(fn, mode=mode))]
        if not results:
            return results
        if mode in ("tf", "cold_start"):
            extra = ""
            if mode == "cold_start":
                extra = (
                    f" | prior RMSE Fc={np.mean([r['prior_rmse_Fc'] for r in results]):.4f} "
                    f"Ft={np.mean([r['prior_rmse_Ft'] for r in results]):.4f} N"
                )
            print(
                f"\n[{split_name} {self.model.ablation_mode} {mode}] n={len(results)} "
                f"mean RMSE={np.mean([r['rmse'] for r in results]):.4f} N "
                f"(Fc={np.mean([r['rmse_Fc'] for r in results]):.4f}, "
                f"Ft={np.mean([r['rmse_Ft'] for r in results]):.4f}) | "
                f"mean R²={np.nanmean([r['r2'] for r in results]):.4f} "
                f"(Fc={np.nanmean([r['r2_Fc'] for r in results]):.4f}, "
                f"Ft={np.nanmean([r['r2_Ft'] for r in results]):.4f}){extra}"
            )
        else:
            lead_str = " | ".join(
                f"{b * 5}ms: Fc={np.mean([r['leads'][b]['rmse_Fc'] for r in results]):.4f} "
                f"Ft={np.mean([r['leads'][b]['rmse_Ft'] for r in results]):.4f}"
                for b in ROLLOUT_LEADS
            )
            print(f"\n[{split_name} {self.model.ablation_mode} rollout] n={len(results)} | {lead_str}")
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="双速率 c/t Dual Transformer 预测")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--train-fraction", type=float, default=None)
    parser.add_argument("--subset-seed", type=int, default=None)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ablation-mode", choices=list(config.ABLATION_SPECS), default=None)
    group.add_argument("--training-mode", choices=["data_driven", "physics_guided"], default=None)
    parser.add_argument("--mode", choices=["tf", "rollout", "cold_start"], default="tf")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--file", type=str, default=None)
    args = parser.parse_args()

    explicit_ablation: Optional[str] = None
    if args.ablation_mode is not None or args.training_mode is not None:
        explicit_ablation = config.resolve_ablation_mode(
            training_mode=args.training_mode, ablation_mode=args.ablation_mode
        )
        config.set_ablation_mode(explicit_ablation)

    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    if args.train_fraction is not None or args.subset_seed is not None:
        cli_frac = config.TRAIN_FRACTION if args.train_fraction is None else args.train_fraction
        cli_seed = config.SUBSET_SEED if args.subset_seed is None else args.subset_seed
        config.set_train_subset(cli_frac, cli_seed)
    else:
        config.set_train_subset(config.TRAIN_FRACTION, config.SUBSET_SEED)

    ckpt = Path(args.checkpoint) if args.checkpoint else _default_checkpoint()
    if not ckpt.is_absolute():
        ckpt = _REPO_ROOT / ckpt

    predictor = DualPredictor(
        ckpt,
        expected_ablation=explicit_ablation,
        expected_train_fraction=args.train_fraction,
        expected_subset_seed=args.subset_seed,
    )
    print(f"ablation_mode={predictor.model.ablation_mode} (training_mode={config.training_mode()})")
    print(f"train_fraction={config.train_fraction()}, subset_seed={config.subset_seed()}")
    print(f"checkpoint={ckpt}")
    print(f"predictions_dir={config.get_predictions_dir(_REPO_ROOT)}")

    if args.file:
        predictor.predict_file(args.file, mode=args.mode)
    else:
        print(f"\n{'=' * 60}\n{args.split} mode={args.mode}（2s稳态段）\n{'=' * 60}")
        predictor.predict_split(args.split, mode=args.mode)


if __name__ == "__main__":
    main()
