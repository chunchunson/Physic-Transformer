# -*- coding: utf-8 -*-
"""
predict_transformer_dual.py — 双速率 c/t 双通道整文件块预测（2 秒稳态段）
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
    context_physics_norm,
    crop_to_steady_2s,
    expand_vib_to_model_ratio,
    infer_ratio,
    load_dual_channels,
    load_dual_split,
)
from data_utils import load_cutting_parameters, strip_abnormal_mark
from model_transformer_dual import PINN_Transformer_Dual
from scaler import FeatureScaler

Mode = Literal["tf"]
_REPO_ROOT = Path(__file__).parent


def _default_checkpoint() -> Path:
    return config.get_checkpoint_dir(_REPO_ROOT) / "best.pt"


def _channel_metrics(
    tgt_eval: np.ndarray,
    pred_eval: np.ndarray,
    persist_eval: np.ndarray,
) -> Dict[str, float]:
    rmse = float(np.sqrt(np.mean((pred_eval - tgt_eval) ** 2)))
    mape = float(np.mean(np.abs((pred_eval - tgt_eval) / (np.abs(tgt_eval) + 1e-8))) * 100.0)
    ss_res = float(np.sum((tgt_eval - pred_eval) ** 2))
    ss_tot = float(np.sum((tgt_eval - np.mean(tgt_eval)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    ss_res_p = float(np.sum((tgt_eval - persist_eval) ** 2))
    persist_r2 = float(1.0 - ss_res_p / ss_tot) if ss_tot > 0 else float("nan")
    delta_r2 = float(r2 - persist_r2) if np.isfinite(r2) and np.isfinite(persist_r2) else float("nan")
    rmse_persist = float(np.sqrt(np.mean((persist_eval - tgt_eval) ** 2)))
    return {
        "rmse": rmse,
        "mape": mape,
        "r2": r2,
        "persist_r2": persist_r2,
        "delta_r2": delta_r2,
        "rmse_persist": rmse_persist,
    }


class DualPredictor:
    def __init__(self, checkpoint_path: Path | str) -> None:
        self.device = config.device
        self.checkpoint_path = Path(checkpoint_path)
        self.scaler: FeatureScaler | None = None
        self.ckpt_meta: Dict[str, Any] = {}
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
        dual_meta = ckpt.get("dual") if isinstance(ckpt.get("dual"), dict) else {}
        decoder_mode = dual_meta.get("decoder_mode")
        if decoder_mode != "residual_1rev_anchor":
            raise ValueError(
                f"checkpoint 缺少或不匹配 dual.decoder_mode='residual_1rev_anchor'（收到 {decoder_mode!r}），"
                "疑似旧版非残差模型权重，请用当前残差锚点模型重新训练后再预测"
            )
        expected_meta = {
            "arch": config.MODEL_ARCH,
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
            raise ValueError(
                f"checkpoint 缺少 {config.MODEL_ARCH} 权重 {missing}"
            )
        head_shape = tuple(sd["head_force.2.weight"].shape)
        expected_shape = (2, config.D_MODEL // 2)
        if head_shape != expected_shape:
            raise ValueError(
                f"checkpoint head_force.2.weight 维度为 {head_shape}，期望 {expected_shape}"
            )
        return PINN_Transformer_Dual().to(self.device)

    def _load_checkpoint(self) -> None:
        ckpt = self._read_ckpt()
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        dual_meta = ckpt["dual"]
        self.ckpt_meta = {
            "epoch": ckpt.get("epoch"),
            "val_loss_data": ckpt.get("val_loss_data", ckpt.get("val_loss")),
            "training_mode": ckpt.get("training_mode"),
            "select_from_epoch": ckpt.get("select_from_epoch"),
            "decoder_mode": dual_meta.get("decoder_mode"),
            "arch": dual_meta.get("arch"),
        }
        if "scaler" in ckpt:
            self.scaler = FeatureScaler.from_dict(ckpt["scaler"])
            print(
                f"已加载 epoch={ckpt.get('epoch')} val_data={self.ckpt_meta.get('val_loss_data')} | "
                f"Fc=[{self.scaler.force_min['Fc']:.4f}, {self.scaler.force_max['Fc']:.4f}] "
                f"Ft=[{self.scaler.force_min['Ft']:.4f}, {self.scaler.force_max['Ft']:.4f}] N"
            )
        else:
            print(f"已加载 epoch={ckpt.get('epoch')} | checkpoint 无 scaler")

    def _ensure_scaler(self) -> FeatureScaler:
        if self.scaler is not None:
            return self.scaler
        from data_loader_dual import build_dual_scaler

        split = load_dual_split()
        self.scaler = build_dual_scaler(split["train"], self.data_dir)
        print(
            f"[WARN] 使用 train 统计重建 scaler | "
            f"Fc=[{self.scaler.force_min['Fc']:.4f}, {self.scaler.force_max['Fc']:.4f}] "
            f"Ft=[{self.scaler.force_min['Ft']:.4f}, {self.scaler.force_max['Ft']:.4f}] N"
        )
        return self.scaler

    def _build_batch(
        self,
        force: np.ndarray,
        t_fc: np.ndarray,
        vib: np.ndarray,
        t_vib: np.ndarray,
        ratio: int,
        start: int,
        alpha_p_norm: float,
        alpha_p_um: float,
        n_rpm: float,
        n_rpm_norm: float,
        v_f_norm: float,
        v_f_mm_min: float,
        scaler: FeatureScaler,
        fs_fc: float,
        fs_vib: float,
        dt_fc: float,
    ) -> dict:
        end = start + self.cl + self.pl
        seg_force = scaler.normalize_force(force[start:end]).astype(np.float32)

        vib_i0 = int(np.searchsorted(t_vib, t_fc[start], side="left"))
        vib_i1 = vib_i0 + self.cl * ratio
        if vib_i0 < 0 or vib_i1 > len(vib):
            raise ValueError(f"振动覆盖不足 start={start}")
        vib_seg = scaler.normalize_vib(vib[vib_i0:vib_i1])
        vib_model = expand_vib_to_model_ratio(vib_seg, ratio, self.vib_r)

        ctx_force = seg_force[: self.cl]
        tgt_force = seg_force[self.cl :]
        fc_mean = float(np.mean(force[start : start + self.cl, 0]))
        feed_um = v_f_mm_min * 1000.0 / max(n_rpm, 1e-6)
        eps_u, temp_u, temp_k = context_physics_norm(feed_um, alpha_p_um, fc_mean)
        if not (np.isfinite(fc_mean) and np.isfinite(feed_um) and np.isfinite(alpha_p_um)):
            temp_k = float("nan")

        return {
            "force_ctx": torch.from_numpy(ctx_force).unsqueeze(0).to(self.device),
            "force_tgt": torch.from_numpy(tgt_force).unsqueeze(0).to(self.device),
            "vib_ctx": torch.from_numpy(vib_model).unsqueeze(0).to(self.device),
            "eps_ctx": torch.full((1, self.cl), eps_u, device=self.device),
            "T_ctx": torch.full((1, self.cl), temp_u, device=self.device),
            "T_ref_K": torch.tensor([[temp_k]], dtype=torch.float32, device=self.device),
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
        }

    @torch.no_grad()
    def predict_file(
        self,
        file_name: str,
        mode: Mode = "tf",
        save_path: Optional[Path] = None,
    ) -> Optional[Dict[str, Any]]:
        print(f"\n预测：{file_name}（mode={mode}）")
        scaler = self._ensure_scaler()
        t_fc, force, t_vib, vib, fs_fc, fs_vib = load_dual_channels(self.data_dir, file_name)
        t_fc, force, t_vib, vib, dur_s = crop_to_steady_2s(file_name, t_fc, force, t_vib, vib)
        n_fc, n_vib = len(t_fc), len(t_vib)
        print(f"  2s稳态段 dur={dur_s:.4f}s, n_fc={n_fc}, n_vib={n_vib}")

        ratio = infer_ratio(fs_fc, fs_vib, n_fc, n_vib)
        total = self.cl + self.pl
        if n_fc < total:
            print("  文件过短")
            return None

        max_start = min(n_fc - total, (n_vib // ratio) - self.cl)
        if max_start < 0:
            print("  振动覆盖不足")
            return None

        cutting_params = load_cutting_parameters(Path(config.CUTTING_PARAMS_FILE))
        key = file_name if file_name in cutting_params else strip_abnormal_mark(file_name)
        alpha_p_um = float(cutting_params[key]["alpha_p"])
        n_rpm = float(cutting_params[key]["n"])
        v_f_mm_min = float(cutting_params[key]["v_f"])
        alpha_p_norm = float(scaler.normalize_alpha_p(alpha_p_um))
        n_rpm_norm = float(scaler.normalize_n_rpm(n_rpm))
        v_f_norm = float(scaler.normalize_v_f(v_f_mm_min))
        dt_fc = float(np.median(np.diff(t_fc))) if n_fc > 1 else 1.0 / fs_fc

        accum_pred = np.zeros((n_fc, 2), dtype=np.float64)
        accum_weight = np.zeros(n_fc, dtype=np.float64)
        accum_eps = np.zeros(n_fc, dtype=np.float64)
        accum_T = np.zeros(n_fc, dtype=np.float64)
        accum_edot = np.zeros(n_fc, dtype=np.float64)
        accum_T_ref = np.zeros(n_fc, dtype=np.float64)
        accum_T_ref_weight = np.zeros(n_fc, dtype=np.float64)
        starts_used: list[int] = []

        for start in range(0, max_start + 1, self.stride):
            vib_i0 = int(np.searchsorted(t_vib, t_fc[start], side="left"))
            if vib_i0 + self.cl * ratio > n_vib:
                continue
            batch = self._build_batch(
                force, t_fc, vib, t_vib, ratio, start,
                alpha_p_norm, alpha_p_um, n_rpm, n_rpm_norm, v_f_norm, v_f_mm_min,
                scaler, fs_fc, fs_vib, dt_fc,
            )
            force_p, eps_p, T_p, edot_p = self.model.predict_block(batch, mode=mode)
            sl = slice(start + self.cl, start + total)
            accum_pred[sl] += force_p.squeeze(0).cpu().numpy()
            accum_eps[sl] += eps_p.squeeze(0).cpu().numpy()
            accum_T[sl] += T_p.squeeze(0).cpu().numpy()
            accum_edot[sl] += float(edot_p.reshape(-1)[0].cpu())
            accum_weight[sl] += 1.0
            t_ref_val = float(batch["T_ref_K"].reshape(-1)[0].cpu())
            if np.isfinite(t_ref_val):
                accum_T_ref[sl] += t_ref_val
                accum_T_ref_weight[sl] += 1.0
            starts_used.append(start)

        n_blocks = len(starts_used)
        if n_blocks == 0:
            print("  没有可用窗口")
            return None

        valid = accum_weight > 0
        out_force_norm = np.full((n_fc, 2), np.nan, dtype=np.float64)
        out_eps_n = np.full(n_fc, np.nan, dtype=np.float64)
        out_T_n = np.full(n_fc, np.nan, dtype=np.float64)
        out_edot = np.full(n_fc, np.nan, dtype=np.float64)
        out_force_norm[valid] = accum_pred[valid] / accum_weight[valid, None]
        out_eps_n[valid] = accum_eps[valid] / accum_weight[valid]
        out_T_n[valid] = accum_T[valid] / accum_weight[valid]
        out_edot[valid] = accum_edot[valid] / accum_weight[valid]
        out_T_ref = np.full(n_fc, np.nan, dtype=np.float64)
        t_ref_valid = valid & (accum_T_ref_weight > 0)
        out_T_ref[t_ref_valid] = accum_T_ref[t_ref_valid] / accum_T_ref_weight[t_ref_valid]

        out_force = scaler.denormalize_force(out_force_norm)
        out_Fc, out_Ft = out_force[:, 0], out_force[:, 1]
        tgt_Fc, tgt_Ft = force[:, 0], force[:, 1]
        out_eps = config.eps_phys_from_unit(out_eps_n)
        out_T = config.temp_phys_from_unit(out_T_n)

        persist = np.full((n_fc, 2), np.nan, dtype=np.float64)
        for start in starts_used:
            persist[start + self.cl : start + total] = force[start + self.cl - 1]
        persist_Fc, persist_Ft = persist[:, 0], persist[:, 1]

        m_fc = _channel_metrics(tgt_Fc[valid], out_Fc[valid], persist_Fc[valid])
        m_ft = _channel_metrics(tgt_Ft[valid], out_Ft[valid], persist_Ft[valid])
        rmse = float(0.5 * (m_fc["rmse"] + m_ft["rmse"]))
        mape = float(0.5 * (m_fc["mape"] + m_ft["mape"]))
        r2 = float(np.nanmean([m_fc["r2"], m_ft["r2"]]))
        persist_r2 = float(np.nanmean([m_fc["persist_r2"], m_ft["persist_r2"]]))
        delta_r2 = float(r2 - persist_r2) if np.isfinite(r2) and np.isfinite(persist_r2) else float("nan")
        rmse_persist = float(0.5 * (m_fc["rmse_persist"] + m_ft["rmse_persist"]))

        if save_path is None:
            save_dir = config.get_predictions_dir(_REPO_ROOT)
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / f"{file_name}_pred_dual_{mode}.npz"

        save_path = Path(save_path)
        np.savez(
            save_path,
            Fc_pred=out_Fc,
            Fc_target=tgt_Fc,
            Fc_persist=persist_Fc,
            Ft_pred=out_Ft,
            Ft_target=tgt_Ft,
            Ft_persist=persist_Ft,
            eps_pred=out_eps,
            T_pred=out_T,
            T_ref_K=out_T_ref,
            epsilon_dot=out_edot,
            time=t_fc,
            eval_mask=valid,
            alpha_p=np.float32(alpha_p_um),
            file_name=np.asarray(file_name, dtype=object),
            mode=np.asarray(mode, dtype=object),
            training_mode=np.asarray(config.training_mode(), dtype=object),
            run_name=np.asarray(config.get_run_name(), dtype=object),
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
            persist_r2=np.float32(persist_r2),
            delta_r2_vs_persist=np.float32(delta_r2),
            rmse_persist=np.float32(rmse_persist),
            rmse_h005=np.float32(rmse),
            rmse_persist_h005=np.float32(rmse_persist),
            rmse_Fc=np.float32(m_fc["rmse"]),
            mape_Fc=np.float32(m_fc["mape"]),
            r2_Fc=np.float32(m_fc["r2"]),
            persist_r2_Fc=np.float32(m_fc["persist_r2"]),
            delta_r2_Fc=np.float32(m_fc["delta_r2"]),
            rmse_persist_Fc=np.float32(m_fc["rmse_persist"]),
            rmse_Ft=np.float32(m_ft["rmse"]),
            mape_Ft=np.float32(m_ft["mape"]),
            r2_Ft=np.float32(m_ft["r2"]),
            persist_r2_Ft=np.float32(m_ft["persist_r2"]),
            delta_r2_Ft=np.float32(m_ft["delta_r2"]),
            rmse_persist_Ft=np.float32(m_ft["rmse_persist"]),
        )

        n_eval = int(np.sum(valid))
        print(
            f"  块数={n_blocks}，可评估点={n_eval} | "
            f"Fc: RMSE={m_fc['rmse']:.4f} N (persist={m_fc['rmse_persist']:.4f}), R²={m_fc['r2']:.4f} | "
            f"Ft: RMSE={m_ft['rmse']:.4f} N (persist={m_ft['rmse_persist']:.4f}), R²={m_ft['r2']:.4f}"
        )
        print(f"  已保存：{save_path}")
        return {
            "file_name": file_name,
            "mode": mode,
            "rmse": rmse,
            "rmse_Fc": m_fc["rmse"],
            "rmse_Ft": m_ft["rmse"],
            "mape": mape,
            "r2": r2,
            "r2_Fc": m_fc["r2"],
            "r2_Ft": m_ft["r2"],
            "persist_r2": persist_r2,
            "delta_r2_vs_persist": delta_r2,
            "rmse_h005": rmse,
            "rmse_persist_h005": rmse_persist,
            "save_path": str(save_path),
            "n_eval": n_eval,
        }

    def predict_split(self, split_name: str, mode: Mode = "tf") -> list[Dict[str, Any]]:
        split = load_dual_split()
        if split_name not in split:
            raise KeyError(f"未知划分: {split_name}")
        results = [r for fn in split[split_name] if (r := self.predict_file(fn, mode=mode))]
        if results:
            print(
                f"\n[{split_name} {mode}] n={len(results)} "
                f"mean RMSE={np.mean([r['rmse'] for r in results]):.4f} N "
                f"(Fc={np.mean([r['rmse_Fc'] for r in results]):.4f}, "
                f"Ft={np.mean([r['rmse_Ft'] for r in results]):.4f}) | "
                f"mean R²={np.nanmean([r['r2'] for r in results]):.4f} "
                f"(Fc={np.nanmean([r['r2_Fc'] for r in results]):.4f}, "
                f"Ft={np.nanmean([r['r2_Ft'] for r in results]):.4f})"
            )
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="双速率 c/t Dual Transformer 预测")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--training-mode", choices=["data_driven", "physics_guided"], default=None)
    parser.add_argument("--mode", choices=["tf"], default="tf")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--file", type=str, default=None)
    args = parser.parse_args()

    if args.training_mode:
        config.set_training_mode(args.training_mode)
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    ckpt = Path(args.checkpoint) if args.checkpoint else _default_checkpoint()
    if not ckpt.is_absolute():
        ckpt = _REPO_ROOT / ckpt

    print(f"training_mode={config.training_mode()}")
    print(f"checkpoint={ckpt}")
    print(f"predictions_dir={config.get_predictions_dir(_REPO_ROOT)}")

    predictor = DualPredictor(ckpt)
    if args.file:
        predictor.predict_file(args.file, mode="tf")
    else:
        print(f"\n{'=' * 60}\n{args.split} mode=tf（2s稳态段）\n{'=' * 60}")
        predictor.predict_split(args.split, mode="tf")


if __name__ == "__main__":
    main()
