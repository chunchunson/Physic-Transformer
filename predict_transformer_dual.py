# -*- coding: utf-8 -*-
"""
predict_transformer_dual.py — 双速率力–振 Seq2Seq 整文件块预测（TF / AR）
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
    dual_npz_path,
    infer_ratio,
    load_dual_split,
)
from data_utils import load_cutting_parameters, strip_abnormal_mark
from model_transformer_dual import PINN_Transformer_Dual
from scaler import FeatureScaler

Mode = Literal["tf"]
_REPO_ROOT = Path(__file__).parent


def _default_checkpoint() -> Path:
    return config.get_checkpoint_dir(_REPO_ROOT) / "best.pt"


def _expand_vib_to_model_ratio(vib_seg: np.ndarray, ratio: int, target_r: int) -> np.ndarray:
    if ratio == target_r:
        return vib_seg.astype(np.float32)
    if ratio == 1 and target_r == 2:
        return np.repeat(vib_seg, 2).astype(np.float32)
    raise ValueError(f"暂不支持 vib_ratio={ratio} → model_r={target_r}")


class DualPredictor:
    def __init__(self, checkpoint_path: Path | str) -> None:
        self.device = config.device
        self.checkpoint_path = Path(checkpoint_path)
        self.scaler: FeatureScaler | None = None
        self.ckpt_meta: Dict[str, Any] = {}
        self._ckpt = None
        self.cl = config.CONTEXT_LEN_FC
        self.pl = config.PRED_LEN_FC
        # 与预测长度相同，预测段不重叠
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
        src_w = ckpt["model_state_dict"]["src_embed.weight"]
        if int(src_w.shape[1]) != 6:
            raise ValueError(
                f"checkpoint 输入维是 {int(src_w.shape[1])}，当前模型是 6"
                "（力、应变、温度、切深、转速、进给）"
            )
        return PINN_Transformer_Dual().to(self.device)

    def _load_checkpoint(self) -> None:
        ckpt = self._read_ckpt()
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.ckpt_meta = {
            "epoch": ckpt.get("epoch"),
            "val_loss_data": ckpt.get("val_loss_data", ckpt.get("val_loss")),
            "training_mode": ckpt.get("training_mode"),
            "select_from_epoch": ckpt.get("select_from_epoch"),
        }
        if "scaler" in ckpt:
            self.scaler = FeatureScaler.from_dict(ckpt["scaler"])
            print(
                f"已加载 epoch={ckpt.get('epoch')} "
                f"val_data={self.ckpt_meta.get('val_loss_data')} "
                f"| scaler Fx=[{self.scaler.F_c_min:.4f}, {self.scaler.F_c_max:.4f}]"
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
            f"[WARN] 使用 train 统计重建 scaler "
            f"Fx=[{self.scaler.F_c_min:.4f}, {self.scaler.F_c_max:.4f}]"
        )
        return self.scaler

    def _build_batch(
        self,
        fx: np.ndarray,
        t_fc: np.ndarray,
        vib_x: np.ndarray,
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
        seg_fx = scaler.normalize_F_c(fx[start:end]).astype(np.float32)

        vib_i0 = int(np.searchsorted(t_vib, t_fc[start], side="left"))
        vib_i1 = vib_i0 + self.cl * ratio
        if vib_i1 > len(vib_x) or vib_i0 < 0:
            raise ValueError(f"振动覆盖不足 start={start}")
        vib_seg = scaler.normalize_vib(vib_x[vib_i0:vib_i1], "x")
        vib_model = _expand_vib_to_model_ratio(vib_seg, ratio, self.vib_r)

        ctx_fx = seg_fx[: self.cl]
        tgt_fx = seg_fx[self.cl :]
        f_mean = float(np.mean(fx[start : start + self.cl]))
        eps_u, temp_u, _ = context_physics_norm(v_f_mm_min, alpha_p_um, f_mean)

        return {
            "F_c_ctx": torch.from_numpy(ctx_fx).unsqueeze(0).to(self.device),
            "F_c_tgt": torch.from_numpy(tgt_fx).unsqueeze(0).to(self.device),
            "vib_x_ctx": torch.from_numpy(vib_model).unsqueeze(0).to(self.device),
            "eps_ctx": torch.full((1, self.cl), eps_u, device=self.device),
            "T_ctx": torch.full((1, self.cl), temp_u, device=self.device),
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
        path = dual_npz_path(self.data_dir, file_name)
        d = np.load(path)
        t_fc = np.asarray(d["t_fc"], dtype=np.float64)
        fx = np.asarray(d[config.USE_FORCE_CHANNEL], dtype=np.float64)
        t_vib = np.asarray(d["t_vib"], dtype=np.float64)
        vib_x = np.asarray(d[config.USE_VIB_CHANNEL], dtype=np.float64)
        fs_fc = float(np.asarray(d["fs_fc"]).reshape(-1)[0])
        fs_vib = float(np.asarray(d["fs_vib"]).reshape(-1)[0])
        n_fc = min(len(t_fc), len(fx))
        n_vib = min(len(t_vib), len(vib_x))
        t_fc, fx = t_fc[:n_fc], fx[:n_fc]
        t_vib, vib_x = t_vib[:n_vib], vib_x[:n_vib]
        t_fc, fx, t_vib, vib_x, dur_s = crop_to_steady_2s(
            file_name, t_fc, fx, t_vib, vib_x
        )
        n_fc = len(t_fc)
        n_vib = len(t_vib)
        print(f"  2s稳态段 dur={dur_s:.4f}s, n_fc={n_fc}, n_vib={n_vib}")
        ratio = infer_ratio(fs_fc, fs_vib, n_fc, n_vib)
        total = self.cl + self.pl
        if n_fc < total:
            print("  文件过短")
            return None

        max_start = n_fc - total
        max_by_vib = (n_vib // ratio) - self.cl
        max_start = min(max_start, max_by_vib)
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

        accum_pred = np.zeros(n_fc, dtype=np.float64)
        accum_weight = np.zeros(n_fc, dtype=np.float64)
        accum_eps = np.zeros(n_fc, dtype=np.float64)
        accum_T = np.zeros(n_fc, dtype=np.float64)
        accum_edot = np.zeros(n_fc, dtype=np.float64)
        n_blocks = 0
        starts_used: list[int] = []

        for start in range(0, max_start + 1, self.stride):
            vib_i0 = int(np.searchsorted(t_vib, t_fc[start], side="left"))
            if vib_i0 + self.cl * ratio > n_vib:
                continue
            batch = self._build_batch(
                fx,
                t_fc,
                vib_x,
                t_vib,
                ratio,
                start,
                alpha_p_norm,
                alpha_p_um,
                n_rpm,
                n_rpm_norm,
                v_f_norm,
                v_f_mm_min,
                scaler,
                fs_fc,
                fs_vib,
                dt_fc,
            )
            fc_p, eps_p, T_p, edot_p = self.model.predict_block(batch, mode=mode)
            fc_np = fc_p.squeeze(0).cpu().numpy()
            eps_np = eps_p.squeeze(0).cpu().numpy()
            T_np = T_p.squeeze(0).cpu().numpy()
            edot_np = float(edot_p.reshape(-1)[0].cpu())
            for k in range(self.pl):
                idx = start + self.cl + k
                accum_pred[idx] = fc_np[k]
                accum_eps[idx] = eps_np[k]
                accum_T[idx] = T_np[k]
                accum_edot[idx] = edot_np
                accum_weight[idx] = 1.0
            starts_used.append(start)
            n_blocks += 1

        if n_blocks == 0:
            print("  没有可用窗口")
            return None

        valid = accum_weight > 0
        out_fc_norm = np.full(n_fc, np.nan, dtype=np.float64)
        out_eps_n = np.full(n_fc, np.nan, dtype=np.float64)
        out_T_n = np.full(n_fc, np.nan, dtype=np.float64)
        out_edot = np.full(n_fc, np.nan, dtype=np.float64)
        out_fc_norm[valid] = accum_pred[valid] / accum_weight[valid]
        out_eps_n[valid] = accum_eps[valid] / accum_weight[valid]
        out_T_n[valid] = accum_T[valid] / accum_weight[valid]
        out_edot[valid] = accum_edot[valid] / accum_weight[valid]

        out_fc = scaler.denormalize_F_c(out_fc_norm)
        out_eps = config.eps_phys_from_unit(out_eps_n)
        out_T = config.temp_phys_from_unit(out_T_n)

        # persistence：每个窗口用上下文最后一个真实力铺满这 0.05 s
        persist = np.full(n_fc, np.nan, dtype=np.float64)
        for start in starts_used:
            last = float(fx[start + self.cl - 1])
            persist[start + self.cl : start + total] = last

        pred_eval = out_fc[valid]
        tgt_eval = fx[valid]
        persist_eval = persist[valid]
        rmse = float(np.sqrt(np.mean((pred_eval - tgt_eval) ** 2)))
        mape = float(np.mean(np.abs((pred_eval - tgt_eval) / (tgt_eval + 1e-8))) * 100.0)
        ss_res = float(np.sum((tgt_eval - pred_eval) ** 2))
        ss_tot = float(np.sum((tgt_eval - np.mean(tgt_eval)) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
        ss_res_p = float(np.sum((tgt_eval - persist_eval) ** 2))
        persist_r2 = float(1.0 - ss_res_p / ss_tot) if ss_tot > 0 else float("nan")
        delta_r2 = float(r2 - persist_r2) if np.isfinite(r2) and np.isfinite(persist_r2) else float("nan")
        rmse_persist = float(np.sqrt(np.mean((persist_eval - tgt_eval) ** 2)))

        if save_path is None:
            save_dir = config.get_predictions_dir(_REPO_ROOT)
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / f"{file_name}_pred_dual_{mode}.npz"

        save_path = Path(save_path)
        np.savez(
            save_path,
            F_c_pred=out_fc,
            F_c_target=fx,
            F_c_persist=persist,
            eps_pred=out_eps,
            T_pred=out_T,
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
            rmse=np.float32(rmse),
            mape=np.float32(mape),
            r2=np.float32(r2),
            segment=np.asarray("steady_2s", dtype=object),
            segment_duration_s=np.float32(dur_s),
            persist_r2=np.float32(persist_r2),
            delta_r2_vs_persist=np.float32(delta_r2),
            rmse_persist=np.float32(rmse_persist),
            rmse_h005=np.float32(rmse),
            rmse_persist_h005=np.float32(rmse_persist),
        )

        n_eval = int(np.sum(valid))
        print(
            f"  块数={n_blocks}，可评估点={n_eval}，"
            f"RMSE={rmse:.4f} N，MAPE={mape:.2f}%，"
            f"R²={r2:.4f} (persist={persist_r2:.4f}, Δ={delta_r2:+.4f}) | "
            f"0.05s={rmse:.4f}/{rmse_persist:.4f} N"
        )
        print(f"  已保存：{save_path}")
        return {
            "file_name": file_name,
            "mode": mode,
            "rmse": rmse,
            "mape": mape,
            "r2": r2,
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
        results = []
        for fn in split[split_name]:
            r = self.predict_file(fn, mode=mode)
            if r:
                results.append(r)
        if results:
            mean_r2 = float(np.mean([r["r2"] for r in results]))
            mean_rmse = float(np.mean([r["rmse"] for r in results]))
            mean_d = float(np.mean([r["delta_r2_vs_persist"] for r in results]))
            mean_h005 = float(np.mean([r["rmse_h005"] for r in results]))
            print(
                f"\n[{split_name} {mode}] n={len(results)} "
                f"mean R2={mean_r2:.4f}, mean RMSE={mean_rmse:.4f} N, "
                f"mean dR2={mean_d:.4f} | 0.05s={mean_h005:.4f} N"
            )
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="双速率 Dual Transformer 预测")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument(
        "--training-mode",
        choices=["data_driven", "physics_guided"],
        default=None,
    )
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
