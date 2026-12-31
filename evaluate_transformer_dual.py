# -*- coding: utf-8 -*-
"""
evaluate_transformer_dual.py — 双速率 c/t 双通道预测评估 + 可视化

输出至 results/figures_data/{run_name}/：
  dual_fig1_loss_data.png / dual_fig1_loss_total.png
  dual_fig2_val_accuracy.png（含 persistence 基线）
  dual_fig3_physical_{file}_tf.png
  dual_fig4_metrics_{file}_{mode}.png（Fc / Ft 并排指标）
  dual_{file}_Fc_{mode}.png / dual_{file}_Ft_{mode}.png
报告：results/transformer_evaluation_report_dual_v2_p0_{am}_p{pred}[_lp{λ}]_{run_id}[_{mode}].json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

import config
from data_loader_dual import load_dual_split
from eval_utils import calculate_metrics, plot_single_file_prediction
from formulas import formula_6_epsilon_ref
from scaler import FORCE_CHANNELS

_REPO_ROOT = Path(__file__).parent
FIG_SIZE = (12.8, 7.2)

COLOR_TRAIN = "#1F4E8C"
COLOR_VAL = "#F4A23C"
COLOR_ACC = "#1F4E8C"
COLOR_BEST = "#2E8B57"
COLOR_PERSIST = "#C0392B"
COLOR_STAGE_1 = "#E67E22"


def _smooth_epsilon_1d(eps: np.ndarray, kernel: int = 5) -> np.ndarray:
    x = np.asarray(eps, dtype=np.float64).reshape(-1)
    if x.size < kernel or kernel < 2:
        return x.copy()
    pad = kernel // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    return np.convolve(xp, np.ones(kernel, dtype=np.float64) / kernel, mode="valid")


def _extract_eps_dot(data: Dict[str, Any], mask: np.ndarray, eps: np.ndarray, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """仅读取模型保存的运动学 epsilon_dot；缺失（如 M0/M1）时不伪造有限差分。"""
    del eps
    if "epsilon_dot" in data:
        edot = np.asarray(data["epsilon_dot"], dtype=np.float64).reshape(-1)[mask]
        if edot.size > 0 and np.any(np.isfinite(edot)):
            return t, edot
    return np.array([]), np.array([])


def _extract_t_ref(
    data: Dict[str, Any], mask: np.ndarray, expected_len: Optional[int] = None
) -> Tuple[np.ndarray, Optional[float], Optional[float], str]:
    full_len = expected_len if expected_len is not None else (
        int(np.asarray(data["T_pred"]).reshape(-1).size) if "T_pred" in data else int(mask.size)
    )
    if "T_ref_K" in data:
        raw = np.asarray(data["T_ref_K"], dtype=np.float64).reshape(-1)
        if raw.size != full_len:
            raise ValueError(f"T_ref_K 长度 {raw.size} 与 T_pred 长度 {full_len} 不一致")
        arr = raw[mask] if mask.size == full_len else raw
        finite = arr[np.isfinite(arr)]
        mean_k = float(np.mean(finite)) if finite.size else None
        std_k = float(np.std(finite)) if finite.size else None
        return arr, mean_k, std_k, "window_dynamic"

    const = float(getattr(config, "T_REF_K", 700.0))
    n_out = int(np.sum(mask)) if mask.size == full_len else full_len
    return np.full(n_out, const, dtype=np.float64), const, 0.0, "config_fallback"


def _compute_physics_compliance(data: Dict[str, Any]) -> Dict[str, Any]:
    if "eps_pred" not in data or "T_pred" not in data:
        return {}
    mask = np.asarray(data.get("eval_mask", True), dtype=bool).reshape(-1)
    eps = np.asarray(data["eps_pred"], dtype=np.float64).reshape(-1)[mask]
    T = np.asarray(data["T_pred"], dtype=np.float64).reshape(-1)[mask]
    if eps.size == 0:
        return {}
    eps_ref = float(formula_6_epsilon_ref())
    t_ref_arr, t_ref_mean, t_ref_std, t_ref_source = _extract_t_ref(
        data, mask, expected_len=int(np.asarray(data["T_pred"]).reshape(-1).size)
    )
    pair_valid = np.isfinite(T) & np.isfinite(t_ref_arr)
    t_ref_valid_pct = float(np.mean(pair_valid) * 100.0) if T.size else 0.0
    t_err_mean = float(np.mean(np.abs(T[pair_valid] - t_ref_arr[pair_valid]))) if np.any(pair_valid) else None
    eps_lo, eps_hi = float(config.EPS_MIN), float(config.EPS_MAX)
    t = np.asarray(data.get("time", np.arange(len(mask))), dtype=np.float64).reshape(-1)[mask]
    _, eps_dot = _extract_eps_dot(data, mask, eps, t)
    finite_edot = eps_dot[np.isfinite(eps_dot)] if eps_dot.size else np.array([])
    return {
        "eps_mean": float(np.mean(eps)),
        "eps_std": float(np.std(eps)),
        "eps_err_vs_ref_mean": float(np.mean(np.abs(eps - eps_ref))),
        "eps_in_valid_range_pct": float(np.mean((eps >= eps_lo) & (eps <= eps_hi)) * 100.0),
        "T_mean_K": float(np.mean(T)),
        "T_std_K": float(np.std(T)),
        "T_err_vs_ref_mean_K": t_err_mean,
        "T_in_valid_range_pct": float(np.mean((T >= config.T_MIN) & (T <= config.T_MAX)) * 100.0),
        "eps_dot_mean_abs": float(np.mean(np.abs(finite_edot))) if finite_edot.size else None,
        "eps_dot_max_abs": float(np.max(np.abs(finite_edot))) if finite_edot.size else None,
        "eps_ref": eps_ref,
        "T_ref_K": t_ref_mean,
        "T_ref_K_std": t_ref_std,
        "T_ref_source": t_ref_source,
        "T_ref_valid_pct": t_ref_valid_pct,
    }


def _load_npz(path: Path) -> Dict[str, Any]:
    d = np.load(path, allow_pickle=True)
    out = {k: d[k] for k in d.files}
    out["file_name"] = str(d["file_name"].reshape(-1)[0]) if "file_name" in d else path.stem
    return out


def _load_force_norm_bounds(ckpt_dir: Path) -> Tuple[Dict[str, float], Dict[str, float]]:
    """恢复训练集 Fc / Ft 归一化上下界，与验证 L_data 使用的尺度一致。"""
    import torch
    from scaler import FeatureScaler

    ckpt = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
    scaler = FeatureScaler.from_dict(ckpt["scaler"])
    return dict(scaler.force_min), dict(scaler.force_max)


def _normalize_1d(y: np.ndarray, lo: float, hi: float) -> np.ndarray:
    span = max(hi - lo, 1e-12)
    return (y - lo) / span * 2.0 - 1.0


def _channel_eval_metrics(
    data: Dict[str, Any],
    mask: np.ndarray,
    ch: str,
    bounds: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    y_true = np.asarray(data[f"{ch}_target"], dtype=np.float64).reshape(-1)[mask]
    y_pred = np.asarray(data[f"{ch}_pred"], dtype=np.float64).reshape(-1)[mask]
    if y_true.size == 0:
        return {"samples": 0}
    m = calculate_metrics(y_true, y_pred)
    m["MSE_N"] = m["MSE"]
    m["RMSE_h005"] = m["RMSE"]
    m["bias"] = float(np.mean(y_pred - y_true))
    centered_diff = (y_pred - np.mean(y_pred)) - (y_true - np.mean(y_true))
    m["centered_RMSE"] = float(np.sqrt(np.mean(centered_diff ** 2)))
    if bounds is not None:
        lo, hi = bounds
        yn = _normalize_1d(y_true, lo, hi)
        pn = _normalize_1d(y_pred, lo, hi)
        m["MSE_norm"] = float(np.mean((yn - pn) ** 2))
        m["norm_sse"] = float(np.sum((yn - pn) ** 2))
        m["norm_count"] = int(len(yn))

    prior_key = f"{ch}_prior"
    if prior_key in data:
        prior_val = float(np.asarray(data[prior_key]).reshape(-1)[0])
        if np.isfinite(prior_val):
            m["prior_RMSE"] = float(np.sqrt(np.mean((prior_val - y_true) ** 2)))
            m["prior_bias"] = float(np.mean(prior_val - y_true))

    persist_key = f"{ch}_persist"
    if persist_key in data:
        y_per = np.asarray(data[persist_key], dtype=np.float64).reshape(-1)[mask]
        if np.all(np.isfinite(y_per)):
            ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
            ss_res_p = float(np.sum((y_true - y_per) ** 2))
            persist_r2 = float(1.0 - ss_res_p / ss_tot) if ss_tot > 0 else float("nan")
            m["persist_R2"] = persist_r2
            m["delta_R2_vs_persist"] = float(m["R2"] - persist_r2) if np.isfinite(m["R2"]) and np.isfinite(persist_r2) else float("nan")
            m["persist_RMSE"] = float(np.sqrt(np.mean((y_per - y_true) ** 2)))
            m["persist_RMSE_h005"] = m["persist_RMSE"]
    return m


def _metrics_from_npz(
    data: Dict[str, Any],
    force_bounds: Optional[Tuple[Dict[str, float], Dict[str, float]]] = None,
) -> Dict[str, Any]:
    mask = np.asarray(data.get("eval_mask", True), dtype=bool).reshape(-1)
    channels: Dict[str, Dict[str, Any]] = {}
    for ch in FORCE_CHANNELS:
        b = (force_bounds[0][ch], force_bounds[1][ch]) if force_bounds is not None else None
        channels[ch] = _channel_eval_metrics(data, mask, ch, b)

    m_fc, m_ft = channels["Fc"], channels["Ft"]
    if m_fc.get("samples", 0) == 0:
        return {"samples": 0, "channels": channels}

    def _avg(key: str) -> float:
        vals = [c[key] for c in (m_fc, m_ft) if key in c and np.isfinite(c[key])]
        return float(np.mean(vals)) if vals else float("nan")

    out: Dict[str, Any] = {
        "file_name": str(data.get("file_name", "")),
        "mode": str(data.get("mode", "unknown")),
        "samples": int(m_fc["samples"]),
        "R2": _avg("R2"),
        "RMSE": _avg("RMSE"),
        "MAE": _avg("MAE"),
        "MAPE": _avg("MAPE"),
        "MSE_N": _avg("MSE_N"),
        "RMSE_h005": _avg("RMSE_h005"),
        "persist_R2": _avg("persist_R2"),
        "delta_R2_vs_persist": _avg("delta_R2_vs_persist"),
        "persist_RMSE": _avg("persist_RMSE"),
        "persist_RMSE_h005": _avg("persist_RMSE_h005"),
        "channels": channels,
    }
    if "MSE_norm" in m_fc and "MSE_norm" in m_ft:
        out["MSE_norm"] = float(0.5 * (m_fc["MSE_norm"] + m_ft["MSE_norm"]))
        out["norm_sse"] = float(m_fc["norm_sse"] + m_ft["norm_sse"])
        out["norm_count"] = int(m_fc["norm_count"] + m_ft["norm_count"])
    return out


def _series_from_history(
    history: Dict[str, Any], scalar_key: str, breakdown_key: str, field: str
) -> List[float]:
    if history.get(scalar_key):
        return [float(x) for x in history[scalar_key]]
    bd = history.get(breakdown_key, [])
    return [float(x.get(field, np.nan)) for x in bd] if bd else []


def _best_epoch_official(history: Dict[str, Any]) -> int:
    return int(history.get("best_epoch") or history.get("best_epoch_data") or 1)


def plot_fig1_loss_curve(history: Dict[str, Any], save_path_data: Path, save_path_total: Path) -> None:
    train_total = history.get("train_losses", [])
    val_total = history.get("val_losses", [])
    train_data = _series_from_history(history, "train_data_losses", "train_loss_breakdown", "data")
    val_data = _series_from_history(history, "val_data_losses", "val_loss_breakdown", "data")
    if not train_total and not train_data:
        return

    n = max(len(train_total), len(train_data), len(val_total), len(val_data))
    epochs = np.arange(1, n + 1)
    best_ep = _best_epoch_official(history)
    best_data = float(history.get("best_val_loss", history.get("best_val_data_loss", np.nan)))
    select_from = int(history.get("select_from_epoch", 1))

    if train_data or val_data:
        fig, ax = plt.subplots(1, 1, figsize=FIG_SIZE)
        if train_data:
            ax.plot(epochs[: len(train_data)], train_data, "-", color=COLOR_TRAIN, linewidth=1.8, label="train L_data")
        if val_data:
            ax.plot(epochs[: len(val_data)], val_data, "-", color=COLOR_VAL, linewidth=1.8, label="val L_data")
        if 1 < select_from <= n:
            ax.axvline(select_from, color=COLOR_STAGE_1, linestyle=":", linewidth=1.4, label=f"select from @{select_from}")
        ax.axvline(best_ep, color=COLOR_BEST, linestyle="--", linewidth=1.4, label=f"best L_data ({best_ep})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("L_data")
        ax.set_title("Dual (c/t) Loss Curve: L_data")
        if np.isfinite(best_data):
            ax.text(best_ep, ax.get_ylim()[1] * 0.95, f"  best={best_data:.6f}", fontsize=9, color=COLOR_BEST, va="top")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, alpha=0.25)
        plt.tight_layout()
        save_path_data.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path_data, dpi=180, bbox_inches="tight")
        plt.close()
        print(f"图1(L_data) 已保存：{save_path_data}")

    if train_total or val_total:
        fig, ax = plt.subplots(1, 1, figsize=FIG_SIZE)
        if train_total:
            ax.plot(epochs[: len(train_total)], train_total, "-", color=COLOR_TRAIN, linewidth=1.8, label="train L_total")
        if val_total:
            ax.plot(epochs[: len(val_total)], val_total, "-", color=COLOR_VAL, linewidth=1.8, label="val L_total")
        ax.axvline(best_ep, color=COLOR_BEST, linestyle="--", linewidth=1.4, label=f"best ({best_ep})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("L_total")
        ax.set_title("Dual (c/t) Loss Curve: L_total")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.25)
        plt.tight_layout()
        save_path_total.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path_total, dpi=180, bbox_inches="tight")
        plt.close()
        print(f"图1(L_total) 已保存：{save_path_total}")


def plot_fig2_val_accuracy(history: Dict[str, Any], save_path: Path) -> None:
    r2 = history.get("val_r2_scores") or []
    persist = history.get("val_persist_r2_scores") or []
    if not r2:
        return
    epochs = np.arange(1, len(r2) + 1)
    best_ep = _best_epoch_official(history)

    fig, ax = plt.subplots(1, 1, figsize=FIG_SIZE)
    ax.plot(epochs, r2, "-", color=COLOR_ACC, linewidth=1.9, label="val R² (mean)")
    if history.get("val_r2_fc_scores"):
        ax.plot(epochs[: len(history["val_r2_fc_scores"])], history["val_r2_fc_scores"], "-", color="#2ca02c", linewidth=1.2, alpha=0.8, label="val R² Fc")
    if history.get("val_r2_ft_scores"):
        ax.plot(epochs[: len(history["val_r2_ft_scores"])], history["val_r2_ft_scores"], "-", color="#ff7f0e", linewidth=1.2, alpha=0.8, label="val R² Ft")
    if persist:
        ax.plot(epochs[: len(persist)], persist, "--", color=COLOR_PERSIST, linewidth=1.5, label="persistence R²")
    ax.axvline(best_ep, color=COLOR_BEST, linestyle="--", linewidth=1.5, label=f"best ({best_ep})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation R²")
    ax.set_title("Dual (c/t) Validation R² vs Epoch")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"图2 已保存：{save_path}")


def plot_fig3_physical_single(pred: Dict[str, Any], save_path: Path, *, mode: str = "tf") -> None:
    if not pred:
        return
    eps_ref = float(formula_6_epsilon_ref())
    eps_lo, eps_hi = float(config.EPS_MIN), float(config.EPS_MAX)
    T_lo, T_hi = float(config.T_MIN), float(config.T_MAX)

    fig, axes = plt.subplots(3, 1, figsize=(12.8, 10), sharex=True)
    fn = pred["file_name"]
    t = pred["time"]
    eps = pred["eps_pred"]
    T = pred["T_pred"]
    t_dot = pred["t_dot"]
    eps_dot = pred["eps_dot"]

    n_show = min(20000, len(t))
    axes[0].plot(t[:n_show], eps[:n_show], color="#1F4E8C", linewidth=1.0, label=f"{fn} ε")
    axes[1].plot(t[:n_show], T[:n_show], color="#C0392B", linewidth=1.0, label=f"{fn} T")
    if len(eps_dot) > 0:
        n2 = min(20000, len(t_dot))
        axes[2].plot(t_dot[:n2], eps_dot[:n2], color="#16A085", linewidth=1.0, label=f"{fn} ε̇")

    axes[0].axhline(eps_ref, color="red", linestyle="--", linewidth=1.2, label=f"ε_ref={eps_ref:.2f}")
    axes[0].axhspan(eps_lo, eps_hi, alpha=0.08, color="green")
    axes[0].set_ylabel("Strain ε")
    axes[0].set_title(f"Physical Variables: {fn} ({mode})")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(True, alpha=0.3)

    t_ref_raw = pred.get("T_ref_K")
    t_ref_source = pred.get("T_ref_source", "config_fallback")
    if t_ref_raw is not None and t_ref_source == "window_dynamic":
        t_ref_arr = np.asarray(t_ref_raw, dtype=np.float64).reshape(-1)
        if len(t_ref_arr) == len(t):
            finite = t_ref_arr[np.isfinite(t_ref_arr)]
            lbl = f"T_ref (mean={float(np.mean(finite)):.0f} K)" if finite.size else "T_ref (dynamic)"
            axes[1].plot(t[:n_show], t_ref_arr[:n_show], color="red", linestyle="--", linewidth=1.2, label=lbl)
        else:
            t_ref_const = float(getattr(config, "T_REF_K", 700.0))
            axes[1].axhline(t_ref_const, color="red", linestyle="--", linewidth=1.2, label=f"T_ref={t_ref_const:.0f} K")
    else:
        t_ref_const = pred.get("T_ref_mean_K")
        if t_ref_const is None or not np.isfinite(t_ref_const):
            t_ref_const = float(getattr(config, "T_REF_K", 700.0))
        axes[1].axhline(float(t_ref_const), color="red", linestyle="--", linewidth=1.2, label=f"T_ref={float(t_ref_const):.0f} K")
    axes[1].axhspan(T_lo, T_hi, alpha=0.08, color="green")
    axes[1].set_ylabel("T (K)")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(True, alpha=0.3)

    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("ε̇ (s⁻¹)")
    axes[2].legend(loc="upper right", fontsize=8)
    axes[2].grid(True, alpha=0.3)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"图3 已保存：{save_path}")


def plot_fig4_metrics_single(
    metrics: Dict[str, Any],
    save_path: Path,
    *,
    file_name: str,
    infer_mode: str = "tf",
) -> None:
    channels = metrics.get("channels") or {}
    m_fc, m_ft = channels.get("Fc", {}), channels.get("Ft", {})
    labels = ["R2", "ΔR2 vs persist", "RMSE (N)", "persist RMSE (N)"]
    keys = ["R2", "delta_R2_vs_persist", "RMSE", "persist_RMSE"]
    vals_fc = [float(m_fc.get(k, np.nan)) for k in keys]
    vals_ft = [float(m_ft.get(k, np.nan)) for k in keys]
    if not any(np.isfinite(v) for v in vals_fc + vals_ft):
        return

    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    x = np.arange(len(labels))
    w = 0.35
    b1 = ax.bar(x - w / 2, vals_fc, width=w, color="#2E8B57", edgecolor="#222", linewidth=0.7, label="Fc")
    b2 = ax.bar(x + w / 2, vals_ft, width=w, color="#1F4E8C", edgecolor="#222", linewidth=0.7, label="Ft")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_title(f"Dual (c/t) Metrics: {file_name} ({infer_mode})")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    for bars, vals in ((b1, vals_fc), (b2, vals_ft)):
        for bar, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v,
                    f"{v:.4f}",
                    ha="center",
                    va="bottom" if v >= 0 else "top",
                    fontsize=8,
                )
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"图4 已保存：{save_path}")


def _mean_finite(vals: List[float]) -> Optional[float]:
    ok = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return float(np.mean(ok)) if ok else None


def _fmt(v: Optional[float], digits: int = 4) -> str:
    if v is None:
        return "N/A"
    fv = float(v)
    return f"{fv:.{digits}f}" if np.isfinite(fv) else "N/A"


def _summarize_subset(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "n_files": len(rows),
        "mean_R2": _mean_finite([x.get("R2") for x in rows]),
        "mean_RMSE": _mean_finite([x.get("RMSE") for x in rows]),
        "mean_RMSE_h005": _mean_finite([x.get("RMSE_h005") for x in rows]),
        "mean_persist_RMSE_h005": _mean_finite([x.get("persist_RMSE_h005") for x in rows]),
        "mean_MSE_N": _mean_finite([x.get("MSE_N") for x in rows]),
        "mean_MSE_norm": _mean_finite([x.get("MSE_norm") for x in rows]),
        "mean_delta_R2_vs_persist": _mean_finite([x.get("delta_R2_vs_persist") for x in rows]),
    }
    for ch in FORCE_CHANNELS:
        ch_rows = [x["channels"][ch] for x in rows if "channels" in x and ch in x["channels"]]
        out[f"mean_R2_{ch}"] = _mean_finite([c.get("R2") for c in ch_rows])
        out[f"mean_RMSE_{ch}"] = _mean_finite([c.get("RMSE") for c in ch_rows])
        out[f"mean_bias_{ch}"] = _mean_finite([c.get("bias") for c in ch_rows])
        out[f"mean_centered_RMSE_{ch}"] = _mean_finite([c.get("centered_RMSE") for c in ch_rows])
        out[f"mean_prior_RMSE_{ch}"] = _mean_finite([c.get("prior_RMSE") for c in ch_rows])
        out[f"mean_persist_RMSE_{ch}"] = _mean_finite([c.get("persist_RMSE") for c in ch_rows])
        out[f"mean_MSE_norm_{ch}"] = _mean_finite([c.get("MSE_norm") for c in ch_rows])
    return out


def _metrics_from_rollout_npz(data: Dict[str, Any]) -> Dict[str, Any]:
    """严格按单个 lead 块汇总多步滚动指标（绝不将不同步长混在一起求均值）。"""
    pred_blocks = np.asarray(data["pred_blocks"], dtype=np.float64)            # [O, S, W, 2]
    tgt_blocks = np.asarray(data["target_blocks"], dtype=np.float64)           # [O, S, W, 2]
    pa_blocks = np.asarray(data["persist_anchor_blocks"], dtype=np.float64)
    pl_blocks = np.asarray(data["persist_last_blocks"], dtype=np.float64)
    lead_blocks = [int(x) for x in np.asarray(data["lead_blocks"]).reshape(-1)]

    leads: Dict[str, Dict[str, Any]] = {}
    for lead in lead_blocks:
        idx = lead - 1
        ch_metrics: Dict[str, Dict[str, float]] = {}
        for ch_i, ch in enumerate(FORCE_CHANNELS):
            yt = tgt_blocks[:, idx, :, ch_i].reshape(-1)
            yp = pred_blocks[:, idx, :, ch_i].reshape(-1)
            pa = pa_blocks[:, idx, :, ch_i].reshape(-1)
            pl = pl_blocks[:, idx, :, ch_i].reshape(-1)
            m = calculate_metrics(yt, yp)
            centered_diff = (yp - np.mean(yp)) - (yt - np.mean(yt))
            ch_metrics[ch] = {
                "RMSE": float(m["RMSE"]),
                "R2": float(m["R2"]),
                "bias": float(np.mean(yp - yt)),
                "centered_RMSE": float(np.sqrt(np.mean(centered_diff ** 2))),
                "persist_anchor_RMSE": float(np.sqrt(np.mean((pa - yt) ** 2))),
                "persist_last_RMSE": float(np.sqrt(np.mean((pl - yt) ** 2))),
            }
        leads[f"{lead * 5}ms"] = {
            "lead_block": lead,
            "lead_ms": lead * 5,
            "RMSE": float(0.5 * (ch_metrics["Fc"]["RMSE"] + ch_metrics["Ft"]["RMSE"])),
            "R2": float(np.nanmean([ch_metrics["Fc"]["R2"], ch_metrics["Ft"]["R2"]])),
            "persist_anchor_RMSE": float(
                0.5 * (ch_metrics["Fc"]["persist_anchor_RMSE"] + ch_metrics["Ft"]["persist_anchor_RMSE"])
            ),
            "channels": ch_metrics,
        }

    return {
        "file_name": str(data.get("file_name", "")),
        "mode": "rollout",
        "n_origins": int(pred_blocks.shape[0]),
        "leads": leads,
    }


def _summarize_rollout_subset(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    lead_keys: List[str] = list(rows[0]["leads"].keys()) if rows else []
    leads_out: Dict[str, Dict[str, Any]] = {}
    for lk in lead_keys:
        lr = [r["leads"][lk] for r in rows if lk in r.get("leads", {})]
        entry: Dict[str, Any] = {
            "n_files": len(lr),
            "mean_RMSE": _mean_finite([x.get("RMSE") for x in lr]),
            "mean_R2": _mean_finite([x.get("R2") for x in lr]),
            "mean_persist_anchor_RMSE": _mean_finite([x.get("persist_anchor_RMSE") for x in lr]),
        }
        for ch in FORCE_CHANNELS:
            cr = [x["channels"][ch] for x in lr if ch in x.get("channels", {})]
            entry[f"mean_RMSE_{ch}"] = _mean_finite([c.get("RMSE") for c in cr])
            entry[f"mean_R2_{ch}"] = _mean_finite([c.get("R2") for c in cr])
            entry[f"mean_bias_{ch}"] = _mean_finite([c.get("bias") for c in cr])
            entry[f"mean_centered_RMSE_{ch}"] = _mean_finite([c.get("centered_RMSE") for c in cr])
            entry[f"mean_persist_anchor_RMSE_{ch}"] = _mean_finite([c.get("persist_anchor_RMSE") for c in cr])
            entry[f"mean_persist_last_RMSE_{ch}"] = _mean_finite([c.get("persist_last_RMSE") for c in cr])
        leads_out[lk] = entry
    return {"n_files": len(rows), "leads": leads_out}


def _baseline_mode() -> str:
    return str(config.get_ablation_spec().get("baseline_mode", "m0"))


def _load_baseline_report(infer_mode: str = "tf") -> Optional[Dict[str, Any]]:
    """严格读取同一推理模式下的纯黑箱基线报告（再生对照组用 m0s，其余用 m0，绝不跨模式回退到 tf）。"""
    path = config.get_evaluation_report_path(_REPO_ROOT, mode=_baseline_mode(), infer_mode=infer_mode)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _compare_with_baseline(
    report: Dict[str, Any],
    baseline: Optional[Dict[str, Any]],
    infer_mode: str = "tf",
) -> Dict[str, Any]:
    if baseline is None:
        return {"available": False, "infer_mode": infer_mode}
    if baseline.get("ablation_mode") not in (None, _baseline_mode()):
        return {"available": False, "infer_mode": infer_mode}
    cur_frac = float(report.get("train_fraction", 1.0))
    base_frac = float(baseline.get("train_fraction", 1.0))
    if abs(cur_frac - base_frac) > 1e-12:
        return {"available": False, "infer_mode": infer_mode, "reason": "train_fraction_mismatch"}
    if cur_frac < 1.0 - 1e-12:
        if report.get("subset_seed", config.SUBSET_SEED) != baseline.get("subset_seed", config.SUBSET_SEED):
            return {"available": False, "infer_mode": infer_mode, "reason": "subset_seed_mismatch"}
        if report.get("train_groups") is not None and baseline.get("train_groups") is not None:
            if list(report["train_groups"]) != list(baseline["train_groups"]):
                return {"available": False, "infer_mode": infer_mode, "reason": "train_groups_mismatch"}
    seeds = report.get("train_seed"), baseline.get("train_seed")
    if None not in seeds and seeds[0] != seeds[1]:
        return {"available": False, "infer_mode": infer_mode, "reason": "train_seed_mismatch"}
    cur_keys = sorted((report.get("files") or {}).keys())
    base_keys = sorted((baseline.get("files") or {}).keys())
    if not cur_keys or cur_keys != base_keys:
        return {"available": False, "infer_mode": infer_mode, "reason": "scored_files_mismatch"}
    out: Dict[str, Any] = {
        "available": True,
        "infer_mode": infer_mode,
        "baseline_run": baseline.get("run_name"),
        "modes": {},
    }
    cur = report.get(f"summary_{infer_mode}") or {}
    base = baseline.get(f"summary_{infer_mode}") or {}
    if not cur or not base:
        return out
    if infer_mode == "rollout":
        lead_cmp: Dict[str, Any] = {}
        for lk, c_ld in (cur.get("leads") or {}).items():
            b_ld = (base.get("leads") or {}).get(lk)
            if not b_ld:
                continue
            rc, rb = c_ld.get("mean_RMSE"), b_ld.get("mean_RMSE")
            lead_cmp[lk] = {
                "mean_RMSE_current": rc,
                "mean_RMSE_baseline": rb,
                "mean_RMSE_delta": (rc - rb) if rc is not None and rb is not None else None,
                "beats_baseline_RMSE": bool(rc is not None and rb is not None and rc < rb),
            }
        out["modes"]["rollout"] = lead_cmp
        return out

    r2_c, r2_b = cur.get("mean_R2"), base.get("mean_R2")
    rmse_c, rmse_b = cur.get("mean_RMSE"), base.get("mean_RMSE")
    out["modes"][infer_mode] = {
        "mean_R2_current": r2_c,
        "mean_R2_baseline": r2_b,
        "mean_R2_delta": (r2_c - r2_b) if r2_c is not None and r2_b is not None else None,
        "mean_RMSE_current": rmse_c,
        "mean_RMSE_baseline": rmse_b,
        "mean_RMSE_delta": (rmse_c - rmse_b) if rmse_c is not None and rmse_b is not None else None,
        "beats_baseline_RMSE": bool(rmse_c is not None and rmse_b is not None and rmse_c < rmse_b),
        "beats_baseline_R2": bool(r2_c is not None and r2_b is not None and r2_c > r2_b),
    }
    return out


def run_evaluation(infer_mode: str = "tf") -> Dict[str, Any]:
    pred_dir = config.get_predictions_dir(_REPO_ROOT)
    fig_dir = config.get_figures_dir(_REPO_ROOT)
    ckpt_dir = config.get_checkpoint_dir(_REPO_ROOT)
    report_path = config.get_evaluation_report_path(_REPO_ROOT, infer_mode=infer_mode)
    config.ensure_new(report_path)
    split = load_dual_split()
    split_raw = json.loads(config.DUAL_SPLIT_JSON.read_text(encoding="utf-8"))
    split["test_in_range"] = list(split_raw.get("test_in_range", []))
    split["test_unseen_depth"] = list(split_raw.get("test_unseen_depth", []))
    test_files = split["test"]
    force_bounds = _load_force_norm_bounds(ckpt_dir)
    fmin, fmax = force_bounds
    print(
        f"训练集力范围：Fc=[{fmin['Fc']:.4f}, {fmax['Fc']:.4f}] N, "
        f"Ft=[{fmin['Ft']:.4f}, {fmax['Ft']:.4f}] N"
    )

    fig_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"ablation_mode={config.ablation_mode()} (training_mode={config.training_mode()}), infer_mode={infer_mode}, "
        f"train_fraction={config.train_fraction()}, subset_seed={config.subset_seed()}"
    )
    print(f"predictions_dir={pred_dir}")
    print(f"figures_dir={fig_dir}")
    print(f"test_files={test_files}")

    report: Dict[str, Any] = {
        "model": "transformer_dual_ct",
        "run_name": config.get_run_name(),
        "ablation_mode": config.ablation_mode(),
        "training_mode": config.training_mode(),
        "infer_mode": infer_mode,
        "train_fraction": config.train_fraction(),
        "subset_seed": config.subset_seed(),
        "force_mask_p": float(config.HYPERPARAMS.get("force_mask_p", config.FORCE_MASK_P)),
        "context_len": config.CONTEXT_LEN_FC,
        "pred_len": config.PRED_LEN_FC,
        "infer_stride": config.INFER_STRIDE_FC,
        "vib_ratio_model": config.VIB_RATIO_MODEL,
        "force_channels": list(FORCE_CHANNELS),
        "test_files": test_files,
        "files": {},
        "physics_compliance": {},
    }

    phys_tf: List[Dict[str, Any]] = []
    if infer_mode in ("tf", "cold_start"):
        mode_files: List[Dict[str, Any]] = []
        for fn in test_files:
            path = pred_dir / f"{fn}_pred_dual_{infer_mode}.npz"
            if not path.exists():
                print(f"跳过（不存在）：{path.name}")
                continue
            data = _load_npz(path)
            m = _metrics_from_npz(data, force_bounds)
            mode_files.append(m)
            report["files"][f"{fn}_{infer_mode}"] = m

            phys_m = _compute_physics_compliance(data)
            if phys_m:
                report["physics_compliance"][f"{fn}_{infer_mode}"] = phys_m

            mask = np.asarray(data.get("eval_mask", True), dtype=bool).reshape(-1)
            t_valid = np.asarray(data.get("time", np.arange(len(mask))), dtype=np.float64).reshape(-1)[mask]
            if infer_mode == "tf" and "eps_pred" in data and "T_pred" in data:
                eps_v = np.asarray(data["eps_pred"], dtype=np.float64).reshape(-1)[mask]
                T_v = np.asarray(data["T_pred"], dtype=np.float64).reshape(-1)[mask]
                t_dot, edot_v = _extract_eps_dot(data, mask, eps_v, t_valid)
                t_ref_v, t_ref_mean, _, t_ref_source = _extract_t_ref(
                    data, mask, expected_len=int(np.asarray(data["T_pred"]).reshape(-1).size)
                )
                phys_tf.append(
                    {
                        "file_name": fn,
                        "time": t_valid,
                        "eps_pred": eps_v,
                        "T_pred": T_v,
                        "T_ref_K": t_ref_v,
                        "T_ref_mean_K": t_ref_mean,
                        "T_ref_source": t_ref_source,
                        "t_dot": t_dot,
                        "eps_dot": edot_v,
                    }
                )

            if infer_mode == "tf":
                plot_fig4_metrics_single(
                    m, fig_dir / f"dual_fig4_metrics_{fn}_{infer_mode}.png", file_name=fn, infer_mode=infer_mode
                )
            for ch, lbl in (("Fc", "Cutting Force Fc (N)"), ("Ft", "Thrust Force Ft (N)")):
                plot_single_file_prediction(
                    {
                        "file_name": f"{fn} {ch} ({infer_mode})",
                        "pred": np.asarray(data[f"{ch}_pred"])[mask],
                        "target": np.asarray(data[f"{ch}_target"])[mask],
                        "time": t_valid,
                    },
                    save_path=fig_dir / f"dual_{fn}_{ch}_{infer_mode}.png",
                    force_label=lbl,
                )

        if mode_files:
            summary = _summarize_subset(mode_files)
            sse = float(sum(x.get("norm_sse", 0.0) for x in mode_files))
            n_pts = int(sum(x.get("norm_count", 0) for x in mode_files))
            summary["pooled_MSE_norm"] = (sse / n_pts) if n_pts else None
            summary["force_norm_min"] = fmin
            summary["force_norm_max"] = fmax

            for label, names in (
                ("in_range", split.get("test_in_range", [])),
                ("unseen_depth", split.get("test_unseen_depth", [])),
            ):
                chosen = [x for x in mode_files if x.get("file_name") in names]
                if chosen:
                    summary[label] = _summarize_subset(chosen)
            report[f"summary_{infer_mode}"] = summary
    elif infer_mode == "rollout":
        roll_files: List[Dict[str, Any]] = []
        for fn in test_files:
            path = pred_dir / f"{fn}_pred_dual_rollout.npz"
            if not path.exists():
                print(f"跳过（不存在）：{path.name}")
                continue
            data = _load_npz(path)
            m = _metrics_from_rollout_npz(data)
            roll_files.append(m)
            report["files"][f"{fn}_rollout"] = m

        if roll_files:
            summary = _summarize_rollout_subset(roll_files)
            for label, names in (
                ("in_range", split.get("test_in_range", [])),
                ("unseen_depth", split.get("test_unseen_depth", [])),
            ):
                chosen = [x for x in roll_files if x.get("file_name") in names]
                if chosen:
                    summary[label] = _summarize_rollout_subset(chosen)
            report["summary_rollout"] = summary
    else:
        raise ValueError(f"未知评估模式: {infer_mode!r}")

    hist_path = ckpt_dir / "training_history.json"
    if hist_path.exists():
        with open(hist_path, encoding="utf-8") as f:
            history = json.load(f)
        if infer_mode == "tf":
            plot_fig1_loss_curve(
                history,
                fig_dir / "dual_fig1_loss_data.png",
                fig_dir / "dual_fig1_loss_total.png",
            )
            plot_fig2_val_accuracy(history, fig_dir / "dual_fig2_val_accuracy.png")
        report["best_metric"] = history.get("best_metric", "data")
        report["best_epoch"] = history.get("best_epoch")
        report["best_val_loss"] = history.get("best_val_loss")
        report["best_epoch_data"] = history.get("best_epoch_data")
        report["best_val_data_loss"] = history.get("best_val_data_loss")
        report["select_from_epoch"] = history.get("select_from_epoch")
        report["selection_rule"] = history.get("selection_rule")
        if isinstance(history.get("dual"), dict):
            dual_hist = history["dual"]
            for key in ("n_train_groups", "n_train_files", "train_groups", "train_seed", "lambda_regen"):
                if key in dual_hist and dual_hist[key] is not None:
                    report[key] = dual_hist[key]
    else:
        print(f"未找到训练历史：{hist_path}")

    report["scored_test_files"] = sorted(v.get("file_name", k) for k, v in report["files"].items())
    report["baseline_comparison"] = _compare_with_baseline(
        report, _load_baseline_report(infer_mode), infer_mode=infer_mode
    )

    for pd in phys_tf:
        fn = pd.get("file_name", "unknown")
        plot_fig3_physical_single(pd, fig_dir / f"dual_fig3_physical_{fn}_tf.png", mode="tf")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n报告已保存：{report_path}")
    s = report.get(f"summary_{infer_mode}")
    if s and infer_mode in ("tf", "cold_start"):
        extra_all = ""
        if infer_mode == "cold_start":
            extra_all = (
                f" | centered(Fc={_fmt(s.get('mean_centered_RMSE_Fc'))}, Ft={_fmt(s.get('mean_centered_RMSE_Ft'))}) "
                f"| bias(Fc={_fmt(s.get('mean_bias_Fc'))}, Ft={_fmt(s.get('mean_bias_Ft'))}) "
                f"| prior RMSE(Fc={_fmt(s.get('mean_prior_RMSE_Fc'))}, Ft={_fmt(s.get('mean_prior_RMSE_Ft'))})"
            )
        print(
            f"  [{infer_mode} 全体] mean RMSE={_fmt(s.get('mean_RMSE'))} N "
            f"(Fc={_fmt(s.get('mean_RMSE_Fc'))}, Ft={_fmt(s.get('mean_RMSE_Ft'))}) | "
            f"mean R²={_fmt(s.get('mean_R2'))} (Fc={_fmt(s.get('mean_R2_Fc'))}, Ft={_fmt(s.get('mean_R2_Ft'))}){extra_all}"
        )
        for label, title in (("in_range", "切深 1–5 μm"), ("unseen_depth", "切深 6–7 μm")):
            sub = s.get(label)
            if sub:
                if infer_mode == "cold_start":
                    print(
                        f"  [{infer_mode} {title}] RMSE Fc={_fmt(sub.get('mean_RMSE_Fc'))} Ft={_fmt(sub.get('mean_RMSE_Ft'))} N | "
                        f"centered Fc={_fmt(sub.get('mean_centered_RMSE_Fc'))} Ft={_fmt(sub.get('mean_centered_RMSE_Ft'))} | "
                        f"prior Fc={_fmt(sub.get('mean_prior_RMSE_Fc'))} Ft={_fmt(sub.get('mean_prior_RMSE_Ft'))} N"
                    )
                else:
                    print(
                        f"  [{infer_mode} {title}] RMSE={_fmt(sub.get('mean_RMSE'))} N "
                        f"(Fc={_fmt(sub.get('mean_RMSE_Fc'))}, Ft={_fmt(sub.get('mean_RMSE_Ft'))}, "
                        f"persist={_fmt(sub.get('mean_persist_RMSE_h005'))})"
                    )
    elif s and infer_mode == "rollout":
        for subset_label, title, block in (
            ("all", "全体", s),
            ("in_range", "切深 1–5 μm", s.get("in_range")),
            ("unseen_depth", "切深 6–7 μm", s.get("unseen_depth")),
        ):
            if not block:
                continue
            lead_txt = " | ".join(
                f"{lk}: Fc={_fmt(lv.get('mean_RMSE_Fc'))} Ft={_fmt(lv.get('mean_RMSE_Ft'))} "
                f"(anc={_fmt(lv.get('mean_persist_anchor_RMSE_Fc'))}/{_fmt(lv.get('mean_persist_anchor_RMSE_Ft'))})"
                for lk, lv in (block.get("leads") or {}).items()
            )
            print(f"  [rollout {title}] {lead_txt}")

    bc = report.get("baseline_comparison", {})
    if bc.get("available"):
        bm = bc.get("modes", {}).get(infer_mode)
        if infer_mode == "rollout" and isinstance(bm, dict):
            delta_txt = " | ".join(
                f"{lk}: ΔRMSE={_fmt(v.get('mean_RMSE_delta'))}" for lk, v in bm.items()
            )
            print(f"  [vs {_baseline_mode().upper()} rollout] {delta_txt}")
        elif isinstance(bm, dict):
            print(
                f"  [vs {_baseline_mode().upper()} {infer_mode}] ΔRMSE={_fmt(bm.get('mean_RMSE_delta'))} | "
                f"ΔR²={_fmt(bm.get('mean_R2_delta'))}"
            )
    else:
        print(f"  [vs {_baseline_mode().upper()} {infer_mode}] 尚未有同模式基线报告（可先训练并评估基线档位）")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="双速率 c/t Dual 评估")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ablation-mode", choices=list(config.ABLATION_SPECS), default=None)
    group.add_argument("--training-mode", choices=["data_driven", "physics_guided"], default=None)
    parser.add_argument("--mode", choices=["tf", "rollout", "cold_start"], default="tf")
    parser.add_argument("--train-fraction", type=float, default=config.TRAIN_FRACTION)
    parser.add_argument("--subset-seed", type=int, default=config.SUBSET_SEED)
    parser.add_argument("--lambda-regen", type=float, default=config.LAMBDA_REGEN, help="须与训练时一致，用于定位 m2r 的运行目录")
    parser.add_argument("--run-id", type=str, required=True, help="训练结束时打印的运行编号")
    args = parser.parse_args()
    config.set_run_id(args.run_id)
    config.set_lambda_regen(args.lambda_regen)
    if args.ablation_mode is not None or args.training_mode is not None:
        config.set_ablation_mode(
            config.resolve_ablation_mode(
                training_mode=args.training_mode, ablation_mode=args.ablation_mode
            )
        )
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    config.set_train_subset(args.train_fraction, args.subset_seed)
    run_evaluation(infer_mode=args.mode)


if __name__ == "__main__":
    main()
