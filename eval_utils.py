#!/usr/bin/env python3
"""Seq2Seq 评估共用的指标计算与预测对比图（支持 Fc / Ft 双通道）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np


def calculate_metrics(y_true, y_pred) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    if y_true.size > 1 and np.std(y_true) > 0 and np.std(y_pred) > 0:
        R = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        R = float("nan")

    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    R2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    MSE = float(np.mean((y_true - y_pred) ** 2))
    RMSE = float(np.sqrt(MSE))
    MAE = float(np.mean(np.abs(y_true - y_pred)))
    MAPE = float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-8))) * 100.0)
    NSE = R2

    return {
        "R": R,
        "R2": R2,
        "MSE": MSE,
        "RMSE": RMSE,
        "MAE": MAE,
        "MAPE": MAPE,
        "NSE": NSE,
        "samples": int(len(y_true)),
    }


def plot_single_file_prediction(
    predictions: Dict[str, Any],
    save_path: Path | None = None,
    title_suffix: str = "",
    *,
    force_label: str = "Cutting Force (N)",
    max_plot_points: int = 50_000,
) -> Tuple[Path, Dict[str, float]]:
    file_name = predictions.get("file_name", "Unknown")
    y_pred = np.asarray(predictions["pred"] if "pred" in predictions else predictions["F_c_pred"])
    y_true = np.asarray(predictions["target"] if "target" in predictions else predictions["F_c_target"])
    time_arr = np.asarray(predictions.get("time", np.arange(len(y_pred))), dtype=np.float64)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    n = len(y_pred)
    plot_idx = np.arange(n, dtype=int) if (max_plot_points <= 0 or n <= max_plot_points) else np.linspace(0, n - 1, max_plot_points, dtype=int)
    t_plot = time_arr[plot_idx]
    errors = y_pred - y_true
    span_s = float(t_plot[-1] - t_plot[0]) if len(plot_idx) > 1 else 0.0

    ax = axes[0]
    ax.plot(t_plot, y_true[plot_idx], "-", color="#F4A23C", label="True", linewidth=1.4, alpha=0.95)
    ax.plot(t_plot, y_pred[plot_idx], "-", color="#1F4E8C", label="Pred", linewidth=1.4, alpha=0.95)
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel(force_label, fontsize=12)
    suf = f" {title_suffix}".rstrip() if title_suffix else ""
    sub_note = "" if len(plot_idx) == n else f" [display subsampled {len(plot_idx)}/{n}]"
    ax.set_title(
        f"Time Series Comparison: {file_name}{suf}\n"
        f"shown: {len(plot_idx)} pts, ~{span_s:.2f} s{sub_note}",
        fontsize=12,
    )
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    err_plot = errors[plot_idx]
    ax.plot(t_plot, err_plot, color="#C0392B", linewidth=1.0, alpha=0.9, label="Error")
    ax.fill_between(t_plot, err_plot, 0.0, color="#C0392B", alpha=0.18)
    ax.axhline(y=0.0, color="#3B3B3B", linestyle="--", linewidth=1.2, label="Zero Error")
    mean_err = float(np.mean(err_plot))
    ax.axhline(y=mean_err, color="g", linestyle="-", linewidth=1.2, label=f"Mean = {mean_err:.4f} N")
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel("Prediction Error (N)", fontsize=12)
    ax.set_title("Error vs Time", fontsize=14)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path is None:
        save_dir = Path(__file__).parent / "results" / "figures_data"
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / f"dual_{file_name}_prediction.png"

    save_path = Path(save_path)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    return save_path, calculate_metrics(y_true, y_pred)
