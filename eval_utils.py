#!/usr/bin/env python3
"""Seq2Seq 评估共用的指标计算与预测对比图。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np


def calculate_metrics(y_true, y_pred) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    correlation_matrix = np.corrcoef(y_true, y_pred)
    R = float(correlation_matrix[0, 1])

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    R2 = float(1 - (ss_res / ss_tot))

    MSE = float(np.mean((y_true - y_pred) ** 2))
    RMSE = float(np.sqrt(MSE))
    MAE = float(np.mean(np.abs(y_true - y_pred)))

    epsilon = 1e-8
    MAPE = float(np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100)
    NSE = float(1 - (np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2)))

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
    max_plot_points: int = 50_000,
) -> Tuple[Path, Dict[str, float]]:
    file_name = predictions.get("file_name", "Unknown")
    F_c_pred = np.asarray(predictions["F_c_pred"])
    F_c_target = np.asarray(predictions["F_c_target"])
    time_arr = np.asarray(predictions.get("time", np.arange(len(F_c_pred))), dtype=np.float64)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    ax = axes[0]
    n = len(F_c_pred)
    if max_plot_points <= 0 or n <= max_plot_points:
        plot_idx = np.arange(n, dtype=int)
    else:
        plot_idx = np.linspace(0, n - 1, max_plot_points, dtype=int)
    t_plot = time_arr[plot_idx]
    errors = F_c_pred - F_c_target
    span_s = float(t_plot[-1] - t_plot[0]) if len(plot_idx) > 1 else 0.0
    true_color = "#F4A23C"   # 橙：真实值
    pred_color = "#1F4E8C"   # 深蓝：预测值
    err_color = "#C0392B"    # 砖红：误差
    ax.plot(t_plot, F_c_target[plot_idx], "-", color=true_color, label="True", linewidth=1.4, alpha=0.95)
    ax.plot(t_plot, F_c_pred[plot_idx], "-", color=pred_color, label="Pred", linewidth=1.4, alpha=0.95)
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel("Cutting Force Fc (N)", fontsize=12)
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
    ax.plot(t_plot, err_plot, color=err_color, linewidth=1.0, alpha=0.9, label="Error")
    ax.fill_between(t_plot, err_plot, 0.0, color=err_color, alpha=0.18)
    ax.axhline(y=0.0, color="#3B3B3B", linestyle="--", linewidth=1.2, label="Zero Error")
    mean_err = float(np.mean(errors[plot_idx]))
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

    metrics = calculate_metrics(F_c_target, F_c_pred)
    return save_path, metrics
