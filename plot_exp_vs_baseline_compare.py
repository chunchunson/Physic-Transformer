# -*- coding: utf-8 -*-
"""测试集 2 秒稳态段：physics（红）与 data_driven（蓝）叠在同一张图上。"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO = Path(__file__).resolve().parent
OUT = _REPO / "results" / "figures_data" / "compare_tf_2s_lp0p15"
DD_DIR = _REPO / "predictions" / "transformer_dual_data_driven_c1500p500_r2_ss0.2"
LP_DIR = (
    _REPO
    / "predictions"
    / "transformer_dual_physics_guided_c1500p500_r2_ss0.2_lp0p15"
)
SPLIT = _REPO / "Dataset" / "Processed_dual" / "split_dual.json"

COLOR_TRUE = "#F4A23C"
COLOR_DATA = "#1F4E8C"
COLOR_PHYS = "#E53935"


def _setup_font() -> None:
    from matplotlib import font_manager

    for name in ("Microsoft YaHei", "SimHei", "SimSun"):
        if any(name.lower() in f.name.lower() for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            break


def _load_eval(path: Path) -> dict:
    d = np.load(path, allow_pickle=True)
    mask = np.asarray(d["eval_mask"], dtype=bool).reshape(-1)
    return {
        "t": np.asarray(d["time"], dtype=np.float64).reshape(-1)[mask],
        "y": np.asarray(d["F_c_target"], dtype=np.float64).reshape(-1)[mask],
        "pred": np.asarray(d["F_c_pred"], dtype=np.float64).reshape(-1)[mask],
        "r2": float(d["r2"]),
        "rmse": float(d["rmse"]),
        "delta_r2": float(d["delta_r2_vs_persist"]),
        "persist_rmse": float(d["rmse_persist"]),
    }


def _plot_series(fn: str, dd: dict, lp: dict) -> Path:
    t, y = dd["t"], dd["y"]
    err_data = dd["pred"] - y
    err_phys = lp["pred"] - y
    span = float(t[-1] - t[0]) if len(t) > 1 else 0.0

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    ax = axes[0]
    ax.plot(t, y, color=COLOR_TRUE, lw=1.3, label="True", zorder=2)
    ax.plot(t, dd["pred"], color=COLOR_DATA, lw=1.5, label="data_driven", zorder=3)
    ax.plot(t, lp["pred"], color=COLOR_PHYS, lw=1.6, label="physics", zorder=4)
    ax.set_ylabel("Cutting Force Fc (N)")
    ax.set_title(
        f"Time Series Comparison: {fn} (tf, 2s steady)\n"
        f"shown: {len(t)} pts, ~{span:.2f} s"
    )
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(t, err_data, color=COLOR_DATA, lw=1.0, label="data_driven error")
    ax.plot(t, err_phys, color=COLOR_PHYS, lw=1.0, label="physics error")
    ax.axhline(0.0, color="#3B3B3B", ls="--", lw=1.1, label="Zero Error")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Prediction Error (N)")
    ax.set_title("Error vs Time")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out = OUT / f"{fn}_tf_overlay.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_metrics(fn: str, dd: dict, lp: dict) -> Path:
    labels = ["R2", "dR2 vs persist", "RMSE (N)", "persist RMSE (N)"]
    phys_vals = [lp["r2"], lp["delta_r2"], lp["rmse"], lp["persist_rmse"]]
    data_vals = [dd["r2"], dd["delta_r2"], dd["rmse"], dd["persist_rmse"]]

    fig, axes = plt.subplots(1, 4, figsize=(12.6, 3.8))
    for ax, name, vp, vd in zip(axes, labels, phys_vals, data_vals):
        bars = ax.bar(
            np.arange(2),
            [vp, vd],
            color=[COLOR_PHYS, COLOR_DATA],
            width=0.55,
            edgecolor="#222",
            linewidth=0.6,
        )
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["physics", "data"], fontsize=9)
        ax.set_title(name, fontsize=11)
        ax.axhline(0.0, color="#666", lw=0.8)
        ax.grid(True, axis="y", alpha=0.3)
        lo = min(0.0, vp, vd)
        hi = max(0.0, vp, vd)
        pad = max((hi - lo) * 0.22, 0.02)
        ax.set_ylim(lo - pad, hi + pad)
        for bar, v in zip(bars, [vp, vd]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v,
                f"{v:.4f}",
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=8,
            )
    fig.suptitle(f"Dual Metrics: {fn} (tf, 2s steady)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = OUT / f"{fn}_tf_metrics.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    _setup_font()
    OUT.mkdir(parents=True, exist_ok=True)
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    for fn in split["test"]:
        dd_path = DD_DIR / f"{fn}_pred_dual_tf.npz"
        lp_path = LP_DIR / f"{fn}_pred_dual_tf.npz"
        dd = _load_eval(dd_path)
        lp = _load_eval(lp_path)
        if len(dd["t"]) != len(lp["t"]) or not np.allclose(dd["t"], lp["t"]):
            raise RuntimeError(f"{fn}: 两组时间轴不一致")
        if not np.allclose(dd["y"], lp["y"]):
            raise RuntimeError(f"{fn}: 两组真值不一致")
        p1 = _plot_series(fn, dd, lp)
        p2 = _plot_metrics(fn, dd, lp)
        print(
            f"{fn} | phys R2={lp['r2']:.4f} RMSE={lp['rmse']:.4f} "
            f"| data R2={dd['r2']:.4f} RMSE={dd['rmse']:.4f}"
        )
        print(f"  {p1}")
        print(f"  {p2}")


if __name__ == "__main__":
    main()
