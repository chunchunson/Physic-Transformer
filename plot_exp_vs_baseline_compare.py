# -*- coding: utf-8 -*-
"""测试集 2 秒稳态段（Fc / Ft 双通道）：physics（红）与 data_driven（蓝）红蓝对比图。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from scaler import FORCE_CHANNELS

_REPO = Path(__file__).resolve().parent

COLOR_TRUE = "#F4A23C"
COLOR_DATA = "#1F4E8C"
COLOR_PHYS = "#E53935"

CHANNEL_YLABEL = {
    "Fc": "Cutting Force Fc (N)",
    "Ft": "Thrust Force Ft (N)",
}


def _setup_font() -> None:
    from matplotlib import font_manager

    for name in ("Microsoft YaHei", "SimHei", "SimSun"):
        if any(name.lower() in f.name.lower() for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            break


def _load_eval(path: Path) -> Dict:
    d = np.load(path, allow_pickle=True)
    mask = np.asarray(d["eval_mask"], dtype=bool).reshape(-1)
    out: Dict = {
        "t": np.asarray(d["time"], dtype=np.float64).reshape(-1)[mask],
        "channels": {},
    }
    for ch in FORCE_CHANNELS:
        out["channels"][ch] = {
            "y": np.asarray(d[f"{ch}_target"], dtype=np.float64).reshape(-1)[mask],
            "pred": np.asarray(d[f"{ch}_pred"], dtype=np.float64).reshape(-1)[mask],
            "r2": float(d[f"r2_{ch}"]),
            "rmse": float(d[f"rmse_{ch}"]),
            "delta_r2": float(d[f"delta_r2_{ch}"]),
            "persist_rmse": float(d[f"rmse_persist_{ch}"]),
        }
    return out


def _plot_series(fn: str, ch: str, t: np.ndarray, dd_ch: Dict, lp_ch: Dict, out_dir: Path) -> Path:
    y = dd_ch["y"]
    err_data = dd_ch["pred"] - y
    err_phys = lp_ch["pred"] - y
    span = float(t[-1] - t[0]) if len(t) > 1 else 0.0

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    ax = axes[0]
    ax.plot(t, y, color=COLOR_TRUE, lw=1.3, label="True", zorder=2)
    ax.plot(t, dd_ch["pred"], color=COLOR_DATA, lw=1.5, label="data_driven", zorder=3)
    ax.plot(t, lp_ch["pred"], color=COLOR_PHYS, lw=1.6, label="physics", zorder=4)
    ax.set_ylabel(CHANNEL_YLABEL.get(ch, f"{ch} (N)"))
    ax.set_title(
        f"Time Series Comparison: {fn} [{ch}] (tf, 2s steady)\n"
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
    ax.set_title(f"{ch} Error vs Time")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out = out_dir / f"{fn}_{ch}_tf_overlay.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_metrics(fn: str, dd: Dict, lp: Dict, out_dir: Path) -> Path:
    labels = ["R2", "dR2 vs persist", "RMSE (N)", "persist RMSE (N)"]
    keys = ["r2", "delta_r2", "rmse", "persist_rmse"]

    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.8))
    for row_i, ch in enumerate(FORCE_CHANNELS):
        dd_c, lp_c = dd["channels"][ch], lp["channels"][ch]
        for col_i, (name, key) in enumerate(zip(labels, keys)):
            ax = axes[row_i, col_i]
            vp, vd = float(lp_c[key]), float(dd_c[key])
            bar_vals = [vp if np.isfinite(vp) else 0.0, vd if np.isfinite(vd) else 0.0]
            bars = ax.bar(
                np.arange(2),
                bar_vals,
                color=[COLOR_PHYS, COLOR_DATA],
                width=0.55,
                edgecolor="#222",
                linewidth=0.6,
            )
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["physics", "data"], fontsize=9)
            ax.set_title(f"{ch} — {name}", fontsize=10)
            ax.axhline(0.0, color="#666", lw=0.8)
            ax.grid(True, axis="y", alpha=0.3)

            finite_vals = [v for v in (0.0, vp, vd) if np.isfinite(v)]
            lo, hi = min(finite_vals), max(finite_vals)
            pad = max((hi - lo) * 0.22, 0.02)
            ax.set_ylim(lo - pad, hi + pad)

            for bar, raw_v, plot_v in zip(bars, (vp, vd), bar_vals):
                txt = f"{raw_v:.4f}" if np.isfinite(raw_v) else "NaN"
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    plot_v,
                    txt,
                    ha="center",
                    va="bottom" if plot_v >= 0 else "top",
                    fontsize=8,
                )

    fig.suptitle(f"Dual (c/t) Metrics: {fn} (tf, 2s steady)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = out_dir / f"{fn}_tf_metrics.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def _default_dirs() -> tuple[Path, Path, Path]:
    dd_dir = _REPO / "predictions" / config.get_run_name("data_driven")
    lp_dir = _REPO / "predictions" / config.get_run_name("physics_guided")
    lp_tag = config._physics_run_tag("physics_guided")
    out_dir = _REPO / "results" / "figures_data" / f"compare_tf_2s{lp_tag}{config._run_id_tag()}"
    return dd_dir, lp_dir, out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="测试集双通道 (Fc/Ft) physics vs data_driven 叠图对比")
    parser.add_argument("--run-id", type=str, required=True, help="训练结束时打印的运行编号")
    parser.add_argument("--dd-dir", type=str, default=None, help="data_driven 预测目录，默认按 run-id 查找")
    parser.add_argument("--lp-dir", type=str, default=None, help="physics_guided 预测目录，默认按 run-id 查找")
    parser.add_argument("--out-dir", type=str, default=None, help="对比图输出目录，默认带 run-id")
    parser.add_argument("--split-json", type=str, default=str(config.DUAL_SPLIT_JSON))
    args = parser.parse_args()
    config.set_run_id(args.run_id)

    dd_dir, lp_dir, out_dir = (
        Path(given) if given else default
        for given, default in zip((args.dd_dir, args.lp_dir, args.out_dir), _default_dirs())
    )
    config.ensure_new(out_dir)
    _setup_font()
    out_dir.mkdir(parents=True, exist_ok=True)

    split = json.loads(Path(args.split_json).read_text(encoding="utf-8"))
    rows: List[Dict] = []

    for fn in split["test"]:
        dd_path = dd_dir / f"{fn}_pred_dual_tf.npz"
        lp_path = lp_dir / f"{fn}_pred_dual_tf.npz"
        if not dd_path.exists() or not lp_path.exists():
            print(f"跳过 {fn}（缺少预测文件：dd={dd_path.exists()}, lp={lp_path.exists()}）")
            continue
        dd = _load_eval(dd_path)
        lp = _load_eval(lp_path)
        if len(dd["t"]) != len(lp["t"]) or not np.allclose(dd["t"], lp["t"]):
            raise RuntimeError(f"{fn}: 两组时间轴不一致")

        for ch in FORCE_CHANNELS:
            if not np.allclose(dd["channels"][ch]["y"], lp["channels"][ch]["y"]):
                raise RuntimeError(f"{fn} [{ch}]: 两组真值不一致")
            _plot_series(fn, ch, dd["t"], dd["channels"][ch], lp["channels"][ch], out_dir)
        _plot_metrics(fn, dd, lp, out_dir)

        fc_p, fc_d = lp["channels"]["Fc"], dd["channels"]["Fc"]
        ft_p, ft_d = lp["channels"]["Ft"], dd["channels"]["Ft"]
        rows.append(
            {
                "fn": fn,
                "phys_fc_rmse": fc_p["rmse"],
                "data_fc_rmse": fc_d["rmse"],
                "phys_ft_rmse": ft_p["rmse"],
                "data_ft_rmse": ft_d["rmse"],
            }
        )
        print(
            f"{fn} | Fc RMSE phys/data={fc_p['rmse']:.4f}/{fc_d['rmse']:.4f} N "
            f"| Ft RMSE phys/data={ft_p['rmse']:.4f}/{ft_d['rmse']:.4f} N"
        )

    if rows:
        print(
            f"\n汇总 (n={len(rows)}) → {out_dir}\n"
            f"  mean Fc RMSE: phys={np.mean([r['phys_fc_rmse'] for r in rows]):.4f} N vs "
            f"data={np.mean([r['data_fc_rmse'] for r in rows]):.4f} N\n"
            f"  mean Ft RMSE: phys={np.mean([r['phys_ft_rmse'] for r in rows]):.4f} N vs "
            f"data={np.mean([r['data_ft_rmse'] for r in rows]):.4f} N"
        )


if __name__ == "__main__":
    main()
