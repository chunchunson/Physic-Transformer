# -*- coding: utf-8 -*-
"""
evaluate_transformer_dual.py — 双速率 Dual 预测评估 + 可视化

输出至 results/figures_data/{run_name}/：
  dual_fig1_loss_data.png / dual_fig1_loss_total.png
  dual_fig2_val_accuracy.png（含 persistence 基线）
  dual_fig3_physical_{file}_tf.png
  dual_fig4_metrics_{file}_{mode}.png
  dual_{file}_{mode}.png
报告：results/transformer_evaluation_report_dual_{mode}.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np

import config

from data_loader_dual import load_dual_split
from eval_utils import calculate_metrics, plot_single_file_prediction
from formulas import formula_6_epsilon_ref

_REPO_ROOT = Path(__file__).parent
FIG_SIZE = (12.8, 7.2)
EPSILON_DOT_PLOT_YLIM = 150.0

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
    w = np.ones(kernel, dtype=np.float64) / kernel
    return np.convolve(xp, w, mode="valid")


def _compute_physics_compliance(data: Dict[str, Any]) -> Dict[str, Any]:
    if "eps_pred" not in data or "T_pred" not in data:
        return {}
    mask = np.asarray(data.get("eval_mask", True), dtype=bool).reshape(-1)
    eps = np.asarray(data["eps_pred"], dtype=np.float64).reshape(-1)[mask]
    T = np.asarray(data["T_pred"], dtype=np.float64).reshape(-1)[mask]
    if eps.size == 0:
        return {}
    eps_ref = float(formula_6_epsilon_ref())
    T_ref = float(getattr(config, "T_REF_K", 700.0))
    eps_lo, eps_hi = float(config.EPS_MIN), float(config.EPS_MAX)
    t = np.asarray(data.get("time", np.arange(len(mask))), dtype=np.float64).reshape(-1)[mask]
    dt = float(np.median(np.diff(t))) if t.size > 1 else 1.0 / config.FORCE_FS_HZ
    eps_s = _smooth_epsilon_1d(eps, kernel=5)
    if eps_s.size > 2:
        eps_dot = (eps_s[2:] - eps_s[:-2]) / (2 * dt)
    else:
        eps_dot = np.array([])
    return {
        "eps_mean": float(np.mean(eps)),
        "eps_std": float(np.std(eps)),
        "eps_err_vs_ref_mean": float(np.mean(np.abs(eps - eps_ref))),
        "eps_in_valid_range_pct": float(np.mean((eps >= eps_lo) & (eps <= eps_hi)) * 100.0),
        "T_mean_K": float(np.mean(T)),
        "T_std_K": float(np.std(T)),
        "T_err_vs_ref_mean_K": float(np.mean(np.abs(T - T_ref))),
        "T_in_valid_range_pct": float(
            np.mean((T >= config.T_MIN) & (T <= config.T_MAX)) * 100.0
        ),
        "eps_dot_mean_abs": float(np.mean(np.abs(eps_dot))) if eps_dot.size else None,
        "eps_dot_max_abs": float(np.max(np.abs(eps_dot))) if eps_dot.size else None,
        "eps_ref": eps_ref,
        "T_ref_K": T_ref,
    }


def _load_npz(path: Path) -> Dict[str, Any]:
    d = np.load(path, allow_pickle=True)
    out = {k: d[k] for k in d.files}
    out["file_name"] = str(d["file_name"].reshape(-1)[0]) if "file_name" in d else path.stem
    return out


def _load_fc_norm_bounds(ckpt_dir: Path) -> tuple[float, float]:
    """训练集 Fx 的归一化上下界，与验证 L_data 使用的尺度相同。"""
    import torch
    from scaler import FeatureScaler

    ckpt = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
    scaler = FeatureScaler.from_dict(ckpt["scaler"])
    return float(scaler.F_c_min), float(scaler.F_c_max)


def _normalize_fc(y: np.ndarray, lo: float, hi: float) -> np.ndarray:
    span = max(hi - lo, 1e-12)
    return (y - lo) / span * 2.0 - 1.0


def _metrics_from_npz(
    data: Dict[str, Any],
    fc_bounds: tuple[float, float] | None = None,
) -> Dict[str, Any]:
    mask = np.asarray(data.get("eval_mask", True), dtype=bool).reshape(-1)
    y_true = np.asarray(data["F_c_target"], dtype=np.float64).reshape(-1)[mask]
    y_pred = np.asarray(data["F_c_pred"], dtype=np.float64).reshape(-1)[mask]
    if len(y_true) == 0:
        return {"samples": 0}
    base = calculate_metrics(y_true, y_pred)
    if fc_bounds is not None:
        lo, hi = fc_bounds
        yn = _normalize_fc(y_true, lo, hi)
        pn = _normalize_fc(y_pred, lo, hi)
        base["MSE_N"] = base["MSE"]
        base["MSE_norm"] = float(np.mean((yn - pn) ** 2))
        base["norm_sse"] = float(np.sum((yn - pn) ** 2))
        base["norm_count"] = int(len(yn))
    out: Dict[str, Any] = {
        **base,
        "samples": len(y_true),
        "mode": str(data.get("mode", "unknown")),
        "file_name": str(data.get("file_name", "")),
    }
    if "F_c_persist" in data:
        y_per = np.asarray(data["F_c_persist"], dtype=np.float64).reshape(-1)[mask]
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        ss_res_p = float(np.sum((y_true - y_per) ** 2))
        persist_r2 = float(1.0 - ss_res_p / ss_tot) if ss_tot > 0 else float("nan")
        out["persist_R2"] = persist_r2
        out["delta_R2_vs_persist"] = float(base["R2"] - persist_r2)
        out["persist_RMSE"] = float(np.sqrt(np.mean((y_per - y_true) ** 2)))
    elif "persist_r2" in data:
        out["persist_R2"] = float(np.asarray(data["persist_r2"]).reshape(-1)[0])
        out["delta_R2_vs_persist"] = float(
            np.asarray(data.get("delta_r2_vs_persist", np.nan)).reshape(-1)[0]
        )
    for src, dst in (
        ("rmse_h005", "RMSE_h005"),
        ("rmse_persist_h005", "persist_RMSE_h005"),
    ):
        if src in data:
            out[dst] = float(np.asarray(data[src]).reshape(-1)[0])
    return out


def _series_from_history(
    history: Dict[str, Any], scalar_key: str, breakdown_key: str, field: str
) -> List[float]:
    if history.get(scalar_key):
        return [float(x) for x in history[scalar_key]]
    bd = history.get(breakdown_key, [])
    if not bd:
        return []
    return [float(x.get(field, np.nan)) for x in bd]


def _best_epoch_official(history: Dict[str, Any]) -> int:
    return int(history.get("best_epoch") or history.get("best_epoch_data") or 1)


def plot_fig1_loss_curve(
    history: Dict[str, Any],
    save_path_data: Path,
    save_path_total: Path,
) -> None:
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
            ax.plot(
                epochs[: len(train_data)],
                train_data,
                "-",
                color=COLOR_TRAIN,
                linewidth=1.8,
                label="train L_data",
            )
        if val_data:
            ax.plot(
                epochs[: len(val_data)],
                val_data,
                "-",
                color=COLOR_VAL,
                linewidth=1.8,
                label="val L_data",
            )
        if select_from > 1 and select_from <= n:
            ax.axvline(
                select_from,
                color=COLOR_STAGE_1,
                linestyle=":",
                linewidth=1.4,
                label=f"select from @{select_from}",
            )
        ax.axvline(
            best_ep,
            color=COLOR_BEST,
            linestyle="--",
            linewidth=1.4,
            label=f"best L_data ({best_ep})",
        )
        ax.set_xlabel("Epoch")
        ax.set_ylabel("L_data")
        ax.set_title("Dual Loss Curve: L_data")
        if np.isfinite(best_data):
            ax.text(
                best_ep,
                ax.get_ylim()[1] * 0.95,
                f"  best={best_data:.6f}",
                fontsize=9,
                color=COLOR_BEST,
                va="top",
            )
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
            ax.plot(
                epochs[: len(train_total)],
                train_total,
                "-",
                color=COLOR_TRAIN,
                linewidth=1.8,
                label="train L_total",
            )
        if val_total:
            ax.plot(
                epochs[: len(val_total)],
                val_total,
                "-",
                color=COLOR_VAL,
                linewidth=1.8,
                label="val L_total",
            )
        if not getattr(config, "PHYSICS_FIXED_WEIGHTS", False):
            for ep_mark, lbl, c in [
                (config.PHYSICS_CURRICULUM_START, "physics on", COLOR_STAGE_1),
            ]:
                if ep_mark <= n:
                    ax.axvline(
                        ep_mark, color=c, linestyle=":", linewidth=1.2,
                        alpha=0.85, label=f"{lbl}@{ep_mark}",
                    )
        ax.axvline(best_ep, color=COLOR_BEST, linestyle="--", linewidth=1.4, label=f"best ({best_ep})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("L_total")
        ax.set_title("Dual Loss Curve: L_total")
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
    select_from = int(history.get("select_from_epoch", 1))

    fig, ax = plt.subplots(1, 1, figsize=FIG_SIZE)
    ax.plot(epochs, r2, "-", color=COLOR_ACC, linewidth=1.9, label="val R² (TF)")
    if persist:
        ax.plot(
            epochs[: len(persist)],
            persist,
            "--",
            color=COLOR_PERSIST,
            linewidth=1.5,
            label="persistence R²",
        )
    if select_from > 1 and select_from <= len(r2):
        ax.axvline(select_from, color=COLOR_STAGE_1, linestyle=":", linewidth=1.3, label=f"select from @{select_from}")
    ax.axvline(best_ep, color=COLOR_BEST, linestyle="--", linewidth=1.5, label=f"best ({best_ep})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation R²")
    ax.set_title("Dual Validation R² vs Epoch")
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
    T_ref = float(getattr(config, "T_REF_K", 700.0))
    eps_lo, eps_hi = float(config.EPS_MIN), float(config.EPS_MAX)
    T_lo, T_hi = float(config.T_MIN), float(config.T_MAX)

    fig, axes = plt.subplots(3, 1, figsize=(12.8, 10), sharex=True)
    fn = pred["file_name"]
    t = pred["time"]
    eps = pred["eps_pred"]
    T = pred["T_pred"]
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0 / config.FORCE_FS_HZ
    eps_s = _smooth_epsilon_1d(eps, kernel=5)
    if len(eps_s) > 2:
        eps_dot = (eps_s[2:] - eps_s[:-2]) / (2 * dt)
        t_dot = t[1:-1]
    else:
        eps_dot = np.array([])
        t_dot = np.array([])

    # 10 kHz 很长，最多画约 2 s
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

    axes[1].axhline(T_ref, color="red", linestyle="--", linewidth=1.2, label=f"T_ref={T_ref:.0f} K")
    axes[1].axhspan(T_lo, T_hi, alpha=0.08, color="green")
    axes[1].set_ylabel("T (K)")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(True, alpha=0.3)

    axes[2].axhline(0.0, color="#444444", linestyle="--", linewidth=1.0)
    if len(eps_dot) > 0:
        edot_abs = float(np.percentile(np.abs(eps_dot[: min(20000, len(eps_dot))]), 99))
        edot_lim = min(EPSILON_DOT_PLOT_YLIM, max(edot_abs * 1.3, 1.0))
    else:
        edot_lim = EPSILON_DOT_PLOT_YLIM
    axes[2].set_ylim(-edot_lim, edot_lim)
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
    labels = ["R2", "ΔR2 vs persist", "RMSE", "persist RMSE"]
    keys = ["R2", "delta_R2_vs_persist", "RMSE", "persist_RMSE"]
    vals = [float(metrics.get(k, np.nan)) for k in keys]
    if not any(np.isfinite(v) for v in vals):
        return
    fig, ax = plt.subplots(1, 1, figsize=(9, 5))
    x = np.arange(len(labels))
    colors = ["#1F4E8C", "#8E44AD", "#2E8B57", "#C0392B"]
    bars = ax.bar(x, vals, width=0.55, color=colors, edgecolor="#222", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_title(f"Dual Metrics: {file_name} ({infer_mode})")
    ax.grid(True, axis="y", alpha=0.3)
    for bar, v in zip(bars, vals):
        if np.isfinite(v):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v,
                f"{v:.4f}",
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=9,
            )
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"图4 已保存：{save_path}")


def _mean_finite(rows: List[Dict[str, Any]], key: str) -> Optional[float]:
    vals = [float(x[key]) for x in rows if key in x and np.isfinite(x[key])]
    if not vals:
        return None
    return float(np.mean(vals))


def _load_baseline_report() -> Optional[Dict[str, Any]]:
    name = (
        f"transformer_evaluation_report_dual_data_driven_p{config.PRED_LEN_FC}.json"
    )
    path = _REPO_ROOT / "results" / name
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _compare_with_baseline(report: Dict[str, Any], baseline: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if baseline is None:
        return {"available": False}
    out: Dict[str, Any] = {"available": True, "baseline_run": baseline.get("run_name"), "modes": {}}
    for mode in ("tf",):
        cur = report.get(f"summary_{mode}") or {}
        base = baseline.get(f"summary_{mode}") or {}
        if not cur or not base:
            continue
        r2_c, r2_b = cur.get("mean_R2"), base.get("mean_R2")
        d_c, d_b = cur.get("mean_delta_R2_vs_persist"), base.get("mean_delta_R2_vs_persist")
        out["modes"][mode] = {
            "mean_R2_current": r2_c,
            "mean_R2_baseline": r2_b,
            "mean_R2_delta": (r2_c - r2_b) if r2_c is not None and r2_b is not None else None,
            "mean_delta_R2_vs_persist_current": d_c,
            "mean_delta_R2_vs_persist_baseline": d_b,
            "beats_baseline_R2": bool(r2_c is not None and r2_b is not None and r2_c > r2_b),
            "beats_baseline_delta_persist": bool(
                d_c is not None and d_b is not None and d_c > d_b
            ),
        }
    return out


def run_evaluation() -> Dict[str, Any]:
    pred_dir = config.get_predictions_dir(_REPO_ROOT)
    fig_dir = config.get_figures_dir(_REPO_ROOT)
    ckpt_dir = config.get_checkpoint_dir(_REPO_ROOT)
    report_path = config.get_evaluation_report_path(_REPO_ROOT)
    split = load_dual_split()
    split_raw = json.loads(config.DUAL_SPLIT_JSON.read_text(encoding="utf-8"))
    split["test_in_range"] = list(split_raw.get("test_in_range", []))
    split["test_unseen_depth"] = list(split_raw.get("test_unseen_depth", []))
    test_files = split["test"]
    fc_bounds = _load_fc_norm_bounds(ckpt_dir)
    print(f"Fx 归一化范围：[{fc_bounds[0]:.4f}, {fc_bounds[1]:.4f}] N")

    fig_dir.mkdir(parents=True, exist_ok=True)
    print(f"training_mode={config.training_mode()}")
    print(f"predictions_dir={pred_dir}")
    print(f"figures_dir={fig_dir}")
    print(f"test_files={test_files}")

    report: Dict[str, Any] = {
        "model": "transformer_dual",
        "run_name": config.get_run_name(),
        "training_mode": config.training_mode(),
        "context_len": config.CONTEXT_LEN_FC,
        "pred_len": config.PRED_LEN_FC,
        "infer_stride": config.INFER_STRIDE_FC,
        "vib_ratio_model": config.VIB_RATIO_MODEL,
        "test_files": test_files,
        "files": {},
        "physics_compliance": {},
    }

    phys_tf: List[Dict[str, Any]] = []

    for mode in ("tf",):
        mode_files: List[Dict[str, Any]] = []
        for fn in test_files:
            path = pred_dir / f"{fn}_pred_dual_{mode}.npz"
            if not path.exists():
                print(f"跳过（不存在）：{path.name}")
                continue
            data = _load_npz(path)
            m = _metrics_from_npz(data, fc_bounds)
            mode_files.append(m)
            report["files"][f"{fn}_{mode}"] = m

            phys_m = _compute_physics_compliance(data)
            if phys_m:
                report["physics_compliance"][f"{fn}_{mode}"] = phys_m

            if mode == "tf":
                mask = np.asarray(data.get("eval_mask", True), dtype=bool).reshape(-1)
                if "eps_pred" in data and "T_pred" in data:
                    phys_tf.append(
                        {
                            "file_name": fn,
                            "time": np.asarray(data["time"], dtype=np.float64).reshape(-1)[mask],
                            "eps_pred": np.asarray(data["eps_pred"], dtype=np.float64).reshape(-1)[mask],
                            "T_pred": np.asarray(data["T_pred"], dtype=np.float64).reshape(-1)[mask],
                        }
                    )

            plot_fig4_metrics_single(
                m,
                fig_dir / f"dual_fig4_metrics_{fn}_{mode}.png",
                file_name=fn,
                infer_mode=mode,
            )
            mask = np.asarray(data.get("eval_mask", True), dtype=bool)
            plot_single_file_prediction(
                {
                    "file_name": f"{fn} ({mode})",
                    "F_c_pred": np.asarray(data["F_c_pred"])[mask],
                    "F_c_target": np.asarray(data["F_c_target"])[mask],
                    "time": np.asarray(data.get("time", np.arange(len(mask))))[mask],
                },
                save_path=fig_dir / f"dual_{fn}_{mode}.png",
            )

        if mode_files:
            r2_vals = [x["R2"] for x in mode_files if "R2" in x]
            rmse_vals = [x["RMSE"] for x in mode_files if "RMSE" in x]
            d_vals = [
                x["delta_R2_vs_persist"]
                for x in mode_files
                if "delta_R2_vs_persist" in x and np.isfinite(x["delta_R2_vs_persist"])
            ]
            mse_n = [x["MSE_N"] for x in mode_files if "MSE_N" in x]
            mse_norm = [x["MSE_norm"] for x in mode_files if "MSE_norm" in x]
            sse = float(sum(x.get("norm_sse", 0.0) for x in mode_files))
            n_pts = int(sum(x.get("norm_count", 0) for x in mode_files))
            summary = {
                "mean_R2": float(np.mean(r2_vals)) if r2_vals else None,
                "mean_RMSE": float(np.mean(rmse_vals)) if rmse_vals else None,
                "mean_RMSE_h005": _mean_finite(mode_files, "RMSE_h005"),
                "mean_persist_RMSE_h005": _mean_finite(mode_files, "persist_RMSE_h005"),
                "mean_MSE_N": float(np.mean(mse_n)) if mse_n else None,
                "mean_MSE_norm": float(np.mean(mse_norm)) if mse_norm else None,
                "pooled_MSE_norm": (sse / n_pts) if n_pts else None,
                "Fx_norm_min": fc_bounds[0],
                "Fx_norm_max": fc_bounds[1],
                "mean_delta_R2_vs_persist": float(np.mean(d_vals)) if d_vals else None,
                "n_files": len(mode_files),
            }
            report[f"summary_{mode}"] = summary
            for label, names in (
                ("in_range", split.get("test_in_range", [])),
                ("unseen_depth", split.get("test_unseen_depth", [])),
            ):
                chosen = [x for x in mode_files if x.get("file_name") in names]
                if not chosen:
                    continue
                summary[f"mean_MSE_norm_{label}"] = float(
                    np.mean([x["MSE_norm"] for x in chosen])
                )
                summary[f"mean_MSE_N_{label}"] = float(
                    np.mean([x["MSE_N"] for x in chosen])
                )
                summary[f"mean_RMSE_h005_{label}"] = _mean_finite(chosen, "RMSE_h005")
                summary[f"mean_persist_RMSE_h005_{label}"] = _mean_finite(
                    chosen, "persist_RMSE_h005"
                )

    hist_path = ckpt_dir / "training_history.json"
    if hist_path.exists():
        with open(hist_path, encoding="utf-8") as f:
            history = json.load(f)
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
    else:
        print(f"未找到训练历史：{hist_path}")

    report["baseline_comparison"] = _compare_with_baseline(report, _load_baseline_report())

    for pd in phys_tf:
        fn = pd.get("file_name", "unknown")
        plot_fig3_physical_single(pd, fig_dir / f"dual_fig3_physical_{fn}_tf.png", mode="tf")

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n报告已保存：{report_path}")
    for mode in ("tf",):
        s = report.get(f"summary_{mode}")
        if s:
            print(
                f"  [{mode}] mean R²={s['mean_R2']:.4f}, "
                f"mean RMSE={s['mean_RMSE']:.4f} N, "
                f"0.05s={s.get('mean_RMSE_h005')} N "
                f"(persist {s.get('mean_persist_RMSE_h005')})"
            )
            if s.get("mean_MSE_norm_in_range") is not None:
                print(
                    f"  [{mode}] 切深 1–5 μm  mean MSE_norm={s['mean_MSE_norm_in_range']:.6e}, "
                    f"mean MSE={s['mean_MSE_N_in_range']:.6e} N^2"
                )
                print(
                    f"  [{mode}] 切深 6–7 μm  "
                    f"0.05s={s.get('mean_RMSE_h005_unseen_depth')} N "
                    f"(persist {s.get('mean_persist_RMSE_h005_unseen_depth')})"
                )
    bc = report.get("baseline_comparison", {})
    if bc.get("available"):
        for mode, bm in bc.get("modes", {}).items():
            print(
                f"  [vs data_driven {mode}] ΔR²={bm.get('mean_R2_delta')} | "
                f"Δ(Δpersist)={bm.get('mean_delta_R2_vs_persist_current')}"
            )
    else:
        print("  [vs data_driven] 尚未有 dual data_driven 报告（可先训/评对照组）")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="双速率 Dual 评估")
    parser.add_argument(
        "--training-mode",
        choices=["data_driven", "physics_guided"],
        default=None,
    )
    args = parser.parse_args()
    if args.training_mode:
        config.set_training_mode(args.training_mode)
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    run_evaluation()


if __name__ == "__main__":
    main()
