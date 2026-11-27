#!/usr/bin/env python3
"""
extract_steady.py — 从对齐段按 Ft（力第 1 列）截取一段稳态

原则：
  - 只根据 Ft 判稳，c、t 两路共用这一段起止时间
  - 优先「最稳」而非「最长」
  - Ft / Fc / Vc / Vt 用同一起止时刻截取
  - 最短可用时长不足则标记失败，不硬凑

用法：
  python extract_steady.py
  python extract_steady.py --file 0-1000-1-2_000
  python extract_steady.py --min-duration 5 --cv-threshold 0.12 --trim 1.0
  python extract_steady.py --fixed-duration 2
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_BASE_DIR = Path(__file__).resolve().parent
_DEFAULT_ALIGNED = _BASE_DIR / "Dataset" / "aligned"
_DEFAULT_STEADY = _BASE_DIR / "Dataset" / "steady"
_DEFAULT_PLOTS = _DEFAULT_STEADY / "plots"


@dataclass
class SteadyConfig:
    aligned_dir: Path = _DEFAULT_ALIGNED
    output_dir: Path = _DEFAULT_STEADY
    plots_dir: Path = _DEFAULT_PLOTS

    # 包络与局部变异
    rms_window_s: float = 0.05
    eval_window_s: float = 1.0
    cv_threshold: float = 0.12  # 局部 CV = std/mean，越小越稳

    # 「不求长、求稳」
    min_duration_s: float = 5.0
    trim_s: float = 1.0  # 平台两端再内收

    # 若默认阈值下无合格段，允许略放宽一次（仍优先最稳）
    relax_cv_to: float = 0.18
    allow_relax: bool = True


def rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
    w = max(1, int(w))
    if len(x) < w:
        return np.full_like(x, np.nan, dtype=np.float64)
    c = np.cumsum(np.insert(x.astype(np.float64), 0, 0.0))
    out = np.full(len(x), np.nan, dtype=np.float64)
    out[w - 1 :] = (c[w:] - c[:-w]) / w
    # 前缘用已有均值填充，便于整段索引
    first = out[w - 1]
    out[: w - 1] = first
    return out


def rolling_rms(x: np.ndarray, w: int) -> np.ndarray:
    return np.sqrt(np.maximum(rolling_mean(x.astype(np.float64) ** 2, w), 0.0))


def rolling_std(x: np.ndarray, w: int) -> np.ndarray:
    """总体标准差（与 mean 同一窗）。"""
    w = max(1, int(w))
    m1 = rolling_mean(x, w)
    m2 = rolling_mean(x.astype(np.float64) ** 2, w)
    var = np.maximum(m2 - m1 * m1, 0.0)
    return np.sqrt(var)


def contiguous_runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """返回 [start, end) 的 True 段。"""
    mask = np.asarray(mask, dtype=bool)
    if len(mask) == 0:
        return []
    runs: List[Tuple[int, int]] = []
    i = 0
    n = len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i + 1
        while j < n and mask[j]:
            j += 1
        runs.append((i, j))
        i = j
    return runs


def _segment_trend_score(mu_seg: np.ndarray, fs: float) -> float:
    """相对漂移率 |斜率|/均值（1/s），用于剔除爬升/下降段。"""
    y = np.asarray(mu_seg, dtype=np.float64)
    if len(y) < 3:
        return float("inf")
    x = np.arange(len(y), dtype=np.float64) / fs
    # 线性拟合斜率
    x0 = x - x.mean()
    y0 = y - y.mean()
    denom = float(np.dot(x0, x0))
    if denom <= 0:
        return float("inf")
    slope = float(np.dot(x0, y0) / denom)
    level = float(np.mean(np.abs(y))) + 1e-9
    return abs(slope) / level


def detect_steady_segment(
    fx: np.ndarray,
    time: np.ndarray,
    fs: float,
    cfg: SteadyConfig,
) -> Dict:
    """
    在对齐段上按 Fx 找最稳平台。

    评分：段内局部 CV 的均值（越低越好）；不按长度偏好。
    """
    fx = np.asarray(fx, dtype=np.float64)
    time = np.asarray(time, dtype=np.float64)
    n = len(fx)
    if n < int(cfg.min_duration_s * fs) + 2:
        return {"status": "failed", "error": "信号过短，无法判稳"}

    abs_f = np.abs(fx)
    w_rms = max(3, int(round(cfg.rms_window_s * fs)))
    if w_rms % 2 == 0:
        w_rms += 1
    env = rolling_rms(abs_f, w_rms)

    w_eval = max(w_rms + 2, int(round(cfg.eval_window_s * fs)))
    mu = rolling_mean(env, w_eval)
    sd = rolling_std(env, w_eval)
    cv = sd / (mu + 1e-9)

    # 中位力过低的区域不当成切削稳态（空闲/近零）
    med_abs = float(np.median(abs_f))
    active = mu > max(0.05, 0.25 * med_abs)

    def _search(thr: float) -> Optional[Dict]:
        stable = (cv <= thr) & active & np.isfinite(cv)
        runs = contiguous_runs(stable)
        trim_n = int(round(cfg.trim_s * fs))
        min_n = int(round(cfg.min_duration_s * fs))
        need_n = min_n + 2 * trim_n

        candidates: List[Dict] = []
        for i0, i1 in runs:
            if (i1 - i0) < need_n:
                continue
            a = i0 + trim_n
            b = i1 - trim_n
            if b - a < min_n:
                continue
            seg_cv = cv[a:b]
            score = float(np.nanmean(seg_cv))
            if not np.isfinite(score):
                continue
            candidates.append(
                {
                    "i0": int(a),
                    "i1": int(b),  # exclusive
                    "t0": float(time[a]),
                    "t1": float(time[b - 1]),
                    "duration_s": float(time[b - 1] - time[a]),
                    "score_cv": score,
                    "mean_fx": float(np.mean(fx[a:b])),
                    "std_fx": float(np.std(fx[a:b])),
                }
            )

        if not candidates:
            return None
        # 最稳优先；同分取较短（更「干净」），再同分取较早
        candidates.sort(key=lambda c: (c["score_cv"], c["duration_s"], c["t0"]))
        best = candidates[0]
        best["n_candidates"] = len(candidates)
        best["cv_threshold_used"] = float(thr)
        return best

    best = _search(cfg.cv_threshold)
    relaxed = False
    if best is None and cfg.allow_relax and cfg.relax_cv_to > cfg.cv_threshold:
        best = _search(cfg.relax_cv_to)
        relaxed = best is not None

    if best is None:
        return {
            "status": "failed",
            "error": (
                f"未找到满足 min_duration={cfg.min_duration_s}s "
                f"且 CV≤{cfg.cv_threshold}"
                + (f"/{cfg.relax_cv_to}" if cfg.allow_relax else "")
                + " 的稳态段"
            ),
            "cv_median": float(np.nanmedian(cv[active])) if np.any(active) else None,
        }

    return {
        "status": "ok",
        "relaxed": relaxed,
        "i0": best["i0"],
        "i1": best["i1"],
        "t0": best["t0"],
        "t1": best["t1"],
        "duration_s": best["duration_s"],
        "score_cv": best["score_cv"],
        "mean_fx": best["mean_fx"],
        "std_fx": best["std_fx"],
        "n_candidates": best["n_candidates"],
        "cv_threshold_used": best["cv_threshold_used"],
        "fs": float(fs),
    }


def refine_steady_within(
    fx: np.ndarray,
    time: np.ndarray,
    fs: float,
    parent_i0: int,
    parent_i1: int,
    *,
    min_duration_s: float = 5.0,
    max_cv: float = 0.06,
    max_rel_slope: float = 0.012,
    rms_window_s: float = 0.05,
    eval_window_s: float = 1.0,
) -> Dict:
    """
    在已有截取区间 [parent_i0, parent_i1) 内二次精选更稳子段。

    滑动窗扫描：优先低 CV、低趋势斜率，再偏好较短（去掉两端爬升/漂移）。
    """
    fx = np.asarray(fx, dtype=np.float64)
    time = np.asarray(time, dtype=np.float64)
    parent_i0 = max(0, int(parent_i0))
    parent_i1 = min(len(fx), int(parent_i1))
    if parent_i1 - parent_i0 < int(min_duration_s * fs) + 2:
        return {"status": "failed", "error": "父区间过短，无法二次精选"}

    fx_p = fx[parent_i0:parent_i1]
    t_p = time[parent_i0:parent_i1]
    n = len(fx_p)

    w_rms = max(3, int(round(rms_window_s * fs)))
    if w_rms % 2 == 0:
        w_rms += 1
    env = rolling_rms(np.abs(fx_p), w_rms)
    w_eval = max(w_rms + 2, int(round(eval_window_s * fs)))
    mu = rolling_mean(env, w_eval)
    sd = rolling_std(env, w_eval)
    cv = sd / (mu + 1e-9)

    parent_dur = float(t_p[-1] - t_p[0])
    # 候选窗长：从最短到父时长的约 85%（避免几乎整段又含两端）
    length_caps = [5.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0]
    lengths = [L for L in length_caps if min_duration_s - 1e-9 <= L <= parent_dur * 0.85 + 1e-9]
    if not lengths:
        lengths = [min(min_duration_s, parent_dur * 0.8)]

    step = max(1, int(round(0.25 * fs)))
    candidates: List[Dict] = []

    def _collect(cv_lim: float, slope_lim: float) -> None:
        for L in lengths:
            Ln = int(round(L * fs))
            if Ln > n:
                continue
            for a in range(0, n - Ln + 1, step):
                b = a + Ln
                seg_cv = float(np.nanmean(cv[a:b]))
                if not np.isfinite(seg_cv) or seg_cv > cv_lim:
                    continue
                rel_slope = _segment_trend_score(mu[a:b], fs)
                if not np.isfinite(rel_slope) or rel_slope > slope_lim:
                    continue
                candidates.append(
                    {
                        "a": a,
                        "b": b,
                        "score_cv": seg_cv,
                        "rel_slope": rel_slope,
                        "duration_s": float(t_p[b - 1] - t_p[a]),
                        "mean_fx": float(np.mean(fx_p[a:b])),
                        "std_fx": float(np.std(fx_p[a:b])),
                    }
                )

    _collect(max_cv, max_rel_slope)
    used_cv, used_slope = max_cv, max_rel_slope
    relaxed = False
    if not candidates:
        # 略放宽一次（仍远严于首轮）
        _collect(max(max_cv * 1.5, 0.09), max(max_rel_slope * 1.5, 0.02))
        used_cv, used_slope = max(max_cv * 1.5, 0.09), max(max_rel_slope * 1.5, 0.02)
        relaxed = bool(candidates)

    if not candidates:
        return {
            "status": "failed",
            "error": (
                f"二次精选无合格子段 (max_cv={max_cv}, max_rel_slope={max_rel_slope}/s, "
                f"min_dur={min_duration_s}s)"
            ),
            "parent_t0": float(t_p[0]),
            "parent_t1": float(t_p[-1]),
        }

    # 先按平稳性排序，取 CV 接近最优的一批，再在其中取较长平台
    # （仍远短于含爬升/漂移的父区间；不牺牲平稳去拉长）
    candidates.sort(key=lambda c: (c["score_cv"], c["rel_slope"]))
    best_cv = candidates[0]["score_cv"]
    best_slope = candidates[0]["rel_slope"]
    band = [
        c
        for c in candidates
        if c["score_cv"] <= best_cv * 1.20 + 1e-12
        and c["rel_slope"] <= max(best_slope * 1.5, best_slope + 0.002)
    ]
    band.sort(key=lambda c: (-c["duration_s"], c["score_cv"], c["rel_slope"]))
    best = band[0]
    a = parent_i0 + best["a"]
    b = parent_i0 + best["b"]
    return {
        "status": "ok",
        "relaxed": relaxed,
        "i0": int(a),
        "i1": int(b),
        "t0": float(time[a]),
        "t1": float(time[b - 1]),
        "duration_s": best["duration_s"],
        "score_cv": best["score_cv"],
        "rel_slope": best["rel_slope"],
        "mean_fx": best["mean_fx"],
        "std_fx": best["std_fx"],
        "n_candidates": len(candidates),
        "n_band": len(band),
        "cv_threshold_used": float(used_cv),
        "max_rel_slope_used": float(used_slope),
        "parent_t0": float(t_p[0]),
        "parent_t1": float(t_p[-1]),
        "parent_duration_s": parent_dur,
        "fs": float(fs),
        "method": "refine_within_parent_fx_cv_slope",
    }


def pick_fixed_duration_within(
    fx: np.ndarray,
    time: np.ndarray,
    fs: float,
    parent_i0: int,
    parent_i1: int,
    *,
    duration_s: float = 2.0,
    step_s: float = 0.05,
    rms_window_s: float = 0.05,
    eval_window_s: float = 1.0,
) -> Dict:
    """在已有稳态区间内滑动，取固定时长、局部 CV 最低的子段。"""
    fx = np.asarray(fx, dtype=np.float64)
    time = np.asarray(time, dtype=np.float64)
    parent_i0 = max(0, int(parent_i0))
    parent_i1 = min(len(fx), int(parent_i1))
    if parent_i1 - parent_i0 < 3:
        return {"status": "failed", "error": "父区间过短"}

    fx_p = fx[parent_i0:parent_i1]
    t_p = time[parent_i0:parent_i1]
    n = len(fx_p)
    parent_dur = float(t_p[-1] - t_p[0])
    if parent_dur + 1e-9 < duration_s:
        return {
            "status": "failed",
            "error": f"父区间 {parent_dur:.3f}s 短于目标 {duration_s:.3f}s",
            "parent_t0": float(t_p[0]),
            "parent_t1": float(t_p[-1]),
        }

    w_rms = max(3, int(round(rms_window_s * fs)))
    if w_rms % 2 == 0:
        w_rms += 1
    env = rolling_rms(np.abs(fx_p), w_rms)
    w_eval = max(w_rms + 2, int(round(eval_window_s * fs)))
    mu = rolling_mean(env, w_eval)
    sd = rolling_std(env, w_eval)
    cv = sd / (mu + 1e-9)

    ln = int(round(duration_s * fs))
    if ln >= n:
        ln = n - 1
    step = max(1, int(round(step_s * fs)))
    # 因果滚动窗：只对窗口完全落在候选段内的 CV 取均值，避开前缘填充
    inner0 = w_eval - 1

    candidates: List[Dict] = []
    for a in range(0, n - ln + 1, step):
        b = a + ln
        lo = max(a, inner0)
        if b - lo < max(10, w_eval // 5):
            continue
        seg_cv = float(np.nanmean(cv[lo:b]))
        if not np.isfinite(seg_cv):
            continue
        rel_slope = _segment_trend_score(mu[lo:b], fs)
        if not np.isfinite(rel_slope):
            continue
        candidates.append(
            {
                "a": a,
                "b": b,
                "score_cv": seg_cv,
                "rel_slope": rel_slope,
                "duration_s": float(t_p[b - 1] - t_p[a]),
                "mean_fx": float(np.mean(fx_p[a:b])),
                "std_fx": float(np.std(fx_p[a:b])),
            }
        )

    if not candidates:
        return {
            "status": "failed",
            "error": f"没有可用的 {duration_s:.3f}s 子段",
            "parent_t0": float(t_p[0]),
            "parent_t1": float(t_p[-1]),
        }

    candidates.sort(key=lambda c: (c["score_cv"], c["rel_slope"], c["a"]))
    best = candidates[0]
    a = parent_i0 + best["a"]
    b = parent_i0 + best["b"]
    return {
        "status": "ok",
        "relaxed": False,
        "i0": int(a),
        "i1": int(b),
        "t0": float(time[a]),
        "t1": float(time[b - 1]),
        "duration_s": best["duration_s"],
        "score_cv": best["score_cv"],
        "rel_slope": best["rel_slope"],
        "mean_fx": best["mean_fx"],
        "std_fx": best["std_fx"],
        "n_candidates": len(candidates),
        "cv_threshold_used": None,
        "parent_t0": float(t_p[0]),
        "parent_t1": float(t_p[-1]),
        "parent_duration_s": parent_dur,
        "fs": float(fs),
        "method": "fixed_duration_within_steady",
        "target_duration_s": float(duration_s),
    }


def load_aligned(file_name: str, aligned_dir: Path) -> Dict[str, np.ndarray]:
    path = aligned_dir / f"{file_name}_aligned.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    t = pd.to_numeric(df["t_rel_s"], errors="coerce").to_numpy(dtype=np.float64)
    fx = pd.to_numeric(df["force_ch1_N"], errors="coerce").to_numpy(dtype=np.float64)
    fz = pd.to_numeric(df["force_ch3_N"], errors="coerce").to_numpy(dtype=np.float64)
    vx = pd.to_numeric(df["vibration_x"], errors="coerce").to_numpy(dtype=np.float64)
    # 可选保留（本阶段不参与判稳）
    fy = (
        pd.to_numeric(df["force_ch2_N"], errors="coerce").to_numpy(dtype=np.float64)
        if "force_ch2_N" in df.columns
        else np.zeros_like(fx)
    )
    vy = (
        pd.to_numeric(df["vibration_y"], errors="coerce").to_numpy(dtype=np.float64)
        if "vibration_y" in df.columns
        else np.zeros_like(vx)
    )
    vz = (
        pd.to_numeric(df["vibration_z"], errors="coerce").to_numpy(dtype=np.float64)
        if "vibration_z" in df.columns
        else np.zeros_like(vx)
    )
    m = np.isfinite(t) & np.isfinite(fx)
    t, fx, fy, fz, vx, vy, vz = t[m], fx[m], fy[m], fz[m], vx[m], vy[m], vz[m]
    if len(t) < 2:
        raise ValueError(f"{file_name}: 有效点过少")
    fs = float(1.0 / np.median(np.diff(t)))
    return {
        "time": t,
        "Fx": fx,
        "Fy": fy,
        "Fz": fz,
        "vib_x": vx,
        "vib_y": vy,
        "vib_z": vz,
        "fs": fs,
    }


def save_steady(
    file_name: str,
    data: Dict[str, np.ndarray],
    det: Dict,
    out_dir: Path,
) -> Dict[str, Path]:
    i0, i1 = det["i0"], det["i1"]
    t = data["time"][i0:i1] - data["time"][i0]  # 稳态段内从 0 起算
    fx = data["Fx"][i0:i1]
    fy = data["Fy"][i0:i1]
    fz = data["Fz"][i0:i1]
    vx = data["vib_x"][i0:i1]
    vy = data["vib_y"][i0:i1]
    vz = data["vib_z"][i0:i1]

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{file_name}_steady.csv"
    npz_path = out_dir / f"{file_name}_steady.npz"
    meta_path = out_dir / f"{file_name}_steady_meta.json"

    pd.DataFrame(
        {
            "t_rel_s": t,
            "force_ch1_N": fx,
            "force_ch2_N": fy,
            "force_ch3_N": fz,
            "vibration_x": vx,
            "vibration_y": vy,
            "vibration_z": vz,
        }
    ).to_csv(csv_path, index=False)

    meta = {
        "file_name": file_name,
        "source": "aligned",
        "method": "fx_rolling_cv_most_stable",
        "extracted_at": datetime.now().isoformat(),
        "t0_in_aligned_s": det["t0"],
        "t1_in_aligned_s": det["t1"],
        "duration_s": det["duration_s"],
        "score_cv": det["score_cv"],
        "cv_threshold_used": det["cv_threshold_used"],
        "relaxed": det.get("relaxed", False),
        "n_candidates": det.get("n_candidates"),
        "mean_fx": det["mean_fx"],
        "std_fx": det["std_fx"],
        "fs": det["fs"],
        "n_samples": int(len(t)),
        "channels": {
            "Ft": "Fx 力第1列",
            "Fc": "Fz 力第3列",
            "Vc": "vib_x 振动第1列",
            "Vt": "vib_z 振动第3列",
            "steady_judged_on": "Ft",
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    np.savez_compressed(
        npz_path,
        time=t.astype(np.float64),
        Fx=fx.astype(np.float64),
        Fy=fy.astype(np.float64),
        Fz=fz.astype(np.float64),
        vib_x=vx.astype(np.float64),
        vib_y=vy.astype(np.float64),
        vib_z=vz.astype(np.float64),
        fs=np.float64(det["fs"]),
    )
    return {"csv": csv_path, "npz": npz_path, "meta": meta_path}


def _downsample(t: np.ndarray, *arrs: np.ndarray, max_points: int = 80000):
    n = len(t)
    if n <= max_points:
        return t, list(arrs)
    step = int(np.ceil(n / max_points))
    sl = slice(None, None, step)
    return t[sl], [a[sl] for a in arrs]


def plot_steady_check(
    file_name: str,
    data: Dict[str, np.ndarray],
    det: Dict,
    plots_dir: Path,
    parent: Optional[Dict] = None,
) -> Path:
    plots_dir.mkdir(parents=True, exist_ok=True)
    t = data["time"]
    fx = data["Fx"]
    vx = data["vib_x"]
    t0, t1 = det["t0"], det["t1"]

    t_ds, (fx_ds, vx_ds) = _downsample(t, fx, vx)
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)

    axes[0].plot(t_ds, fx_ds, color="#1f77b4", lw=0.7, label="Ft")
    if parent is not None:
        axes[0].axvspan(
            parent["t0"], parent["t1"], color="#ffbb78", alpha=0.35, label="parent (1st)"
        )
    axes[0].axvspan(t0, t1, color="#2ca02c", alpha=0.30, label="steady")
    axes[0].axvline(t0, color="#2ca02c", ls="--", lw=0.9)
    axes[0].axvline(t1, color="#2ca02c", ls="--", lw=0.9)
    axes[0].set_ylabel("Ft (N)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8)

    axes[1].plot(t_ds, vx_ds, color="#d62728", lw=0.55, alpha=0.9, label="Vc")
    if parent is not None:
        axes[1].axvspan(parent["t0"], parent["t1"], color="#ffbb78", alpha=0.35)
    axes[1].axvspan(t0, t1, color="#2ca02c", alpha=0.30)
    axes[1].axvline(t0, color="#2ca02c", ls="--", lw=0.9)
    axes[1].axvline(t1, color="#2ca02c", ls="--", lw=0.9)
    axes[1].set_ylabel("Vc")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=8)

    m = (t >= t0) & (t <= t1)
    if np.any(m):
        ts, (fxs, vxs) = _downsample(t[m], fx[m], vx[m], max_points=20000)
        axes[2].plot(ts, fxs, color="#1f77b4", lw=0.8, label="Ft (steady)")
        ax2b = axes[2].twinx()
        ax2b.plot(ts, vxs, color="#d62728", lw=0.6, alpha=0.75, label="Vc")
        axes[2].set_ylabel("Ft (N)")
        ax2b.set_ylabel("Vc")
        axes[2].grid(True, alpha=0.3)
        lines, labels = axes[2].get_legend_handles_labels()
        lines2, labels2 = ax2b.get_legend_handles_labels()
        axes[2].legend(lines + lines2, labels + labels2, loc="upper right", fontsize=8)
    axes[2].set_xlabel("Time in aligned segment (s)")

    slope_txt = ""
    if "rel_slope" in det and det["rel_slope"] is not None:
        slope_txt = f", slope={det['rel_slope']:.4f}/s"
    fig.suptitle(
        f"{file_name} | steady [{t0:.2f}, {t1:.2f}] s "
        f"(dur={det['duration_s']:.2f}s, CV={det['score_cv']:.4f}{slope_txt}"
        f"{', relaxed' if det.get('relaxed') else ''})",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = plots_dir / f"{file_name}_steady_check.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


def discover_aligned_names(aligned_dir: Path) -> List[str]:
    names = []
    for p in sorted(aligned_dir.glob("*_aligned.csv")):
        names.append(p.name[: -len("_aligned.csv")])
    return names


def run_extract(
    cfg: SteadyConfig,
    file_filter: Optional[str] = None,
    no_plots: bool = False,
) -> List[Dict]:
    names = discover_aligned_names(cfg.aligned_dir)
    if file_filter:
        names = [n for n in names if n == file_filter]
    if not names:
        raise FileNotFoundError(f"未找到 aligned CSV: {cfg.aligned_dir}")

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    results: List[Dict] = []
    print(f"稳态截取: {len(names)} 个文件 → {cfg.output_dir}")
    print(
        f"  参数: CV≤{cfg.cv_threshold} (relax→{cfg.relax_cv_to}), "
        f"min_dur={cfg.min_duration_s}s, trim={cfg.trim_s}s, prefer=most_stable"
    )

    for name in names:
        entry: Dict = {"file_name": name, "status": "pending"}
        try:
            data = load_aligned(name, cfg.aligned_dir)
            det = detect_steady_segment(data["Fx"], data["time"], data["fs"], cfg)
            if det["status"] != "ok":
                entry.update(det)
                print(f"  FAIL {name}: {det.get('error')}")
            else:
                paths = save_steady(name, data, det, cfg.output_dir)
                if not no_plots:
                    plot_path = plot_steady_check(name, data, det, cfg.plots_dir)
                    entry["plot"] = str(plot_path)
                entry.update(
                    {
                        "status": "ok",
                        "t0": det["t0"],
                        "t1": det["t1"],
                        "duration_s": det["duration_s"],
                        "score_cv": det["score_cv"],
                        "relaxed": det.get("relaxed", False),
                        "cv_threshold_used": det["cv_threshold_used"],
                        "n_candidates": det.get("n_candidates"),
                        "csv": str(paths["csv"]),
                    }
                )
                flag = " [relaxed]" if det.get("relaxed") else ""
                print(
                    f"  OK   {name}: [{det['t0']:.2f}, {det['t1']:.2f}]s "
                    f"dur={det['duration_s']:.2f}s CV={det['score_cv']:.4f} "
                    f"cands={det.get('n_candidates')}{flag}"
                )
        except Exception as exc:
            entry["status"] = "failed"
            entry["error"] = str(exc)
            print(f"  FAIL {name}: {exc}")
        results.append(entry)

    summary = {
        "extracted_at": datetime.now().isoformat(),
        "config": {
            "cv_threshold": cfg.cv_threshold,
            "relax_cv_to": cfg.relax_cv_to,
            "allow_relax": cfg.allow_relax,
            "min_duration_s": cfg.min_duration_s,
            "trim_s": cfg.trim_s,
            "rms_window_s": cfg.rms_window_s,
            "eval_window_s": cfg.eval_window_s,
            "prefer": "lowest_mean_cv_then_shorter",
        },
        "ok": sum(1 for r in results if r["status"] == "ok"),
        "failed": sum(1 for r in results if r["status"] != "ok"),
        "files": results,
    }
    summary_path = cfg.output_dir / "steady_extract_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"汇总: {summary_path}  (ok={summary['ok']}, fail={summary['failed']})")
    return results


def run_refine_1000(
    cfg: SteadyConfig,
    *,
    max_cv: float = 0.06,
    max_rel_slope: float = 0.012,
    min_duration_s: float = 5.0,
    no_plots: bool = False,
    file_filter: Optional[str] = None,
) -> List[Dict]:
    """仅对 0-1000-*：在已有稳态区间内二次精选。0-800 不动。"""
    names = [
        n
        for n in discover_aligned_names(cfg.aligned_dir)
        if n.startswith("0-1000-")
    ]
    if file_filter:
        names = [n for n in names if n == file_filter]
    if not names:
        raise FileNotFoundError("没有可精选的 0-1000 对齐文件")

    print(f"二次精选 0-1000: {len(names)} 个文件（在已有 steady 区间内）")
    print(
        f"  参数: max_cv={max_cv}, max_rel_slope={max_rel_slope}/s, "
        f"min_dur={min_duration_s}s, prefer=flattest+shortest"
    )

    results: List[Dict] = []
    for name in names:
        entry: Dict = {"file_name": name, "status": "pending"}
        meta_path = cfg.output_dir / f"{name}_steady_meta.json"
        try:
            if not meta_path.exists():
                raise FileNotFoundError(f"缺少首轮稳态 meta: {meta_path}")
            parent_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            data = load_aligned(name, cfg.aligned_dir)
            t = data["time"]
            # 若已精选过，父区间在 parent_*；否则用当前 t0/t1
            if parent_meta.get("refined") and "parent_t0_in_aligned_s" in parent_meta:
                pt0 = float(parent_meta["parent_t0_in_aligned_s"])
                pt1 = float(parent_meta["parent_t1_in_aligned_s"])
            else:
                pt0 = float(parent_meta["t0_in_aligned_s"])
                pt1 = float(parent_meta["t1_in_aligned_s"])
            parent_i0 = int(np.searchsorted(t, pt0, side="left"))
            parent_i1 = int(np.searchsorted(t, pt1, side="right"))
            parent_i1 = max(parent_i1, parent_i0 + 1)

            det = refine_steady_within(
                data["Fx"],
                data["time"],
                data["fs"],
                parent_i0,
                parent_i1,
                min_duration_s=min_duration_s,
                max_cv=max_cv,
                max_rel_slope=max_rel_slope,
            )
            if det["status"] != "ok":
                entry.update(det)
                print(f"  FAIL {name}: {det.get('error')}")
            else:
                # 写入时保留父区间信息
                det_save = dict(det)
                paths = save_steady(name, data, det_save, cfg.output_dir)
                # 覆盖 meta 增加 parent 字段
                meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
                meta.update(
                    {
                        "refined": True,
                        "parent_t0_in_aligned_s": det["parent_t0"],
                        "parent_t1_in_aligned_s": det["parent_t1"],
                        "parent_duration_s": det["parent_duration_s"],
                        "rel_slope": det.get("rel_slope"),
                        "method": det.get("method"),
                        "max_rel_slope_used": det.get("max_rel_slope_used"),
                    }
                )
                paths["meta"].write_text(
                    json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                parent_vis = {"t0": det["parent_t0"], "t1": det["parent_t1"]}
                if not no_plots:
                    plot_path = plot_steady_check(
                        name, data, det, cfg.plots_dir, parent=parent_vis
                    )
                    entry["plot"] = str(plot_path)
                entry.update(
                    {
                        "status": "ok",
                        "t0": det["t0"],
                        "t1": det["t1"],
                        "duration_s": det["duration_s"],
                        "score_cv": det["score_cv"],
                        "rel_slope": det.get("rel_slope"),
                        "parent_t0": det["parent_t0"],
                        "parent_t1": det["parent_t1"],
                        "relaxed": det.get("relaxed", False),
                        "csv": str(paths["csv"]),
                    }
                )
                print(
                    f"  OK   {name}: parent[{det['parent_t0']:.2f},{det['parent_t1']:.2f}] "
                    f"→ [{det['t0']:.2f},{det['t1']:.2f}] "
                    f"dur={det['duration_s']:.2f}s CV={det['score_cv']:.4f} "
                    f"slope={det['rel_slope']:.4f}/s cands={det.get('n_candidates')}"
                )
        except Exception as exc:
            entry["status"] = "failed"
            entry["error"] = str(exc)
            print(f"  FAIL {name}: {exc}")
        results.append(entry)

    summary = {
        "refined_at": datetime.now().isoformat(),
        "scope": "0-1000-* only (within previous steady)",
        "config": {
            "max_cv": max_cv,
            "max_rel_slope": max_rel_slope,
            "min_duration_s": min_duration_s,
        },
        "ok": sum(1 for r in results if r["status"] == "ok"),
        "failed": sum(1 for r in results if r["status"] != "ok"),
        "files": results,
    }
    out = cfg.output_dir / "steady_refine_1000_summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"汇总: {out}  (ok={summary['ok']}, fail={summary['failed']})")
    return results


def _load_steady_npz_as_aligned(steady_dir: Path, file_name: str, t0_aligned: float) -> Dict[str, np.ndarray]:
    """已有稳态 NPZ 的时间从 0 起算，这里加回对齐时间轴上的起点。"""
    path = steady_dir / f"{file_name}_steady.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    z = np.load(path)
    t_rel = np.asarray(z["time"], dtype=np.float64)
    fx = np.asarray(z["Fx"], dtype=np.float64)
    fs = float(np.asarray(z["fs"]).reshape(-1)[0]) if "fs" in z.files else (
        float(1.0 / np.median(np.diff(t_rel))) if len(t_rel) > 1 else 10000.0
    )
    return {
        "time": t_rel + float(t0_aligned),
        "Fx": fx,
        "Fy": np.asarray(z["Fy"], dtype=np.float64),
        "Fz": np.asarray(z["Fz"], dtype=np.float64),
        "vib_x": np.asarray(z["vib_x"], dtype=np.float64),
        "vib_y": np.asarray(z["vib_y"], dtype=np.float64),
        "vib_z": np.asarray(z["vib_z"], dtype=np.float64),
        "fs": fs,
    }


def run_fixed_duration(
    cfg: SteadyConfig,
    *,
    source_steady_dir: Path,
    duration_s: float = 2.0,
    step_s: float = 0.05,
    no_plots: bool = False,
    file_filter: Optional[str] = None,
) -> List[Dict]:
    """在现有稳态段内截固定时长。不改 source_steady_dir。"""
    names = []
    for p in sorted(source_steady_dir.glob("*_steady_meta.json")):
        names.append(p.name[: -len("_steady_meta.json")])
    if file_filter:
        names = [n for n in names if n == file_filter]
    if not names:
        raise FileNotFoundError(f"未找到稳态 meta: {source_steady_dir}")

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"固定时长截取: {len(names)} 个文件，目标 {duration_s:.3f}s，"
        f"步长 {step_s:.3f}s"
    )
    print(f"  来源: {source_steady_dir}")
    print(f"  输出: {cfg.output_dir}")

    results: List[Dict] = []
    for name in names:
        entry: Dict = {"file_name": name, "status": "pending"}
        meta_path = source_steady_dir / f"{name}_steady_meta.json"
        try:
            parent_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            t0_aligned = float(parent_meta["t0_in_aligned_s"])
            data = _load_steady_npz_as_aligned(source_steady_dir, name, t0_aligned)
            det = pick_fixed_duration_within(
                data["Fx"],
                data["time"],
                data["fs"],
                0,
                len(data["Fx"]),
                duration_s=duration_s,
                step_s=step_s,
                rms_window_s=cfg.rms_window_s,
                eval_window_s=cfg.eval_window_s,
            )
            if det["status"] != "ok":
                entry.update(det)
                print(f"  FAIL {name}: {det.get('error')}")
            else:
                paths = save_steady(name, data, det, cfg.output_dir)
                meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
                meta.update(
                    {
                        "method": det["method"],
                        "target_duration_s": det["target_duration_s"],
                        "parent_t0_in_aligned_s": det["parent_t0"],
                        "parent_t1_in_aligned_s": det["parent_t1"],
                        "parent_duration_s": det["parent_duration_s"],
                        "rel_slope": det["rel_slope"],
                        "source_steady_dir": str(source_steady_dir),
                    }
                )
                paths["meta"].write_text(
                    json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                if not no_plots:
                    plot_path = plot_steady_check(name, data, det, cfg.plots_dir)
                    entry["plot"] = str(plot_path)
                entry.update(
                    {
                        "status": "ok",
                        "t0": det["t0"],
                        "t1": det["t1"],
                        "duration_s": det["duration_s"],
                        "score_cv": det["score_cv"],
                        "rel_slope": det["rel_slope"],
                        "parent_t0": det["parent_t0"],
                        "parent_t1": det["parent_t1"],
                        "parent_duration_s": det["parent_duration_s"],
                        "n_candidates": det["n_candidates"],
                        "csv": str(paths["csv"]),
                    }
                )
                print(
                    f"  OK   {name}: parent[{det['parent_t0']:.2f},{det['parent_t1']:.2f}] "
                    f"→ [{det['t0']:.2f},{det['t1']:.2f}] "
                    f"dur={det['duration_s']:.4f}s CV={det['score_cv']:.4f} "
                    f"slope={det['rel_slope']:.4f}/s"
                )
        except Exception as exc:
            entry["status"] = "failed"
            entry["error"] = str(exc)
            print(f"  FAIL {name}: {exc}")
        results.append(entry)

    durs = [r["duration_s"] for r in results if r.get("status") == "ok"]
    summary = {
        "extracted_at": datetime.now().isoformat(),
        "scope": "fixed duration inside existing steady windows",
        "source_steady_dir": str(source_steady_dir),
        "config": {
            "target_duration_s": duration_s,
            "step_s": step_s,
            "rms_window_s": cfg.rms_window_s,
            "eval_window_s": cfg.eval_window_s,
            "prefer": "lowest_mean_cv_then_flattest",
        },
        "ok": sum(1 for r in results if r["status"] == "ok"),
        "failed": sum(1 for r in results if r["status"] != "ok"),
        "duration_s_min": min(durs) if durs else None,
        "duration_s_max": max(durs) if durs else None,
        "files": results,
    }
    out = cfg.output_dir / "steady_fixed_duration_summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"汇总: {out}  (ok={summary['ok']}, fail={summary['failed']}, "
        f"dur={summary['duration_s_min']}..{summary['duration_s_max']}s)"
    )
    return results


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="从对齐数据按 Fx 截取最稳稳态段")
    p.add_argument("--aligned-dir", type=str, default=str(_DEFAULT_ALIGNED))
    p.add_argument("--output-dir", type=str, default=str(_DEFAULT_STEADY))
    p.add_argument("--plots-dir", type=str, default=str(_DEFAULT_PLOTS))
    p.add_argument("--file", type=str, default=None)
    p.add_argument("--cv-threshold", type=float, default=0.12)
    p.add_argument("--relax-cv", type=float, default=0.18)
    p.add_argument("--min-duration", type=float, default=5.0)
    p.add_argument("--trim", type=float, default=1.0)
    p.add_argument("--no-relax", action="store_true")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument(
        "--refine-1000",
        action="store_true",
        help="仅对 0-1000-* 在已有稳态区间内二次精选（0-800 不动）",
    )
    p.add_argument("--refine-max-cv", type=float, default=0.06)
    p.add_argument("--refine-max-slope", type=float, default=0.012)
    p.add_argument(
        "--fixed-duration",
        type=float,
        default=None,
        help="在已有稳态段内截固定时长（秒），默认写到 Dataset/steady_<时长>s，不覆盖 Dataset/steady",
    )
    p.add_argument("--fixed-step", type=float, default=0.05, help="固定时长滑动步长（秒）")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    cfg = SteadyConfig(
        aligned_dir=Path(args.aligned_dir),
        output_dir=Path(args.output_dir),
        plots_dir=Path(args.plots_dir),
        cv_threshold=args.cv_threshold,
        relax_cv_to=args.relax_cv,
        allow_relax=not args.no_relax,
        min_duration_s=args.min_duration,
        trim_s=args.trim,
    )
    if args.fixed_duration is not None:
        source_steady = _DEFAULT_STEADY
        if cfg.output_dir.resolve() == _DEFAULT_STEADY.resolve():
            tag = f"{args.fixed_duration:g}".replace(".", "p")
            cfg.output_dir = _BASE_DIR / "Dataset" / f"steady_{tag}s"
            cfg.plots_dir = cfg.output_dir / "plots"
        run_fixed_duration(
            cfg,
            source_steady_dir=source_steady,
            duration_s=args.fixed_duration,
            step_s=args.fixed_step,
            no_plots=args.no_plots,
            file_filter=args.file,
        )
    elif args.refine_1000:
        run_refine_1000(
            cfg,
            max_cv=args.refine_max_cv,
            max_rel_slope=args.refine_max_slope,
            min_duration_s=args.min_duration,
            no_plots=args.no_plots,
            file_filter=args.file,
        )
    else:
        run_extract(cfg, file_filter=args.file, no_plots=args.no_plots)


if __name__ == "__main__":
    main()
