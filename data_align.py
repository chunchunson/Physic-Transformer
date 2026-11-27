#!/usr/bin/env python3
"""
data_align.py — 切削力与振动时间对齐 + 质量检查图（唯一入口）

常用命令：
  python data_align.py --check              # 只画检查图（读双采样率 npz 的原始力、振动）
  python data_align.py --check --file NAME
  python data_align.py --realign            # 全量重对齐（含 0-800 / vf=1 / vf=2）→ 检查图
  python data_align.py --realign-vf1        # 仅 vf=1
  python data_align.py --audit-vf2          # vf=2 只读审计
  python data_align.py --all                # 全量重对齐 + vf2 审计 + 全量检查图

对齐后检查图统一写到 Dataset/aligned/plots/*_align_check.png
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
import pandas as pd

from data_process_v2 import read_dynoware_csv
from data_utils import (
    discover_aligned_file_names,
    experiment_stem,
    group_files_by_experiment,
    parse_params_from_file_name,
)

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

_BASE_DIR = Path(__file__).resolve().parent
_DEFAULT_CUT_DIR = _BASE_DIR / "Dataset" / "Data_raw" / "data" / "Data_cutting"
_DEFAULT_VIB_DIR = _BASE_DIR / "Dataset" / "Data_raw" / "data" / "data_vibration"
_DEFAULT_PARAMS = _BASE_DIR / "Dataset" / "cutting_parameters.csv"
_DEFAULT_ALIGNED_DIR = _BASE_DIR / "Dataset" / "aligned"
_DEFAULT_OUTPUT = _DEFAULT_ALIGNED_DIR  # 兼容旧字段名：CSV 对齐输出目录
_DEFAULT_PLOTS_DIR = _DEFAULT_ALIGNED_DIR / "plots"
_SUMMARY_JSON = _DEFAULT_ALIGNED_DIR / "realign_summary.json"
_VF2_AUDIT_JSON = _DEFAULT_ALIGNED_DIR / "vf2_alignment_audit.json"
_SPLIT_JSON = _BASE_DIR / "Dataset" / "seq2seq_v2_split.json"
_NORM_STATS_JSON = _BASE_DIR / "Dataset" / "normalization_stats_train.json"

_MIN_VIB_DUR_S = 50.0
_FC_REFINE_SEARCH_S = 2.0
_ZOOM_VF1_END_S = 0.6
_ZOOM_VF2_END_S = 2.0
_PRE_CUT_S = 1.0
_POST_QUIET_S = 1.0
_PLOT_MAX_POINTS = 80_000

_PARAM_KEY = ("n_rpm", "v_f_mm_per_min", "a_p_um")


@dataclass
class AlignConfig:
    cut_dir: Path = _DEFAULT_CUT_DIR
    vib_dir: Path = _DEFAULT_VIB_DIR
    params_csv: Path = _DEFAULT_PARAMS
    output_dir: Path = _DEFAULT_ALIGNED_DIR
    dynoware_skip_rows: int = 18

    fc_threshold_N: float = 0.1
    fc_sustain_samples: int = 500
    fc_baseline_seconds: float = 2.0
    fc_energy_k_mad: float = 8.0
    fc_energy_window_s: float = 0.05
    fc_energy_sustain_s: float = 0.05

    vib_k: float = 3.0
    vib_sustain_samples: int = 200
    vib_baseline_seconds: float = 0.1

    use_xcorr_vib: bool = True
    xcorr_search_seconds: float = 5.0
    xcorr_min_score: float = 0.10
    xcorr_step_samples: int = 50

    min_length_samples: int = 1000
    vib_min_duration_vf1: float = 50.0
    vib_min_duration_vf2: float = 10.0
    vib_min_duration_default: float = 5.0

    always_substitute_vf1: bool = True
    generate_plots: bool = True


@dataclass
class VibCandidate:
    stem: str
    file_path: Path
    duration_s: float
    n_samples: int


@dataclass
class AlignResult:
    file_name: str
    status: str
    time: np.ndarray = field(default_factory=lambda: np.array([]))
    f_c: np.ndarray = field(default_factory=lambda: np.array([]))
    vib_x: np.ndarray = field(default_factory=lambda: np.array([]))
    vib_y: np.ndarray = field(default_factory=lambda: np.array([]))
    vib_z: np.ndarray = field(default_factory=lambda: np.array([]))
    metadata: Dict = field(default_factory=dict)
    error: Optional[str] = None


_ABNORMAL_MARK = "（异常）"


def stem_to_vib_stem(stem: str) -> str:
    """切削力 stem（如 0-1000-1-1_000）→ 振动 stem（0-1000-1-1_0000）。

    若 stem 含（异常），振动 stem 同样保留该标记。
    """
    marked = _ABNORMAL_MARK in stem
    base = stem.replace(_ABNORMAL_MARK, "")
    m = re.match(r"(.+_)(\d{3})$", base)
    if not m:
        raise ValueError(f"无法解析文件名 stem: {stem}")
    vib = f"{m.group(1)}{m.group(2).zfill(4)}"
    return f"{vib}{_ABNORMAL_MARK}" if marked else vib


def load_cutting_parameters(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"file_name", "n_rpm", "v_f_mm_per_min", "a_p_um"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"cutting_parameters.csv 缺少列: {missing}")
    df = df.drop_duplicates(subset=["file_name"], keep="first").reset_index(drop=True)
    return df


def read_vibration_csv(filepath: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    读取振动 CSV，兼容两种格式：
    1) 旧：表头 t_s, x, y, z
    2) 新：若干元数据行 + Time (s), AI...（典型 20 kHz）
    """
    filepath = Path(filepath)
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        head_lines = [f.readline() for _ in range(24)]

    meta_fs: Optional[float] = None
    header_row: Optional[int] = None
    for i, line in enumerate(head_lines):
        if "Sample rate" in line:
            parts = line.replace("：", ":").split(":")
            if len(parts) >= 2:
                try:
                    meta_fs = float(parts[-1].strip().split()[0].replace(",", ""))
                except ValueError:
                    pass
        if line.startswith("Time") or line.startswith("t_s") or "Time (s)" in line:
            header_row = i
            break

    if header_row is None:
        # 可能是无前导元数据的旧格式
        df = pd.read_csv(filepath)
    else:
                df = pd.read_csv(filepath, skiprows=header_row, low_memory=False)

    cols = list(df.columns)
    lower = {c: str(c).strip().lower() for c in cols}

    def _pick(*cands: str) -> Optional[str]:
        for c in cols:
            lc = lower[c]
            for cand in cands:
                if lc == cand or lc.startswith(cand):
                    return c
        return None

    if "t_s" in cols and "x" in cols:
        t_col, x_col, y_col, z_col = "t_s", "x", "y", "z"
    else:
        t_col = _pick("time (s)", "time", "t_s", "t")
        # AI 2/3/4 或 x/y/z
        x_col = _pick("ai 2", "x")
        y_col = _pick("ai 3", "y")
        z_col = _pick("ai 4", "z")
        if t_col is None or x_col is None or y_col is None or z_col is None:
            # 回退：第 0 列为时间，后三列为振动
            if df.shape[1] >= 4:
                t_col, x_col, y_col, z_col = cols[0], cols[1], cols[2], cols[3]
            else:
                raise ValueError(f"无法解析振动列: {filepath} cols={cols}")

    t = pd.to_numeric(df[t_col], errors="coerce").to_numpy(dtype=np.float64)
    x = pd.to_numeric(df[x_col], errors="coerce").to_numpy(dtype=np.float64)
    y = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=np.float64)
    z = pd.to_numeric(df[z_col], errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(t) & np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    t, x, y, z = t[valid], x[valid], y[valid], z[valid]
    if len(t) < 2:
        fs = float(meta_fs) if meta_fs else 20000.0
    else:
        fs = 1.0 / float(np.median(np.diff(t)))
        if meta_fs and abs(fs - meta_fs) / meta_fs > 0.2:
            fs = float(meta_fs)
    return t, x, y, z, fs


def rolling_rms(values: np.ndarray, window: int) -> np.ndarray:
    """滑动 RMS 能量包络。"""
    window = max(1, int(window))
    x = np.abs(np.asarray(values, dtype=np.float64))
    kernel = np.ones(window, dtype=np.float64) / window
    mean_sq = np.convolve(x * x, kernel, mode="same")
    return np.sqrt(np.maximum(mean_sq, 0.0))


def detect_energy_onset(
    values: np.ndarray,
    time: np.ndarray,
    fs: float,
    *,
    baseline_seconds: float,
    window_seconds: float,
    k_mad: float,
    sustain_seconds: float,
    search_start_seconds: float = 0.0,
) -> Tuple[int, float, float, float]:
    """
    能量包络突变检测起点：基线 = 前段 median(RMS)，阈值 = baseline + k * MAD。
    """
    if len(values) == 0:
        raise ValueError("空信号，无法检测起点")

    w = max(10, int(round(window_seconds * fs)))
    sustain = max(1, int(round(sustain_seconds * fs)))
    env = rolling_rms(values, w)

    search_start = min(len(env) - 1, max(0, int(round(search_start_seconds * fs))))
    n_base_end = min(len(env), max(search_start + 10, int(round(baseline_seconds * fs))))
    base_slice = env[search_start:n_base_end]
    if len(base_slice) < 10:
        base_slice = env[: min(len(env), max(10, w * 2))]

    baseline = float(np.median(base_slice))
    mad = float(np.median(np.abs(base_slice - baseline)))
    if mad < 1e-12:
        mad = float(np.std(base_slice))
    if mad < 1e-12:
        mad = 1e-6
    threshold = baseline + k_mad * mad

    above = env > threshold
    for i in range(search_start, len(above) - sustain + 1):
        if above[i : i + sustain].all():
            return i, float(time[i]), baseline, threshold

    idx = search_start + int(np.argmax(env[search_start:]))
    return idx, float(time[idx]), baseline, threshold


def _normalized_envelope(values: np.ndarray, window: int) -> np.ndarray:
    env = rolling_rms(values, window)
    env = env - env.mean()
    std = float(env.std())
    if std > 1e-12:
        env = env / std
    return env


def detect_vib_spike_onset(
    mag: np.ndarray,
    time: np.ndarray,
    fs: float,
    *,
    search_seconds: float = 1.5,
    skip_seconds: float = 0.02,
) -> Tuple[int, float, float, float]:
    """检测振动冲击峰（vf=1 短文件常见：前段平静 → 进刀尖峰）。"""
    w = max(10, int(round(0.02 * fs)))
    env = rolling_rms(mag, w)
    skip = min(int(round(skip_seconds * fs)), len(env) - 1)
    search_n = min(len(env), int(round(search_seconds * fs)))
    if search_n <= skip + 10:
        return 0, float(time[0]), float(np.median(env[: max(1, skip)])), 0.0

    base = float(np.median(env[:skip]))
    segment = env[skip:search_n]
    peak_rel = int(np.argmax(segment))
    peak_idx = skip + peak_rel
    peak_val = float(env[peak_idx])
    threshold = max(0.004, base * 2.5)
    if peak_val < threshold:
        return detect_energy_onset(
            mag, time, fs,
            baseline_seconds=0.1, window_seconds=0.05, k_mad=5.0, sustain_seconds=0.02,
        )

    onset = peak_idx
    lookback = max(skip, peak_idx - int(round(0.15 * fs)))
    for j in range(peak_idx, lookback, -1):
        if env[j] < peak_val * 0.25:
            onset = min(j + 1, peak_idx)
            break
    return onset, float(time[onset]), base, threshold


def detect_vib_spike_peak(
    mag: np.ndarray,
    time: np.ndarray,
    fs: float,
    *,
    search_seconds: float = 1.5,
) -> Tuple[int, float]:
    """振动进刀冲击峰（幅值最大点）。"""
    search_n = min(len(mag), int(round(search_seconds * fs)))
    if search_n < 20:
        return 0, float(time[0])
    peak_idx = int(np.argmax(mag[:search_n]))
    return peak_idx, float(time[peak_idx])


def find_vib_start_by_xcorr(
    f_c_seg: np.ndarray,
    mag: np.ndarray,
    time_vib: np.ndarray,
    fs: float,
    *,
    search_seconds: float,
    window_seconds: float,
    step_samples: int,
    transient_seconds: float = 1.0,
) -> Tuple[int, float, float]:
    """
    以切削力包络为参考，在振动信号前 search_seconds 内搜索最佳对齐起点。
    仅用切削开始后 transient_seconds 的瞬态段做匹配，突出「进刀」时刻。
    """
    w = max(10, int(round(window_seconds * fs)))
    transient_len = min(len(f_c_seg), int(round(transient_seconds * fs)))
    transient_len = max(transient_len, w * 4)
    if transient_len > len(mag):
        transient_len = min(len(f_c_seg), len(mag))
    if transient_len < w * 4:
        return 0, float(time_vib[0]), 0.0

    env_fc = _normalized_envelope(f_c_seg[:transient_len], w)
    compare_len = transient_len

    search_max = min(len(mag) - compare_len, int(round(search_seconds * fs)))
    if search_max < 0:
        return 0, float(time_vib[0]), 0.0

    best_corr = -2.0
    best_idx = 0
    step = max(1, int(step_samples))

    for j in range(0, search_max + 1, step):
        env_v = _normalized_envelope(mag[j : j + compare_len], w)
        corr = float(np.mean(env_fc * env_v))
        if corr > best_corr:
            best_corr = corr
            best_idx = j

    lo = max(0, best_idx - step)
    hi = min(search_max, best_idx + step)
    for j in range(lo, hi + 1):
        env_v = _normalized_envelope(mag[j : j + compare_len], w)
        corr = float(np.mean(env_fc * env_v))
        if corr > best_corr:
            best_corr = corr
            best_idx = j

    return best_idx, float(time_vib[best_idx]), best_corr


def _pair_corr(tmpl: np.ndarray, denom: float, seg: np.ndarray) -> float:
    seg = seg - float(seg.mean())
    return float(np.dot(tmpl, seg) / (denom * (float(np.sqrt(np.sum(seg * seg))) + 1e-12)))


def find_vib_anchor_envelope_xcorr(
    f_c_seg: np.ndarray,
    fs_fc: float,
    mag: np.ndarray,
    time_vib: np.ndarray,
    fs_vib: float,
    *,
    transient_seconds: float = 2.0,
    env_win_s: float = 0.05,
    coarse_fs: float = 100.0,
    min_remain_s: float = 0.0,
    f_seg2: Optional[np.ndarray] = None,
    mag2: Optional[np.ndarray] = None,
) -> Tuple[int, float, float]:
    """
    用切削力起点后 transient 段的包络，在振动全长上做降采样互相关，找 t_vib_anchor。
    传入第二对时，分数是两对相关的平均，仍只返回一个共用时间偏移。
    min_remain_s：锚点后至少保留的振动时长，避免锚到文件末尾导致整段被截断。
    """
    if len(f_c_seg) < 20 or len(mag) < 20 or len(time_vib) < 20:
        return 0, float(time_vib[0]) if len(time_vib) else 0.0, 0.0

    n_fc = min(len(f_c_seg), max(20, int(round(transient_seconds * fs_fc))))
    if f_seg2 is not None:
        n_fc = min(n_fc, len(f_seg2))
    w_fc = max(5, int(round(env_win_s * fs_fc)))
    env_fc = rolling_rms(f_c_seg[:n_fc], w_fc)
    t_fc = np.arange(n_fc, dtype=np.float64) / max(fs_fc, 1.0)

    w_v = max(5, int(round(env_win_s * fs_vib)))
    env_v = rolling_rms(mag, w_v)
    env_v2 = rolling_rms(mag2, w_v) if mag2 is not None else None

    dt = 1.0 / max(coarse_fs, 1.0)
    t_template = np.arange(0.0, min(transient_seconds, float(t_fc[-1])) + 1e-12, dt)
    if len(t_template) < 8:
        return 0, float(time_vib[0]), 0.0
    tmpl = np.interp(t_template, t_fc, env_fc)
    tmpl = tmpl - float(tmpl.mean())
    denom_t = float(np.sqrt(np.sum(tmpl * tmpl))) + 1e-12
    tmpl2 = None
    denom2 = 1.0
    if f_seg2 is not None:
        env2 = rolling_rms(f_seg2[:n_fc], w_fc)
        tmpl2 = np.interp(t_template, t_fc, env2)
        tmpl2 = tmpl2 - float(tmpl2.mean())
        denom2 = float(np.sqrt(np.sum(tmpl2 * tmpl2))) + 1e-12

    t_vib0 = float(time_vib[0])
    t_vib1 = float(time_vib[-1])
    need = max(float(t_template[-1]), float(min_remain_s))
    max_start = t_vib1 - need
    if max_start <= t_vib0:
        # 振动不够长时尽量靠前，至少保住 transient
        max_start = max(t_vib0, t_vib1 - float(t_template[-1]))
    if max_start <= t_vib0:
        return 0, t_vib0, 0.0

    def _score(t0: float) -> float:
        query = t0 + t_template
        corr = _pair_corr(tmpl, denom_t, np.interp(query, time_vib, env_v))
        if tmpl2 is not None and env_v2 is not None:
            corr2 = _pair_corr(tmpl2, denom2, np.interp(query, time_vib, env_v2))
            corr = 0.5 * (corr + corr2)
        return corr

    starts = np.arange(t_vib0, max_start + 1e-12, dt)
    best_corr = -2.0
    best_t = t_vib0
    for t0 in starts:
        corr = _score(float(t0))
        if corr > best_corr:
            best_corr = corr
            best_t = float(t0)

    # 精细搜索 ±0.5 s @ 500 Hz
    refine_dt = 1.0 / 500.0
    r0 = max(t_vib0, best_t - 0.5)
    r1 = min(max_start, best_t + 0.5)
    for t0 in np.arange(r0, r1 + 1e-12, refine_dt):
        corr = _score(float(t0))
        if corr > best_corr:
            best_corr = corr
            best_t = float(t0)

    vib_idx = int(np.argmin(np.abs(time_vib - best_t)))
    return vib_idx, float(time_vib[vib_idx]), float(best_corr)


def refine_vib_anchor_to_onset(
    f_c_seg: np.ndarray,
    fs_fc: float,
    mag: np.ndarray,
    time_vib: np.ndarray,
    fs_vib: float,
    t_anchor: float,
    *,
    look_s: float = 3.0,
    search_s: float = 1.5,
    f_seg2: Optional[np.ndarray] = None,
    mag2: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """在锚点附近用前 3 s 包络相关把振动抬升对齐到力抬升。两对同时传入时取平均。"""
    n_fc = min(len(f_c_seg), max(20, int(round(look_s * fs_fc))))
    if f_seg2 is not None:
        n_fc = min(n_fc, len(f_seg2))
    if n_fc < 50 or len(mag) < 50 or len(time_vib) < 50:
        return t_anchor, 0.0
    env_fc = rolling_rms(f_c_seg[:n_fc], max(5, int(round(0.1 * fs_fc))))
    env_v = rolling_rms(mag, max(5, int(round(0.1 * fs_vib))))
    env_v2 = rolling_rms(mag2, max(5, int(round(0.1 * fs_vib)))) if mag2 is not None else None
    grid = np.arange(0.0, look_s, 0.02)
    if grid[-1] > (n_fc - 1) / max(fs_fc, 1.0):
        grid = grid[grid <= (n_fc - 1) / max(fs_fc, 1.0)]
    if len(grid) < 8:
        return t_anchor, 0.0
    t_fc = np.arange(n_fc, dtype=np.float64) / max(fs_fc, 1.0)
    tmpl = np.interp(grid, t_fc, env_fc)
    tmpl = tmpl - float(tmpl.mean())
    denom_t = float(np.sqrt(np.sum(tmpl * tmpl))) + 1e-12
    tmpl2 = None
    denom2 = 1.0
    if f_seg2 is not None:
        env2 = rolling_rms(f_seg2[:n_fc], max(5, int(round(0.1 * fs_fc))))
        tmpl2 = np.interp(grid, t_fc, env2)
        tmpl2 = tmpl2 - float(tmpl2.mean())
        denom2 = float(np.sqrt(np.sum(tmpl2 * tmpl2))) + 1e-12

    lo = float(time_vib[0])
    hi = float(time_vib[-1]) - float(grid[-1])
    best_corr = -2.0
    best_shift = 0.0
    for shift in np.arange(-search_s, search_s + 1e-9, 0.02):
        t0 = t_anchor + float(shift)
        if t0 < lo or t0 > hi:
            continue
        query = t0 + grid
        corr = _pair_corr(tmpl, denom_t, np.interp(query, time_vib, env_v))
        if tmpl2 is not None and env_v2 is not None:
            corr = 0.5 * (corr + _pair_corr(tmpl2, denom2, np.interp(query, time_vib, env_v2)))
        if corr > best_corr:
            best_corr = corr
            best_shift = float(shift)
    if abs(best_shift) < 0.04:
        return t_anchor, 0.0
    return float(t_anchor + best_shift), float(best_shift)


def find_vib_anchor_for_fc_start(
    f_c_seg: np.ndarray,
    mag: np.ndarray,
    time_vib: np.ndarray,
    fs: float,
    cfg: AlignConfig,
    *,
    vf: float,
    vib_source: str,
    fs_fc: float = 10000.0,
    min_remain_s: float = 0.0,
) -> Tuple[int, float, float, str]:
    """
    在振动文件中找与「切削力起点」对应的绝对时刻 t_vib_anchor。
    该时刻将与切削力 t=0 对齐，作为统一物理时间基准。
    """
    vib_dur = float(time_vib[-1] - time_vib[0]) if len(time_vib) > 1 else 0.0

    # 长振动（vf=1/2）：以力起点包络互相关锚定；短振动仍用进刀冲击峰
    if vib_dur >= 10.0:
        tag = "vf1" if abs(vf - 1.0) < 1e-9 else "vf2" if abs(vf - 2.0) < 1e-9 else "vf"
        vib_idx, t_anchor, score = find_vib_anchor_envelope_xcorr(
            f_c_seg,
            fs_fc,
            mag,
            time_vib,
            fs,
            transient_seconds=2.0,
            min_remain_s=min_remain_s,
        )
        if score >= 0.05:
            return vib_idx, t_anchor, score, f"{tag}_env_xcorr"
        if abs(vf - 1.0) < 1e-9:
            peak_idx, t_peak, method0 = detect_vib_contact_vf1(mag, time_vib, fs)
            return peak_idx, t_peak, float(score), f"{method0}_after_xcorr_fail"

    if abs(vf - 1.0) < 1e-9 and vib_dur < 10.0:
        peak_idx, t_peak = detect_vib_spike_peak(mag, time_vib, fs)
        return peak_idx, t_peak, 1.0, "spike_peak_anchor"

    if vib_source == "substituted" and vib_dur < 5.0:
        peak_idx, t_peak = detect_vib_spike_peak(mag, time_vib, fs)
        return peak_idx, t_peak, 1.0, "spike_peak_anchor"

    search_seconds = vib_dur if vib_dur < 5.0 else max(cfg.xcorr_search_seconds, min(vib_dur, 120.0))

    vib_idx, t_anchor, score = find_vib_start_by_xcorr(
        f_c_seg,
        mag,
        time_vib,
        fs,
        search_seconds=search_seconds,
        window_seconds=cfg.fc_energy_window_s,
        step_samples=cfg.xcorr_step_samples,
    )
    method = "xcorr_anchor"

    if score < cfg.xcorr_min_score:
        spike_idx, t_spike, _, _ = detect_vib_spike_onset(mag, time_vib, fs)
        w = max(10, int(round(cfg.fc_energy_window_s * fs)))
        transient_len = min(len(f_c_seg), int(round(1.0 * fs)))
        transient_len = max(transient_len, w * 4)
        compare_len = min(transient_len, len(mag))
        env_fc = _normalized_envelope(f_c_seg[:compare_len], w)
        lo = max(0, spike_idx - int(0.2 * fs))
        hi = min(len(mag) - compare_len, spike_idx + int(0.2 * fs))
        best_corr = score
        best_idx = vib_idx
        for j in range(lo, hi + 1, max(1, cfg.xcorr_step_samples // 2)):
            env_v = _normalized_envelope(mag[j : j + compare_len], w)
            corr = float(np.mean(env_fc * env_v))
            if corr > best_corr:
                best_corr = corr
                best_idx = j
        vib_idx = best_idx
        t_anchor = float(time_vib[vib_idx])
        score = best_corr
        method = "spike_xcorr_anchor"

    return vib_idx, t_anchor, score, method


def resample_vib_on_fc_timeline(
    f_c_seg: np.ndarray,
    t_out: np.ndarray,
    t_vib: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    t_vib_anchor: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    以切削力时间轴 t_out（t=0 为切削开始）为准，在振动原始时间轴上插值采样。
    振动在 t_out[k] 的值 = vib(t_vib_anchor + t_out[k])。
    """
    if len(t_out) == 0:
        raise ValueError("空时间轴")

    t_query = t_vib_anchor + t_out
    valid = (t_query >= t_vib[0]) & (t_query <= t_vib[-1])
    if not np.any(valid):
        raise ValueError("振动时间轴无法覆盖切削时间轴")

    n = int(np.where(~valid)[0][0]) if np.any(~valid) else len(t_out)
    n = min(n, len(f_c_seg))
    if n <= 0:
        raise ValueError("无有效重叠时长")

    t_out = t_out[:n]
    t_query = t_query[:n]
    return (
        f_c_seg[:n],
        t_out,
        np.interp(t_query, t_vib, vx).astype(np.float64),
        np.interp(t_query, t_vib, vy).astype(np.float64),
        np.interp(t_query, t_vib, vz).astype(np.float64),
    )


def detect_sustained_onset(
    values: np.ndarray,
    time: np.ndarray,
    threshold: float,
    sustain: int,
    *,
    use_abs: bool = True,
) -> Tuple[int, float]:
    """返回第一个持续超阈值的起点索引与时间。"""
    if len(values) == 0:
        raise ValueError("空信号，无法检测起点")
    sig = np.abs(values) if use_abs else values
    above = sig > threshold
    sustain = max(1, int(sustain))
    for i in range(len(above) - sustain + 1):
        if above[i : i + sustain].all():
            return i, float(time[i])
    idx = int(np.argmax(above))
    return idx, float(time[idx])


def detect_cut_start(
    f_c: np.ndarray,
    time: np.ndarray,
    fs: float,
    cfg: AlignConfig,
) -> Tuple[int, float, float, float, str]:
    """
    切削力起点：先识别空闲段，再检测能量跃升进入切削。
    避免 vf=1 长时间空采后误把中段噪声当初始切削点。
    """
    if len(f_c) == 0:
        raise ValueError("切削力信号为空")

    w = max(10, int(round(cfg.fc_energy_window_s * fs)))
    sustain = max(1, int(round(cfg.fc_energy_sustain_s * fs)))
    pre_quiet = max(w, int(round(0.5 * fs)))
    env = rolling_rms(f_c, w)

    head_n = min(len(env), max(int(round(cfg.fc_baseline_seconds * fs)), int(round(5.0 * fs))))
    quiet_level = float(np.percentile(env[:head_n], 95))
    if quiet_level < 1e-9:
        quiet_level = float(np.median(env[:head_n]))
    active_level = max(
        cfg.fc_threshold_N * 0.5,
        quiet_level + cfg.fc_energy_k_mad * max(quiet_level * 0.5, 1e-6),
    )

    idx_thr, t_thr = detect_sustained_onset(
        f_c, time, cfg.fc_threshold_N, cfg.fc_sustain_samples, use_abs=True
    )

    for i in range(head_n, len(env) - sustain + 1):
        if not np.all(env[i : i + sustain] > active_level):
            continue
        prev_start = max(0, i - pre_quiet)
        prev_median = float(np.median(env[prev_start:i])) if i > prev_start else quiet_level
        if prev_median < active_level * 0.4:
            idx_main, t_main = i, float(time[i])
            # vf>=2 时若阈值法找到更晚的可靠起点，取更晚者（避免提前截到空切）
            if t_thr > t_main + 0.5:
                return idx_thr, t_thr, quiet_level, cfg.fc_threshold_N, "threshold_later"
            return idx_main, t_main, quiet_level, active_level, "idle_then_active"

    # 回退：能量法全文件搜索
    try:
        idx, t0, baseline, threshold = detect_energy_onset(
            f_c,
            time,
            fs,
            baseline_seconds=cfg.fc_baseline_seconds,
            window_seconds=cfg.fc_energy_window_s,
            k_mad=cfg.fc_energy_k_mad,
            sustain_seconds=cfg.fc_energy_sustain_s,
        )
        if float(np.max(np.abs(f_c[idx : idx + sustain]))) >= cfg.fc_threshold_N * 0.5:
            if t_thr > t0 + 0.5:
                return idx_thr, t_thr, baseline, cfg.fc_threshold_N, "threshold_later"
            return idx, t0, baseline, threshold, "energy"
    except Exception:
        pass

    return idx_thr, t_thr, quiet_level, cfg.fc_threshold_N, "threshold"


def _first_sustained_true(mask: np.ndarray, sustain: int) -> int:
    """返回 mask 首次连续 sustain 个 True 的起点；找不到则 -1。"""
    sustain = max(1, int(sustain))
    if len(mask) < sustain:
        return -1
    acc = np.convolve(mask.astype(np.int32), np.ones(sustain, dtype=np.int32), mode="valid")
    hits = np.flatnonzero(acc >= sustain)
    return int(hits[0]) if len(hits) else -1


def detect_cut_start_vf1(
    f_c: np.ndarray,
    time: np.ndarray,
    fs: float,
) -> Tuple[int, float, str]:
    """
    vf=1 切削起点：用力包络（RMS）找首次进入切削，再回退到近空闲。
    不用瞬时 |Fx| 回退——脉冲切削谷底会接近 0，会误停在切削中段。
    """
    if len(f_c) == 0:
        raise ValueError("切削力信号为空")

    w = max(10, int(round(0.05 * fs)))
    env = rolling_rms(f_c, w)
    sust = max(1, int(round(0.25 * fs)))
    active_thr = 0.12
    method = "vf1_env_rise"
    idx = _first_sustained_true(env >= active_thr, sust)
    if idx < 0:
        method = "vf1_env_rise_low"
        idx = _first_sustained_true(env >= 0.08, sust)
    if idx < 0:
        method = "vf1_env_rise_fallback"
        idx = _first_sustained_true(env >= 0.05, max(1, int(round(0.15 * fs))))
    if idx < 0:
        idx2, t2, _, _ = detect_energy_onset(
            f_c,
            time,
            fs,
            baseline_seconds=2.0,
            window_seconds=0.05,
            k_mad=3.0,
            sustain_seconds=0.05,
        )
        return idx2, t2, "vf1_energy_fallback"

    # 用包络回退到持续空闲段末端（真正进刀脚点）
    idle_thr = 0.06
    idle_sust = max(1, int(round(0.2 * fs)))
    lookback = max(idle_sust + 1, int(round(8.0 * fs)))
    j0 = max(idle_sust, idx - lookback)
    found_idle = False
    for j in range(idx, j0 - 1, -1):
        if np.all(env[j - idle_sust : j] < idle_thr):
            idx = j
            found_idle = True
            break
    if not found_idle:
        # 回看窗内一直偏高：再向前找包络首次抬升
        early = _first_sustained_true(env[: idx + 1] >= active_thr, sust)
        if early >= 0:
            idx = early
            method = f"{method}_early"
    return idx, float(time[idx]), method


def detect_cut_end_vf1(
    f_c: np.ndarray,
    time: np.ndarray,
    fs: float,
    t_start: float,
) -> Tuple[int, float, float, str]:
    """
    切削终点：离开工件 —— 末段「刀高误差」大尖峰后再掉到近 0。
    按录音总时长缩放搜索窗，兼容 ~140s(vf1)、~100s(0-800)、~60s(vf2)。
    """
    if len(f_c) == 0:
        raise ValueError("切削力信号为空")

    T = float(time[-1]) if len(time) else 0.0
    if T >= 110.0:
        lo_t = max(t_start + 50.0, 90.0)
        lo2_t = 80.0
        tag = "long"
    elif T >= 80.0:
        lo_t = max(t_start + 35.0, min(0.70 * T, T - 12.0))
        lo2_t = max(t_start + 20.0, 0.50 * T)
        tag = "mid"
    else:
        lo_t = max(t_start + 12.0, min(0.45 * T, T - 8.0))
        lo2_t = max(t_start + 8.0, 0.35 * T)
        tag = "short"

    lo = int(round(lo_t * fs))
    lo = min(max(0, lo), max(0, len(f_c) - int(round(3.0 * fs))))
    seg = np.abs(f_c[lo:])
    if len(seg) < 10:
        return len(f_c) - 1, float(time[-1]), float(time[-1]), f"end_eof_{tag}"

    peak_rel = int(np.argmax(seg))
    peak_idx = lo + peak_rel
    peak_val = float(np.abs(f_c[peak_idx]))
    med = float(np.median(seg))

    if peak_val < max(0.6, med * 2.5):
        lo2 = int(round(lo2_t * fs))
        lo2 = min(max(0, lo2), len(f_c) - 2)
        peak_idx = lo2 + int(np.argmax(np.abs(f_c[lo2:])))
        peak_val = float(np.abs(f_c[peak_idx]))

    thr_idle = 0.08
    sust = max(1, int(round(0.1 * fs)))
    abs_tail = np.abs(f_c[peak_idx:])
    idle_rel = _first_sustained_true(abs_tail < thr_idle, sust)
    if idle_rel >= 0:
        i = peak_idx + idle_rel
        tail = abs_tail[idle_rel : min(len(abs_tail), idle_rel + int(1.0 * fs))]
        if len(tail) and float(np.median(tail)) < thr_idle:
            return i, float(time[i]), float(time[peak_idx]), f"after_exit_peak_{tag}"

    end_idx = min(len(f_c) - 1, peak_idx + int(round(0.5 * fs)))
    return end_idx, float(time[end_idx]), float(time[peak_idx]), f"peak_plus_{tag}"


def _rms_env(values: np.ndarray, fs: float, win_s: float = 0.1) -> np.ndarray:
    w = max(5, int(round(win_s * fs)))
    return rolling_rms(values, w)


def _env_levels(env: np.ndarray, fs: float) -> Tuple[float, float]:
    n0 = min(len(env), max(10, int(round(2.0 * fs))))
    base = float(np.median(env[:n0]))
    high = float(np.percentile(env, 75))
    return base, max(high - base, 1e-9)


def _fluct_env(values: np.ndarray, fs: float) -> Tuple[np.ndarray, float, float]:
    """0.2 s 波动强度，以及空载水平和进入切削后的典型水平。"""
    env = _rms_env(values, fs, win_s=0.2)
    n = max(10, int(round(2.0 * fs)))
    idle = float(min(np.median(env[:n]), np.median(env[-n:]), np.percentile(env, 10)))
    active = float(np.percentile(env, 60))
    return env, idle, max(active - idle, 1e-9)


def detect_leave_idle(
    values: np.ndarray,
    time: np.ndarray,
    fs: float,
) -> Tuple[int, float, str]:
    """波动明显变大并持续约 0.3 s 的第一下。不用离刀尖峰。"""
    env, idle, span = _fluct_env(values, fs)
    sust = max(1, int(round(0.3 * fs)))
    pre = max(1, int(round(0.5 * fs)))
    rel = -1
    for frac in (0.25, 0.15):
        thr = idle + frac * span
        above = env >= thr
        rel = _first_sustained_true(above, sust)
        if rel < 0:
            continue
        prev = env[max(0, rel - pre) : rel]
        if len(prev) == 0 or float(np.median(prev)) < thr:
            break
        rel = -1
    if rel < 0:
        return 0, float(time[0]), "jump_at_start"
    # 阈值落在慢爬升的半坡上时，退回到刚离开空载的那一点。
    foot_thr = idle + 0.08 * span
    step = max(1, int(round(0.02 * fs)))
    j = rel
    while j > step and env[j] > foot_thr:
        j -= step
    return j, float(time[j]), "fluct_jump"


def detect_obvious_start(
    values: np.ndarray,
    time: np.ndarray,
    fs: float,
) -> Tuple[int, float, str]:
    """明显振动/切削抬升：离开空载并持续 0.3 s。"""
    env = _rms_env(values, fs)
    base, span = _env_levels(env, fs)
    n0 = min(len(env), max(10, int(round(2.0 * fs))))
    sust = max(1, int(round(0.3 * fs)))
    for frac, tag in ((0.35, "obvious_onset"), (0.2, "obvious_onset_low")):
        thr = base + frac * span
        rel = _first_sustained_true(env[n0:] >= thr, sust)
        if rel >= 0:
            idx = n0 + rel
            return idx, float(time[idx]), tag
    return 0, float(time[0]), "onset_fallback"


def detect_signal_foot(
    values: np.ndarray,
    time: np.ndarray,
    fs: float,
    t_onset: float,
) -> float:
    """从已判定的抬升往前，找到包络刚离开空载的时刻。"""
    env = _rms_env(values, fs)
    base, span = _env_levels(env, fs)
    thr = base + 0.03 * span
    i = int(np.searchsorted(time, t_onset, side="left"))
    i = min(max(i, 0), len(env) - 1)
    step = max(1, int(round(0.02 * fs)))
    j = i
    while j > 0 and env[j] > thr:
        j -= step
    return float(time[max(j, 0)])


def detect_after_quiet(
    values: np.ndarray,
    time: np.ndarray,
    fs: float,
    t_not_before: float,
    tail_s: float = _POST_QUIET_S,
) -> Tuple[int, float, str]:
    """最后一次明显活动之后，再留 tail_s 的平静段。"""
    env, idle, span = _fluct_env(values, fs)
    quiet = idle + 0.15 * span
    i0 = int(np.searchsorted(time, t_not_before, side="left"))
    i0 = min(max(0, i0), len(env) - 1)
    above = np.flatnonzero(env[i0:] >= quiet)
    if len(above) == 0:
        return len(values) - 1, float(time[-1]), "quiet_eof"
    last = i0 + int(above[-1])
    end_t = float(time[last]) + tail_s
    end_idx = int(np.searchsorted(time, end_t, side="left"))
    end_idx = min(max(last, end_idx), len(values) - 1)
    return end_idx, float(time[end_idx]), "after_quiet"


def detect_vib_contact_vf1(
    mag: np.ndarray,
    time: np.ndarray,
    fs: float,
) -> Tuple[int, float, str]:
    """振动侧接触起点（长文件）：能量相对空闲首次抬升。"""
    w = max(10, int(round(0.05 * fs)))
    env = rolling_rms(mag, w)
    n0 = min(len(env), max(int(round(2.0 * fs)), 10))
    quiet = float(np.percentile(env[:n0], 90))
    thr = max(quiet * 3.0, 1e-4)
    sust = max(1, int(round(0.02 * fs)))
    pre = max(1, int(round(0.3 * fs)))
    hi = min(len(env) - sust, int(round(60.0 * fs)))
    for i in range(n0, hi):
        if not np.all(env[i : i + sust] > thr):
            continue
        prev = env[max(n0, i - pre) : i]
        if len(prev) > 10 and float(np.median(prev)) < thr * 0.5:
            return i, float(time[i]), "vf1_vib_energy_early"
    peak_idx, t_peak = detect_vib_spike_peak(mag, time, fs)
    return peak_idx, t_peak, "vf1_vib_spike_fallback"


def detect_vib_start(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    time: np.ndarray,
    fs: float,
    *,
    k: float,
    sustain: int,
    baseline_seconds: float,
) -> Tuple[int, float, float, float]:
    mag = np.sqrt(x * x + y * y + z * z)
    try:
        idx, t0, baseline, threshold = detect_energy_onset(
            mag,
            time,
            fs,
            baseline_seconds=baseline_seconds,
            window_seconds=0.05,
            k_mad=k,
            sustain_seconds=sustain / fs,
        )
        return idx, t0, baseline, threshold
    except Exception:
        n_base = max(10, int(round(baseline_seconds * fs)))
        n_base = min(n_base, len(mag))
        baseline = float(np.median(mag[:n_base]))
        threshold = max(baseline * k, 0.003)
        idx, t0 = detect_sustained_onset(mag, time, threshold, sustain, use_abs=False)
        return idx, t0, baseline, threshold


def min_vib_duration(vf: float, cfg: AlignConfig) -> float:
    if abs(vf - 1.0) < 1e-9:
        return cfg.vib_min_duration_vf1
    if abs(vf - 2.0) < 1e-9:
        return cfg.vib_min_duration_vf2
    return cfg.vib_min_duration_default


def build_vib_candidate_pool(
    params_df: pd.DataFrame,
    vib_dir: Path,
) -> Dict[Tuple[int, float, float], List[VibCandidate]]:
    pool: Dict[Tuple[int, float, float], List[VibCandidate]] = {}
    for _, row in params_df.iterrows():
        stem = str(row["file_name"])
        key = (int(row["n_rpm"]), float(row["v_f_mm_per_min"]), float(row["a_p_um"]))
        vib_stem = stem_to_vib_stem(stem)
        vib_path = vib_dir / f"{vib_stem}.csv"
        if not vib_path.exists():
            continue
        t, _, _, _, fs = read_vibration_csv(vib_path)
        duration = float(t[-1] - t[0]) if len(t) > 1 else 0.0
        cand = VibCandidate(stem=vib_stem, file_path=vib_path, duration_s=duration, n_samples=len(t))
        pool.setdefault(key, []).append(cand)
    for key in pool:
        pool[key].sort(key=lambda c: (c.duration_s, c.n_samples), reverse=True)
    return pool


def select_vibration_file(
    file_name: str,
    row: pd.Series,
    native_vib_path: Path,
    pool: Dict[Tuple[int, float, float], List[VibCandidate]],
    cfg: AlignConfig,
) -> Tuple[Path, str, str, str]:
    """
    返回 (振动文件路径, vib_source, vib_source_file, selection_reason)。
    vib_source: native | substituted
    """
    vf = float(row["v_f_mm_per_min"])
    key = (int(row["n_rpm"]), vf, float(row["a_p_um"]))
    candidates = pool.get(key, [])
    if not candidates:
        if native_vib_path.exists():
            return native_vib_path, "native", stem_to_vib_stem(file_name), "only_available"
        raise FileNotFoundError(f"同参数组无可用振动: {key}")

    native_stem = stem_to_vib_stem(file_name)
    native_cand = next((c for c in candidates if c.stem == native_stem), None)
    best = candidates[0]

    if cfg.always_substitute_vf1 and abs(vf - 1.0) < 1e-9:
        return best.file_path, "substituted", best.stem, "vf1_always_longest_in_group"

    if native_cand is None:
        return best.file_path, "substituted", best.stem, "native_missing_use_longest"

    min_dur = min_vib_duration(vf, cfg)
    if native_cand.duration_s < min_dur:
        return best.file_path, "substituted", best.stem, "native_too_short"

    return native_cand.file_path, "native", native_cand.stem, "native_ok"


def vf_sanity_check(delta_orig: float, vf: float) -> str:
    """粗粒度合理性检查（仅记录，不参与对齐计算）。"""
    if abs(vf - 1.0) < 1e-9:
        return "pass" if delta_orig > 5.0 else "warn"
    if abs(vf - 2.0) < 1e-9:
        return "pass" if -3.0 <= delta_orig <= 3.0 else "warn"
    return "unknown"


def align_one_sample(
    file_name: str,
    row: pd.Series,
    cfg: AlignConfig,
    vib_pool: Dict[Tuple[int, float, float], List[VibCandidate]],
) -> AlignResult:
    cut_path = cfg.cut_dir / f"{file_name}.csv"
    native_vib_path = cfg.vib_dir / f"{stem_to_vib_stem(file_name)}.csv"

    if not cut_path.exists():
        return AlignResult(file_name=file_name, status="failed", error=f"切削力文件不存在: {cut_path}")

    try:
        time_raw, f_c_raw, cut_meta = read_dynoware_csv(str(cut_path), skip_rows=cfg.dynoware_skip_rows)
        if len(f_c_raw) == 0:
            raise ValueError("切削力信号为空")

        fs_cut = float(cut_meta.get("sampling_rate", 10000.0))
        cut_idx, t_cut0, fc_baseline, fc_threshold, fc_method = detect_cut_start(
            f_c_raw,
            time_raw,
            fs_cut,
            cfg,
        )

        vib_path, vib_source, vib_source_stem, selection_reason = select_vibration_file(
            file_name, row, native_vib_path, vib_pool, cfg
        )
        t_vib, vx, vy, vz, fs_vib = read_vibration_csv(vib_path)
        if len(t_vib) == 0:
            raise ValueError("振动信号为空")

        mag = np.sqrt(vx * vx + vy * vy + vz * vz)
        f_c_seg = f_c_raw[cut_idx:]

        vf = float(row["v_f_mm_per_min"])

        vib_idx, t_vib_anchor, xcorr_score, vib_method = find_vib_anchor_for_fc_start(
            f_c_seg, mag, t_vib, fs_vib, cfg, vf=vf, vib_source=vib_source,
        )
        vib_baseline = float(np.median(mag[: max(10, int(0.1 * fs_vib))]))
        vib_threshold = None

        t_out = time_raw[cut_idx:] - t_cut0
        f_c_out, t_out, vx_out, vy_out, vz_out = resample_vib_on_fc_timeline(
            f_c_seg, t_out, t_vib, vx, vy, vz, t_vib_anchor,
        )

        min_len = len(t_out)
        if min_len <= 0:
            raise ValueError("对齐后无重叠数据")

        status = "ok"
        if min_len < cfg.min_length_samples:
            status = "warning_too_short"

        f_c_out = np.asarray(f_c_out, dtype=np.float64)

        delta_orig = float(t_cut0 - t_vib_anchor)
        duration_s = float(t_out[-1] - t_out[0]) if len(t_out) > 1 else 0.0

        def _json_num(v):
            if v is None:
                return None
            if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
                return None
            return v

        metadata = {
            "file_name": file_name,
            "status": status,
            "align_method": "fc_master_unified_time",
            "time_reference": "fc_cut_start",
            "vib_processing": "none_raw_interp",
            "aligned_at": datetime.now().isoformat(),
            "cut_file": cut_path.name,
            "vib_file_paired": native_vib_path.name if native_vib_path.exists() else None,
            "vib_file_used": vib_path.name,
            "vib_source": vib_source,
            "vib_source_file": vib_source_stem if vib_source == "substituted" else None,
            "vib_selection_reason": selection_reason,
            "t_cut0_orig": float(t_cut0),
            "t_vib_anchor_orig": float(t_vib_anchor),
            "t_vib0_orig": float(t_vib_anchor),
            "delta_orig": delta_orig,
            "aligned_length": int(min_len),
            "aligned_duration_s": duration_s,
            "fs_cut": fs_cut,
            "fs_vib": fs_vib,
            "fs": float(fs_cut),
            "vf_sanity": vf_sanity_check(delta_orig, vf),
            "params": {
                "n_rpm": int(row["n_rpm"]),
                "v_f": vf,
                "a_p": float(row["a_p_um"]),
            },
            "detection": {
                "fc_method": fc_method,
                "fc_baseline": fc_baseline,
                "fc_threshold": fc_threshold,
                "fc_threshold_N_legacy": cfg.fc_threshold_N,
                "fc_sustain_samples": cfg.fc_sustain_samples,
                "cut_start_idx": int(cut_idx),
                "vib_method": vib_method,
                "vib_xcorr_score": xcorr_score,
                "vib_anchor_idx": int(vib_idx),
                "vib_k": cfg.vib_k,
                "vib_sustain_samples": cfg.vib_sustain_samples,
                "vib_baseline": vib_baseline,
                "vib_threshold": _json_num(vib_threshold),
                "vib_start_idx": int(vib_idx),
            },
            "source_cut_metadata": cut_meta,
        }

        return AlignResult(
            file_name=file_name,
            status=status,
            time=t_out,
            f_c=f_c_out,
            vib_x=vx_out,
            vib_y=vy_out,
            vib_z=vz_out,
            metadata=metadata,
        )
    except Exception as exc:
        return AlignResult(file_name=file_name, status="failed", error=str(exc))


def save_align_result(result: AlignResult, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    meta = result.metadata
    params = meta.get("params", {})

    npz_path = output_dir / f"{result.file_name}.npz"
    np.savez_compressed(
        npz_path,
        time=result.time,
        F_c=result.f_c,
        vib_x=result.vib_x,
        vib_y=result.vib_y,
        vib_z=result.vib_z,
        n_rpm=np.float64(params.get("n_rpm", 0)),
        v_f=np.float64(params.get("v_f", 0)),
        a_p=np.float64(params.get("a_p", 0)),
        fs=np.float64(meta.get("fs", 10000.0)),
    )

    json_path = output_dir / f"{result.file_name}_metadata.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def plot_align_result(result: AlignResult, plots_dir: Path) -> None:
    if result.status == "failed" or len(result.time) == 0:
        return

    plots_dir.mkdir(parents=True, exist_ok=True)
    meta = result.metadata
    t = result.time

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(t, result.f_c, color="C0", linewidth=0.8)
    axes[0].set_ylabel("F_c (N)")
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title(
        f"{result.file_name} | {meta.get('vib_source')} | "
        f"len={meta.get('aligned_length')} | unified t=0 @ fc cut "
        f"({meta.get('detection', {}).get('vib_method', '')})"
    )

    axes[1].plot(t, result.vib_x, label="x", linewidth=0.6, alpha=0.9)
    axes[1].plot(t, result.vib_y, label="y", linewidth=0.6, alpha=0.9)
    axes[1].plot(t, result.vib_z, label="z", linewidth=0.6, alpha=0.9)
    axes[1].set_ylabel("Vibration")
    axes[1].set_xlabel("Time (s)")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(True, alpha=0.3)

    if meta.get("vib_source") == "substituted":
        fig.text(
            0.01, 0.01,
            f"vib used: {meta.get('vib_file_used')} ({meta.get('vib_selection_reason')})",
            fontsize=8,
        )

    fig.tight_layout()
    out_path = plots_dir / f"{result.file_name}_align.png"
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def maybe_write_train_norm_stats(output_dir: Path) -> None:
    """若已有实验组划分，则基于 train 文件写入 normalization_stats_train.json。"""
    if not _SPLIT_JSON.exists():
        print(f"- 归一化统计: 跳过（尚无 {_SPLIT_JSON.name}）")
        return
    try:
        from data_utils import compute_aligned_norm_stats, load_split_json, save_norm_stats_json

        split = load_split_json(_SPLIT_JSON)
        train_files = [f for f in split["train"] if (output_dir / f"{f}.npz").exists()]
        if not train_files:
            print("- 归一化统计: 跳过（train 列表无已对齐文件）")
            return
        stats = compute_aligned_norm_stats(train_files, output_dir)
        save_norm_stats_json(stats, _NORM_STATS_JSON)
        print(f"- 归一化统计（仅 train）: {_NORM_STATS_JSON}")
    except Exception as exc:
        print(f"- 归一化统计: 失败 ({exc})")


def run_alignment(cfg: AlignConfig, file_names: Optional[List[str]] = None) -> Dict:
    params_df = load_cutting_parameters(cfg.params_csv)
    if file_names:
        params_df = params_df[params_df["file_name"].isin(file_names)].reset_index(drop=True)
        missing = set(file_names) - set(params_df["file_name"])
        if missing:
            raise ValueError(f"cutting_parameters.csv 中未找到: {sorted(missing)}")

    vib_pool = build_vib_candidate_pool(params_df, cfg.vib_dir)
    plots_dir = cfg.output_dir / "plots"

    results: List[AlignResult] = []
    for i, row in params_df.iterrows():
        file_name = str(row["file_name"])
        print(f"[{i + 1}/{len(params_df)}] 对齐 {file_name} ... ", end="", flush=True)
        result = align_one_sample(file_name, row, cfg, vib_pool)
        results.append(result)

        if result.status == "failed":
            print(f"FAILED: {result.error}")
            continue

        save_align_result(result, cfg.output_dir)
        if cfg.generate_plots:
            plot_align_result(result, plots_dir)
        print(result.status)

    summary = build_summary(results, cfg)
    summary_path = cfg.output_dir / "align_summary.json"
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n对齐完成")
    print(f"- 输出目录: {cfg.output_dir}")
    print(f"- 成功(ok): {summary['counts']['ok']}")
    print(f"- 警告(warning): {summary['counts']['warning_too_short']}")
    print(f"- 失败(failed): {summary['counts']['failed']}")
    print(f"- 替代振动: {summary['counts']['substituted']}")
    print(f"- 汇总: {summary_path}")
    maybe_write_train_norm_stats(cfg.output_dir)

    return summary


def build_summary(results: List[AlignResult], cfg: AlignConfig) -> Dict:
    ok = warning = failed = substituted = native = 0
    entries = []
    durations = []

    for r in results:
        if r.status == "failed":
            failed += 1
            entries.append({"file_name": r.file_name, "status": "failed", "error": r.error})
            continue

        meta = r.metadata
        if r.status == "ok":
            ok += 1
        else:
            warning += 1

        if meta.get("vib_source") == "substituted":
            substituted += 1
        else:
            native += 1

        dur = float(meta.get("aligned_duration_s", 0.0))
        durations.append(dur)
        entries.append(
            {
                "file_name": r.file_name,
                "status": r.status,
                "vib_source": meta.get("vib_source"),
                "vib_file_used": meta.get("vib_file_used"),
                "aligned_duration_s": dur,
                "delta_orig": meta.get("delta_orig"),
                "vf_sanity": meta.get("vf_sanity"),
            }
        )

    return {
        "aligned_at": datetime.now().isoformat(),
        "config": {
            **{k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
        },
        "counts": {
            "total": len(results),
            "ok": ok,
            "warning_too_short": warning,
            "failed": failed,
            "native": native,
            "substituted": substituted,
        },
        "duration_stats": {
            "min_s": float(min(durations)) if durations else None,
            "max_s": float(max(durations)) if durations else None,
            "mean_s": float(np.mean(durations)) if durations else None,
        },
        "samples": entries,
    }


# ---------------------------------------------------------------------------
# 质量检查图（原 plot_aligned_quality.py）
# ---------------------------------------------------------------------------


def parse_vf_from_name(file_name: str) -> Optional[int]:
    m = re.match(r"^\d+-\d+-(\d+)-\d+_\d+$", file_name)
    return int(m.group(1)) if m else None


def load_aligned_csv(aligned_dir: Path, file_name: str) -> Dict[str, np.ndarray]:
    path = aligned_dir / f"{file_name}_aligned.csv"
    if not path.exists():
        raise FileNotFoundError(f"缺少对齐文件: {path}")
    df = pd.read_csv(path)
    t = pd.to_numeric(df["t_rel_s"], errors="coerce").to_numpy(dtype=np.float64)
    return {
        "time": t,
        "F_c": pd.to_numeric(df["force_ch1_N"], errors="coerce").to_numpy(dtype=np.float64),
        "F_c2": pd.to_numeric(df["force_ch2_N"], errors="coerce").to_numpy(dtype=np.float64),
        "F_c3": pd.to_numeric(df["force_ch3_N"], errors="coerce").to_numpy(dtype=np.float64),
        "vib_x": pd.to_numeric(df["vibration_x"], errors="coerce").to_numpy(dtype=np.float64),
        "vib_y": pd.to_numeric(df["vibration_y"], errors="coerce").to_numpy(dtype=np.float64),
        "vib_z": pd.to_numeric(df["vibration_z"], errors="coerce").to_numpy(dtype=np.float64),
    }


def vib_magnitude(vib_x: np.ndarray, vib_y: np.ndarray, vib_z: np.ndarray) -> np.ndarray:
    return np.sqrt(vib_x ** 2 + vib_y ** 2 + vib_z ** 2)


def minmax01(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    lo, hi = np.nanmin(x), np.nanmax(x)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def downsample_for_plot(
    time_s: np.ndarray, *arrays: np.ndarray, max_points: int = _PLOT_MAX_POINTS
) -> Tuple[np.ndarray, List[np.ndarray]]:
    n = len(time_s)
    if n <= max_points:
        return time_s, list(arrays)
    step = int(np.ceil(n / max_points))
    sl = slice(None, None, step)
    return time_s[sl], [a[sl] for a in arrays]


def default_zoom_end(file_name: str, user_zoom_end: Optional[float]) -> float:
    if user_zoom_end is not None:
        return user_zoom_end
    vf = parse_vf_from_name(file_name)
    if vf == 1:
        return _ZOOM_VF1_END_S
    if vf == 2:
        return _ZOOM_VF2_END_S
    return 1.0


def load_aligned_raw(aligned_dir: Path, file_name: str) -> Dict[str, np.ndarray]:
    """双采样率对齐结果：力保持 10 kHz，振动保持 20 kHz，未滤波、未归一化。"""
    path = aligned_dir / f"{file_name}_aligned.npz"
    if not path.exists():
        raise FileNotFoundError(f"缺少原始对齐文件: {path}")
    with np.load(path) as z:
        return {
            "t_fc": np.asarray(z["t_fc"], dtype=np.float64),
            "ft": np.asarray(z["F_c"], dtype=np.float64),
            "fc": np.asarray(z["F_c3"], dtype=np.float64),
            "t_vib": np.asarray(z["t_vib"], dtype=np.float64),
            "vc": np.asarray(z["vib_x"], dtype=np.float64),
            "vt": np.asarray(z["vib_z"], dtype=np.float64),
        }


def _plot_envelope(t: np.ndarray, y: np.ndarray, max_points: int = 8000) -> Tuple[np.ndarray, np.ndarray]:
    """只为画图保留每段的最大和最小，不改保存的数据。"""
    n = len(t)
    if n <= max_points:
        return t, y
    bins = max(1, max_points // 2)
    edges = np.linspace(0, n, bins + 1, dtype=int)
    tt: List[float] = []
    yy: List[float] = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        seg_y = y[a:b]
        i_lo = int(np.argmin(seg_y))
        i_hi = int(np.argmax(seg_y))
        if i_lo > i_hi:
            i_lo, i_hi = i_hi, i_lo
        tt.extend((float(t[a + i_lo]), float(t[a + i_hi])))
        yy.extend((float(seg_y[i_lo]), float(seg_y[i_hi])))
    return np.asarray(tt), np.asarray(yy)


def plot_one_file(
    file_name: str,
    aligned_dir: Path,
    output_dir: Path,
    zoom_start: float = 0.0,
    zoom_end: Optional[float] = None,
    show_all_force_channels: bool = False,
) -> Path:
    """四行全段：Fc、Vc、Ft、Vt 分开画，时间零点是切削起点。"""
    _ = (zoom_start, zoom_end, show_all_force_channels)
    data = load_aligned_raw(aligned_dir, file_name)
    t_fc = data["t_fc"]
    t_vib = data["t_vib"]
    t_end = float(t_fc[-1]) if len(t_fc) else 0.0

    def _one(ax, t, y, ylabel: str, title: str, color: str) -> None:
        tt, yy = _plot_envelope(t, y)
        ax.plot(tt, yy, color=color, linewidth=0.7)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(True, alpha=0.3)
        ax.axvline(0.0, color="red", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.axvline(t_end, color="orange", linestyle="--", linewidth=0.8, alpha=0.7)

    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
    _one(axes[0], t_fc, data["fc"], "Fc (N)", "Fc  力第3列", "#1f77b4")
    _one(axes[1], t_vib, data["vc"], "Vc", "Vc  振动第1列", "#d62728")
    _one(axes[2], t_fc, data["ft"], "Ft (N)", "Ft  力第1列", "#1f77b4")
    _one(axes[3], t_vib, data["vt"], "Vt", "Vt  振动第3列", "#d62728")
    axes[3].set_xlabel("对齐后时间 (s)，0 为开始切削")

    vf = parse_vf_from_name(file_name)
    fig.suptitle(
        f"{file_name} | vf={vf if vf is not None else '?'} | "
        f"全段 {float(t_fc[0]) if len(t_fc) else 0:.2f} s 到 {t_end:.2f} s | 0 为开始切削 | Fc / Vc / Ft / Vt",
        fontsize=11,
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{file_name}_align_check.png"
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_overview_grid(
    file_names: List[str],
    aligned_dir: Path,
    output_dir: Path,
    zoom_start: float = 0.0,
    zoom_end: Optional[float] = None,
    mode: str = "start",
) -> Path:
    n = len(file_names)
    ncols = 4
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 2.8 * nrows), sharex=False)
    axes_flat = np.atleast_1d(axes).ravel()

    for i, file_name in enumerate(file_names):
        ax = axes_flat[i]
        try:
            data = load_aligned_csv(aligned_dir, file_name)
            t = data["time"]
            fx = data["F_c"]
            vx = np.abs(data["vib_x"])
            duration = float(t[-1] - t[0]) if len(t) > 1 else 0.0
            if mode == "end":
                end_win = min(5.0, max(2.0, 0.08 * duration)) if duration > 0 else 2.0
                t0 = max(0.0, duration - end_win)
                t1 = duration
            else:
                t0 = zoom_start
                t1 = default_zoom_end(file_name, zoom_end)
            mask = (t >= t0) & (t <= t1)
            if not np.any(mask):
                mask = slice(None)
            t_z = t[mask]
            ax.plot(t_z, minmax01(fx[mask]), color="#1f77b4", linewidth=0.8, label="Fx")
            ax.plot(t_z, minmax01(vx[mask]), color="#d62728", linewidth=0.7, alpha=0.85, label="|vib_x|")
            if mode == "start":
                ax.axvline(0.0, color="gray", linestyle="--", linewidth=0.6)
            else:
                ax.axvline(duration, color="orange", linestyle="--", linewidth=0.6)
            ax.set_title(file_name, fontsize=8)
            ax.grid(True, alpha=0.25)
            if i == 0:
                ax.legend(fontsize=6, loc="upper right")
        except Exception as exc:
            ax.set_title(f"{file_name}\n(ERR)", fontsize=7)
            ax.text(0.5, 0.5, str(exc)[:40], ha="center", va="center", fontsize=6, transform=ax.transAxes)

    for j in range(len(file_names), len(axes_flat)):
        axes_flat[j].axis("off")

    title = "Start overview (Fx vs |vib_x|)" if mode == "start" else "End overview (Fx vs |vib_x|)"
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    output_dir.mkdir(parents=True, exist_ok=True)
    out_name = "overview_start_overlay.png" if mode == "start" else "overview_end_overlay.png"
    out_path = output_dir / out_name
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_quality_check(
    aligned_dir: Path,
    plots_dir: Path,
    file_names: Optional[List[str]] = None,
    zoom_start: float = 0.0,
    zoom_end: Optional[float] = None,
    all_channels: bool = False,
    no_overview: bool = False,
) -> int:
    names = file_names if file_names else discover_aligned_file_names(aligned_dir)
    if not names:
        print(f"未在 {aligned_dir} 找到 *_aligned.csv")
        return 0

    print(f"对齐质量检查: {len(names)} 个文件 → {plots_dir}")
    ok = 0
    for name in names:
        try:
            out = plot_one_file(
                name,
                aligned_dir,
                plots_dir,
                zoom_start=zoom_start,
                zoom_end=zoom_end,
                show_all_force_channels=all_channels,
            )
            print(f"  OK  {out.name}")
            ok += 1
        except Exception as exc:
            print(f"  FAIL {name}: {exc}")

    if not no_overview and len(names) > 1:
        ov_s = plot_overview_grid(
            names, aligned_dir, plots_dir, zoom_start=zoom_start, zoom_end=zoom_end, mode="start"
        )
        ov_e = plot_overview_grid(
            names, aligned_dir, plots_dir, zoom_start=zoom_start, zoom_end=zoom_end, mode="end"
        )
        print(f"  overview → {ov_s.name}, {ov_e.name}")

    print(f"完成: {ok}/{len(names)} 张检查图")
    return ok


# ---------------------------------------------------------------------------
# vf=1 CSV 重对齐 + vf=2 审计（原 realign_vf1.py）
# ---------------------------------------------------------------------------


def read_dynoware_csv_3ch(
    filepath: Path, skip_rows: int = 18
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict]:
    """
    读取 DynoWare 力 CSV。
    兼容 3 通道（Time,Chan1,Chan2,Chan3）与 2 通道（Time,Chan1,Chan3，缺 Chan2 填 0）。
    """
    meta: Dict = {}
    channel_header: Optional[str] = None
    with open(filepath, "r", encoding="utf-8") as f:
        for i in range(skip_rows + 2):
            line = f.readline()
            if not line:
                break
            s = line.strip()
            if "Sampling rate" in s:
                parts = s.split(",")
                if len(parts) >= 2:
                    try:
                        meta["sampling_rate"] = float(parts[1])
                    except ValueError:
                        pass
            elif "Measuring time" in s:
                parts = s.split(",")
                if len(parts) >= 2:
                    try:
                        meta["measuring_time"] = float(parts[1])
                    except ValueError:
                        pass
            if i == skip_rows:
                channel_header = s

    n_cols = len(channel_header.split(",")) if channel_header else 4
    # 数据从 skip_rows+2 开始（跳过通道名行 + 单位行）
    if n_cols <= 3:
        # Time, Chan1, Chan3
        df = pd.read_csv(
            filepath,
            skiprows=skip_rows + 2,
            header=None,
            usecols=[0, 1, 2],
            names=["Time", "Ch1", "Ch3"],
        )
        for c in ("Time", "Ch1", "Ch3"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df[np.isfinite(df["Time"]) & np.isfinite(df["Ch1"])].reset_index(drop=True)
        meta["channels"] = "1+3"
        zeros = np.zeros(len(df), dtype=np.float64)
        return (
            df["Time"].to_numpy(dtype=np.float64),
            df["Ch1"].to_numpy(dtype=np.float64),
            zeros,
            df["Ch3"].to_numpy(dtype=np.float64),
            meta,
        )

    df = pd.read_csv(
        filepath,
        skiprows=skip_rows + 2,
        header=None,
        usecols=[0, 1, 2, 3],
        names=["Time", "Ch1", "Ch2", "Ch3"],
    )
    for c in ("Time", "Ch1", "Ch2", "Ch3"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[np.isfinite(df["Time"]) & np.isfinite(df["Ch1"])].reset_index(drop=True)
    meta["channels"] = "1+2+3"
    return (
        df["Time"].to_numpy(dtype=np.float64),
        df["Ch1"].to_numpy(dtype=np.float64),
        df["Ch2"].to_numpy(dtype=np.float64),
        df["Ch3"].to_numpy(dtype=np.float64),
        meta,
    )


def build_stem_vib_pool(file_names: List[str], vib_dir: Path) -> Dict[str, List[VibCandidate]]:
    groups = group_files_by_experiment(file_names)
    pool: Dict[str, List[VibCandidate]] = {}
    for stem, names in groups.items():
        cands: List[VibCandidate] = []
        seen: set = set()
        for name in names:
            vib_stem = stem_to_vib_stem(name)
            if vib_stem in seen:
                continue
            seen.add(vib_stem)
            vib_path = vib_dir / f"{vib_stem}.csv"
            if not vib_path.exists():
                continue
            # 大文件用体积估时长，避免池化阶段整表读入
            size = vib_path.stat().st_size
            if size > 5_000_000:
                duration = size / (20000 * 50)  # 粗估
                n_samples = int(duration * 20000)
            else:
                t, _, _, _, _ = read_vibration_csv(vib_path)
                duration = float(t[-1] - t[0]) if len(t) > 1 else 0.0
                n_samples = len(t)
                del t
            cands.append(
                VibCandidate(stem=vib_stem, file_path=vib_path, duration_s=duration, n_samples=n_samples)
            )
        cands.sort(key=lambda c: (c.duration_s, c.n_samples), reverse=True)
        pool[stem] = cands
    return pool


def select_vibration_stem_a(
    file_name: str,
    native_vib_path: Path,
    pool: Dict[str, List[VibCandidate]],
    min_dur: float = _MIN_VIB_DUR_S,
) -> Tuple[Path, str, str, str]:
    stem = experiment_stem(file_name)
    candidates = pool.get(stem, [])
    if not candidates:
        if native_vib_path.exists():
            return native_vib_path, "native", stem_to_vib_stem(file_name), "only_available"
        raise FileNotFoundError(f"experiment_stem={stem} 无可用振动文件")

    best = candidates[0]
    native_stem = stem_to_vib_stem(file_name)
    native_cand = next((c for c in candidates if c.stem == native_stem), None)

    if native_cand is None:
        return best.file_path, "substituted", best.stem, "native_missing_use_stem_longest"
    # 仅当本试次振动明显过短、且同组有更长文件时才替代（避免无故换试次）
    if native_cand.duration_s < min_dur and best.duration_s > native_cand.duration_s + 1.0:
        return best.file_path, "substituted", best.stem, "native_too_short_use_stem_longest"
    return native_cand.file_path, "native", native_cand.stem, "native_ok"


def refine_fc_cut_idx(
    f_c: np.ndarray,
    cut_idx: int,
    mag: np.ndarray,
    t_vib: np.ndarray,
    t_vib_anchor: float,
    fs: float,
    search_s: float = _FC_REFINE_SEARCH_S,
) -> Tuple[int, float]:
    search = int(round(search_s * fs))
    step = max(1, int(round(0.02 * fs)))
    compare_len = min(len(f_c) - cut_idx, int(round(1.0 * fs)))
    compare_len = max(compare_len, int(round(0.5 * fs)))
    w = max(10, int(round(0.05 * fs)))

    best_idx = cut_idx
    best_corr = -2.0
    lo = max(0, cut_idx - search)
    hi = min(len(f_c) - compare_len, cut_idx + search)

    for idx in range(lo, hi + 1, step):
        fseg = f_c[idx : idx + compare_len]
        t_rel = np.arange(compare_len, dtype=np.float64) / fs
        t_q = t_vib_anchor + t_rel
        if t_q[-1] > t_vib[-1] or t_q[0] < t_vib[0]:
            continue
        vseg = np.interp(t_q, t_vib, mag)
        corr = float(np.mean(_normalized_envelope(fseg, w) * _normalized_envelope(vseg, w)))
        if corr > best_corr:
            best_corr = corr
            best_idx = idx
    return best_idx, best_corr


def locate_old_aligned_in_raw(
    f_c_raw: np.ndarray,
    time_raw: np.ndarray,
    aligned_csv: Path,
) -> Optional[float]:
    if not aligned_csv.exists():
        return None
    try:
        old = pd.read_csv(aligned_csv)["force_ch1_N"].to_numpy(dtype=np.float64)
    except Exception:
        return None
    if len(old) < 30:
        return None
    needle = old[:30]
    best_i, best_e = 0, 1e18
    for i in range(0, len(f_c_raw) - 30, 20):
        e = float(np.mean(np.abs(f_c_raw[i : i + 30] - needle)))
        if e < best_e:
            best_e = e
            best_i = i
    return float(time_raw[best_i]) if best_e < 0.5 else None


def save_aligned_csv(
    out_path: Path,
    t_out: np.ndarray,
    ch1: np.ndarray,
    ch2: np.ndarray,
    ch3: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
) -> None:
    n = len(t_out)
    pd.DataFrame(
        {
            "sample_idx": np.arange(n, dtype=np.int64),
            "t_rel_s": t_out,
            "force_ch1_N": ch1,
            "force_ch2_N": ch2,
            "force_ch3_N": ch3,
            "vibration_x": vx,
            "vibration_y": vy,
            "vibration_z": vz,
        }
    ).to_csv(out_path, index=False)


def save_aligned_dual_rate(
    out_npz: Path,
    *,
    t_fc: np.ndarray,
    ch1: np.ndarray,
    ch2: np.ndarray,
    ch3: np.ndarray,
    t_vib: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    fs_fc: float,
    fs_vib: float,
    meta: Dict,
) -> None:
    """保存双采样率对齐结果：力 10 kHz，振动 20 kHz（约 1:2）。"""
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        t_fc=t_fc.astype(np.float64),
        F_c=ch1.astype(np.float64),
        F_c2=ch2.astype(np.float64),
        F_c3=ch3.astype(np.float64),
        t_vib=t_vib.astype(np.float64),
        vib_x=vx.astype(np.float64),
        vib_y=vy.astype(np.float64),
        vib_z=vz.astype(np.float64),
        fs_fc=np.float64(fs_fc),
        fs_vib=np.float64(fs_vib),
    )
    meta_path = out_npz.with_name(out_npz.stem + "_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def align_vf1_one(
    file_name: str,
    row: pd.Series,
    cfg: AlignConfig,
    vib_pool: Dict[str, List[VibCandidate]],
    aligned_dir: Path,
    cut_dir: Path,
    vib_dir: Path,
) -> Dict:
    cut_path = cut_dir / f"{file_name}.csv"
    out_npz = aligned_dir / f"{file_name}_aligned.npz"
    out_csv = aligned_dir / f"{file_name}_aligned.csv"
    native_vib = vib_dir / f"{stem_to_vib_stem(file_name)}.csv"

    result: Dict = {
        "file_name": file_name,
        "status": "pending",
        "old_raw_fc_start_s": None,
        "new_raw_fc_start_s": None,
        "new_raw_fc_end_s": None,
    }

    if not cut_path.exists():
        result["status"] = "failed"
        result["error"] = f"切削力不存在: {cut_path}"
        return result

    try:
        time_raw, ch1, ch2, ch3, cut_meta = read_dynoware_csv_3ch(
            cut_path, skip_rows=cfg.dynoware_skip_rows
        )
        if len(ch1) == 0:
            raise ValueError("切削力为空")

        result["old_raw_fc_start_s"] = locate_old_aligned_in_raw(ch1, time_raw, out_csv)

        fs_cut = float(cut_meta.get("sampling_rate", 10000.0))
        cut_idx, t_cut0, fc_method = detect_leave_idle(ch1, time_raw, fs_cut)
        t_cut0 = float(time_raw[cut_idx])

        vib_path, vib_source, _, vib_reason = select_vibration_stem_a(
            file_name,
            native_vib,
            vib_pool,
            min_dur=(50.0 if abs(float(row["v_f_mm_per_min"]) - 1.0) < 1e-9 else 5.0),
        )
        t_vib, vx, vy, vz, fs_vib = read_vibration_csv(vib_path)
        # 波动明显变大的那一下对齐到同一个 0 秒，截取从这一下开始。
        mag = np.sqrt(vx * vx + vy * vy + vz * vz)
        _, t_vib_anchor, vib_method = detect_leave_idle(mag, t_vib, fs_vib)

        _, t_end_force, end_method = detect_after_quiet(
            ch1, time_raw, fs_cut, t_cut0 + 5.0
        )
        _, t_end_vib, vend_method = detect_after_quiet(
            mag, t_vib, fs_vib, t_vib_anchor + 5.0
        )
        end_method = f"{end_method}+{vend_method}"

        t0_force = t_cut0
        t0_vib = t_vib_anchor
        pre = 0.0

        t_end_vib_on_force = t0_force + (t_end_vib - t0_vib)
        t_end_force_abs = min(
            max(t_end_force, t_end_vib_on_force),
            float(time_raw[-1]),
            t0_force + (float(t_vib[-1]) - t0_vib),
        )
        if t_end_force_abs <= t_cut0 + 1.0:
            raise ValueError(
                f"终点不晚于起点: start={t_cut0:.3f}s end={t_end_force_abs:.3f}s"
            )
        t_vib_end = t0_vib + (t_end_force_abs - t0_force)
        truncated_by_vib = bool(t_end_vib_on_force > float(time_raw[-1]) + 1e-6) or bool(
            t0_force + (float(t_vib[-1]) - t0_vib) + 1e-6 < max(t_end_force, t_end_vib_on_force)
        )

        fc_mask = (time_raw >= t0_force) & (time_raw <= t_end_force_abs + 1.0 / fs_cut)
        vib_mask = (t_vib >= t0_vib) & (t_vib <= t_vib_end + 1.0 / max(fs_vib, 1.0))
        if int(np.count_nonzero(fc_mask)) < int(fs_cut) or not np.any(vib_mask):
            raise ValueError("对齐后有效时长过短")

        ch1_o = ch1[fc_mask]
        ch2_o = ch2[fc_mask]
        ch3_o = ch3[fc_mask]
        t_fc = time_raw[fc_mask] - t_cut0
        t_vib_o = t_vib[vib_mask] - t_vib_anchor
        vx_o = vx[vib_mask]
        vy_o = vy[vib_mask]
        vz_o = vz[vib_mask]

        dur_fc = float(t_fc[-1]) if len(t_fc) else 0.0
        dur_vib = float(t_vib_o[-1]) if len(t_vib_o) else 0.0
        dur = min(dur_fc, dur_vib)
        if dur < 1.0:
            raise ValueError(f"对齐后有效时长过短: {dur:.3f}s")
        fc_keep = t_fc <= dur + 1e-9
        vib_keep = t_vib_o <= dur + 1e-9
        t_fc, ch1_o, ch2_o, ch3_o = t_fc[fc_keep], ch1_o[fc_keep], ch2_o[fc_keep], ch3_o[fc_keep]
        t_vib_o, vx_o, vy_o, vz_o = (
            t_vib_o[vib_keep],
            vx_o[vib_keep],
            vy_o[vib_keep],
            vz_o[vib_keep],
        )
        force_true_end = float(t_end_force)
        t_peak = float(t_end_force)
        duration_force = float(t_end_force - t_cut0)
        refine_corr = 0.0
        refine_note = "obvious_onset"
        _ = pre

        ratio = (len(t_vib_o) / max(len(t_fc), 1))

        def _corr2s(force: np.ndarray, vib: np.ndarray) -> float:
            m2 = (t_fc >= 0.0) & (t_fc <= 2.0)
            if int(m2.sum()) <= 10 or len(vib) <= 10:
                return float("nan")
            vib_on_fc = np.interp(t_fc[m2], t_vib_o, np.abs(vib))
            if float(np.std(force[m2])) < 1e-12 or float(np.std(vib_on_fc)) < 1e-12:
                return float("nan")
            return float(np.corrcoef(force[m2], vib_on_fc)[0, 1])

        corr_c = _corr2s(ch3_o, vx_o)
        corr_t = _corr2s(ch1_o, vz_o)
        corr2s = float(np.nanmean([corr_c, corr_t]))

        meta = {
            "file_name": file_name,
            "t_fc_cut_orig": t_cut0,
            "pre_cut_s": float(-t_fc[0]) if len(t_fc) else 0.0,
            "t_fc_end_orig": float(t_cut0 + dur),
            "t_fc_true_end_orig": float(force_true_end),
            "t_fc_peak_orig": t_peak,
            "t_vib_anchor_orig": float(t_vib_anchor),
            "fc_refine_corr": float(refine_corr),
            "fc_refine_note": refine_note,
            "fc_method": fc_method,
            "fc_end_method": end_method,
            "vib_method": vib_method,
            "vib_align_channel": "c:Fc-Vc + t:Ft-Vt",
            "force_ch1": "Fx",
            "force_ch3": "Fz",
            "vib_xcorr_score": 0.0,
            "vib_source": vib_source,
            "vib_file_used": vib_path.name,
            "vib_selection_reason": vib_reason,
            "aligned_duration_s": float(t_fc[-1] - t_fc[0]) if len(t_fc) else 0.0,
            "force_duration_s": float(duration_force),
            "truncated_by_vib": truncated_by_vib,
            "n_fc": int(len(t_fc)),
            "n_vib": int(len(t_vib_o)),
            "fs_fc": float(fs_cut),
            "fs_vib": float(fs_vib),
            "samples_per_force": float(ratio),
            "fc_at_t0": float(ch1_o[int(np.argmin(np.abs(t_fc)))]),
            "corr_c_first_2s": corr_c,
            "corr_t_first_2s": corr_t,
            "corr_fc_vib_first_2s": corr2s,
            "low_corr_warning": bool(np.isfinite(corr2s) and corr2s < 0.15),
            "format": "dual_rate_npz",
        }

        save_aligned_dual_rate(
            out_npz,
            t_fc=t_fc,
            ch1=ch1_o,
            ch2=ch2_o,
            ch3=ch3_o,
            t_vib=t_vib_o,
            vx=vx_o,
            vy=vy_o,
            vz=vz_o,
            fs_fc=fs_cut,
            fs_vib=fs_vib,
            meta=meta,
        )
        # 兼容旧检查流程：写一份 10 kHz CSV（振动抽稀到力轴，仅供快速预览）
        vx_d = np.interp(t_fc, t_vib_o, vx_o)
        vy_d = np.interp(t_fc, t_vib_o, vy_o)
        vz_d = np.interp(t_fc, t_vib_o, vz_o)
        save_aligned_csv(out_csv, t_fc, ch1_o, ch2_o, ch3_o, vx_d, vy_d, vz_d)

        result.update(meta)
        result["new_raw_fc_start_s"] = float(t_cut0 + t_fc[0])
        result["new_raw_fc_end_s"] = float(t_cut0 + dur)
        result["force_true_end_s"] = float(force_true_end)
        result["status"] = "ok"
        result["output_npz"] = str(out_npz)
        result["output_csv"] = str(out_csv)
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = str(exc)
        result["kept_old_csv"] = out_csv.exists()

    return result


def _params_row_for(file_name: str, params_map: Dict[str, pd.Series]) -> pd.Series:
    if file_name in params_map:
        return params_map[file_name]
    p = parse_params_from_file_name(file_name)
    return pd.Series(
        {
            "file_name": file_name,
            "n_rpm": p["n"],
            "v_f_mm_per_min": p["v_f"],
            "a_p_um": p["alpha_p"],
        }
    )


def discover_cutting_file_names(cut_dir: Path) -> List[str]:
    return sorted(p.stem for p in Path(cut_dir).glob("*.csv"))


def run_realign(
    aligned_dir: Path,
    cut_dir: Path,
    vib_dir: Path,
    params_csv: Path,
    file_filter: Optional[str] = None,
    vf_filter: Optional[int] = None,
) -> List[Dict]:
    """按接触→离刀规则重对齐；默认处理 Data_cutting 下全部试次。"""
    params_map: Dict[str, pd.Series] = {}
    if Path(params_csv).exists():
        params_df = pd.read_csv(params_csv).drop_duplicates(subset=["file_name"], keep="first")
        params_map = {str(r["file_name"]): r for _, r in params_df.iterrows()}

    names = discover_cutting_file_names(cut_dir)
    if vf_filter is not None:
        names = [n for n in names if parse_vf_from_name(n) == vf_filter]
    if file_filter:
        names = [n for n in names if n == file_filter]
        if not names:
            # 允许参数表中有、但切削目录暂缺时仍尝试（会失败并报错）
            names = [file_filter]

    cfg = AlignConfig(
        cut_dir=cut_dir,
        vib_dir=vib_dir,
        params_csv=params_csv,
        output_dir=aligned_dir,
        always_substitute_vf1=False,
    )

    pending: List[str] = []
    results: List[Dict] = []
    for name in names:
        try:
            vib_stem = stem_to_vib_stem(name)
        except ValueError as exc:
            results.append({"file_name": name, "status": "skipped", "error": str(exc)})
            print(f"  SKIP {name}: {exc}")
            continue
        native = Path(vib_dir) / f"{vib_stem}.csv"
        if not native.exists():
            msg = f"无对应振动: {native.name}"
            results.append({"file_name": name, "status": "skipped", "error": msg})
            print(f"  SKIP {name}: {msg}")
            continue
        pending.append(name)

    vib_pool = build_stem_vib_pool(pending, vib_dir)

    label = f"vf={vf_filter}" if vf_filter is not None else "全量"
    print(f"{label} 重对齐: {len(pending)} 个文件, 跳过 {len(results)}")
    for name in pending:
        try:
            row = _params_row_for(name, params_map)
        except ValueError as exc:
            results.append({"file_name": name, "status": "skipped", "error": str(exc)})
            print(f"  SKIP {name}: {exc}")
            continue
        res = align_vf1_one(name, row, cfg, vib_pool, aligned_dir, cut_dir, vib_dir)
        results.append(res)
        if res["status"] == "ok":
            flag = " [vib短]" if res.get("truncated_by_vib") else ""
            print(
                f"  OK   {name}: start={res.get('new_raw_fc_start_s'):.2f}s "
                f"end={res.get('new_raw_fc_end_s'):.2f}s "
                f"true_end={res.get('force_true_end_s'):.2f}s "
                f"dur={res.get('aligned_duration_s', 0):.1f}s "
                f"ratio={res.get('samples_per_force', 0):.2f}{flag}"
            )
        else:
            print(f"  FAIL {name}: {res.get('error')}")

    summary = {
        "realigned_at": datetime.now().isoformat(),
        "method": "contact_to_exit_fc_master_dual_rate",
        "vf_filter": vf_filter,
        "files": results,
        "ok": sum(1 for r in results if r["status"] == "ok"),
        "failed": sum(1 for r in results if r["status"] == "failed"),
        "skipped": sum(1 for r in results if r["status"] == "skipped"),
    }
    aligned_dir.mkdir(parents=True, exist_ok=True)
    _SUMMARY_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    # 兼容旧文件名
    legacy = aligned_dir / "realign_vf1_summary.json"
    if vf_filter == 1 or vf_filter is None:
        legacy.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"汇总: {_SUMMARY_JSON} "
        f"(ok={summary['ok']}, fail={summary['failed']}, skip={summary['skipped']})"
    )
    return results


def run_realign_vf1(
    aligned_dir: Path,
    cut_dir: Path,
    vib_dir: Path,
    params_csv: Path,
    file_filter: Optional[str] = None,
) -> List[Dict]:
    return run_realign(
        aligned_dir, cut_dir, vib_dir, params_csv, file_filter=file_filter, vf_filter=1
    )


def audit_vf2(aligned_dir: Path, cut_dir: Path, vib_dir: Path) -> List[Dict]:
    rows: List[Dict] = []
    for name in discover_aligned_file_names(aligned_dir):
        if int(name.split("-")[2]) != 2:
            continue
        entry: Dict = {"file_name": name}
        try:
            adf = pd.read_csv(aligned_dir / f"{name}_aligned.csv")
            fc = adf["force_ch1_N"].to_numpy(dtype=np.float64)
            t = adf["t_rel_s"].to_numpy(dtype=np.float64)
            vm = np.sqrt(
                adf["vibration_x"].to_numpy(dtype=np.float64) ** 2
                + adf["vibration_y"].to_numpy(dtype=np.float64) ** 2
                + adf["vibration_z"].to_numpy(dtype=np.float64) ** 2
            )
            m = t <= 2.0
            entry["corr_fc_vib_first_2s"] = (
                float(np.corrcoef(fc[m], vm[m])[0, 1]) if m.sum() > 10 else None
            )
            entry["fc_slope_N_per_s"] = float(np.polyfit(t, fc, 1)[0])
            entry["fc_at_t0"] = float(fc[0])
            entry["duration_s"] = float(t[-1] - t[0])

            tr, fr, _, _, cmeta = read_dynoware_csv_3ch(cut_dir / f"{name}.csv")
            needle = fc[:30]
            bi, be = 0, 1e18
            for i in range(0, len(fr) - 30, 20):
                e = float(np.mean(np.abs(fr[i : i + 30] - needle)))
                if e < be:
                    be = e
                    bi = i
            entry["raw_fc_segment_start_s"] = float(tr[bi])
            entry["measuring_time_s"] = cmeta.get("measuring_time")

            vib_native = vib_dir / f"{stem_to_vib_stem(name)}.csv"
            entry["native_vib_exists"] = vib_native.exists()
            if vib_native.exists():
                vdf = pd.read_csv(vib_native)
                entry["vib_t0_match"] = bool(
                    np.allclose(vdf["x"].iloc[0], adf["vibration_x"].iloc[0], atol=1e-4)
                )
            else:
                entry["vib_t0_match"] = None

            corr = entry["corr_fc_vib_first_2s"]
            if corr is not None and corr >= 0.45:
                entry["verdict"] = "ok"
            elif corr is not None and corr >= 0.3:
                entry["verdict"] = "acceptable"
            else:
                entry["verdict"] = "review_suggested"
            if entry["raw_fc_segment_start_s"] < 1.0:
                entry["note"] = "force_segment_near_file_start"
        except Exception as exc:
            entry["verdict"] = "error"
            entry["error"] = str(exc)
        rows.append(entry)
    return rows


def plot_vf2_audit_overview(rows: List[Dict], aligned_dir: Path, out_dir: Path) -> Path:
    names = [r["file_name"] for r in rows if r.get("verdict") != "error"]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "vf2_audit_overview.png"
    if not names:
        return path

    ncols = 4
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 2.8 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for i, name in enumerate(names):
        adf = pd.read_csv(aligned_dir / f"{name}_aligned.csv")
        t = adf["t_rel_s"].values
        fc = adf["force_ch1_N"].values
        vm = np.sqrt(adf.vibration_x**2 + adf.vibration_y**2 + adf.vibration_z**2).values
        m = t <= 2.0
        ax = axes_flat[i]
        ax.plot(t[m], minmax01(fc[m]), lw=0.8, label="F_c")
        ax.plot(t[m], minmax01(vm[m]), lw=0.7, alpha=0.85, label="|v|")
        ax.axvline(0, color="gray", ls="--", lw=0.6)
        row = next(r for r in rows if r["file_name"] == name)
        ax.set_title(f"{name}\n{row.get('verdict', '')}", fontsize=8)
        ax.grid(True, alpha=0.25)

    for j in range(len(names), len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("vf=2 alignment audit (first 2s normalized overlay)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def run_audit_vf2(aligned_dir: Path, cut_dir: Path, vib_dir: Path, plots_dir: Path) -> List[Dict]:
    print("vf=2 审计（只读）")
    rows = audit_vf2(aligned_dir, cut_dir, vib_dir)
    doc = {"audited_at": datetime.now().isoformat(), "files": rows}
    _VF2_AUDIT_JSON.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    ov = plot_vf2_audit_overview(rows, aligned_dir, plots_dir)
    for r in rows:
        print(f"  {r['file_name']}: {r.get('verdict')} corr2s={r.get('corr_fc_vib_first_2s')}")
    print(f"  vf2审计: {_VF2_AUDIT_JSON}")
    print(f"  图表: {ov}")
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="切削力与振动对齐 + 质量检查图（唯一入口）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例:\n"
            "  python data_align.py --check\n"
            "  python data_align.py --realign\n"
            "  python data_align.py --realign-vf1\n"
            "  python data_align.py --audit-vf2\n"
            "  python data_align.py --all\n"
        ),
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="只生成对齐检查图（不改 CSV）")
    mode.add_argument("--realign", action="store_true", help="全量重对齐（0-1000/0-800，含 vf=1/2）")
    mode.add_argument("--realign-vf1", action="store_true", help="仅重对齐 vf=1，并生成检查图")
    mode.add_argument("--audit-vf2", action="store_true", help="仅审计 vf=2（不改 CSV）")
    mode.add_argument("--all", action="store_true", help="全量重对齐 + vf2 审计 + 全量检查图")
    mode.add_argument(
        "--legacy-npz",
        action="store_true",
        help="旧版 NPZ 对齐流程（一般不用）",
    )

    p.add_argument("--file", type=str, default=None, help="仅处理单个 file_name")
    p.add_argument("--aligned-dir", type=str, default=str(_DEFAULT_ALIGNED_DIR))
    p.add_argument("--plots-dir", type=str, default=str(_DEFAULT_PLOTS_DIR))
    p.add_argument("--cut-dir", type=str, default=str(_DEFAULT_CUT_DIR))
    p.add_argument("--vib-dir", type=str, default=str(_DEFAULT_VIB_DIR))
    p.add_argument("--params", type=str, default=str(_DEFAULT_PARAMS))
    p.add_argument("--fc-threshold", type=float, default=0.1)
    p.add_argument("--vib-k", type=float, default=3.0)
    p.add_argument("--zoom-start", type=float, default=0.0)
    p.add_argument("--zoom-end", type=float, default=None)
    p.add_argument("--all-channels", action="store_true")
    p.add_argument("--no-overview", action="store_true")
    p.add_argument("--no-plots", action="store_true", help="对齐后不生成检查图")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    aligned_dir = Path(args.aligned_dir)
    plots_dir = Path(args.plots_dir)
    cut_dir = Path(args.cut_dir)
    vib_dir = Path(args.vib_dir)
    params_csv = Path(args.params)

    if args.check:
        names = [args.file] if args.file else None
        run_quality_check(
            aligned_dir,
            plots_dir,
            file_names=names,
            zoom_start=args.zoom_start,
            zoom_end=args.zoom_end,
            all_channels=args.all_channels,
            no_overview=args.no_overview or bool(args.file),
        )
        return

    if args.audit_vf2:
        run_audit_vf2(aligned_dir, cut_dir, vib_dir, plots_dir)
        return

    if args.realign or args.realign_vf1 or args.all:
        vf_filter = 1 if args.realign_vf1 else None
        results = run_realign(
            aligned_dir,
            cut_dir,
            vib_dir,
            params_csv,
            file_filter=args.file,
            vf_filter=vf_filter,
        )
        ok_names = [r["file_name"] for r in results if r.get("status") == "ok"]
        if not args.no_plots and ok_names:
            run_quality_check(
                aligned_dir,
                plots_dir,
                file_names=ok_names if args.file else None,
                zoom_start=args.zoom_start,
                zoom_end=args.zoom_end,
                all_channels=args.all_channels,
                no_overview=args.no_overview or bool(args.file),
            )
        if args.all:
            run_audit_vf2(aligned_dir, cut_dir, vib_dir, plots_dir)
            if not args.no_plots and not args.file:
                run_quality_check(
                    aligned_dir,
                    plots_dir,
                    zoom_start=args.zoom_start,
                    zoom_end=args.zoom_end,
                    all_channels=args.all_channels,
                    no_overview=args.no_overview,
                )
        return

    if args.legacy_npz:
        cfg = AlignConfig(
            cut_dir=cut_dir,
            vib_dir=vib_dir,
            params_csv=params_csv,
            output_dir=aligned_dir,
            fc_threshold_N=args.fc_threshold,
            vib_k=args.vib_k,
            generate_plots=not args.no_plots,
        )
        run_alignment(cfg, file_names=[args.file] if args.file else None)
        return


if __name__ == "__main__":
    main()
