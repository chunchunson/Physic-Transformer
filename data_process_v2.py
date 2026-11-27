#!/usr/bin/env python3
"""滤波函数。双速率主线在 process_dualrate.py 里调用，不再把力降到 1 kHz。"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.signal import butter, savgol_filter, sosfiltfilt


def read_dynoware_csv(filepath: str, skip_rows: int = 18) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """读取 DynoWare CSV，只取 Time 和 Ch1(F_c)。"""
    metadata: Dict = {}

    with open(filepath, "r", encoding="utf-8") as f:
        for _ in range(skip_rows):
            line = f.readline().strip()
            if "Sampling rate" in line:
                parts = line.split(",")
                if len(parts) >= 2:
                    try:
                        metadata["sampling_rate"] = float(parts[1])
                    except ValueError:
                        pass
            elif "Measuring time" in line:
                parts = line.split(",")
                if len(parts) >= 2:
                    try:
                        metadata["measuring_time"] = float(parts[1])
                    except ValueError:
                        pass

    df = pd.read_csv(
        filepath,
        skiprows=skip_rows + 2,  # 元数据 + 列名 + 单位
        header=None,
        usecols=[0, 1],
        names=["Time", "F_c_raw"],
    )

    # 同行对齐解析；filtfilt/savgol 要求无 NaN/Inf，故只保留两行均为有限值的样本。
    df["_t"] = pd.to_numeric(df["Time"], errors="coerce")
    df["_f"] = pd.to_numeric(df["F_c_raw"], errors="coerce")
    df = df[np.isfinite(df["_t"]) & np.isfinite(df["_f"])].reset_index(drop=True)
    if len(df) == 0:
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64), metadata
    t = df["_t"].to_numpy(dtype=np.float64)
    fc = df["_f"].to_numpy(dtype=np.float64)
    return t, fc, metadata


def butterworth_lowpass(data: np.ndarray, fs: float, fc: float, order: int = 4) -> np.ndarray:
    """Butterworth 低通 + sosfiltfilt 零相位滤波（高阶+低截止时比 filtfilt 更稳）。"""
    x = np.asarray(data, dtype=np.float64)
    nyq = fs / 2.0
    wn = fc / nyq
    if wn <= 0 or wn >= 1:
        raise ValueError(f"截止频率 fc={fc} 必须在 (0, {nyq}) 内")
    sos = butter(order, wn, btype="low", output="sos")
    return sosfiltfilt(sos, x)


def fft_analysis(data: np.ndarray, fs: float, top_k: int = 5) -> Dict[str, object]:
    """FFT 分析，返回主频信息（用于元数据记录）。"""
    x = np.asarray(data, dtype=np.float64)
    n = len(x)
    if n <= 1:
        return {"top_frequencies_hz": [], "top_amplitudes": []}

    x_center = x - np.mean(x)
    spectrum = np.fft.rfft(x_center)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    amps = np.abs(spectrum)
    if amps.size > 0:
        amps[0] = 0.0  # 去掉直流分量，便于观察主频

    k = min(max(top_k, 1), amps.size)
    if k == 0:
        return {"top_frequencies_hz": [], "top_amplitudes": []}
    idx = np.argpartition(amps, -k)[-k:]
    idx = idx[np.argsort(amps[idx])[::-1]]
    return {
        "top_frequencies_hz": [float(freqs[i]) for i in idx],
        "top_amplitudes": [float(amps[i]) for i in idx],
    }


def savgol_smooth(data: np.ndarray, window_length: int = 51, polyorder: int = 3) -> np.ndarray:
    """Savitzky-Golay 平滑。"""
    x = np.asarray(data, dtype=np.float64)
    if len(x) < 3:
        return x.copy()
    wl = int(window_length)
    if wl % 2 == 0:
        raise ValueError("savgol_window 必须是奇数")
    if wl <= polyorder:
        raise ValueError("savgol_window 必须大于 savgol_polyorder")
    if wl > len(x):
        wl = len(x) if len(x) % 2 == 1 else len(x) - 1
    if wl <= polyorder:
        return x.copy()
    return savgol_filter(x, window_length=wl, polyorder=polyorder, mode="interp")
