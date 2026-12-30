#!/usr/bin/env python3
"""
process_dualrate.py — 稳态段双速率滤波（仅 c/t 两路，不降采样）

通道对应（与 config.py 一致）：
  c 路：Fc = Fz（力第 3 列，aligned 的 F_c3），Vc = vib_x（振动第 1 列）
  t 路：Ft = Fx（力第 1 列，aligned 的 F_c）， Vt = vib_z（振动第 3 列）

流程：
  1) 读 Dataset/steady/*_steady_meta.json 的稳态时间窗 [t0, t1]
  2) 从 Dataset/aligned/*_aligned.npz 截取同一物理时段（力 10 kHz / 振原生）
  3) 力（Fc, Ft）：Hampel → Butterworth 低通 → SavGol
  4) 振（Vc, Vt）：可选 Hampel → 可选高截止 Butterworth → 可选 SavGol
  5) 写出 Dataset/Processed_dual/{name}_dual.npz + meta + 4 通道对比图
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve

from data_process_v2 import butterworth_lowpass, fft_analysis, savgol_smooth

_BASE = Path(__file__).resolve().parent
_DEFAULT_ALIGNED = _BASE / "Dataset" / "aligned"
_DEFAULT_STEADY = _BASE / "Dataset" / "steady"
_DEFAULT_OUT = _BASE / "Dataset" / "Processed_dual"
_DEFAULT_PLOTS = _DEFAULT_OUT / "plots"


@dataclass
class DualProcessConfig:
    aligned_dir: Path = _DEFAULT_ALIGNED
    steady_dir: Path = _DEFAULT_STEADY
    output_dir: Path = _DEFAULT_OUT
    plots_dir: Path = _DEFAULT_PLOTS

    # 力（10 kHz，Fc / Ft 共用）
    force_hampel_window: int = 31
    force_hampel_k: float = 3.0
    force_butter_fc: float = 100.0
    force_butter_order: int = 4
    force_savgol_window: int = 51
    force_savgol_poly: int = 3

    # 振动（Vc / Vt 共用）
    vib_do_hampel: bool = True
    vib_hampel_window: int = 31
    vib_hampel_k: float = 3.0
    vib_do_lowpass: bool = True
    vib_butter_fc: float = 5000.0  # 自动钳位到 0.45 * Nyquist
    vib_butter_order: int = 4
    vib_do_savgol: bool = False


def hampel_filter_fast(
    data: np.ndarray, window_size: int = 31, threshold: float = 3.0
) -> np.ndarray:
    """中心滚动中位数 Hampel。"""
    if window_size % 2 == 0:
        raise ValueError("hampel_window 必须是奇数")
    x = np.asarray(data, dtype=np.float64)
    if len(x) == 0:
        return x.copy()
    s = pd.Series(x) if x.ndim == 1 else pd.DataFrame(x)
    med = s.rolling(window_size, center=True, min_periods=1).median()
    abs_dev = (s - med).abs()
    mad = abs_dev.rolling(window_size, center=True, min_periods=1).median()
    sigma = (1.4826 * mad).to_numpy()
    y = x.copy()
    mask = (sigma > 1e-12) & (abs_dev.to_numpy() > threshold * sigma)
    y[mask] = med.to_numpy()[mask]
    return y


def load_steady_window(steady_dir: Path, file_name: str) -> Tuple[float, float, Dict]:
    meta_path = steady_dir / f"{file_name}_steady_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(meta_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    t0 = float(meta["t0_in_aligned_s"])
    t1 = float(meta["t1_in_aligned_s"])
    if t1 <= t0:
        raise ValueError(f"{file_name}: 无效稳态窗 [{t0}, {t1}]")
    return t0, t1, meta


def crop_dual_from_aligned(
    aligned_dir: Path, file_name: str, t0: float, t1: float
) -> Dict[str, np.ndarray]:
    """仅裁切 c/t 两路：Fc(F_c3→Fz), Ft(F_c→Fx), Vc(vib_x), Vt(vib_z)。"""
    npz_path = aligned_dir / f"{file_name}_aligned.npz"
    if not npz_path.exists():
        raise FileNotFoundError(npz_path)
    d = np.load(npz_path)
    t_fc = np.asarray(d["t_fc"], dtype=np.float64)
    t_vib = np.asarray(d["t_vib"], dtype=np.float64)
    m_fc = (t_fc >= t0) & (t_fc <= t1)
    m_vib = (t_vib >= t0) & (t_vib <= t1)
    if m_fc.sum() < 10 or m_vib.sum() < 10:
        raise ValueError(
            f"{file_name}: 稳态窗内点数过少 fc={m_fc.sum()} vib={m_vib.sum()}"
        )

    t_fc_c = t_fc[m_fc] - t0
    t_vib_c = t_vib[m_vib] - t0
    fs_fc = (
        float(1.0 / np.median(np.diff(t_fc_c)))
        if len(t_fc_c) > 2
        else float(np.asarray(d["fs_fc"]).reshape(-1)[0])
    )
    fs_vib = (
        float(1.0 / np.median(np.diff(t_vib_c)))
        if len(t_vib_c) > 2
        else float(np.asarray(d["fs_vib"]).reshape(-1)[0])
    )
    return {
        "t_fc": t_fc_c,
        "Fz": np.asarray(d["F_c3"], dtype=np.float64)[m_fc],  # Fc
        "Fx": np.asarray(d["F_c"], dtype=np.float64)[m_fc],   # Ft
        "t_vib": t_vib_c,
        "vib_x": np.asarray(d["vib_x"], dtype=np.float64)[m_vib],  # Vc
        "vib_z": np.asarray(d["vib_z"], dtype=np.float64)[m_vib],  # Vt
        "fs_fc": fs_fc,
        "fs_vib": fs_vib,
    }


def _clamp_fc(fc: float, fs: float, frac: float = 0.45) -> float:
    if fc <= 0:
        raise ValueError(f"fc 必须 > 0, got {fc}")
    return float(min(fc, frac * (fs / 2.0)))


@lru_cache(maxsize=8)
def _history_kernel(fs: float, force: bool) -> np.ndarray:
    """从单位脉冲提取双向低通及力通道 SG 的等效权重，保留中心两侧各 50 ms。"""
    cfg = DualProcessConfig()
    radius = round(0.05 * fs)
    center = 4 * radius
    impulse = np.zeros(2 * center + 1)
    impulse[center] = 1.0
    if force:
        h = butterworth_lowpass(impulse, fs, _clamp_fc(cfg.force_butter_fc, fs), cfg.force_butter_order)
        h = savgol_smooth(h, cfg.force_savgol_window, cfg.force_savgol_poly)
    else:
        h = butterworth_lowpass(impulse, fs, _clamp_fc(cfg.vib_butter_fc, fs), cfg.vib_butter_order)
    return h[center - radius : center + radius + 1, None]


def filter_history(raw: np.ndarray, end: int, length: int, fs: float, *, force: bool) -> np.ndarray:
    """只读取预测起点 end 之前的双通道数据。前 100 ms 用于预热，边界按可用权重归一。"""
    x = raw[max(0, end - length - round(0.1 * fs)) : end]
    x = hampel_filter_fast(x)
    kernel = _history_kernel(fs, force)
    # 同一卷积作用于常数 1，得到各位置实际参与平滑的权重和。
    y = fftconvolve(np.column_stack((x, np.ones(len(x)))), kernel, mode="same", axes=0)
    return y[-length:, :2] / y[-length:, 2:]


def _filter_force_1d(x: np.ndarray, fs: float, fc: float, cfg: DualProcessConfig) -> np.ndarray:
    y = hampel_filter_fast(x, cfg.force_hampel_window, cfg.force_hampel_k)
    y = butterworth_lowpass(y, fs, fc, cfg.force_butter_order)
    return savgol_smooth(y, cfg.force_savgol_window, cfg.force_savgol_poly)


def process_force(
    fc_sig: np.ndarray, ft_sig: np.ndarray, fs: float, cfg: DualProcessConfig
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """对 c/t 两路切削力（Fc=Fz, Ft=Fx）滤波。"""
    cutoff = _clamp_fc(cfg.force_butter_fc, fs)
    fc_out = _filter_force_1d(fc_sig, fs, cutoff, cfg)
    ft_out = _filter_force_1d(ft_sig, fs, cutoff, cfg)
    info = {
        "hampel_window": cfg.force_hampel_window,
        "butter_fc_hz": cutoff,
        "butter_order": cfg.force_butter_order,
        "savgol_window": cfg.force_savgol_window,
        "fft_raw": {"Fc": fft_analysis(fc_sig, fs), "Ft": fft_analysis(ft_sig, fs)},
        "fft_processed": {"Fc": fft_analysis(fc_out, fs), "Ft": fft_analysis(ft_out, fs)},
    }
    return fc_out, ft_out, info


def _filter_vib_1d(
    x: np.ndarray, fs: float, cutoff: Optional[float], cfg: DualProcessConfig
) -> np.ndarray:
    y = x.copy()
    if cfg.vib_do_hampel:
        y = hampel_filter_fast(y, cfg.vib_hampel_window, cfg.vib_hampel_k)
    if cutoff is not None:
        y = butterworth_lowpass(y, fs, cutoff, cfg.vib_butter_order)
    if cfg.vib_do_savgol:
        y = savgol_smooth(y, cfg.force_savgol_window, cfg.force_savgol_poly)
    return y


def process_vibration(
    vc_sig: np.ndarray, vt_sig: np.ndarray, fs: float, cfg: DualProcessConfig
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """对 c/t 两路振动（Vc=vib_x, Vt=vib_z）滤波。"""
    cutoff = _clamp_fc(cfg.vib_butter_fc, fs) if cfg.vib_do_lowpass else None
    vc_out = _filter_vib_1d(vc_sig, fs, cutoff, cfg)
    vt_out = _filter_vib_1d(vt_sig, fs, cutoff, cfg)
    info: Dict = {
        "do_hampel": cfg.vib_do_hampel,
        "do_lowpass": cfg.vib_do_lowpass,
        "do_savgol": cfg.vib_do_savgol,
        "butter_fc_hz": cutoff,
        "fft_raw": {"Vc": fft_analysis(vc_sig, fs), "Vt": fft_analysis(vt_sig, fs)},
        "fft_processed": {"Vc": fft_analysis(vc_out, fs), "Vt": fft_analysis(vt_out, fs)},
    }
    if cfg.vib_do_hampel:
        info["hampel_window"] = cfg.vib_hampel_window
    if cutoff is not None:
        info["butter_order"] = cfg.vib_butter_order
    return vc_out, vt_out, info


def _downsample_plot(t: np.ndarray, *arrs: np.ndarray, max_points: int = 60000):
    n = len(t)
    if n <= max_points:
        return t, list(arrs)
    step = int(np.ceil(n / max_points))
    sl = slice(None, None, step)
    return t[sl], [a[sl] for a in arrs]


def _spectrum(x: np.ndarray, fs: float, fmax: Optional[float] = None):
    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)
    n = len(x)
    if n < 8:
        return np.array([0.0]), np.array([0.0])
    n_use = min(n, int(fs * 20))
    if n > n_use:
        x = x[:n_use]
        n = n_use
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    amps = np.abs(np.fft.rfft(x))
    amps[0] = 0.0
    if fmax is not None:
        m = freqs <= fmax
        return freqs[m], amps[m]
    return freqs, amps


def plot_comparison(
    file_name: str,
    raw: Dict[str, np.ndarray],
    fz_p: np.ndarray,
    fx_p: np.ndarray,
    vx_p: np.ndarray,
    vz_p: np.ndarray,
    force_info: Dict,
    vib_info: Dict,
    plots_dir: Path,
) -> Path:
    """绘制 c/t 两路（Fc, Ft, Vc, Vt）的时域与频谱滤波前后对比。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir.mkdir(parents=True, exist_ok=True)
    fs_fc, fs_vib = raw["fs_fc"], raw["fs_vib"]

    t_fc, (fz_r, fz_o, fx_r, fx_o) = _downsample_plot(
        raw["t_fc"], raw["Fz"], fz_p, raw["Fx"], fx_p
    )
    t_v, (vx_r, vx_o, vz_r, vz_o) = _downsample_plot(
        raw["t_vib"], raw["vib_x"], vx_p, raw["vib_z"], vz_p
    )

    force_fc = force_info["butter_fc_hz"]
    vib_fc = vib_info.get("butter_fc_hz")
    fmax_f = min(2000.0, 0.5 * fs_fc)
    fmax_v = min(8000.0, 0.5 * fs_vib)

    rows = [
        ("Fc (Fz)", "N", t_fc, fz_r, fz_o, raw["Fz"], fz_p, fs_fc, fmax_f, force_fc, "#2ca02c", "#ff7f0e"),
        ("Ft (Fx)", "N", t_fc, fx_r, fx_o, raw["Fx"], fx_p, fs_fc, fmax_f, force_fc, "#1f77b4", "#d62728"),
        ("Vc (vib_x)", "g", t_v, vx_r, vx_o, raw["vib_x"], vx_p, fs_vib, fmax_v, vib_fc, "#9467bd", "#8c564b"),
        ("Vt (vib_z)", "g", t_v, vz_r, vz_o, raw["vib_z"], vz_p, fs_vib, fmax_v, vib_fc, "#17becf", "#e377c2"),
    ]

    fig, axes = plt.subplots(4, 2, figsize=(14, 12))
    for i, (label, unit, t_arr, r_ds, p_ds, r_full, p_full, fs, fmax, cutoff, c_raw, c_proc) in enumerate(rows):
        axes[i, 0].plot(t_arr, r_ds, color=c_raw, lw=0.45, alpha=0.7, label="raw")
        axes[i, 0].plot(t_arr, p_ds, color=c_proc, lw=0.6, alpha=0.9, label="proc")
        axes[i, 0].set_title(label)
        axes[i, 0].set_ylabel(unit)
        axes[i, 0].grid(True, alpha=0.3)
        axes[i, 0].legend(fontsize=7, loc="upper right")

        f1, a1 = _spectrum(r_full, fs, fmax=fmax)
        f2, a2 = _spectrum(p_full, fs, fmax=fmax)
        axes[i, 1].semilogy(f1, a1 + 1e-12, color=c_raw, lw=0.7, alpha=0.7, label="raw")
        axes[i, 1].semilogy(f2, a2 + 1e-12, color=c_proc, lw=0.8, alpha=0.9, label="proc")
        if cutoff is not None:
            axes[i, 1].axvline(cutoff, color="k", ls="--", lw=0.7, alpha=0.6)
            fc_txt = f"fc={cutoff:.0f} Hz"
        else:
            fc_txt = "no lowpass"
        axes[i, 1].set_title(f"{label} spectrum ({fc_txt})")
        axes[i, 1].grid(True, alpha=0.3, which="both")
        axes[i, 1].legend(fontsize=7, loc="upper right")

    axes[-1, 0].set_xlabel("t (s) in steady window")
    axes[-1, 1].set_xlabel("Hz")

    ratio = len(raw["t_vib"]) / max(len(raw["t_fc"]), 1)
    fig.suptitle(
        f"{file_name} | c/t dual-rate (fs_fc={fs_fc:.0f}Hz, fs_vib={fs_vib:.0f}Hz, "
        f"ratio={ratio:.2f}, dur={raw['t_fc'][-1]:.2f}s)",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = plots_dir / f"{file_name}_dual_compare.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


def process_one(file_name: str, cfg: DualProcessConfig) -> Dict:
    t0, t1, steady_meta = load_steady_window(cfg.steady_dir, file_name)
    raw = crop_dual_from_aligned(cfg.aligned_dir, file_name, t0, t1)

    fz_p, fx_p, force_info = process_force(raw["Fz"], raw["Fx"], raw["fs_fc"], cfg)
    vx_p, vz_p, vib_info = process_vibration(raw["vib_x"], raw["vib_z"], raw["fs_vib"], cfg)

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    out_npz = cfg.output_dir / f"{file_name}_dual.npz"
    out_meta = cfg.output_dir / f"{file_name}_dual_meta.json"

    # 键名与 config.py 中 FORCE_FC_CHANNEL(Fz)/FORCE_FT_CHANNEL(Fx)/VIB_VC_CHANNEL(vib_x)/VIB_VT_CHANNEL(vib_z) 对齐
    np.savez_compressed(
        out_npz,
        t_fc=raw["t_fc"].astype(np.float64),
        Fz=fz_p.astype(np.float64),
        Fx=fx_p.astype(np.float64),
        Fz_raw=raw["Fz"].astype(np.float64),
        Fx_raw=raw["Fx"].astype(np.float64),
        t_vib=raw["t_vib"].astype(np.float64),
        vib_x=vx_p.astype(np.float64),
        vib_z=vz_p.astype(np.float64),
        vib_x_raw=raw["vib_x"].astype(np.float64),
        vib_z_raw=raw["vib_z"].astype(np.float64),
        fs_fc=np.float64(raw["fs_fc"]),
        fs_vib=np.float64(raw["fs_vib"]),
    )

    plot_path = plot_comparison(
        file_name, raw, fz_p, fx_p, vx_p, vz_p, force_info, vib_info, cfg.plots_dir
    )

    meta = {
        "file_name": file_name,
        "processed_at": datetime.now().isoformat(),
        "source_aligned": f"{file_name}_aligned.npz",
        "steady_window_in_aligned_s": {"t0": t0, "t1": t1},
        "steady_meta_ref": steady_meta.get("method"),
        "downsample": False,
        "fs_fc": raw["fs_fc"],
        "fs_vib": raw["fs_vib"],
        "n_fc": int(len(raw["t_fc"])),
        "n_vib": int(len(raw["t_vib"])),
        "samples_per_force": float(len(raw["t_vib"]) / max(len(raw["t_fc"]), 1)),
        "duration_s": float(raw["t_fc"][-1]),
        "channels_written": ["Fz", "Fx", "vib_x", "vib_z"],
        "channel_map": {"Fc": "Fz", "Ft": "Fx", "Vc": "vib_x", "Vt": "vib_z"},
        "force_processing": force_info,
        "vibration_processing": vib_info,
        "plot": str(plot_path),
    }
    out_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "file_name": file_name,
        "status": "ok",
        "fs_fc": raw["fs_fc"],
        "fs_vib": raw["fs_vib"],
        "n_fc": len(raw["t_fc"]),
        "n_vib": len(raw["t_vib"]),
        "ratio": len(raw["t_vib"]) / max(len(raw["t_fc"]), 1),
        "duration_s": float(raw["t_fc"][-1]),
        "vib_lowpass_fc": vib_info.get("butter_fc_hz"),
        "npz": str(out_npz),
        "plot": str(plot_path),
    }


def discover_steady_names(steady_dir: Path) -> List[str]:
    return [
        p.name[: -len("_steady_meta.json")]
        for p in sorted(steady_dir.glob("*_steady_meta.json"))
    ]


def run_all(cfg: DualProcessConfig, file_filter: Optional[str] = None) -> List[Dict]:
    names = discover_steady_names(cfg.steady_dir)
    if file_filter:
        names = [n for n in names if n == file_filter]
    if not names:
        raise FileNotFoundError(f"未找到稳态 meta: {cfg.steady_dir}")

    print(f"双速率 c/t 滤波: {len(names)} 个文件 → {cfg.output_dir}")
    print(f"  力(Fc/Ft): Hampel→Butter(fc={cfg.force_butter_fc}Hz)→SavGol | 不降采样")
    vib_desc = (
        f"Butter(fc≈{cfg.vib_butter_fc}Hz)" if cfg.vib_do_lowpass else "no lowpass"
    )
    print(f"  振(Vc/Vt): {'Hampel→' if cfg.vib_do_hampel else ''}{vib_desc} | 不降采样")

    results: List[Dict] = []
    for name in names:
        try:
            res = process_one(name, cfg)
            results.append(res)
            print(
                f"  OK   {name}: fs_fc={res['fs_fc']:.0f} fs_vib={res['fs_vib']:.0f} "
                f"ratio={res['ratio']:.3f} dur={res['duration_s']:.2f}s "
                f"vib_fc={res['vib_lowpass_fc']}"
            )
        except Exception as exc:
            results.append({"file_name": name, "status": "failed", "error": str(exc)})
            print(f"  FAIL {name}: {exc}")

    summary = {
        "processed_at": datetime.now().isoformat(),
        "output_dir": str(cfg.output_dir),
        "channels": {"Fc": "Fz", "Ft": "Fx", "Vc": "vib_x", "Vt": "vib_z"},
        "ok": sum(1 for r in results if r.get("status") == "ok"),
        "failed": sum(1 for r in results if r.get("status") != "ok"),
        "files": results,
    }
    summary_path = cfg.output_dir / "process_dualrate_summary.json"
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"汇总: {summary_path} (ok={summary['ok']}, fail={summary['failed']})")
    return results


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="稳态双速率 c/t 两路滤波（不降采样）")
    p.add_argument("--aligned-dir", type=str, default=str(_DEFAULT_ALIGNED))
    p.add_argument("--steady-dir", type=str, default=str(_DEFAULT_STEADY))
    p.add_argument("--output-dir", type=str, default=str(_DEFAULT_OUT))
    p.add_argument("--plots-dir", type=str, default=str(_DEFAULT_PLOTS))
    p.add_argument("--file", type=str, default=None)
    p.add_argument("--force-butter-fc", type=float, default=100.0)
    p.add_argument("--vib-butter-fc", type=float, default=5000.0)
    p.add_argument("--vib-no-lowpass", action="store_true", help="振动不做低通")
    p.add_argument("--vib-no-hampel", action="store_true")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    cfg = DualProcessConfig(
        aligned_dir=Path(args.aligned_dir),
        steady_dir=Path(args.steady_dir),
        output_dir=Path(args.output_dir),
        plots_dir=Path(args.plots_dir),
        force_butter_fc=args.force_butter_fc,
        vib_butter_fc=args.vib_butter_fc,
        vib_do_lowpass=not args.vib_no_lowpass,
        vib_do_hampel=not args.vib_no_hampel,
    )
    run_all(cfg, file_filter=args.file)


if __name__ == "__main__":
    main()
