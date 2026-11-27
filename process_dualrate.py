#!/usr/bin/env python3
"""
process_dualrate.py — 稳态段双速率数据处理（不降采样）

流程：
  1) 读 Dataset/steady/*_steady_meta.json 的稳态时间窗 [t0, t1]
  2) 从 Dataset/aligned/*_aligned.npz 按同一物理时段截取：
       力 @ ~10 kHz，振动 @ 原生采样率（多为 20 kHz；0-1000-2 为 10 kHz）
  3) 力：Hampel → Butterworth 低通 → SavGol（无降采样）
  4) 振：可选轻度 Hampel → 可选高截止 Butterworth（默认开，fc 较高）
  5) 写出 Dataset/Processed_dual/{name}_dual.npz + meta
  6) 每文件时域+频谱对比图 → Dataset/Processed_dual/plots/

关于振动低通：
  - 可以用，但截止频率必须远高于力（保留振动有效频带）
  - 默认 vib_butter_fc = min(5000, 0.45*Nyquist) Hz；可用 --vib-no-lowpass 关闭

用法：
  python process_dualrate.py
  python process_dualrate.py --file 0-1000-1-2_000
  python process_dualrate.py --vib-no-lowpass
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

    # 力（10 kHz）— 贴近 data_process_v2，但不降采样
    force_hampel_window: int = 31
    force_hampel_k: float = 3.0
    force_butter_fc: float = 100.0
    force_butter_order: int = 4
    force_savgol_window: int = 51
    force_savgol_poly: int = 3

    # 振动 — 高截止低通可选；默认不做 SavGol
    vib_do_hampel: bool = True
    vib_hampel_window: int = 31
    vib_hampel_k: float = 3.0
    vib_do_lowpass: bool = True
    vib_butter_fc: float = 5000.0  # 相对 Nyquist 会自动钳位
    vib_butter_order: int = 4
    vib_do_savgol: bool = False


def hampel_filter_fast(
    data: np.ndarray, window_size: int = 31, threshold: float = 3.0
) -> np.ndarray:
    """中心滚动中位数 Hampel（pandas），适合长序列。"""
    if window_size % 2 == 0:
        raise ValueError("hampel_window 必须是奇数")
    x = np.asarray(data, dtype=np.float64)
    if len(x) == 0:
        return x.copy()
    s = pd.Series(x)
    med = s.rolling(window_size, center=True, min_periods=1).median()
    abs_dev = (s - med).abs()
    mad = abs_dev.rolling(window_size, center=True, min_periods=1).median()
    # 与 scipy median_abs_deviation(scale='normal') 近似：1.4826 * MAD
    sigma = (1.4826 * mad).to_numpy()
    med_a = med.to_numpy()
    abs_a = abs_dev.to_numpy()
    y = x.copy()
    mask = (sigma > 1e-12) & (abs_a > threshold * sigma)
    y[mask] = med_a[mask]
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
    out = {
        "t_fc": t_fc_c,
        "Fx": np.asarray(d["F_c"], dtype=np.float64)[m_fc],
        "Fy": np.asarray(d["F_c2"], dtype=np.float64)[m_fc],
        "Fz": np.asarray(d["F_c3"], dtype=np.float64)[m_fc],
        "t_vib": t_vib_c,
        "vib_x": np.asarray(d["vib_x"], dtype=np.float64)[m_vib],
        "vib_y": np.asarray(d["vib_y"], dtype=np.float64)[m_vib],
        "vib_z": np.asarray(d["vib_z"], dtype=np.float64)[m_vib],
        "fs_fc": float(np.asarray(d["fs_fc"]).reshape(-1)[0]),
        "fs_vib": float(np.asarray(d["fs_vib"]).reshape(-1)[0]),
    }
    # 用实际 dt 校正 fs（更稳）
    if len(out["t_fc"]) > 2:
        out["fs_fc"] = float(1.0 / np.median(np.diff(out["t_fc"])))
    if len(out["t_vib"]) > 2:
        out["fs_vib"] = float(1.0 / np.median(np.diff(out["t_vib"])))
    return out


def _clamp_fc(fc: float, fs: float, frac: float = 0.45) -> float:
    nyq = fs / 2.0
    hi = frac * nyq
    if fc <= 0:
        raise ValueError(f"fc 必须 > 0, got {fc}")
    return float(min(fc, hi))


def process_force(
    fx: np.ndarray, fy: np.ndarray, fz: np.ndarray, fs: float, cfg: DualProcessConfig
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    fx_h = hampel_filter_fast(fx, cfg.force_hampel_window, cfg.force_hampel_k)
    fy_h = hampel_filter_fast(fy, cfg.force_hampel_window, cfg.force_hampel_k)
    fz_h = hampel_filter_fast(fz, cfg.force_hampel_window, cfg.force_hampel_k)

    fc = _clamp_fc(cfg.force_butter_fc, fs)
    fx_f = butterworth_lowpass(fx_h, fs, fc, cfg.force_butter_order)
    fy_f = butterworth_lowpass(fy_h, fs, fc, cfg.force_butter_order)
    fz_f = butterworth_lowpass(fz_h, fs, fc, cfg.force_butter_order)

    fx_o = savgol_smooth(fx_f, cfg.force_savgol_window, cfg.force_savgol_poly)
    fy_o = savgol_smooth(fy_f, cfg.force_savgol_window, cfg.force_savgol_poly)
    fz_o = savgol_smooth(fz_f, cfg.force_savgol_window, cfg.force_savgol_poly)

    info = {
        "hampel_window": cfg.force_hampel_window,
        "butter_fc_hz": fc,
        "butter_order": cfg.force_butter_order,
        "savgol_window": cfg.force_savgol_window,
        "fft_raw": fft_analysis(fx, fs),
        "fft_processed": fft_analysis(fx_o, fs),
    }
    return fx_o, fy_o, fz_o, info


def process_vibration(
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    fs: float,
    cfg: DualProcessConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    vx_o, vy_o, vz_o = vx.copy(), vy.copy(), vz.copy()
    info: Dict = {
        "do_hampel": cfg.vib_do_hampel,
        "do_lowpass": cfg.vib_do_lowpass,
        "do_savgol": cfg.vib_do_savgol,
        "fft_raw": fft_analysis(vx, fs),
    }

    if cfg.vib_do_hampel:
        vx_o = hampel_filter_fast(vx_o, cfg.vib_hampel_window, cfg.vib_hampel_k)
        vy_o = hampel_filter_fast(vy_o, cfg.vib_hampel_window, cfg.vib_hampel_k)
        vz_o = hampel_filter_fast(vz_o, cfg.vib_hampel_window, cfg.vib_hampel_k)
        info["hampel_window"] = cfg.vib_hampel_window

    if cfg.vib_do_lowpass:
        fc = _clamp_fc(cfg.vib_butter_fc, fs)
        vx_o = butterworth_lowpass(vx_o, fs, fc, cfg.vib_butter_order)
        vy_o = butterworth_lowpass(vy_o, fs, fc, cfg.vib_butter_order)
        vz_o = butterworth_lowpass(vz_o, fs, fc, cfg.vib_butter_order)
        info["butter_fc_hz"] = fc
        info["butter_order"] = cfg.vib_butter_order
        info["note"] = (
            "振动低通仅抑制接近 Nyquist 的噪声；"
            "截止远高于力通道，避免抹掉有效振动频带。"
        )
    else:
        info["butter_fc_hz"] = None
        info["note"] = "振动未做低通"

    if cfg.vib_do_savgol:
        # 若启用，窗长随 fs 略放大
        wl = cfg.force_savgol_window
        vx_o = savgol_smooth(vx_o, wl, cfg.force_savgol_poly)
        vy_o = savgol_smooth(vy_o, wl, cfg.force_savgol_poly)
        vz_o = savgol_smooth(vz_o, wl, cfg.force_savgol_poly)

    info["fft_processed"] = fft_analysis(vx_o, fs)
    return vx_o, vy_o, vz_o, info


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
    # 限长加速 FFT
    n_use = min(n, int(fs * 20))  # 最多约 20 s
    if n > n_use:
        x = x[:n_use]
        n = n_use
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    amps = np.abs(spec)
    amps[0] = 0.0
    if fmax is not None:
        m = freqs <= fmax
        return freqs[m], amps[m]
    return freqs, amps


def plot_comparison(
    file_name: str,
    raw: Dict[str, np.ndarray],
    fx_p: np.ndarray,
    fz_p: np.ndarray,
    vx_p: np.ndarray,
    force_info: Dict,
    vib_info: Dict,
    plots_dir: Path,
) -> Path:
    plots_dir.mkdir(parents=True, exist_ok=True)
    fs_fc, fs_vib = raw["fs_fc"], raw["fs_vib"]

    t_fc, (fx_r, fx_o, fz_r, fz_o) = _downsample_plot(
        raw["t_fc"], raw["Fx"], fx_p, raw["Fz"], fz_p
    )
    t_v, (vx_r, vx_o) = _downsample_plot(raw["t_vib"], raw["vib_x"], vx_p)

    fig, axes = plt.subplots(3, 2, figsize=(14, 10))

    axes[0, 0].plot(t_fc, fx_r, color="#1f77b4", lw=0.5, alpha=0.7, label="Fx raw")
    axes[0, 0].plot(t_fc, fx_o, color="#d62728", lw=0.6, alpha=0.9, label="Fx proc")
    axes[0, 0].set_title("Ft 力第1列")
    axes[0, 0].set_ylabel("N")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=7)

    axes[1, 0].plot(t_fc, fz_r, color="#2ca02c", lw=0.5, alpha=0.7, label="Fz raw")
    axes[1, 0].plot(t_fc, fz_o, color="#ff7f0e", lw=0.6, alpha=0.9, label="Fz proc")
    axes[1, 0].set_title("Fc 力第3列")
    axes[1, 0].set_ylabel("N")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=7)

    axes[2, 0].plot(t_v, vx_r, color="#9467bd", lw=0.4, alpha=0.65, label="vib_x raw")
    axes[2, 0].plot(t_v, vx_o, color="#8c564b", lw=0.5, alpha=0.85, label="vib_x proc")
    axes[2, 0].set_title("Vc 振动第1列")
    axes[2, 0].set_xlabel("t (s) in steady window")
    axes[2, 0].set_ylabel("g")
    axes[2, 0].grid(True, alpha=0.3)
    axes[2, 0].legend(fontsize=7)

    # spectra
    f1, a1 = _spectrum(raw["Fx"], fs_fc, fmax=min(2000.0, 0.5 * fs_fc))
    f2, a2 = _spectrum(fx_p, fs_fc, fmax=min(2000.0, 0.5 * fs_fc))
    axes[0, 1].semilogy(f1, a1 + 1e-12, color="#1f77b4", lw=0.7, alpha=0.7, label="raw")
    axes[0, 1].semilogy(f2, a2 + 1e-12, color="#d62728", lw=0.8, alpha=0.9, label="proc")
    axes[0, 1].axvline(force_info["butter_fc_hz"], color="k", ls="--", lw=0.7, alpha=0.6)
    axes[0, 1].set_title(f"Fx spectrum (fc={force_info['butter_fc_hz']:.0f} Hz)")
    axes[0, 1].set_xlabel("Hz")
    axes[0, 1].grid(True, alpha=0.3, which="both")
    axes[0, 1].legend(fontsize=7)

    fmax_v = min(8000.0, 0.5 * fs_vib)
    g1, b1 = _spectrum(raw["vib_x"], fs_vib, fmax=fmax_v)
    g2, b2 = _spectrum(vx_p, fs_vib, fmax=fmax_v)
    axes[1, 1].semilogy(g1, b1 + 1e-12, color="#9467bd", lw=0.7, alpha=0.7, label="raw")
    axes[1, 1].semilogy(g2, b2 + 1e-12, color="#8c564b", lw=0.8, alpha=0.9, label="proc")
    vib_fc = vib_info.get("butter_fc_hz")
    if vib_fc is not None:
        axes[1, 1].axvline(vib_fc, color="k", ls="--", lw=0.7, alpha=0.6)
        title_fc = f"fc={vib_fc:.0f} Hz"
    else:
        title_fc = "no lowpass"
    axes[1, 1].set_title(f"vib_x spectrum ({title_fc})")
    axes[1, 1].set_xlabel("Hz")
    axes[1, 1].grid(True, alpha=0.3, which="both")
    axes[1, 1].legend(fontsize=7)

    axes[2, 1].axis("off")
    ratio = len(raw["t_vib"]) / max(len(raw["t_fc"]), 1)
    txt = (
        f"{file_name}\n"
        f"fs_fc={fs_fc:.1f} Hz, n_fc={len(raw['t_fc'])}\n"
        f"fs_vib={fs_vib:.1f} Hz, n_vib={len(raw['t_vib'])}, ratio={ratio:.3f}\n"
        f"duration≈{raw['t_fc'][-1]:.2f}s\n"
        f"force: Hampel→Butter({force_info['butter_fc_hz']:.0f}Hz)→SavGol\n"
        f"vib: "
        f"{'Hampel→' if vib_info.get('do_hampel') else ''}"
        f"{'Butter(' + str(int(vib_fc)) + 'Hz)' if vib_fc else 'no lowpass'}"
        f"{'→SavGol' if vib_info.get('do_savgol') else ''}\n"
        f"NO downsample"
    )
    axes[2, 1].text(0.02, 0.95, txt, va="top", ha="left", fontsize=9, family="monospace")

    fig.suptitle(f"{file_name} | dual-rate process (no downsample)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = plots_dir / f"{file_name}_dual_compare.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


def process_one(file_name: str, cfg: DualProcessConfig) -> Dict:
    t0, t1, steady_meta = load_steady_window(cfg.steady_dir, file_name)
    raw = crop_dual_from_aligned(cfg.aligned_dir, file_name, t0, t1)

    fx_p, fy_p, fz_p, force_info = process_force(
        raw["Fx"], raw["Fy"], raw["Fz"], raw["fs_fc"], cfg
    )
    vx_p, vy_p, vz_p, vib_info = process_vibration(
        raw["vib_x"], raw["vib_y"], raw["vib_z"], raw["fs_vib"], cfg
    )

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    out_npz = cfg.output_dir / f"{file_name}_dual.npz"
    out_meta = cfg.output_dir / f"{file_name}_dual_meta.json"

    np.savez_compressed(
        out_npz,
        t_fc=raw["t_fc"].astype(np.float64),
        Fx=fx_p.astype(np.float64),
        Fy=fy_p.astype(np.float64),
        Fz=fz_p.astype(np.float64),
        Fx_raw=raw["Fx"].astype(np.float64),
        Fy_raw=raw["Fy"].astype(np.float64),
        Fz_raw=raw["Fz"].astype(np.float64),
        t_vib=raw["t_vib"].astype(np.float64),
        vib_x=vx_p.astype(np.float64),
        vib_y=vy_p.astype(np.float64),
        vib_z=vz_p.astype(np.float64),
        vib_x_raw=raw["vib_x"].astype(np.float64),
        vib_y_raw=raw["vib_y"].astype(np.float64),
        vib_z_raw=raw["vib_z"].astype(np.float64),
        fs_fc=np.float64(raw["fs_fc"]),
        fs_vib=np.float64(raw["fs_vib"]),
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
        "force_processing": force_info,
        "vibration_processing": vib_info,
        "channels_written": ["Fx", "Fy", "Fz", "vib_x", "vib_y", "vib_z"],
        "config": {
            "force_butter_fc": cfg.force_butter_fc,
            "vib_do_lowpass": cfg.vib_do_lowpass,
            "vib_butter_fc": cfg.vib_butter_fc,
            "vib_do_hampel": cfg.vib_do_hampel,
            "vib_do_savgol": cfg.vib_do_savgol,
        },
    }
    out_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    plot_path = plot_comparison(
        file_name, raw, fx_p, fz_p, vx_p, force_info, vib_info, cfg.plots_dir
    )
    meta["plot"] = str(plot_path)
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
    names = []
    for p in sorted(steady_dir.glob("*_steady_meta.json")):
        names.append(p.name[: -len("_steady_meta.json")])
    return names


def run_all(cfg: DualProcessConfig, file_filter: Optional[str] = None) -> List[Dict]:
    names = discover_steady_names(cfg.steady_dir)
    if file_filter:
        names = [n for n in names if n == file_filter]
    if not names:
        raise FileNotFoundError(f"未找到稳态 meta: {cfg.steady_dir}")

    print(f"双速率处理: {len(names)} 个文件 → {cfg.output_dir}")
    print(
        f"  力: Hampel→Butter(fc={cfg.force_butter_fc}Hz)→SavGol | 不降采样"
    )
    if cfg.vib_do_lowpass:
        print(
            f"  振: Hampel→Butter(fc≈{cfg.vib_butter_fc}Hz, 钳位到0.45*Nyquist) | 不降采样"
        )
    else:
        print("  振: Hampel only（无低通）| 不降采样")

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
    p = argparse.ArgumentParser(description="稳态双速率处理（力10kHz/振原生，不降采样）")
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
