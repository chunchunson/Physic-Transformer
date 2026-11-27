# -*- coding: utf-8 -*-
"""
把原始 / 对齐 / 稳态三段数据画到仓库根目录 plot/ 下，配色截断与
Dataset/steady/plots/*_steady_check.png 一致：
  橙色 parent（一次截取）+ 绿色 steady（精选稳态）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data_align import (
    detect_energy_onset,
    read_dynoware_csv_3ch,
    read_vibration_csv,
    stem_to_vib_stem,
)
from extract_steady import (
    _downsample,
    load_aligned,
    plot_steady_check,
)

_REPO = Path(__file__).resolve().parent
PLOT_ROOT = _REPO / "plot"
DIR_RAW = PLOT_ROOT / "plot_raw"
DIR_ALIGNED = PLOT_ROOT / "plot_aligned"
DIR_STEADY = PLOT_ROOT / "plot_steady"

CUT_DIR = _REPO / "Dataset" / "Data_raw" / "data" / "Data_cutting"
VIB_DIR = _REPO / "Dataset" / "Data_raw" / "data" / "data_vibration"
ALIGNED_DIR = _REPO / "Dataset" / "aligned"
STEADY_DIR = _REPO / "Dataset" / "steady"

COLOR_FX = "#1f77b4"
COLOR_VIB = "#d62728"
COLOR_PARENT = "#ffbb78"
COLOR_STEADY = "#2ca02c"
COLOR_ALIGN = "#9ecae1"

FIGSIZE = (13, 9)


def _utf8() -> None:
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    from matplotlib import font_manager

    for name in ("Microsoft YaHei", "SimHei", "SimSun"):
        if any(name.lower() in f.name.lower() for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            break


def discover_raw_names() -> List[str]:
    return sorted(p.stem for p in CUT_DIR.glob("*.csv"))


def discover_aligned_names() -> List[str]:
    return sorted(p.name[: -len("_aligned.csv")] for p in ALIGNED_DIR.glob("*_aligned.csv"))


def load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def windows_from_meta(
    align_meta: Optional[Dict[str, Any]],
    steady_meta: Optional[Dict[str, Any]],
) -> Dict[str, Optional[Tuple[float, float]]]:
    """把对齐/稳态窗口映射到原始力、原始振动、对齐时间轴。"""
    out: Dict[str, Optional[Tuple[float, float]]] = {
        "raw_force_align": None,
        "raw_vib_align": None,
        "raw_force_parent": None,
        "raw_vib_parent": None,
        "raw_force_steady": None,
        "raw_vib_steady": None,
        "aligned_parent": None,
        "aligned_steady": None,
    }
    if align_meta:
        t0 = float(align_meta.get("t_fc_cut_orig", float("nan")))
        t1 = float(align_meta.get("t_fc_end_orig", float("nan")))
        dur = float(align_meta.get("aligned_duration_s", float("nan")))
        va = float(align_meta.get("t_vib_anchor_orig", float("nan")))
        if np.isfinite(t0) and np.isfinite(t1) and t1 > t0:
            out["raw_force_align"] = (t0, t1)
        if np.isfinite(va) and np.isfinite(dur) and dur > 0:
            out["raw_vib_align"] = (va, va + dur)
        elif out["raw_force_align"] is not None:
            out["raw_vib_align"] = out["raw_force_align"]

        def _shift(win: Optional[Tuple[float, float]], origin: float) -> Optional[Tuple[float, float]]:
            if win is None or not np.isfinite(origin):
                return None
            return (origin + win[0], origin + win[1])

        parent = None
        steady = None
        if steady_meta:
            st0 = float(steady_meta.get("t0_in_aligned_s", float("nan")))
            st1 = float(steady_meta.get("t1_in_aligned_s", float("nan")))
            if np.isfinite(st0) and np.isfinite(st1) and st1 > st0:
                steady = (st0, st1)
                out["aligned_steady"] = steady
            pt0 = float(steady_meta.get("parent_t0_in_aligned_s", float("nan")))
            pt1 = float(steady_meta.get("parent_t1_in_aligned_s", float("nan")))
            if np.isfinite(pt0) and np.isfinite(pt1) and pt1 > pt0:
                parent = (pt0, pt1)
                out["aligned_parent"] = parent
        if np.isfinite(t0):
            out["raw_force_parent"] = _shift(parent, t0)
            out["raw_force_steady"] = _shift(steady, t0)
        if np.isfinite(va):
            out["raw_vib_parent"] = _shift(parent, va)
            out["raw_vib_steady"] = _shift(steady, va)
        elif np.isfinite(t0):
            out["raw_vib_parent"] = out["raw_force_parent"]
            out["raw_vib_steady"] = out["raw_force_steady"]
    elif steady_meta:
        st0 = float(steady_meta.get("t0_in_aligned_s", float("nan")))
        st1 = float(steady_meta.get("t1_in_aligned_s", float("nan")))
        if np.isfinite(st0) and np.isfinite(st1) and st1 > st0:
            out["aligned_steady"] = (st0, st1)
        pt0 = float(steady_meta.get("parent_t0_in_aligned_s", float("nan")))
        pt1 = float(steady_meta.get("parent_t1_in_aligned_s", float("nan")))
        if np.isfinite(pt0) and np.isfinite(pt1) and pt1 > pt0:
            out["aligned_parent"] = (pt0, pt1)
    return out


def _span(ax, win: Optional[Tuple[float, float]], color: str, label: Optional[str] = None, alpha: float = 0.35) -> None:
    if win is None:
        return
    ax.axvspan(win[0], win[1], color=color, alpha=alpha, label=label)
    ax.axvline(win[0], color=color, ls="--", lw=0.9)
    ax.axvline(win[1], color=color, ls="--", lw=0.9)


def _zoom_dual(ax, t: np.ndarray, fx: np.ndarray, vx: np.ndarray, win: Tuple[float, float], fx_label: str) -> None:
    m = (t >= win[0]) & (t <= win[1])
    if not np.any(m):
        return
    ts, (fxs, vxs) = _downsample(t[m], fx[m], vx[m], max_points=20000)
    ax.plot(ts, fxs, color=COLOR_FX, lw=0.8, label=fx_label)
    ax2 = ax.twinx()
    ax2.plot(ts, vxs, color=COLOR_VIB, lw=0.6, alpha=0.75, label="vib_x")
    ax.set_ylabel("Fx (N)")
    ax2.set_ylabel("vib_x")
    ax.grid(True, alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)


def plot_raw_one(name: str, wins: Dict[str, Optional[Tuple[float, float]]]) -> Optional[Path]:
    cut_path = CUT_DIR / f"{name}.csv"
    if not cut_path.exists():
        print(f"  skip raw（无力文件）: {name}")
        return None
    t_f, fx, _, _, meta_f = read_dynoware_csv_3ch(cut_path)
    vib_path = VIB_DIR / f"{stem_to_vib_stem(name)}.csv"
    if vib_path.exists():
        t_v, vx, _, _, fs_v = read_vibration_csv(vib_path)
    else:
        t_v, vx, fs_v = np.array([0.0]), np.array([0.0]), 0.0

    t_fds, (fx_ds,) = _downsample(t_f, fx)
    t_vds, (vx_ds,) = _downsample(t_v, vx)

    fig, axes = plt.subplots(3, 1, figsize=FIGSIZE, sharex=False)
    axes[0].plot(t_fds, fx_ds, color=COLOR_FX, lw=0.7, label="Fx")
    _span(axes[0], wins["raw_force_align"], COLOR_ALIGN, "aligned keep", alpha=0.28)
    _span(axes[0], wins["raw_force_parent"], COLOR_PARENT, "parent (1st)")
    _span(axes[0], wins["raw_force_steady"], COLOR_STEADY, "steady")
    axes[0].set_ylabel("Fx (N)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8)
    fs_f = float(meta_f.get("sampling_rate") or (1.0 / np.median(np.diff(t_f)) if len(t_f) > 1 else 0.0))
    axes[0].set_title(f"raw force  fs≈{fs_f:.0f} Hz", fontsize=9, loc="left")

    axes[1].plot(t_vds, vx_ds, color=COLOR_VIB, lw=0.55, alpha=0.9, label="vib_x")
    _span(axes[1], wins["raw_vib_align"], COLOR_ALIGN, "aligned keep", alpha=0.28)
    _span(axes[1], wins["raw_vib_parent"], COLOR_PARENT, "parent (1st)")
    _span(axes[1], wins["raw_vib_steady"], COLOR_STEADY, "steady")
    axes[1].set_ylabel("vib_x")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].set_title(f"raw vibration  fs≈{fs_v:.0f} Hz", fontsize=9, loc="left")

    zoom = wins["raw_force_align"] or wins["raw_force_steady"]
    if zoom is not None:
        m = (t_f >= zoom[0]) & (t_f <= zoom[1])
        if np.any(m):
            ts, (fxs,) = _downsample(t_f[m], fx[m], max_points=20000)
            axes[2].plot(ts, fxs, color=COLOR_FX, lw=0.8, label="Fx (aligned keep)")
        if wins["raw_vib_align"] is not None:
            vw = wins["raw_vib_align"]
            mv = (t_v >= vw[0]) & (t_v <= vw[1])
            if np.any(mv):
                tvs, (vxs,) = _downsample(t_v[mv], vx[mv], max_points=20000)
                ax2 = axes[2].twinx()
                ax2.plot(tvs, vxs, color=COLOR_VIB, lw=0.55, alpha=0.7, label="vib_x (aligned keep)")
                ax2.set_ylabel("vib_x")
                h1, l1 = axes[2].get_legend_handles_labels()
                h2, l2 = ax2.get_legend_handles_labels()
                axes[2].legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
        else:
            axes[2].legend(loc="upper right", fontsize=8)
        axes[2].set_ylabel("Fx (N)")
        axes[2].grid(True, alpha=0.3)
    axes[2].set_xlabel("Time in original recording (s)")

    fig.suptitle(f"{name} | raw (colored = kept / parent / steady)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    DIR_RAW.mkdir(parents=True, exist_ok=True)
    out = DIR_RAW / f"{name}_raw.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_aligned_one(name: str, wins: Dict[str, Optional[Tuple[float, float]]]) -> Optional[Path]:
    data = load_aligned(name, ALIGNED_DIR)
    t, fx, vx = data["time"], data["Fx"], data["vib_x"]
    t_ds, (fx_ds, vx_ds) = _downsample(t, fx, vx)

    fig, axes = plt.subplots(3, 1, figsize=FIGSIZE, sharex=True)
    axes[0].plot(t_ds, fx_ds, color=COLOR_FX, lw=0.7, label="Fx")
    _span(axes[0], wins["aligned_parent"], COLOR_PARENT, "parent (1st)")
    _span(axes[0], wins["aligned_steady"], COLOR_STEADY, "steady")
    axes[0].set_ylabel("Fx (N)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8)

    axes[1].plot(t_ds, vx_ds, color=COLOR_VIB, lw=0.55, alpha=0.9, label="vib_x")
    _span(axes[1], wins["aligned_parent"], COLOR_PARENT)
    _span(axes[1], wins["aligned_steady"], COLOR_STEADY)
    axes[1].set_ylabel("vib_x")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=8)

    zoom = wins["aligned_parent"] or wins["aligned_steady"]
    if zoom is not None:
        _zoom_dual(axes[2], t, fx, vx, zoom, "Fx (parent/keep)")
    axes[2].set_xlabel("Time in aligned segment (s)")

    dur = float(t[-1] - t[0]) if len(t) else 0.0
    fig.suptitle(f"{name} | aligned  dur={dur:.2f}s", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    DIR_ALIGNED.mkdir(parents=True, exist_ok=True)
    out = DIR_ALIGNED / f"{name}_aligned.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_steady_one(name: str, wins: Dict[str, Optional[Tuple[float, float]]]) -> Optional[Path]:
    data = load_aligned(name, ALIGNED_DIR)
    steady = wins["aligned_steady"]
    if steady is None:
        print(f"  skip steady（无窗口）: {name}")
        return None
    det = {
        "t0": steady[0],
        "t1": steady[1],
        "duration_s": steady[1] - steady[0],
        "score_cv": float("nan"),
        "rel_slope": None,
        "relaxed": False,
    }
    meta = load_json(STEADY_DIR / f"{name}_steady_meta.json") or {}
    if "score_cv" in meta:
        det["score_cv"] = float(meta["score_cv"])
    if "rel_slope" in meta:
        det["rel_slope"] = meta["rel_slope"]
    if "duration_s" in meta:
        det["duration_s"] = float(meta["duration_s"])
    parent = None
    if wins["aligned_parent"] is not None:
        parent = {"t0": wins["aligned_parent"][0], "t1": wins["aligned_parent"][1]}
    DIR_STEADY.mkdir(parents=True, exist_ok=True)
    return plot_steady_check(name, data, det, DIR_STEADY, parent=parent)


def _load_raw_pair(name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t_f, fx, _, _, _ = read_dynoware_csv_3ch(CUT_DIR / f"{name}.csv")
    t_v, vx, _, _, _ = read_vibration_csv(VIB_DIR / f"{stem_to_vib_stem(name)}.csv")
    return t_f, fx, t_v, vx


def write_reference_trio(name: str = "0-1000-1-5_000") -> None:
    """只出 3 张参考图到 plot/ 根目录。"""
    import shutil

    _utf8()
    PLOT_ROOT.mkdir(parents=True, exist_ok=True)
    wins = windows_from_meta(
        load_json(ALIGNED_DIR / f"{name}_aligned_meta.json"),
        load_json(STEADY_DIR / f"{name}_steady_meta.json"),
    )
    t_f, fx, t_v, vx = _load_raw_pair(name)
    t_fds, (fx_ds,) = _downsample(t_f, fx)
    t_vds, (vx_ds,) = _downsample(t_v, vx)

    def _two_trace(ax_f, ax_v, *, legend: bool = True) -> None:
        ax_f.plot(t_fds, fx_ds, color=COLOR_FX, lw=0.7, label="Fx")
        ax_f.set_ylabel("Fx (N)")
        ax_f.grid(True, alpha=0.3)
        ax_v.plot(t_vds, vx_ds, color=COLOR_VIB, lw=0.55, alpha=0.9, label="vib_x")
        ax_v.set_ylabel("vib_x")
        ax_v.grid(True, alpha=0.3)
        if legend:
            ax_f.legend(loc="upper right", fontsize=8)
            ax_v.legend(loc="upper right", fontsize=8)

    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=False)
    _two_trace(axes[0], axes[1])
    axes[1].set_xlabel("Time in original recording (s)")
    fig.suptitle(f"{name} | raw", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p1 = PLOT_ROOT / f"{name}_raw.png"
    fig.savefig(p1, dpi=130, bbox_inches="tight")
    plt.close(fig)

    am = load_json(ALIGNED_DIR / f"{name}_aligned_meta.json") or {}
    t_cut = float(am.get("t_fc_cut_orig", 0.0))
    t_anc = float(am.get("t_vib_anchor_orig", 0.0))
    aligned = load_aligned(name, ALIGNED_DIR)
    t_v_on_f = t_cut + (t_v - t_anc)
    t_a_on_f = t_cut + aligned["time"]
    t_vds_f, (vx_ds_f,) = _downsample(t_v_on_f, vx)
    x0, x1 = float(t_f[0]), float(t_f[-1])

    def _truncation_fig(
        span: Tuple[float, float],
        color: str,
        label: str,
        title: str,
        out_path: Path,
        zoom_label_fx: str,
        zoom_label_v: str,
        span_vib: Optional[Tuple[float, float]] = None,
        zoom_span: Optional[Tuple[float, float]] = None,
    ) -> None:
        span_v = span_vib or span
        zspan = zoom_span or span
        fig, axes = plt.subplots(3, 1, figsize=FIGSIZE, sharex=True)
        axes[0].plot(t_fds, fx_ds, color=COLOR_FX, lw=0.7, label="Fx")
        _span(axes[0], span, color, label)
        axes[0].set_ylabel("Fx (N)")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(loc="upper right", fontsize=8)
        axes[0].set_xlim(x0, x1)

        axes[1].plot(t_vds_f, vx_ds_f, color=COLOR_VIB, lw=0.55, alpha=0.9, label="vib_x")
        _span(axes[1], span_v, color, label)
        axes[1].set_ylabel("vib_x")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc="upper right", fontsize=8)

        m = (t_a_on_f >= zspan[0]) & (t_a_on_f <= zspan[1])
        if np.any(m):
            ts, (fxs, vxs) = _downsample(
                t_a_on_f[m], aligned["Fx"][m], aligned["vib_x"][m], max_points=20000
            )
            axes[2].plot(ts, fxs, color=COLOR_FX, lw=0.8, label=zoom_label_fx)
            ax2 = axes[2].twinx()
            ax2.plot(ts, vxs, color=COLOR_VIB, lw=0.55, alpha=0.75, label=zoom_label_v)
            ax2.set_ylabel("vib_x")
            h1, l1 = axes[2].get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            axes[2].legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
        axes[2].set_ylabel("Fx (N)")
        axes[2].set_xlabel("Time aligned to force recording (s)")
        axes[2].grid(True, alpha=0.3)
        fig.suptitle(title, fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(out_path, dpi=130, bbox_inches="tight")
        plt.close(fig)

    p2 = PLOT_ROOT / f"{name}_aligned.png"
    if wins["raw_force_align"] is not None:
        fs_a = float(1.0 / np.median(np.diff(aligned["time"])))
        _, t_vib_on, _, _ = detect_energy_onset(
            aligned["vib_x"],
            aligned["time"],
            fs_a,
            baseline_seconds=3.0,
            window_seconds=0.05,
            k_mad=8.0,
            sustain_seconds=0.3,
        )
        t_end = wins["raw_force_align"][1]
        span_vib = (t_cut + float(t_vib_on), t_end)
        print(f"  vib aligned start: aligned t={t_vib_on:.2f}s → force-clock {span_vib[0]:.2f}s")
        _truncation_fig(
            wins["raw_force_align"],
            COLOR_ALIGN,
            "aligned",
            f"{name} | aligned keep",
            p2,
            "Fx (aligned)",
            "vib_x (aligned)",
            span_vib=span_vib,
            zoom_span=span_vib,
        )

    p3 = PLOT_ROOT / f"{name}_steady.png"
    if wins["raw_force_steady"] is not None:
        _truncation_fig(
            wins["raw_force_steady"],
            COLOR_STEADY,
            "steady",
            f"{name} | steady",
            p3,
            "Fx (steady)",
            "vib_x (steady)",
        )

    # 4) 只剩稳态段
    aligned = load_aligned(name, ALIGNED_DIR)
    st = wins["aligned_steady"]
    if st is None:
        raise ValueError(f"{name}: 没有稳态窗口")
    t = aligned["time"]
    m = (t >= st[0]) & (t <= st[1])
    t_s = t[m] - t[m][0]
    fx_s = aligned["Fx"][m]
    vx_s = aligned["vib_x"][m]
    ts, (fxs, vxs) = _downsample(t_s, fx_s, vx_s, max_points=40000)
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    axes[0].plot(ts, fxs, color=COLOR_FX, lw=0.8, label="Fx")
    axes[0].set_ylabel("Fx (N)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[1].plot(ts, vxs, color=COLOR_VIB, lw=0.6, alpha=0.9, label="vib_x")
    axes[1].set_ylabel("vib_x")
    axes[1].set_xlabel("Time in steady segment (s)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=8)
    fig.suptitle(
        f"{name} | steady only  dur={st[1] - st[0]:.2f}s",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p4 = PLOT_ROOT / f"{name}_steady_only.png"
    fig.savefig(p4, dpi=130, bbox_inches="tight")
    plt.close(fig)

    for d in (DIR_RAW, DIR_ALIGNED, DIR_STEADY):
        if d.exists():
            shutil.rmtree(d)
    print(f"参考图已写入 {PLOT_ROOT}")
    print(f"  {p1.name}")
    print(f"  {p2.name}")
    print(f"  {p3.name}")
    print(f"  {p4.name}")


def run(file_filter: Optional[str] = None) -> None:
    _utf8()
    for d in (DIR_RAW, DIR_ALIGNED, DIR_STEADY):
        d.mkdir(parents=True, exist_ok=True)

    raw_names = discover_raw_names()
    aligned_names = discover_aligned_names()
    if file_filter:
        raw_names = [n for n in raw_names if n == file_filter]
        aligned_names = [n for n in aligned_names if n == file_filter]

    print(f"plot_raw: {len(raw_names)}  | plot_aligned/steady: {len(aligned_names)}")
    print(f"输出目录: {PLOT_ROOT}")

    for i, name in enumerate(raw_names, 1):
        print(f"[{i}/{len(raw_names)}] raw {name}")
        wins = windows_from_meta(
            load_json(ALIGNED_DIR / f"{name}_aligned_meta.json"),
            load_json(STEADY_DIR / f"{name}_steady_meta.json"),
        )
        plot_raw_one(name, wins)

    n = len(aligned_names)
    for i, name in enumerate(aligned_names, 1):
        print(f"[{i}/{n}] aligned+steady {name}")
        wins = windows_from_meta(
            load_json(ALIGNED_DIR / f"{name}_aligned_meta.json"),
            load_json(STEADY_DIR / f"{name}_steady_meta.json"),
        )
        plot_aligned_one(name, wins)
        plot_steady_one(name, wins)

    print("完成。")
    print(f"  {DIR_RAW}")
    print(f"  {DIR_ALIGNED}")
    print(f"  {DIR_STEADY}")


def main() -> None:
    p = argparse.ArgumentParser(description="生成 plot/ 参考图")
    p.add_argument("--file", type=str, default="0-1000-1-5_000")
    p.add_argument("--all", action="store_true", help="给全部样本生成子文件夹图")
    args = p.parse_args()
    if args.all:
        run(file_filter=None)
        return
    write_reference_trio(args.file)


if __name__ == "__main__":
    main()
