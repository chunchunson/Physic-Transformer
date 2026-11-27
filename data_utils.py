#!/usr/bin/env python3
"""Seq2Seq 管线共用的数据路径、划分与 Scaler 工具。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config

_SPLIT_JSON = Path(config.BASE_DIR) / "Dataset" / "seq2seq_v2_split.json"
_ALIGNED_DIR = Path(config.BASE_DIR) / "Dataset" / "aligned"
_NORM_STATS_JSON = Path(config.BASE_DIR) / "Dataset" / "normalization_stats_train.json"


ABNORMAL_MARK = "（异常）"


def strip_abnormal_mark(file_name: str) -> str:
    """去掉文件名末尾的（异常）标记，便于解析参数/实验组。"""
    return file_name.replace(ABNORMAL_MARK, "")


def experiment_stem(file_name: str) -> str:
    """文件 ID → 实验组 ID，如 0-1000-1-1_000 → 0-1000-1-1。"""
    base = strip_abnormal_mark(file_name)
    m = re.match(r"(.+)_\d{3}$", base)
    return m.group(1) if m else base


def group_files_by_experiment(file_names: List[str]) -> Dict[str, List[str]]:
    groups: Dict[str, List[str]] = {}
    for name in sorted(file_names):
        groups.setdefault(experiment_stem(name), []).append(name)
    for g in groups:
        groups[g] = sorted(groups[g])
    return groups


def build_group_split(
    file_names: List[str],
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """
    按实验组划分 train/val/test，同一实验的重复试次不会跨集合。
    """
    groups = group_files_by_experiment(file_names)
    group_ids = sorted(groups.keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(group_ids)

    n = len(group_ids)
    if n == 0:
        return {"train": [], "val": [], "test": []}

    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
    if n_train + n_val >= n:
        n_val = 1 if n >= 2 else 0
        n_train = n - n_val - (1 if n - n_train - n_val > 0 else 0)
    n_test = n - n_train - n_val
    if n_test <= 0 and n >= 2:
        n_test = 1
        n_train = max(1, n_train - 1)

    train_g = group_ids[:n_train]
    val_g = group_ids[n_train : n_train + n_val]
    test_g = group_ids[n_train + n_val :]

    split = {
        "train": sorted(f for g in train_g for f in groups[g]),
        "val": sorted(f for g in val_g for f in groups[g]),
        "test": sorted(f for g in test_g for f in groups[g]),
    }
    return split


def save_split_json(split: Dict[str, List[str]], path: Path = _SPLIT_JSON) -> None:
    all_files = split["train"] + split["val"] + split["test"]
    payload = {
        "split_method": "experiment_group",
        "experiment_groups": group_files_by_experiment(all_files),
        "train": split["train"],
        "val": split["val"],
        "test": split["test"],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_split_json(path: Path = _SPLIT_JSON) -> Dict[str, List[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {"train": data["train"], "val": data["val"], "test": data["test"]}


def aligned_csv_stem_to_file_name(stem: str) -> str:
    """0-1000-1-1_000_aligned → 0-1000-1-1_000"""
    return stem[: -len("_aligned")] if stem.endswith("_aligned") else stem


def discover_aligned_file_names(aligned_dir: Path) -> List[str]:
    """发现手动对齐 CSV（优先）或双速率 NPZ / 历史 NPZ。"""
    names: List[str] = []
    for p in sorted(aligned_dir.glob("*_aligned.csv"), key=lambda x: x.name.lower()):
        names.append(aligned_csv_stem_to_file_name(p.stem))
    for p in sorted(aligned_dir.glob("*_aligned.npz"), key=lambda x: x.name.lower()):
        name = aligned_csv_stem_to_file_name(p.stem)
        if name not in names:
            names.append(name)
    for p in sorted(aligned_dir.glob("*.npz"), key=lambda x: x.name.lower()):
        if p.name.endswith("_aligned.npz"):
            continue
        if p.stem not in names:
            names.append(p.stem)
    return names


def parse_params_from_file_name(file_name: str) -> Dict[str, float]:
    """从 {idx}-{rpm}-{vf}-{ap}_{rep} 解析切削参数。"""
    base = strip_abnormal_mark(file_name)
    m = re.match(r"^(\d+)-(\d+)-(\d+(?:\.\d+)?)-(\d+)_(\d+)$", base)
    if not m:
        raise ValueError(f"无法从文件名解析切削参数: {file_name}")
    return {
        "n": float(m.group(2)),
        "v_f": float(m.group(3)),
        "alpha_p": float(m.group(4)),
    }


def resolve_cutting_params(
    file_name: str,
    cutting_params: Dict[str, Dict[str, float]],
) -> Dict[str, float]:
    if file_name in cutting_params:
        return cutting_params[file_name]
    return parse_params_from_file_name(file_name)


def load_aligned_npz(aligned_dir: Path, file_name: str) -> Dict[str, np.ndarray]:
    p = aligned_dir / f"{file_name}.npz"
    if not p.exists():
        raise FileNotFoundError(f"缺少对齐 NPZ: {p}")
    d = np.load(p)
    return {k: np.asarray(d[k]) for k in d.files}


def load_aligned_csv(aligned_dir: Path, file_name: str) -> Dict[str, np.ndarray]:
    """读取手动对齐 CSV（切削力 + 振动同行）。"""
    p = aligned_dir / f"{file_name}_aligned.csv"
    if not p.exists():
        raise FileNotFoundError(f"缺少对齐 CSV: {p}")
    df = pd.read_csv(p)
    required = {
        "t_rel_s",
        "force_ch1_N",
        "vibration_x",
        "vibration_y",
        "vibration_z",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{p.name} 缺少列: {sorted(missing)}")
    return {
        "time": pd.to_numeric(df["t_rel_s"], errors="coerce").to_numpy(dtype=np.float64),
        "F_c": pd.to_numeric(df["force_ch1_N"], errors="coerce").to_numpy(dtype=np.float64),
        "vib_x": pd.to_numeric(df["vibration_x"], errors="coerce").to_numpy(dtype=np.float64),
        "vib_y": pd.to_numeric(df["vibration_y"], errors="coerce").to_numpy(dtype=np.float64),
        "vib_z": pd.to_numeric(df["vibration_z"], errors="coerce").to_numpy(dtype=np.float64),
    }


def load_aligned_series(aligned_dir: Path, file_name: str) -> Dict[str, np.ndarray]:
    """优先 CSV，回退 NPZ。"""
    csv_path = aligned_dir / f"{file_name}_aligned.csv"
    if csv_path.exists():
        return load_aligned_csv(aligned_dir, file_name)
    return load_aligned_npz(aligned_dir, file_name)


def compute_aligned_norm_stats(
    train_files: List[str],
    aligned_dir: Path = _ALIGNED_DIR,
) -> Dict:
    """仅基于训练集文件统计 F_c 与三轴振动范围（防泄露）。"""
    fc_chunks: List[np.ndarray] = []
    vib_chunks = {ax: [] for ax in ("x", "y", "z")}
    per_file: Dict[str, Dict] = {}

    for name in train_files:
        d = load_aligned_series(aligned_dir, name)
        fc = np.asarray(d["F_c"], dtype=np.float64)
        fc_chunks.append(fc)
        entry = {"F_c": {"min": float(fc.min()), "max": float(fc.max()), "n": int(len(fc))}}
        for ax in ("x", "y", "z"):
            v = np.asarray(d[f"vib_{ax}"], dtype=np.float64)
            vib_chunks[ax].append(v)
            entry[f"vib_{ax}"] = {"min": float(v.min()), "max": float(v.max())}
        per_file[name] = entry

    all_fc = np.concatenate(fc_chunks)
    stats = {
        "computed_from": "train split only (no val/test leakage)",
        "aligned_dir": str(aligned_dir),
        "aligned_format": "csv_priority",
        "train_files": train_files,
        "F_c": {
            "F_C_MIN": float(all_fc.min()),
            "F_C_MAX": float(all_fc.max()),
            "mean": float(all_fc.mean()),
            "std": float(all_fc.std()),
        },
        "vibration": {},
        "per_file": per_file,
    }
    for ax in ("x", "y", "z"):
        all_v = np.concatenate(vib_chunks[ax])
        stats["vibration"][ax] = {
            "min": float(all_v.min()),
            "max": float(all_v.max()),
            "mean": float(all_v.mean()),
            "std": float(all_v.std()),
        }
    return stats


def save_norm_stats_json(stats: Dict, path: Path = _NORM_STATS_JSON) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")


def load_norm_stats_json(path: Path = _NORM_STATS_JSON) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_cutting_parameters(csv_path: Path) -> Dict[str, Dict[str, float]]:
    df = pd.read_csv(csv_path)
    params: Dict[str, Dict[str, float]] = {}
    for _, row in df.iterrows():
        params[str(row["file_name"])] = {
            "n": float(row["n_rpm"]),
            "v_f": float(row["v_f_mm_per_min"]),
            "alpha_p": float(row["a_p_um"]),
        }
    return params

