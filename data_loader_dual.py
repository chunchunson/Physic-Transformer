# -*- coding: utf-8 -*-
"""
data_loader_dual.py — Processed_dual 双速率 c/t 双通道滑窗 Dataset / DataLoader

通道顺序：
  - force_ctx [B, 1500, 2] / force_tgt [B, 50, 2]：第 0 维 Fc (Fz)，第 1 维 Ft (Fx)
  - vib_ctx   [B, 3000, 2]：第 0 维 Vc (vib_x)，第 1 维 Vt (vib_z)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import config
from data_utils import (
    experiment_stem,
    load_cutting_parameters,
    resolve_cutting_params,
    strip_abnormal_mark,
)
from formulas import solve_process_refs, window_physics_refs
from process_dualrate import filter_history
from scaler import FORCE_CHANNELS, VIB_CHANNELS, FeatureScaler

FORCE_NPZ_KEYS: Dict[str, str] = {
    "Fc": config.FORCE_FC_CHANNEL,  # Fz
    "Ft": config.FORCE_FT_CHANNEL,  # Fx
}
VIB_NPZ_KEYS: Dict[str, str] = {
    "Vc": config.VIB_VC_CHANNEL,  # vib_x
    "Vt": config.VIB_VT_CHANNEL,  # vib_z
}


def load_dual_split(path: Path | None = None) -> Dict[str, List[str]]:
    p = Path(path) if path is not None else config.DUAL_SPLIT_JSON
    data = json.loads(p.read_text(encoding="utf-8"))
    return {
        "train": list(data["train"]),
        "val": list(data["val"]),
        "test": list(data["test"]),
    }


def subsample_train_groups(
    train_files: List[str],
    cutting_params: Dict[str, Dict[str, float]],
    *,
    train_fraction: float = 1.0,
    subset_seed: int = 42,
) -> Tuple[List[str], List[str]]:
    if (
        isinstance(train_fraction, bool)
        or not isinstance(train_fraction, (int, float))
        or not 0.0 < train_fraction <= 1.0
    ):
        raise ValueError("train_fraction must be finite and in (0, 1]")
    if isinstance(subset_seed, bool) or not isinstance(subset_seed, int) or subset_seed < 0:
        raise ValueError("subset_seed must be a non-negative int")

    train_files = list(train_files)
    if not train_files:
        raise ValueError("train_files must not be empty")
    if train_fraction >= 1.0 - 1e-12:
        train_fraction = 1.0

    groups: Dict[str, List[str]] = {}
    for fn in train_files:
        groups.setdefault(experiment_stem(fn), []).append(fn)
    if train_fraction == 1.0:
        return train_files, sorted(groups)

    buckets: Dict[float, List[str]] = {}
    group_conditions: Dict[str, Tuple[float, float]] = {}
    for group in sorted(groups):
        fn = groups[group][0]
        params = cutting_params.get(fn) or resolve_cutting_params(
            strip_abnormal_mark(fn), cutting_params
        )
        alpha_p, n_rpm, v_f = (float(params[key]) for key in ("alpha_p", "n", "v_f"))
        if not all(map(math.isfinite, (alpha_p, n_rpm, v_f))):
            raise ValueError(f"Cutting parameters must be finite for {fn}")
        buckets.setdefault(alpha_p, []).append(group)
        group_conditions[group] = (n_rpm, v_f)

    rng = np.random.default_rng(int(subset_seed))
    sorted_depths = sorted(buckets)
    for depth in sorted_depths:
        rng.shuffle(buckets[depth])

    rpm_cnt: Dict[float, int] = {}
    vf_cnt: Dict[float, int] = {}
    pair_cnt: Dict[Tuple[float, float], int] = {}
    order: List[str] = []
    while len(order) < len(groups):
        active_depths = [depth for depth in sorted_depths if buckets[depth]]
        rng.shuffle(active_depths)
        for depth in active_depths:
            bucket = buckets[depth]
            best_i = min(
                range(len(bucket)),
                key=lambda i: (
                    rpm_cnt.get(group_conditions[bucket[i]][0], 0),
                    vf_cnt.get(group_conditions[bucket[i]][1], 0),
                    pair_cnt.get(group_conditions[bucket[i]], 0),
                    i,
                ),
            )
            chosen = bucket.pop(best_i)
            order.append(chosen)
            pair = group_conditions[chosen]
            rpm, vf = pair
            rpm_cnt[rpm] = rpm_cnt.get(rpm, 0) + 1
            vf_cnt[vf] = vf_cnt.get(vf, 0) + 1
            pair_cnt[pair] = pair_cnt.get(pair, 0) + 1

    k = max(1, min(len(order), int(math.floor(len(order) * float(train_fraction) + 0.5))))
    selected_groups = sorted(order[:k])
    selected_set = set(selected_groups)
    selected_files = [fn for fn in train_files if experiment_stem(fn) in selected_set]
    return selected_files, selected_groups


def resolve_active_split(
    split_json: Path | None = None,
    *,
    cutting_params: Optional[Dict[str, Dict[str, float]]] = None,
    train_fraction: Optional[float] = None,
    subset_seed: Optional[int] = None,
) -> Dict:
    split = load_dual_split(split_json)
    frac = config.train_fraction() if train_fraction is None else train_fraction
    seed = config.subset_seed() if subset_seed is None else subset_seed
    if isinstance(frac, bool) or not isinstance(frac, (int, float)) or not 0.0 < frac <= 1.0:
        raise ValueError("train_fraction must be finite and in (0, 1]")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("subset_seed must be a non-negative int")
    if frac >= 1.0 - 1e-12:
        frac = 1.0

    if frac == 1.0:
        active_train = list(split["train"])
        train_groups = sorted({experiment_stem(fn) for fn in active_train})
    else:
        params = cutting_params if cutting_params is not None else load_cutting_parameters(
            Path(config.CUTTING_PARAMS_FILE)
        )
        active_train, train_groups = subsample_train_groups(
            split["train"], params, train_fraction=frac, subset_seed=seed
        )
    return {
        "train": active_train,
        "val": list(split["val"]),
        "test": list(split["test"]),
        "full_train": list(split["train"]),
        "train_groups": train_groups,
        "train_fraction": float(frac),
        "subset_seed": int(seed),
    }


def dual_npz_path(data_dir: Path, file_name: str) -> Path:
    p = data_dir / f"{file_name}_dual.npz"
    if p.exists():
        return p
    raise FileNotFoundError(f"缺少双速率文件: {p}")


def load_dual_channels(
    data_dir: Path, file_name: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """读取离线平滑通道，供训练集归一化和物理标定使用。"""
    with np.load(dual_npz_path(data_dir, file_name)) as d:
        return _read_channels(d)


def _read_channels(d, suffix: str = ""):
    t_fc = np.asarray(d["t_fc"], dtype=np.float64)
    fc = np.asarray(d[FORCE_NPZ_KEYS["Fc"] + suffix], dtype=np.float64)
    ft = np.asarray(d[FORCE_NPZ_KEYS["Ft"] + suffix], dtype=np.float64)
    t_vib = np.asarray(d["t_vib"], dtype=np.float64)
    vc = np.asarray(d[VIB_NPZ_KEYS["Vc"] + suffix], dtype=np.float64)
    vt = np.asarray(d[VIB_NPZ_KEYS["Vt"] + suffix], dtype=np.float64)
    fs_fc = float(np.asarray(d["fs_fc"]).reshape(-1)[0])
    fs_vib = float(np.asarray(d["fs_vib"]).reshape(-1)[0])

    n_fc = min(len(t_fc), len(fc), len(ft))
    n_vib = min(len(t_vib), len(vc), len(vt))
    force = np.stack([fc[:n_fc], ft[:n_fc]], axis=-1)
    vib = np.stack([vc[:n_vib], vt[:n_vib]], axis=-1)
    return t_fc[:n_fc], force, t_vib[:n_vib], vib, fs_fc, fs_vib


def steady_2s_window_s(file_name: str) -> Tuple[float, float]:
    """2 秒窗在 Processed_dual 时间轴上的起止（相对整段稳态起点，秒）。"""
    meta_path = config.DATASET_DIR / "steady_2s" / f"{file_name}_steady_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"缺少 2s 稳态窗: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    parent_t0 = float(meta["parent_t0_in_aligned_s"])
    t0 = float(meta["t0_in_aligned_s"]) - parent_t0
    t1 = float(meta["t1_in_aligned_s"]) - parent_t0
    if t1 <= t0:
        raise ValueError(f"{file_name}: 无效 2s 窗 [{t0}, {t1}]")
    return t0, t1


def crop_to_steady_2s(
    file_name: str,
    t_fc: np.ndarray,
    force: np.ndarray,
    t_vib: np.ndarray,
    vib: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """按稳态 2 秒窗裁切双通道力 [N_fc, 2] 与双通道振动 [N_vib, 2]。"""
    t0, t1 = steady_2s_window_s(file_name)
    m_fc = (t_fc >= t0) & (t_fc <= t1)
    m_vib = (t_vib >= t0) & (t_vib <= t1)
    if int(m_fc.sum()) < 10 or int(m_vib.sum()) < 10:
        raise ValueError(
            f"{file_name}: 2s 窗内点数过少 fc={int(m_fc.sum())} vib={int(m_vib.sum())}"
        )
    return t_fc[m_fc], force[m_fc], t_vib[m_vib], vib[m_vib], float(t1 - t0)


def infer_ratio(fs_fc: float, fs_vib: float, n_fc: int, n_vib: int) -> int:
    r = max(1, int(round(float(fs_vib) / float(fs_fc)))) if fs_fc > 0 else 1
    if n_fc > 0:
        r_len = int(round(n_vib / n_fc))
        if r_len >= 1 and abs(r_len - r) >= 1:
            r = r_len
    return max(1, r)


def _channel_stats(arr: np.ndarray) -> Dict[str, float]:
    return {
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
    }


def compute_dual_norm_stats(train_files: List[str], data_dir: Path) -> Dict:
    """仅基于 train 的 2 秒稳态段统计 Fc / Ft / Vc / Vt（防泄露）。"""
    force_chunks: List[np.ndarray] = []
    vib_chunks: List[np.ndarray] = []
    per_file: Dict[str, Dict] = {}

    for name in train_files:
        t_fc, force, t_vib, vib, fs_fc, fs_vib = load_dual_channels(data_dir, name)
        _, force, _, vib, _ = crop_to_steady_2s(name, t_fc, force, t_vib, vib)
        force_chunks.append(force)
        vib_chunks.append(vib)
        per_file[name] = {
            "Fc": {"min": float(force[:, 0].min()), "max": float(force[:, 0].max()), "n": int(len(force))},
            "Ft": {"min": float(force[:, 1].min()), "max": float(force[:, 1].max()), "n": int(len(force))},
            "Vc": {"min": float(vib[:, 0].min()), "max": float(vib[:, 0].max()), "n": int(len(vib))},
            "Vt": {"min": float(vib[:, 1].min()), "max": float(vib[:, 1].max()), "n": int(len(vib))},
            "fs_fc": fs_fc,
            "fs_vib": fs_vib,
        }

    all_force = np.concatenate(force_chunks, axis=0)
    all_vib = np.concatenate(vib_chunks, axis=0)
    return {
        "computed_from": "train split, steady 2s windows only (Processed_dual, c/t 4ch)",
        "data_dir": str(data_dir),
        "train_files": train_files,
        "channel_map": {**FORCE_NPZ_KEYS, **VIB_NPZ_KEYS},
        "force": {ch: _channel_stats(all_force[:, i]) for i, ch in enumerate(FORCE_CHANNELS)},
        "vibration": {ch: _channel_stats(all_vib[:, i]) for i, ch in enumerate(VIB_CHANNELS)},
        "per_file": per_file,
    }


def save_dual_norm_stats(stats: Dict, path: Path | None = None) -> Path:
    out = Path(path) if path is not None else config.DUAL_NORM_STATS_JSON
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def _has_4ch_schema(stats: Dict) -> bool:
    return (
        isinstance(stats.get("force"), dict)
        and all(ch in stats["force"] for ch in FORCE_CHANNELS)
        and isinstance(stats.get("vibration"), dict)
        and all(ch in stats["vibration"] for ch in VIB_CHANNELS)
    )


def build_dual_scaler(
    train_files: List[str],
    data_dir: Path,
    stats_path: Path | None = None,
    *,
    recompute: bool = False,
) -> FeatureScaler:
    """加载或按训练集重新统计 4 通道归一化器；旧单通道缓存自动重算。"""
    path = Path(stats_path) if stats_path is not None else config.DUAL_NORM_STATS_JSON
    if path.exists() and not recompute:
        cached = json.loads(path.read_text(encoding="utf-8"))
        if (
            _has_4ch_schema(cached)
            and cached.get("train_files") == list(train_files)
            and cached.get("channel_map") == {**FORCE_NPZ_KEYS, **VIB_NPZ_KEYS}
            and cached.get("data_dir") is not None
            and Path(str(cached["data_dir"])).resolve() == Path(data_dir).resolve()
        ):
            return FeatureScaler(norm_stats=cached)
    stats = compute_dual_norm_stats(train_files, data_dir)
    save_dual_norm_stats(stats, path)
    return FeatureScaler(norm_stats=stats)


def context_physics_norm(feed_um: float, ap_um: float, fc_mean_n: float):
    """窗口参考应变、温度（由主切削力 Fc 均值计算，温度限制在 [T_MIN, T_MAX]）→ 编码器 [0,1] 值及物理温度。"""
    eps, temp = window_physics_refs(feed_um, ap_um, fc_mean_n)
    temp = min(float(config.T_MAX), max(float(config.T_MIN), float(temp)))
    return (
        float(config.eps_unit_from_phys(eps)),
        float(config.temp_unit_from_phys(temp)),
        float(temp),
    )


def expand_vib_to_model_ratio(vib_seg: np.ndarray, ratio: int, target_r: int) -> np.ndarray:
    """将振动 [L*ratio, 2] 调整到模型倍率 [L*target_r, 2]。"""
    if ratio == target_r:
        return vib_seg.astype(np.float32)
    if ratio == 1 and target_r == 2:
        return np.repeat(vib_seg, 2, axis=0).astype(np.float32)
    raise ValueError(f"暂不支持 vib_ratio={ratio} → model_r={target_r}")


class DualWindows:
    """训练和推理共用同一预测边界。原始通道只生成历史输入，平滑力只作标签。"""

    def __init__(self, data_dir: Path, file_name: str, context_len: int, *, crop_steady_2s=True):
        with np.load(dual_npz_path(data_dir, file_name)) as d:
            t_fc, self.raw_force, t_vib, self.raw_vib, self.fs_fc, self.fs_vib = _read_channels(d, "_raw")
            target = np.column_stack([d[k] for k in FORCE_NPZ_KEYS.values()])

        self.cl = context_len
        self.ratio = infer_ratio(self.fs_fc, self.fs_vib, len(t_fc), len(t_vib))
        # 只限制样本起点和标签范围，保留 2 s 之前已有的原始数据用于预热。
        self.offset, stop = 0, len(t_fc)
        if crop_steady_2s:
            t0, t1 = steady_2s_window_s(file_name)
            self.offset = int(np.searchsorted(t_fc, t0))
            stop = int(np.searchsorted(t_fc, t1, side="right"))
            self.duration = t1 - t0
        self.t_fc = t_fc[self.offset:stop]
        self.target = target[self.offset:stop]
        self.dt_fc = float(np.median(np.diff(self.t_fc))) if len(self.t_fc) > 1 else 1.0 / self.fs_fc
        # 排除与预测起点同刻的振动点，容忍时标相减造成的浮点误差。
        self.vib_edges = np.searchsorted(t_vib, self.t_fc - 1e-9)

    def force_context(self, start: int) -> np.ndarray:
        end = self.offset + start + self.cl
        return filter_history(self.raw_force, end, self.cl, self.fs_fc, force=True)

    def vib_context(self, start: int, scaler: FeatureScaler) -> Optional[np.ndarray]:
        end = self.vib_edges[start + self.cl]
        length = self.cl * self.ratio
        if end - self.vib_edges[start] != length:
            return None
        x = filter_history(self.raw_vib, end, length, self.fs_vib, force=False)
        return expand_vib_to_model_ratio(scaler.normalize_vib(x), self.ratio, config.VIB_RATIO_MODEL)


class DualSeq2SeqDataset(Dataset):
    """力时间轴滑窗（双通道 Fc/Ft + 双通道 Vc/Vt）。未来力只作标签；振动只对齐上下文。"""

    def __init__(
        self,
        file_names: List[str],
        cutting_params: Dict[str, Dict[str, float]],
        data_dir: Path,
        scaler: FeatureScaler,
        *,
        context_len: int = config.CONTEXT_LEN_FC,
        pred_len: int = config.PRED_LEN_FC,
        slide_step: int = config.TRAIN_SLIDE_STEP_FC,
        use_augmentation: bool = False,
        aug_probability: float = 0.3,
        crop_steady_2s: bool = False,
        calibration: Optional[Dict] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.scaler = scaler
        self.calibration = dict(calibration) if calibration is not None else None
        self.file_names = list(file_names)
        self.experiment_groups = sorted({experiment_stem(fn) for fn in self.file_names})
        self.context_len = int(context_len)
        self.pred_len = int(pred_len)
        self.total_len = self.context_len + self.pred_len
        self.slide_step = int(slide_step)
        self.use_augmentation = use_augmentation
        self.crop_steady_2s = crop_steady_2s
        self.aug_probability = aug_probability
        self.aug_noise_std = 0.01
        self.samples: List[Dict] = []

        for file_name in self.file_names:
            self.samples.extend(self._file_to_samples(file_name, cutting_params))

        print(
            f"[DualSeq2SeqDataset] files={len(self.file_names)}, "
            f"samples={len(self.samples)}, "
            f"ctx={self.context_len}, pred={self.pred_len}, slide={self.slide_step}"
        )

    def _augment(self, force_ctx: np.ndarray) -> np.ndarray:
        if not self.use_augmentation:
            return force_ctx
        out = force_ctx.copy()
        if np.random.rand() < self.aug_probability:
            out += np.random.normal(0, self.aug_noise_std, size=out.shape).astype(np.float32)
        return out

    def _file_to_samples(
        self,
        file_name: str,
        cutting_params: Dict[str, Dict[str, float]],
    ) -> List[Dict]:
        windows = DualWindows(self.data_dir, file_name, self.context_len, crop_steady_2s=self.crop_steady_2s)
        t_fc, fs_fc, fs_vib, ratio = windows.t_fc, windows.fs_fc, windows.fs_vib, windows.ratio
        max_start = len(t_fc) - self.total_len
        if max_start < 0:
            return []

        params = cutting_params.get(file_name) or resolve_cutting_params(
            strip_abnormal_mark(file_name), cutting_params
        )
        alpha_p = float(params["alpha_p"])
        n_rpm = float(params["n"])
        v_f = float(params["v_f"])
        exp_group = experiment_stem(file_name)
        target_r = int(config.VIB_RATIO_MODEL)
        cl = self.context_len

        refs = solve_process_refs(alpha_p, n_rpm, v_f, calibration=self.calibration)
        eps_u = float(config.eps_unit_from_phys(refs["eps_ref"]))
        temp_k = float(refs["T_ref_K"])
        temp_u = float(config.temp_unit_from_phys(temp_k))
        edot_kin = float(refs["edot_kin"])
        p_mech_n = np.array([[refs["Fc_mech_N"], refs["Ft_mech_N"]]], dtype=np.float32)
        p_mech_norm = self.scaler.normalize_force(p_mech_n).astype(np.float32)  # shape [1, 2]

        out: List[Dict] = []
        for start in range(0, max_start + 1, self.slide_step):
            vib_model = windows.vib_context(start, self.scaler)
            if vib_model is None:
                continue
            ctx_force = self.scaler.normalize_force(windows.force_context(start)).astype(np.float32)
            target = windows.target[start + cl : start + self.total_len]
            tgt_force = self.scaler.normalize_force(target).astype(np.float32)

            out.append(
                {
                    "force_ctx": ctx_force,
                    "force_tgt": tgt_force,
                    "vib_ctx": vib_model,
                    "eps_ctx": np.full(cl, eps_u, dtype=np.float32),
                    "T_ctx": np.full(cl, temp_u, dtype=np.float32),
                    "T_ref_K": np.float32(temp_k),
                    "P_mech_norm": p_mech_norm,
                    "edot_kin": np.float32(edot_kin),
                    "alpha_p": np.float32(self.scaler.normalize_alpha_p(alpha_p)),
                    "alpha_p_um": np.float32(alpha_p),
                    "n_rpm": np.float32(n_rpm),
                    "n_rpm_norm": np.float32(self.scaler.normalize_n_rpm(n_rpm)),
                    "v_f": np.float32(self.scaler.normalize_v_f(v_f)),
                    "v_f_mm_min": np.float32(v_f),
                    "dt": np.float32(windows.dt_fc),
                    "fs_fc": np.float32(fs_fc),
                    "fs_vib": np.float32(fs_vib),
                    "vib_ratio": np.int64(ratio),
                    "vib_ratio_model": np.int64(target_r),
                    "file_name": file_name,
                    "experiment_group": exp_group,
                    "start_idx": int(start),
                    "vib_start_idx": int(windows.vib_edges[start] - windows.vib_edges[0]),
                }
            )
        return out

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        s = self.samples[idx]
        ctx_force = self._augment(s["force_ctx"].astype(np.float32, copy=True))
        return {
            "force_ctx": torch.from_numpy(ctx_force),
            "force_tgt": torch.from_numpy(s["force_tgt"]),
            "vib_ctx": torch.from_numpy(s["vib_ctx"]),
            "eps_ctx": torch.from_numpy(s["eps_ctx"]),
            "T_ctx": torch.from_numpy(s["T_ctx"]),
            "T_ref_K": torch.tensor([s["T_ref_K"]], dtype=torch.float32),
            "P_mech_norm": torch.tensor(s["P_mech_norm"], dtype=torch.float32),
            "edot_kin": torch.tensor(s["edot_kin"], dtype=torch.float32),
            "alpha_p": torch.tensor([s["alpha_p"]], dtype=torch.float32),
            "alpha_p_um": torch.tensor([s["alpha_p_um"]], dtype=torch.float32),
            "n_rpm": torch.tensor([s["n_rpm"]], dtype=torch.float32),
            "n_rpm_norm": torch.tensor([s["n_rpm_norm"]], dtype=torch.float32),
            "v_f": torch.tensor([s["v_f"]], dtype=torch.float32),
            "v_f_mm_min": torch.tensor([s["v_f_mm_min"]], dtype=torch.float32),
            "dt": torch.tensor([s["dt"]], dtype=torch.float32),
            "fs_fc": torch.tensor([s["fs_fc"]], dtype=torch.float32),
            "fs_vib": torch.tensor([s["fs_vib"]], dtype=torch.float32),
            "vib_ratio": torch.tensor([s["vib_ratio"]], dtype=torch.int64),
            "vib_ratio_model": torch.tensor([s["vib_ratio_model"]], dtype=torch.int64),
            "file_name": s["file_name"],
            "experiment_group": s["experiment_group"],
            "start_idx": s["start_idx"],
            "vib_start_idx": s["vib_start_idx"],
        }


def collate_dual_batch(batch: List[Dict]) -> Dict:
    def stack(key: str) -> torch.Tensor:
        return torch.stack([b[key] for b in batch], dim=0)

    return {
        "force_ctx": stack("force_ctx"),
        "force_tgt": stack("force_tgt"),
        "vib_ctx": stack("vib_ctx"),
        "eps_ctx": stack("eps_ctx"),
        "T_ctx": stack("T_ctx"),
        "T_ref_K": stack("T_ref_K"),
        "P_mech_norm": stack("P_mech_norm"),
        "edot_kin": stack("edot_kin"),
        "alpha_p": stack("alpha_p"),
        "alpha_p_um": stack("alpha_p_um"),
        "n_rpm": stack("n_rpm"),
        "n_rpm_norm": stack("n_rpm_norm"),
        "v_f": stack("v_f"),
        "v_f_mm_min": stack("v_f_mm_min"),
        "dt": stack("dt"),
        "fs_fc": stack("fs_fc"),
        "fs_vib": stack("fs_vib"),
        "vib_ratio": stack("vib_ratio"),
        "vib_ratio_model": stack("vib_ratio_model"),
        "file_name": [b["file_name"] for b in batch],
        "experiment_group": [b["experiment_group"] for b in batch],
        "start_idx": torch.tensor([b["start_idx"] for b in batch], dtype=torch.int64),
        "vib_start_idx": torch.tensor([b["vib_start_idx"] for b in batch], dtype=torch.int64),
    }


def create_dataloaders_dual(
    data_dir: Path | None = None,
    split_json: Path | None = None,
    *,
    recompute_norm: bool = False,
    batch_size: Optional[int] = None,
    train_fraction: Optional[float] = None,
    subset_seed: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, FeatureScaler]:
    data_dir = Path(data_dir) if data_dir is not None else config.DUAL_DATA_DIR
    frac = config.train_fraction() if train_fraction is None else train_fraction
    seed = config.subset_seed() if subset_seed is None else subset_seed
    config.set_train_subset(frac, seed)
    cutting_params = load_cutting_parameters(Path(config.CUTTING_PARAMS_FILE))
    active = resolve_active_split(
        split_json,
        cutting_params=cutting_params,
        train_fraction=config.train_fraction(),
        subset_seed=config.subset_seed(),
    )
    stats_path = config.get_dual_norm_stats_path(data_dir)
    scaler = build_dual_scaler(active["train"], data_dir, stats_path=stats_path, recompute=recompute_norm)

    if config.train_fraction() < 1.0:
        from calibrate_physics import calibrate_dual_from_files

        dual_cal = calibrate_dual_from_files(
            active["train"],
            data_dir=data_dir,
            train_fraction=config.train_fraction(),
            subset_seed=config.subset_seed(),
        )
        config.set_dual_physics_calibration(dual_cal)
        print(
            f"[subset train] frac={config.train_fraction():g} seed={config.subset_seed()} | "
            f"groups={len(active['train_groups'])} files={len(active['train'])} | "
            f"dual_calib Fc=({dual_cal['c_s_fc']:.5f}, {dual_cal['k_p_fc']:.5f}) "
            f"Ft=({dual_cal['c_s_ft']:.5f}, {dual_cal['k_p_ft']:.5f})"
        )
    else:
        config.set_dual_physics_calibration(None)
        dual_cal = None

    bs = int(batch_size if batch_size is not None else config.BATCH_SIZE_DUAL)
    cl = config.CONTEXT_LEN_FC
    pl = config.PRED_LEN_FC

    def _make(files: List[str], *, slide: int, aug: bool, shuffle: bool) -> DataLoader:
        ds = DualSeq2SeqDataset(
            files,
            cutting_params,
            data_dir,
            scaler,
            context_len=cl,
            pred_len=pl,
            slide_step=slide,
            use_augmentation=aug,
            crop_steady_2s=True,
            calibration=dual_cal,
        )
        return DataLoader(
            ds,
            batch_size=bs,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=True,
            collate_fn=collate_dual_batch,
        )

    train_loader = _make(active["train"], slide=config.TRAIN_SLIDE_STEP_FC, aug=True, shuffle=True)
    val_loader = _make(active["val"], slide=config.INFER_STRIDE_FC, aug=False, shuffle=False)
    test_loader = _make(active["test"], slide=config.INFER_STRIDE_FC, aug=False, shuffle=False)
    train_loader.dataset.active_split = active
    train_loader.dataset.dual_calibration = dict(dual_cal) if dual_cal is not None else None
    train_loader.dataset.norm_stats_path = stats_path
    return train_loader, val_loader, test_loader, scaler


def _smoke_test() -> None:
    train_loader, val_loader, test_loader, scaler = create_dataloaders_dual(recompute_norm=True)
    print(
        f"scaler Fc=[{scaler.force_min['Fc']:.4f}, {scaler.force_max['Fc']:.4f}] "
        f"Ft=[{scaler.force_min['Ft']:.4f}, {scaler.force_max['Ft']:.4f}] | "
        f"Vc=[{scaler.vib_min['Vc']:.4g}, {scaler.vib_max['Vc']:.4g}] "
        f"Vt=[{scaler.vib_min['Vt']:.4g}, {scaler.vib_max['Vt']:.4g}]"
    )
    print(f"n_batches train/val/test = {len(train_loader)}/{len(val_loader)}/{len(test_loader)}")
    batch = next(iter(train_loader))
    print("batch shapes:", {k: tuple(v.shape) for k, v in batch.items() if torch.is_tensor(v)})
    assert batch["force_ctx"].shape[1:] == (config.CONTEXT_LEN_FC, 2)
    assert batch["force_tgt"].shape[1:] == (config.PRED_LEN_FC, 2)
    assert batch["vib_ctx"].shape[1:] == (config.CONTEXT_LEN_FC * config.VIB_RATIO_MODEL, 2)
    print("smoke OK")


def main() -> None:
    p = argparse.ArgumentParser(description="双速率 c/t Dataset 冒烟 / 写归一化统计")
    p.add_argument("--smoke", action="store_true", help="构建 loader 并打印一个 batch")
    p.add_argument("--recompute-norm", action="store_true")
    p.add_argument("--train-fraction", type=float, default=config.TRAIN_FRACTION)
    p.add_argument("--subset-seed", type=int, default=config.SUBSET_SEED)
    args = p.parse_args()
    config.set_train_subset(args.train_fraction, args.subset_seed)
    if args.smoke:
        _smoke_test()
        return
    active = resolve_active_split()
    stats_path = config.get_dual_norm_stats_path()
    scaler = build_dual_scaler(
        active["train"], config.DUAL_DATA_DIR, stats_path=stats_path, recompute=args.recompute_norm
    )
    print(
        f"norm stats → {stats_path}\n"
        f"Fc=[{scaler.force_min['Fc']:.4f}, {scaler.force_max['Fc']:.4f}] "
        f"Ft=[{scaler.force_min['Ft']:.4f}, {scaler.force_max['Ft']:.4f}]\n"
        f"Vc=[{scaler.vib_min['Vc']:.4g}, {scaler.vib_max['Vc']:.4g}] "
        f"Vt=[{scaler.vib_min['Vt']:.4g}, {scaler.vib_max['Vt']:.4g}]"
    )


if __name__ == "__main__":
    main()
