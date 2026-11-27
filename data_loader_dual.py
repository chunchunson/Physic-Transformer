# -*- coding: utf-8 -*-
"""
data_loader_dual.py — Processed_dual 双速率滑窗 Dataset / DataLoader

约定：
1) 划分：Dataset/Processed_dual/split_dual.json（train / val / test）
2) 归一化：仅用 train 统计 Fx / vib_x（及 α_p 用全局实验范围）
3) 力窗口：1500 上下文 + 500 未来真值（只做损失，不进网络），滑窗 500
4) 振动：只取与这 0.15 s 上下文对齐的实测片段
5) ratio = round(fs_vib / fs_fc)，常见 1 或 2；batch 内 pad 到本 batch 最大 vib 长
"""

from __future__ import annotations

import argparse
import json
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
from formulas import window_physics_refs
from scaler import FeatureScaler


def load_dual_split(path: Path | None = None) -> Dict[str, List[str]]:
    p = Path(path) if path is not None else config.DUAL_SPLIT_JSON
    data = json.loads(p.read_text(encoding="utf-8"))
    return {
        "train": list(data["train"]),
        "val": list(data["val"]),
        "test": list(data["test"]),
    }


def dual_npz_path(data_dir: Path, file_name: str) -> Path:
    p = data_dir / f"{file_name}_dual.npz"
    if p.exists():
        return p
    raise FileNotFoundError(f"缺少双速率文件: {p}")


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
    fx: np.ndarray,
    t_vib: np.ndarray,
    vib_x: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """从整段稳态信号上切出已选定的 2 秒窗。滤波仍是整段上做过的。"""
    t0, t1 = steady_2s_window_s(file_name)
    m_fc = (t_fc >= t0) & (t_fc <= t1)
    m_vib = (t_vib >= t0) & (t_vib <= t1)
    n_fc = int(m_fc.sum())
    n_vib = int(m_vib.sum())
    if n_fc < 10 or n_vib < 10:
        raise ValueError(f"{file_name}: 2s 窗内点数过少 fc={n_fc} vib={n_vib}")
    return t_fc[m_fc], fx[m_fc], t_vib[m_vib], vib_x[m_vib], float(t1 - t0)


def infer_ratio(fs_fc: float, fs_vib: float, n_fc: int, n_vib: int) -> int:
    r = int(round(float(fs_vib) / float(fs_fc))) if fs_fc > 0 else 1
    if r < 1:
        r = 1
    # 长度比作兜底校正（避免 fs 浮点导致误判）
    if n_fc > 0:
        r_len = int(round(n_vib / n_fc))
        if r_len >= 1 and abs(r_len - r) >= 1:
            r = r_len
    return max(1, r)


def compute_dual_norm_stats(
    train_files: List[str],
    data_dir: Path,
) -> Dict:
    """仅基于 train 的 2 秒稳态段统计 Fx / vib_x（防泄露）。"""
    fx_chunks: List[np.ndarray] = []
    vib_chunks: List[np.ndarray] = []
    per_file: Dict[str, Dict] = {}

    for name in train_files:
        d = np.load(dual_npz_path(data_dir, name))
        t_fc, fx, t_vib, vx, _ = crop_to_steady_2s(
            name,
            np.asarray(d["t_fc"], dtype=np.float64),
            np.asarray(d["Fx"], dtype=np.float64),
            np.asarray(d["t_vib"], dtype=np.float64),
            np.asarray(d["vib_x"], dtype=np.float64),
        )
        fx_chunks.append(fx)
        vib_chunks.append(vx)
        per_file[name] = {
            "Fx": {"min": float(fx.min()), "max": float(fx.max()), "n": int(len(fx))},
            "vib_x": {"min": float(vx.min()), "max": float(vx.max()), "n": int(len(vx))},
            "fs_fc": float(np.asarray(d["fs_fc"]).reshape(-1)[0]),
            "fs_vib": float(np.asarray(d["fs_vib"]).reshape(-1)[0]),
        }

    all_fx = np.concatenate(fx_chunks)
    all_vx = np.concatenate(vib_chunks)
    stats = {
        "computed_from": "train split, steady 2s windows only (Processed_dual)",
        "data_dir": str(data_dir),
        "train_files": train_files,
        "F_c": {
            "F_C_MIN": float(all_fx.min()),
            "F_C_MAX": float(all_fx.max()),
            "mean": float(all_fx.mean()),
            "std": float(all_fx.std()),
        },
        "vibration": {
            "x": {
                "min": float(all_vx.min()),
                "max": float(all_vx.max()),
                "mean": float(all_vx.mean()),
                "std": float(all_vx.std()),
            },
            # y/z 占位，与 FeatureScaler 接口兼容；当前建模不用
            "y": {"min": -1.0, "max": 1.0, "mean": 0.0, "std": 1.0},
            "z": {"min": -1.0, "max": 1.0, "mean": 0.0, "std": 1.0},
        },
        "per_file": per_file,
    }
    return stats


def save_dual_norm_stats(stats: Dict, path: Path | None = None) -> Path:
    out = Path(path) if path is not None else config.DUAL_NORM_STATS_JSON
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def build_dual_scaler(
    train_files: List[str],
    data_dir: Path,
    stats_path: Path | None = None,
    *,
    recompute: bool = False,
) -> FeatureScaler:
    """data load and normalization"""
    path = Path(stats_path) if stats_path is not None else config.DUAL_NORM_STATS_JSON
    if path.exists() and not recompute:
        return FeatureScaler.from_norm_stats_json(path)
    stats = compute_dual_norm_stats(train_files, data_dir)
    save_dual_norm_stats(stats, path)
    return FeatureScaler(norm_stats=stats)


def context_physics_norm(feed_um: float, ap_um: float, f_mean_n: float):
    """窗口参考应变、温度 → 编码器使用的 [0,1] 值，以及物理温度。"""
    eps, temp = window_physics_refs(feed_um, ap_um, f_mean_n)
    return (
        float(config.eps_unit_from_phys(eps)),
        float(config.temp_unit_from_phys(temp)),
        float(temp),
    )


class DualSeq2SeqDataset(Dataset):
    """力时间轴滑窗。未来力只作标签；振动只对齐上下文。"""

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
    ) -> None:
        self.data_dir = Path(data_dir)
        self.scaler = scaler
        self.context_len = int(context_len)
        self.pred_len = int(pred_len)
        self.total_len = self.context_len + self.pred_len
        self.slide_step = int(slide_step)
        self.use_augmentation = use_augmentation
        self.crop_steady_2s = crop_steady_2s
        self.aug_probability = aug_probability
        self.aug_noise_std = 0.01
        self.samples: List[Dict] = []

        for file_name in file_names:
            self.samples.extend(
                self._file_to_samples(file_name, cutting_params)
            )

        print(
            f"[DualSeq2SeqDataset] files={len(file_names)}, "
            f"samples={len(self.samples)}, "
            f"ctx={self.context_len}, pred={self.pred_len}, slide={self.slide_step}"
        )

    def _augment(self, fx: np.ndarray) -> np.ndarray:
        if not self.use_augmentation:
            return fx
        out = fx.copy()
        if np.random.rand() < self.aug_probability:
            out += np.random.normal(0, self.aug_noise_std, size=out.shape).astype(np.float32)
            out = np.clip(out, -1.5, 1.5)
        return out

    def _file_to_samples(
        self,
        file_name: str,
        cutting_params: Dict[str, Dict[str, float]],
    ) -> List[Dict]:
        path = dual_npz_path(self.data_dir, file_name)
        d = np.load(path)
        t_fc = np.asarray(d["t_fc"], dtype=np.float64)
        fx = np.asarray(d[config.USE_FORCE_CHANNEL], dtype=np.float64)
        t_vib = np.asarray(d["t_vib"], dtype=np.float64)
        vib_x = np.asarray(d[config.USE_VIB_CHANNEL], dtype=np.float64)
        fs_fc = float(np.asarray(d["fs_fc"]).reshape(-1)[0])
        fs_vib = float(np.asarray(d["fs_vib"]).reshape(-1)[0])

        n_fc = min(len(t_fc), len(fx))
        n_vib = min(len(t_vib), len(vib_x))
        if n_fc < self.total_len:
            return []

        t_fc = t_fc[:n_fc]
        fx = fx[:n_fc]
        t_vib = t_vib[:n_vib]
        vib_x = vib_x[:n_vib]
        if self.crop_steady_2s:
            t_fc, fx, t_vib, vib_x, _ = crop_to_steady_2s(
                file_name, t_fc, fx, t_vib, vib_x
            )
            n_fc = len(t_fc)
            n_vib = len(t_vib)
            if n_fc < self.total_len:
                return []

        ratio = infer_ratio(fs_fc, fs_vib, n_fc, n_vib)
        # 振动只需盖住每个窗口的 0.15 s 上下文
        max_start = n_fc - self.total_len
        max_by_vib = (n_vib // ratio) - self.context_len
        max_start = min(max_start, max_by_vib)
        if max_start < 0:
            return []

        try:
            params = cutting_params[file_name]
        except KeyError:
            params = resolve_cutting_params(
                strip_abnormal_mark(file_name), cutting_params
            )

        alpha_p = float(params["alpha_p"])
        n_rpm = float(params["n"])
        v_f = float(params["v_f"])
        exp_group = experiment_stem(file_name)

        dt_fc = float(np.median(np.diff(t_fc))) if n_fc > 1 else 1.0 / fs_fc

        target_r = int(config.VIB_RATIO_MODEL)
        out: List[Dict] = []
        for start in range(0, max_start + 1, self.slide_step):
            end = start + self.total_len
            if end > n_fc:
                continue
            # 振动按力窗口起点对齐，只覆盖上下文，不取未来力对应的振动。
            vib_i0 = int(np.searchsorted(t_vib, t_fc[start], side="left"))
            vib_i1 = vib_i0 + self.context_len * ratio
            if vib_i0 < 0 or vib_i1 > n_vib:
                continue
            vib_seg = self.scaler.normalize_vib(
                vib_x[vib_i0:vib_i1], "x"
            ).astype(np.float32)
            if ratio == target_r:
                vib_model = vib_seg
            elif ratio == 1 and target_r == 2:
                vib_model = np.repeat(vib_seg, 2).astype(np.float32)
            else:
                raise ValueError(
                    f"{file_name}: 暂不支持 vib_ratio={ratio} → model_r={target_r}"
                )
            if len(vib_model) != self.context_len * target_r:
                continue

            seg_fx = self.scaler.normalize_F_c(fx[start:end]).astype(np.float32)

            # 增强放在 __getitem__，避免构建时只加一次固定噪声
            ctx_fx = seg_fx[: self.context_len]
            # 后面 0.05 s 真实力只给损失对照，不写回网络
            tgt_fx = seg_fx[self.context_len :]
            # 参考值只用过去 0.15 s 的真实力
            f_mean = float(np.mean(fx[start : start + self.context_len]))
            eps_u, temp_u, temp_k = context_physics_norm(v_f, alpha_p, f_mean)
            cl = self.context_len

            out.append(
                {
                    "F_c_ctx": ctx_fx,
                    "F_c_tgt": tgt_fx,
                    "vib_x_ctx": vib_model,
                    "eps_ctx": np.full(cl, eps_u, dtype=np.float32),
                    "T_ctx": np.full(cl, temp_u, dtype=np.float32),
                    "T_ref_K": np.float32(temp_k),
                    "alpha_p": np.float32(self.scaler.normalize_alpha_p(alpha_p)),
                    "alpha_p_um": np.float32(alpha_p),
                    "n_rpm": np.float32(n_rpm),
                    "n_rpm_norm": np.float32(self.scaler.normalize_n_rpm(n_rpm)),
                    "v_f": np.float32(self.scaler.normalize_v_f(v_f)),
                    "v_f_mm_min": np.float32(v_f),
                    "dt": np.float32(dt_fc),
                    "fs_fc": np.float32(fs_fc),
                    "fs_vib": np.float32(fs_vib),
                    "vib_ratio": np.int64(ratio),
                    "vib_ratio_model": np.int64(target_r),
                    "file_name": file_name,
                    "experiment_group": exp_group,
                    "start_idx": int(start),
                    "vib_start_idx": int(vib_i0),
                }
            )
        return out

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        s = self.samples[idx]
        ctx_fx = self._augment(s["F_c_ctx"].astype(np.float32, copy=True))
        return {
            "F_c_ctx": torch.from_numpy(ctx_fx),
            "F_c_tgt": torch.from_numpy(s["F_c_tgt"]),
            "vib_x_ctx": torch.from_numpy(s["vib_x_ctx"]),
            "eps_ctx": torch.from_numpy(s["eps_ctx"]),
            "T_ctx": torch.from_numpy(s["T_ctx"]),
            "T_ref_K": torch.tensor([s["T_ref_K"]], dtype=torch.float32),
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
    """振动长度已统一为 context*VIB_RATIO_MODEL；仍保留 mask 以兼容。"""
    max_vib = max(int(b["vib_x_ctx"].numel()) for b in batch)
    B = len(batch)
    vib = torch.zeros(B, max_vib, dtype=torch.float32)
    mask = torch.zeros(B, max_vib, dtype=torch.float32)
    for i, b in enumerate(batch):
        n = int(b["vib_x_ctx"].numel())
        vib[i, :n] = b["vib_x_ctx"]
        mask[i, :n] = 1.0

    def stack(key: str) -> torch.Tensor:
        return torch.stack([b[key] for b in batch], dim=0)

    return {
        "F_c_ctx": stack("F_c_ctx"),
        "F_c_tgt": stack("F_c_tgt"),
        "vib_x_ctx": vib,
        "vib_ctx_mask": mask,
        "eps_ctx": stack("eps_ctx"),
        "T_ctx": stack("T_ctx"),
        "T_ref_K": stack("T_ref_K"),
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
        "vib_start_idx": torch.tensor(
            [b["vib_start_idx"] for b in batch], dtype=torch.int64
        ),
    }


def create_dataloaders_dual(
    data_dir: Path | None = None,
    split_json: Path | None = None,
    *,
    recompute_norm: bool = False,
    batch_size: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, FeatureScaler]:
    data_dir = Path(data_dir) if data_dir is not None else config.DUAL_DATA_DIR
    split = load_dual_split(split_json)
    cutting_params = load_cutting_parameters(Path(config.CUTTING_PARAMS_FILE))
    scaler = build_dual_scaler(
        split["train"], data_dir, recompute=recompute_norm
    )

    bs = int(batch_size if batch_size is not None else config.BATCH_SIZE_DUAL)
    cl = config.CONTEXT_LEN_FC
    pl = config.PRED_LEN_FC

    train_ds = DualSeq2SeqDataset(
        split["train"],
        cutting_params,
        data_dir,
        scaler,
        context_len=cl,
        pred_len=pl,
        slide_step=config.TRAIN_SLIDE_STEP_FC,
        use_augmentation=True,
        crop_steady_2s=True,
    )
    val_ds = DualSeq2SeqDataset(
        split["val"],
        cutting_params,
        data_dir,
        scaler,
        context_len=cl,
        pred_len=pl,
        slide_step=config.INFER_STRIDE_FC,
        use_augmentation=False,
        crop_steady_2s=True,
    )
    test_ds = DualSeq2SeqDataset(
        split["test"],
        cutting_params,
        data_dir,
        scaler,
        context_len=cl,
        pred_len=pl,
        slide_step=config.INFER_STRIDE_FC,
        use_augmentation=False,
        crop_steady_2s=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        collate_fn=collate_dual_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=bs,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=collate_dual_batch,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=bs,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=collate_dual_batch,
    )
    return train_loader, val_loader, test_loader, scaler


def _smoke_test() -> None:
    train_loader, val_loader, test_loader, scaler = create_dataloaders_dual(
        recompute_norm=True
    )
    print(
        f"scaler Fx=[{scaler.F_c_min:.4f}, {scaler.F_c_max:.4f}] "
        f"vib_x=[{scaler.vib_min['x']:.4g}, {scaler.vib_max['x']:.4g}]"
    )
    print(
        f"n_batches train/val/test = "
        f"{len(train_loader)}/{len(val_loader)}/{len(test_loader)}"
    )
    batch = next(iter(train_loader))
    print(
        "batch shapes:",
        {k: tuple(v.shape) for k, v in batch.items() if torch.is_tensor(v)},
    )
    ratios = batch["vib_ratio"].view(-1).tolist()
    print("batch vib_ratio:", ratios)
    # ratio=1 → vib_len=1500; ratio=2 → 3000；pad 后为 batch 最大
    assert batch["F_c_ctx"].shape[-1] == config.CONTEXT_LEN_FC
    assert batch["F_c_tgt"].shape[-1] == config.PRED_LEN_FC
    assert batch["vib_x_ctx"].shape[-1] == (
        config.CONTEXT_LEN_FC * config.VIB_RATIO_MODEL
    )
    assert batch["vib_x_ctx"].shape[0] == batch["F_c_ctx"].shape[0]
    print("smoke OK")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="双速率 Dataset 冒烟 / 写归一化统计")
    p.add_argument("--smoke", action="store_true", help="构建 loader 并打印一个 batch")
    p.add_argument("--recompute-norm", action="store_true")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    if args.smoke:
        _smoke_test()
        return
    split = load_dual_split()
    scaler = build_dual_scaler(
        split["train"], config.DUAL_DATA_DIR, recompute=args.recompute_norm
    )
    print(
        f"norm stats → {config.DUAL_NORM_STATS_JSON}\n"
        f"Fx=[{scaler.F_c_min:.4f}, {scaler.F_c_max:.4f}] "
        f"vib_x=[{scaler.vib_min['x']:.4g}, {scaler.vib_max['x']:.4g}]"
    )


if __name__ == "__main__":
    main()
