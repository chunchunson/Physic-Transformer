# -*- coding: utf-8 -*-
"""
train_transformer_dual.py — 双速率 c/t 双通道 Seq2Seq 训练（1500→50 @ 10 kHz）
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.optim as optim

import config
from data_loader_dual import FORCE_NPZ_KEYS, VIB_NPZ_KEYS, create_dataloaders_dual
from diagnose_transformer_dual import (
    DiagnosisAbort,
    append_epoch_log,
    assert_finite_grad,
    assert_finite_loss,
    check_epoch_health,
    run_preflight,
)
from loss import L_total
from model_transformer_dual import PINN_Transformer_Dual, count_parameters
from scaler import FORCE_CHANNELS, VIB_CHANNELS, FeatureScaler

_REPO_ROOT = Path(__file__).parent


def _safe_torch_save(obj, path: Path) -> None:
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    tmp_path.write_bytes(buffer.getvalue())
    if path.exists():
        path.unlink()
    tmp_path.replace(path)


def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _batch_dt(batch) -> float | None:
    dt = batch.get("dt")
    if dt is None:
        return None
    return float(dt.reshape(-1)[0].item()) if isinstance(dt, torch.Tensor) else float(dt)


def _compute_loss(
    model,
    batch,
    epoch: int,
    scaler: FeatureScaler,
    tf_ratio: float | None = None,
):
    del tf_ratio
    force_pred, eps_unit, T_unit, epsilon_dot = model(batch, tf_ratio=1.0)
    epsilon_pred_abs = config.eps_phys_from_unit(eps_unit) if eps_unit is not None else None
    force_regen = regen_mask = None
    if model.use_regen:
        force_regen = model.regen_force(batch)
        valid = batch.get("force_valid")
        if valid is not None:
            # 被屏蔽的样本没有历史力，再生关系无定义，不参与残差损失。
            regen_mask = valid.reshape(-1, 1).expand(-1, force_pred.size(1))
    loss, losses_dict = L_total(
        force_pred=force_pred,
        epsilon_pred=epsilon_pred_abs,
        epsilon_pred_norm=eps_unit,
        T_pred=T_unit,
        force_true=batch["force_tgt"],
        alpha_p_um=batch["alpha_p_um"].squeeze(-1),
        n_rpm=batch["n_rpm"].squeeze(-1),
        v_f_mm_min=batch["v_f_mm_min"].squeeze(-1),
        loss_mask=None,
        dt=_batch_dt(batch),
        use_variance_penalty=config.HYPERPARAMS.get("use_variance_penalty", False),
        epoch=epoch,
        force_min=scaler.force_min,
        force_max=scaler.force_max,
        epsilon_dot=epsilon_dot,
        T_ref_K=batch["T_ref_K"].squeeze(-1) if "T_ref_K" in batch else None,
        force_regen=force_regen,
        regen_mask=regen_mask,
    )
    return loss, losses_dict, force_pred


def _physics_compliance_score(ld: dict) -> float:
    return float(ld.get("physics", 0.0)) + float(ld.get("strain", 0.0)) + float(ld.get("temp", 0.0)) + float(ld.get("regen", 0.0))


def _metric_from_breakdown(ld: dict, metric: str) -> float:
    return float(ld.get("data" if metric == "data" else "total", float("inf")))


def _phys_to_data_ratio(ld: dict) -> float:
    w_data = float(ld.get("w_data", 0.0))
    w_phys = float(ld.get("w_physics", 0.0)) + float(ld.get("w_strain", 0.0)) + float(ld.get("w_temp", 0.0))
    w_phys += float(ld.get("w_regen", 0.0))
    return w_phys / max(w_data, 1e-12)


def _enrich_loss_breakdown(ld: dict) -> dict:
    enriched = dict(ld)
    enriched["phys_to_data_ratio"] = _phys_to_data_ratio(ld)
    return enriched


def _format_loss_breakdown(ld: dict) -> str:
    total = float(ld.get("total", 0.0))
    ratio = ld.get("phys_to_data_ratio", _phys_to_data_ratio(ld))
    return (
        f"raw[data={ld.get('data', 0):.6f} (Fc={ld.get('data_fc', 0):.6f} Ft={ld.get('data_ft', 0):.6f}) "
        f"phys={ld.get('physics', 0):.4f} strain={ld.get('strain', 0):.6f} temp={ld.get('temp', 0):.6f} regen={ld.get('regen', 0):.6f}] | "
        f"w[data={ld.get('w_data', 0):.6f} phys={ld.get('w_physics', 0):.5f} "
        f"strain={ld.get('w_strain', 0):.6f} temp={ld.get('w_temp', 0):.6f} regen={ld.get('w_regen', 0):.6f}] | "
        f"phys/data={ratio:.2f} | total={total:.6f}"
    )


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def _as_numpy(x) -> np.ndarray:
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2))) if y_true.size else float("nan")


def _nanmean_safe(vals) -> float:
    values = np.asarray(vals)
    ok = values[np.isfinite(values)]
    return float(np.mean(ok)) if ok.size else float("nan")


@torch.no_grad()
def validate(model, val_loader, epoch: int, scaler: FeatureScaler) -> Tuple[float, Dict, Dict[str, float | None]]:
    model.eval()
    losses = []
    loss_dicts = []
    y_true_all: list[np.ndarray] = []
    y_pred_all: list[np.ndarray] = []
    per_file: dict[str, dict[str, list[np.ndarray]]] = {}
    window_stats: list[np.ndarray] = []

    for batch in val_loader:
        batch = {k: v.to(config.device) if hasattr(v, "to") else v for k, v in batch.items()}
        loss, ld, force_pred = _compute_loss(model, batch, epoch, scaler)
        losses.append(loss.item())
        loss_dicts.append(ld)

        y_true = batch["force_tgt"].detach().cpu().numpy()  # [B, pl, 2]
        y_pred = force_pred.detach().cpu().numpy()
        pl = y_true.shape[1]
        y_true_all.append(y_true.reshape(-1, 2))
        y_pred_all.append(y_pred.reshape(-1, 2))

        last_ctx = batch["force_ctx"][:, -1:, :].detach().cpu().numpy()  # [B, 1, 2]
        last_n = _as_numpy(scaler.denormalize_force(batch["force_ctx"][:, -1:, :]))
        batch_arrays = {
            "yt": y_true,
            "yp": y_pred,
            "yper": np.repeat(last_ctx, pl, axis=1),
            "tn": _as_numpy(scaler.denormalize_force(batch["force_tgt"])),
            "pn": _as_numpy(scaler.denormalize_force(force_pred)),
            "pern": np.repeat(last_n, pl, axis=1),
        }
        tn, pn = batch_arrays["tn"], batch_arrays["pn"]
        with np.errstate(invalid="ignore", over="ignore"):
            s_pred = np.std(pn, axis=1)
            s_true = np.std(tn, axis=1)
        valid = (
            np.isfinite(tn).all(axis=1) & np.isfinite(pn).all(axis=1)
            & np.isfinite(s_true) & np.isfinite(s_pred)
            & (s_true >= 1e-6) & (s_pred >= 1e-8)
        )
        true_windows = tn.swapaxes(1, 2)[valid]
        pred_windows = pn.swapaxes(1, 2)[valid]
        true_ac = (true_windows - true_windows.mean(axis=1, keepdims=True)) / s_true[valid, None]
        pred_ac = (pred_windows - pred_windows.mean(axis=1, keepdims=True)) / s_pred[valid, None]
        corr = np.full_like(s_true, np.nan)
        corr[valid] = np.clip(np.mean(true_ac * pred_ac, axis=1), -1.0, 1.0)
        window_stats.append(np.stack((s_pred, s_true, corr), axis=-1))

        file_names = batch.get("file_name")
        if file_names is None:
            file_names = ["__unknown__"] * y_true.shape[0]
        for i, fn in enumerate(file_names):
            bucket = per_file.setdefault(str(fn), {key: [] for key in batch_arrays})
            for key, values in batch_arrays.items():
                bucket[key].append(values[i])

    avg = float(np.mean(losses)) if losses else float("inf")
    keys = loss_dicts[0].keys() if loss_dicts else []
    avg_dict = {k: float(np.mean([d[k] for d in loss_dicts])) for k in keys}

    if y_true_all:
        file_metrics = []
        for bucket in per_file.values():
            yt, yp, yper, tn, pn, pern = (
                np.concatenate(bucket[key], axis=0)
                for key in ("yt", "yp", "yper", "tn", "pn", "pern")
            )
            file_metrics.append({
                "r2_fc": _r2_score(yt[:, 0], yp[:, 0]),
                "r2_ft": _r2_score(yt[:, 1], yp[:, 1]),
                "per_r2_fc": _r2_score(yt[:, 0], yper[:, 0]),
                "per_r2_ft": _r2_score(yt[:, 1], yper[:, 1]),
                "rmse_fc": _rmse(tn[:, 0], pn[:, 0]),
                "rmse_ft": _rmse(tn[:, 1], pn[:, 1]),
                "rmse_per_fc": _rmse(tn[:, 0], pern[:, 0]),
                "rmse_per_ft": _rmse(tn[:, 1], pern[:, 1]),
            })
        file_means = {
            key: _nanmean_safe([scores[key] for scores in file_metrics])
            for key in file_metrics[0]
        }
        r2_fc, r2_ft = file_means["r2_fc"], file_means["r2_ft"]
        per_r2_fc, per_r2_ft = file_means["per_r2_fc"], file_means["per_r2_ft"]
        rmse_fc, rmse_ft = file_means["rmse_fc"], file_means["rmse_ft"]
        rmse_per_fc, rmse_per_ft = file_means["rmse_per_fc"], file_means["rmse_per_ft"]
        val_r2 = _nanmean_safe([r2_fc, r2_ft])
        persist_r2 = _nanmean_safe([per_r2_fc, per_r2_ft])
        delta_r2 = float(val_r2 - persist_r2) if np.isfinite(val_r2) and np.isfinite(persist_r2) else float("nan")
        rmse = _nanmean_safe([rmse_fc, rmse_ft])
        rmse_persist = _nanmean_safe([rmse_per_fc, rmse_per_ft])

        yt_all = np.concatenate(y_true_all, axis=0)
        yp_all = np.concatenate(y_pred_all, axis=0)
        pooled_val_r2 = _nanmean_safe([
            _r2_score(yt_all[:, 0], yp_all[:, 0]),
            _r2_score(yt_all[:, 1], yp_all[:, 1]),
        ])
        pred_std = float(min(np.std(yp_all[:, 0]), np.std(yp_all[:, 1])))
        metrics = {
            "val_r2": val_r2,
            "pooled_val_r2": pooled_val_r2,
            "val_r2_fc": r2_fc,
            "val_r2_ft": r2_ft,
            "persist_r2": persist_r2,
            "delta_r2": delta_r2,
            "pred_std": pred_std,
            "rmse": rmse,
            "rmse_fc": rmse_fc,
            "rmse_ft": rmse_ft,
            "rmse_persist": rmse_persist,
            "rmse_persist_fc": rmse_per_fc,
            "rmse_persist_ft": rmse_per_ft,
        }
    else:
        metrics = {
            k: float("nan")
            for k in (
                "val_r2", "pooled_val_r2", "val_r2_fc", "val_r2_ft", "persist_r2", "delta_r2",
                "pred_std", "rmse", "rmse_fc", "rmse_ft", "rmse_persist",
                "rmse_persist_fc", "rmse_persist_ft",
            )
        }
    stats = np.concatenate(window_stats, axis=0) if window_stats else np.empty((0, 2, 3))
    for idx, ch in enumerate(("fc", "ft")):
        s_pred, s_true, corr = stats[:, idx, :].T
        mean_pred = _nanmean_safe(s_pred)
        mean_true = _nanmean_safe(s_true)
        mean_corr = _nanmean_safe(corr)
        ratio = None
        if not np.isfinite(s_pred).all():
            ratio = float("nan")
        elif np.isfinite(mean_pred) and np.isfinite(mean_true) and mean_true >= 1e-6:
            ratio = mean_pred / mean_true
        metrics[f"win_pred_std_{ch}"] = mean_pred if np.isfinite(mean_pred) else None
        metrics[f"win_true_std_{ch}"] = mean_true if np.isfinite(mean_true) else None
        metrics[f"win_std_ratio_{ch}"] = ratio
        metrics[f"win_ac_corr_{ch}"] = mean_corr if np.isfinite(mean_corr) else None
    return avg, avg_dict, metrics


def _build_lr_scheduler(optimizer, steps_per_epoch: int):
    lr = float(config.HYPERPARAMS["lr"])
    min_lr = float(config.HYPERPARAMS.get("min_lr", 1e-5))
    warmup_epochs = float(config.HYPERPARAMS.get("warmup_epochs", 2))
    warmup_start_factor = float(config.HYPERPARAMS.get("warmup_start_factor", 0.1))
    cosine_epochs = float(config.HYPERPARAMS.get("cosine_epochs", 40))
    warmup_steps = max(1, int(round(warmup_epochs * steps_per_epoch))) if warmup_epochs > 0 else 0
    cosine_steps = max(1, int(round(cosine_epochs * steps_per_epoch)))
    min_factor = min(max(min_lr / max(lr, 1e-12), 0.0), 1.0)
    start_factor = min(max(warmup_start_factor, 1e-6), 1.0)

    def lr_lambda(step):
        if warmup_steps > 0 and step < warmup_steps:
            return start_factor + (1.0 - start_factor) * (step / warmup_steps)
        if step < warmup_steps + cosine_steps:
            progress = (step - warmup_steps) / cosine_steps
            return min_factor + 0.5 * (1.0 - min_factor) * (1.0 + math.cos(math.pi * progress))
        return min_factor

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train(*, skip_diagnose: bool = False, seed: int = 42) -> None:
    print("=" * 70)
    print(
        f"PINN-Transformer Dual (c/t 双通道) 训练"
        f"（{config.CONTEXT_LEN_FC}→{config.PRED_LEN_FC}，滑窗 {config.TRAIN_SLIDE_STEP_FC}）"
    )
    print("=" * 70)
    config.print_config_dual()

    set_seed(seed)
    run_name = config.get_run_name()
    output_dir = config.get_checkpoint_dir(_REPO_ROOT)
    config.ensure_new(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"训练模式：{config.training_mode()}，输出目录：{output_dir}")

    model = PINN_Transformer_Dual().to(config.device)
    print(f"参数量：{count_parameters(model):,}")

    train_loader, val_loader, test_loader, scaler = create_dataloaders_dual()
    active_split = getattr(train_loader.dataset, "active_split", None)
    if isinstance(active_split, dict):
        train_files_used = list(active_split.get("train", []))
        train_groups_used = list(active_split.get("train_groups", []))
    else:
        train_files_used = list(getattr(train_loader.dataset, "file_names", []))
        train_groups_used = list(getattr(train_loader.dataset, "experiment_groups", []))
    if skip_diagnose:
        print("[WARN] 已跳过开训诊断")
    else:
        run_preflight(model, train_loader, val_loader, scaler, save_dir=output_dir)

    steps_per_epoch = max(len(train_loader), 1)
    param_groups = [{"params": [p for n, p in model.named_parameters() if n != "regen_coef"]}]
    if model.use_regen:
        param_groups.append({
            "params": [model.regen_coef],
            "lr": config.HYPERPARAMS["lr"] * config.REGEN_LR_SCALE,
            "weight_decay": 0.0,
        })
    optimizer = optim.AdamW(
        param_groups,
        lr=config.HYPERPARAMS["lr"],
        weight_decay=float(config.HYPERPARAMS.get("weight_decay", 0.0)),
    )
    scheduler = _build_lr_scheduler(optimizer, steps_per_epoch)
    warmup_epochs = float(config.HYPERPARAMS.get("warmup_epochs", 2))
    cosine_epochs = float(config.HYPERPARAMS.get("cosine_epochs", 40))
    warmup_steps = max(1, int(round(warmup_epochs * steps_per_epoch))) if warmup_epochs > 0 else 0
    cosine_steps = max(1, int(round(cosine_epochs * steps_per_epoch)))
    print(
        f"训练样本：{len(train_loader.dataset)}，验证：{len(val_loader.dataset)}，"
        f"测试：{len(test_loader.dataset)}"
    )
    print(
        f"每 epoch {steps_per_epoch} batch，"
        f"warmup={warmup_steps} 步，cosine={cosine_steps} 步，"
        f"peak/min lr={float(config.HYPERPARAMS['lr']):.3g}/{float(config.HYPERPARAMS.get('min_lr', 1e-5)):.3g}"
    )
    print(
        f"力范围：Fc=[{scaler.force_min['Fc']:.4f}, {scaler.force_max['Fc']:.4f}] N, "
        f"Ft=[{scaler.force_min['Ft']:.4f}, {scaler.force_max['Ft']:.4f}] N"
    )
    print(
        f"振范围：Vc=[{scaler.vib_min['Vc']:.4g}, {scaler.vib_max['Vc']:.4g}], "
        f"Vt=[{scaler.vib_min['Vt']:.4g}, {scaler.vib_max['Vt']:.4g}]"
    )

    window_metric_keys = (
        "win_pred_std_fc", "win_pred_std_ft", "win_std_ratio_fc", "win_std_ratio_ft",
        "win_ac_corr_fc", "win_ac_corr_ft",
    )
    spec = config.get_ablation_spec()
    force_mask_p = float(config.HYPERPARAMS.get("force_mask_p", config.FORCE_MASK_P))
    physics_model = config.HYPERPARAMS.get("physics_force_model", config.PHYSICS_FORCE_MODEL)
    calibration = None
    if physics_model == "micro_turning_dual":
        if spec["use_phys_loss"] or config.train_fraction() < 1.0:
            calibration = config.get_dual_physics_calibration()
    elif spec["use_phys_loss"]:
        calibration = config.get_physics_calibration()
    history = {
        "run_name": run_name,
        "training_mode": config.training_mode(),
        "ablation_mode": spec["ablation_mode"],
        "model": "PINN_Transformer_Dual",
        "train_losses": [],
        "val_losses": [],
        "train_data_losses": [],
        "val_data_losses": [],
        "val_r2_scores": [],
        "val_pooled_r2_scores": [],
        "val_r2_fc_scores": [],
        "val_r2_ft_scores": [],
        "val_persist_r2_scores": [],
        "val_delta_r2_vs_persist": [],
        "val_rmse_h005": [],
        "val_rmse_fc_h005": [],
        "val_rmse_ft_h005": [],
        "val_rmse_persist_h005": [],
        **{f"val_{key}": [] for key in window_metric_keys},
        "train_loss_breakdown": [],
        "val_loss_breakdown": [],
        "tf_ratio_history": [],
        "lr_history": [],
        "regen_coef_history": [],
        "grad_clip_frac_history": [],
        "best_metric": config.get_selection_metric(),
        "best_epoch": 0,
        "best_val_loss": float("inf"),
        "best_epoch_data": 0,
        "best_val_data_loss": float("inf"),
        "best_epoch_data_all": 0,
        "best_val_data_loss_all": float("inf"),
        "best_epoch_total": 0,
        "best_val_total_loss": float("inf"),
        "best_epoch_physics": 0,
        "best_val_physics_compliance": float("inf"),
        "config": dict(config.HYPERPARAMS),
        "scaler": scaler.to_dict(),
        "dual": {
            "schema_version": config.DUAL_SCHEMA_VERSION,
            **spec,
            "edot_source": "kinematic" if spec["use_phys_heads"] else "none",
            "force_mask_p": force_mask_p,
            "context_len": config.CONTEXT_LEN_FC,
            "pred_len": config.PRED_LEN_FC,
            "slide_step": config.TRAIN_SLIDE_STEP_FC,
            "infer_stride": config.INFER_STRIDE_FC,
            "decoder_mode": "residual_anchor",
            "arch": config.MODEL_ARCH,
            "patch_size_fc": config.PATCH_SIZE_FC,
            "spindle_harmonics": config.SPINDLE_HARMONICS,
            "d_model": config.D_MODEL,
            "nhead": config.NHEAD,
            "num_layers": config.NUM_LAYERS,
            "dim_ff": config.DIM_FF,
            "physics_force_model": physics_model,
            "physics_calibration": calibration,
            "train_fraction": config.train_fraction(),
            "subset_seed": config.subset_seed(),
            "n_train_groups": len(train_groups_used),
            "n_train_files": len(train_files_used),
            "train_groups": train_groups_used,
            "train_files": train_files_used,
            "train_seed": seed,
            "lambda_regen": config.get_lambda_regen(spec),
            "vib_ratio_model": config.VIB_RATIO_MODEL,
            "force_channels": list(FORCE_CHANNELS),
            "vib_channels": list(VIB_CHANNELS),
            "channel_map": {**FORCE_NPZ_KEYS, **VIB_NPZ_KEYS},
        },
    }
    checkpoint_metadata = {key: history[key] for key in (
        "dual", "run_name", "training_mode", "ablation_mode", "config", "scaler",
    )}
    selection_metric = config.get_selection_metric()
    es_metric = config.get_early_stopping_metric()
    mode = config.training_mode()
    physics_start = int(config.HYPERPARAMS.get("physics_curriculum_start", 15))
    select_from_epoch = physics_start if spec["use_phys_loss"] else 1
    history["select_from_epoch"] = select_from_epoch
    history["selection_rule"] = f"val {selection_metric}; eligible only if epoch>={select_from_epoch}"

    best_val_sel = float("inf")
    best_val_es = float("inf")
    best_val_data = float("inf")
    best_val_data_all = float("inf")
    best_val_total = float("inf")
    best_val_physics = float("inf")
    patience = 0
    es_patience = int(config.HYPERPARAMS["early_stopping_patience"])
    warmup_epochs_int = int(math.ceil(float(config.HYPERPARAMS.get("warmup_epochs", 0))))
    collapse_streak = {"Fc": 0, "Ft": 0}
    print(f"选模={selection_metric}，早停={es_metric}，patience={es_patience}，可竞争 epoch>={select_from_epoch}（mode={mode}）")

    diag_log_path = output_dir / "diagnosis_epoch.jsonl"

    t0 = time.time()
    for epoch in range(1, config.HYPERPARAMS["max_epochs"] + 1):
        model.train()
        tf_ratio = 1.0
        history["tf_ratio_history"].append(tf_ratio)
        batch_losses = []
        train_loss_dicts: list[dict] = []
        grad_norms: list[float] = []
        step_lrs: list[float] = []
        grad_clip = float(config.HYPERPARAMS["grad_clip"])

        for batch_i, batch in enumerate(train_loader):
            batch = {k: v.to(config.device) if hasattr(v, "to") else v for k, v in batch.items()}
            if force_mask_p > 0:
                bs = batch["force_ctx"].size(0)
                batch["force_valid"] = torch.rand((bs, 1, 1), device=batch["force_ctx"].device) >= force_mask_p
            optimizer.zero_grad()
            loss, ld, _ = _compute_loss(model, batch, epoch, scaler)
            assert_finite_loss(loss, epoch=epoch, batch_i=batch_i)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            gn_f = float(gn.item()) if torch.is_tensor(gn) else float(gn)
            assert_finite_grad(gn_f, epoch=epoch, batch_i=batch_i)
            step_lrs.append(float(optimizer.param_groups[0]["lr"]))
            optimizer.step()
            scheduler.step()
            batch_losses.append(loss.item())
            train_loss_dicts.append(ld)
            grad_norms.append(gn_f)

        epoch_lr = float(np.mean(step_lrs)) if step_lrs else float(optimizer.param_groups[0]["lr"])
        grad_clip_frac = float(np.mean([g > grad_clip for g in grad_norms])) if grad_norms else 0.0
        train_loss = float(np.mean(batch_losses))
        val_loss, val_dict, vm = validate(model, val_loader, epoch, scaler)
        train_avg_dict = (
            {k: float(np.mean([d[k] for d in train_loss_dicts])) for k in train_loss_dicts[0]}
            if train_loss_dicts
            else {}
        )
        train_data = float(train_avg_dict.get("data", train_loss))
        val_data = float(val_dict.get("data", val_loss))

        history["train_losses"].append(train_loss)
        history["val_losses"].append(val_loss)
        history["train_data_losses"].append(train_data)
        history["val_data_losses"].append(val_data)
        history["val_r2_scores"].append(vm["val_r2"])
        history["val_pooled_r2_scores"].append(vm["pooled_val_r2"])
        history["val_r2_fc_scores"].append(vm["val_r2_fc"])
        history["val_r2_ft_scores"].append(vm["val_r2_ft"])
        history["val_persist_r2_scores"].append(vm["persist_r2"])
        history["val_delta_r2_vs_persist"].append(vm["delta_r2"])
        history["val_rmse_h005"].append(vm["rmse"])
        history["val_rmse_fc_h005"].append(vm["rmse_fc"])
        history["val_rmse_ft_h005"].append(vm["rmse_ft"])
        history["val_rmse_persist_h005"].append(vm["rmse_persist"])
        history["train_loss_breakdown"].append(_enrich_loss_breakdown(train_avg_dict))
        history["val_loss_breakdown"].append(_enrich_loss_breakdown(val_dict))
        history["lr_history"].append(epoch_lr)
        history["grad_clip_frac_history"].append(grad_clip_frac)
        window_log = {}
        for key in window_metric_keys:
            value = vm[key]
            log_key = f"val_{key}"
            window_log[log_key] = value if value is not None and np.isfinite(value) else None
            history[log_key].append(window_log[log_key])

        if epoch > warmup_epochs_int:
            for ch in collapse_streak:
                ratio = vm[f"win_std_ratio_{ch.lower()}"]
                if ratio is not None and np.isfinite(ratio) and ratio < 0.25:
                    collapse_streak[ch] += 1
                else:
                    collapse_streak[ch] = 0

        mean_grad = float(np.mean(grad_norms)) if grad_norms else float("nan")
        diag_checks = check_epoch_health(
            epoch=epoch,
            train_ld=train_avg_dict,
            val_ld=val_dict,
            val_r2=vm["val_r2"],
            persist_r2=vm["persist_r2"],
            mean_grad_norm=mean_grad,
            force_pred_std=vm["pred_std"],
            win_std_ratio_fc=vm["win_std_ratio_fc"],
            win_std_ratio_ft=vm["win_std_ratio_ft"],
            win_ac_corr_fc=vm["win_ac_corr_fc"],
            win_ac_corr_ft=vm["win_ac_corr_ft"],
            warmup_epochs=warmup_epochs_int,
            collapse_streak=dict(collapse_streak),
        )
        append_epoch_log(
            diag_log_path,
            epoch,
            diag_checks,
            {
                "val_r2": vm["val_r2"],
                "pooled_val_r2": vm["pooled_val_r2"],
                "val_r2_fc": vm["val_r2_fc"],
                "val_r2_ft": vm["val_r2_ft"],
                "persist_r2": vm["persist_r2"],
                "delta_r2": vm["delta_r2"],
                "mean_grad_norm": mean_grad,
                "lr": epoch_lr,
                "grad_clip_frac": grad_clip_frac,
                **window_log,
            },
        )

        lam = config.get_lambdas(epoch)
        ratio_fc, ratio_ft, corr_fc, corr_ft = (
            "n/a" if value is None else f"{value:.3f}"
            for value in (
                window_log["val_win_std_ratio_fc"], window_log["val_win_std_ratio_ft"],
                window_log["val_win_ac_corr_fc"], window_log["val_win_ac_corr_ft"],
            )
        )
        print(
            f"Epoch {epoch:4d} | total train/val={train_loss:.6f}/{val_loss:.6f} | "
            f"data={train_data:.6f}/{val_data:.6f} | "
            f"R2={vm['val_r2']:.4f} (Fc={vm['val_r2_fc']:.4f}, Ft={vm['val_r2_ft']:.4f}, "
            f"persist={vm['persist_r2']:.4f}, Δ={vm['delta_r2']:+.4f}) | "
            f"RMSE Fc={vm['rmse_fc']:.4f}/{vm['rmse_persist_fc']:.4f} "
            f"Ft={vm['rmse_ft']:.4f}/{vm['rmse_persist_ft']:.4f} N | "
            f"lr={epoch_lr:.3g} clip={grad_clip_frac:.1%} | "
            f"win_ratio(Fc/Ft)={ratio_fc}/{ratio_ft} r_ac(Fc/Ft)={corr_fc}/{corr_ft} | "
            f"lam=[{lam['lambda_physics']:.4g},{lam['lambda_strain']:.4g},{lam['lambda_temp_range']:.4g}]"
        )
        print(f"  train | {_format_loss_breakdown(train_avg_dict)}")
        print(f"  val   | {_format_loss_breakdown(val_dict)}")
        if model.use_regen:
            coef = model.regen_coef.detach().cpu().tolist()
            history["regen_coef_history"].append(coef)
            print("  regen | " + " ".join(f"a{k + 1}(Fc/Ft)={c[0]:+.3f}/{c[1]:+.3f}" for k, c in enumerate(coef)))

        val_phys = _physics_compliance_score(val_dict)
        min_delta = config.HYPERPARAMS["early_stopping_min_delta"]
        sel_val = _metric_from_breakdown(val_dict, selection_metric)
        es_val = _metric_from_breakdown(val_dict, es_metric)
        eligible = epoch >= select_from_epoch
        save_best = eligible and (sel_val < best_val_sel - min_delta)
        improved_data = eligible and (val_data < best_val_data - min_delta)
        improved_total = eligible and (val_loss < best_val_total - min_delta)
        improved_phys = eligible and (val_phys < best_val_physics - min_delta)
        best_pt_path = output_dir / "best.pt"

        if val_data < best_val_data_all - min_delta:
            best_val_data_all = val_data
            history["best_epoch_data_all"] = epoch
            history["best_val_data_loss_all"] = best_val_data_all

        if epoch == select_from_epoch and spec["use_phys_loss"]:
            print(f"  >> 选模窗口开启：epoch>={select_from_epoch}，此后用 val {selection_metric} 竞争 best.pt")

        if improved_data:
            best_val_data = val_data
            history["best_epoch_data"] = epoch
            history["best_val_data_loss"] = best_val_data
        if improved_total:
            best_val_total = val_loss
            history["best_epoch_total"] = epoch
            history["best_val_total_loss"] = best_val_total
        if improved_phys:
            best_val_physics = val_phys
            history["best_epoch_physics"] = epoch
            history["best_val_physics_compliance"] = best_val_physics
        if save_best:
            best_val_sel = sel_val
            history["best_epoch"] = epoch
            history["best_val_loss"] = best_val_sel
        if eligible and es_val < best_val_es - min_delta:
            best_val_es = es_val
            patience = 0
        elif eligible and epoch > warmup_epochs_int:
            patience += 1
        if selection_metric != es_metric:
            print(f"  >> best selection ({selection_metric})={best_val_sel:.6f}, best early stop ({es_metric})={best_val_es:.6f}")

        print(
            f"  >> best_metric={selection_metric} | eligible={eligible} | "
            f"patience={patience}/{es_patience} | "
            f"phys={best_val_physics:.6f}@ep{history.get('best_epoch_physics', 0)} | "
            f"best_data={best_val_data:.6f}@ep{history.get('best_epoch_data', 0)} | "
            f"best_data_all={best_val_data_all:.6f}@ep{history.get('best_epoch_data_all', 0)}"
        )

        if save_best:
            _safe_torch_save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "val_loss_total": val_loss,
                    "val_loss_data": val_data,
                    "val_physics_compliance": val_phys,
                    "val_r2": vm["val_r2"],
                    "val_r2_fc": vm["val_r2_fc"],
                    "val_r2_ft": vm["val_r2_ft"],
                    "persist_r2": vm["persist_r2"],
                    "delta_r2_vs_persist": vm["delta_r2"],
                    "best_metric": selection_metric,
                    "select_from_epoch": select_from_epoch,
                    "tf_ratio": tf_ratio,
                    **checkpoint_metadata,
                },
                best_pt_path,
            )
            sel_show = val_data if selection_metric == "data" else val_loss
            print(
                f"  -> 保存 best.pt (metric={selection_metric}, val={sel_show:.6f}, "
                f"data={val_data:.6f}, total={val_loss:.6f}, epoch={epoch})"
            )

        if epoch % 100 == 0:
            _safe_torch_save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_loss": val_loss,
                    **checkpoint_metadata,
                },
                output_dir / f"checkpoint_epoch_{epoch}.pt",
            )

        if eligible and epoch > warmup_epochs_int and patience >= es_patience:
            print(f"Early stop @ epoch {epoch}")
            break

    with open(output_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print("=" * 70)
    print(
        f"完成，best {selection_metric}={best_val_sel:.6f} @ epoch {history['best_epoch']} | "
        f"best_data={best_val_data:.6f}@ep{history.get('best_epoch_data', 0)} | "
        f"select_from_epoch={select_from_epoch}"
    )
    print(f"耗时 {time.time() - t0:.1f}s，模型：{output_dir / 'best.pt'}")
    print(f"预测和评估请加：--run-id {config.HYPERPARAMS['run_id']}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="双速率 c/t Dual Transformer 训练")
    modes_group = parser.add_mutually_exclusive_group()
    modes_group.add_argument("--ablation-mode", choices=list(config.ABLATION_SPECS), default=None)
    modes_group.add_argument(
        "--training-mode",
        choices=["data_driven", "physics_guided", "both"],
        default=None,
        help="默认 both：先 data_driven 再 physics_guided",
    )
    parser.add_argument("--skip-diagnose", action="store_true", help="跳过开训诊断（不建议）")
    parser.add_argument("--train-fraction", type=float, default=config.TRAIN_FRACTION)
    parser.add_argument("--subset-seed", type=int, default=config.SUBSET_SEED)
    parser.add_argument("--seed", type=int, default=42, help="网络初始化和批次顺序的随机种子，不同种子请用不同 --run-id")
    parser.add_argument("--lambda-regen", type=float, default=config.LAMBDA_REGEN, help="再生残差损失权重，只影响 m2r 和 m2r_badtau")
    parser.add_argument("--run-id", type=str, default=None, help="运行编号，默认取当前日期时间；分开训练的对照组应使用同一编号")
    args = parser.parse_args()
    config.set_run_id(args.run_id if args.run_id is not None else config.new_run_id())
    config.set_train_subset(args.train_fraction, args.subset_seed)
    config.set_lambda_regen(args.lambda_regen)
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    if args.ablation_mode is not None:
        modes = [args.ablation_mode]
    elif args.training_mode in (None, "both"):
        modes = ["m0", "m2"]
    else:
        modes = [config.resolve_ablation_mode(training_mode=args.training_mode)]
    try:
        for am in modes:
            config.set_train_subset(args.train_fraction, args.subset_seed)
            config.set_dual_physics_calibration(None)
            config.set_ablation_mode(am)
            train(skip_diagnose=args.skip_diagnose, seed=args.seed)
    except DiagnosisAbort as exc:
        print(f"\n[DIAG ABORT] {exc}")
        raise SystemExit(1) from exc
