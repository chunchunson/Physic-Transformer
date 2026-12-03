# -*- coding: utf-8 -*-
"""
diagnose_transformer_dual.py — 双速率 c/t 双通道模型逻辑 + 训练健康诊断

开训前检查数据划分 / 窗口对齐 / 主轴相位时间轴 / 无未来力泄露 / c、t 两路振动是否均进入 Encoder 并收到梯度；
训练中拦截 NaN、梯度爆炸、物理权重错绑、任一力通道塌缩。
致命项抛 DiagnosisAbort；警告只记录。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

import config
from data_loader_dual import load_dual_split
from data_utils import experiment_stem

_REPO_ROOT = Path(__file__).parent


class DiagnosisAbort(RuntimeError):
    """致命诊断失败：应立刻停训。"""


@dataclass
class Check:
    name: str
    ok: bool
    level: str  # ok | warn | error
    message: str


def _check(name: str, ok: bool, message: str, *, warn: bool = False) -> Check:
    if ok:
        return Check(name, True, "ok", message)
    return Check(name, False, "warn" if warn else "error", message)


def _to_device(batch: dict) -> dict:
    return {k: v.to(config.device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _tensor_finite(x: torch.Tensor) -> bool:
    return bool(torch.isfinite(x).all().item())


def check_split() -> List[Check]:
    split = load_dual_split()
    out: List[Check] = []
    sets = {k: set(split[k]) for k in ("train", "val", "test")}

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sets[a] & sets[b]
        out.append(
            _check(
                f"split_{a}_{b}_disjoint",
                not overlap,
                "无交集" if not overlap else f"泄露: {sorted(overlap)}",
            )
        )

    groups = {k: {experiment_stem(n) for n in sets[k]} for k in sets}
    g_overlap = (
        (groups["train"] & groups["val"])
        | (groups["train"] & groups["test"])
        | (groups["val"] & groups["test"])
    )
    out.append(
        _check(
            "split_group_disjoint",
            not g_overlap,
            "实验组无跨集合" if not g_overlap else f"组泄露: {sorted(g_overlap)}",
        )
    )
    return out


def check_batch_shapes(batch: dict) -> List[Check]:
    cl, pl, r = config.CONTEXT_LEN_FC, config.PRED_LEN_FC, config.VIB_RATIO_MODEL
    out: List[Check] = []
    shapes = {
        "force_ctx": (cl, 2),
        "force_tgt": (pl, 2),
        "vib_ctx": (cl * r, 2),
        "v_f": (1,),
        "n_rpm_norm": (1,),
        "alpha_p": (1,),
    }
    for key, tail in shapes.items():
        if key not in batch:
            out.append(_check(f"shape_{key}", False, "缺失"))
            continue
        got = tuple(batch[key].shape[1:])
        out.append(
            _check(
                f"shape_{key}",
                got == tail,
                f"{tuple(batch[key].shape)} 期望 [B,{','.join(map(str, tail))}]",
            )
        )

    out.append(
        _check(
            "vib_not_in_decoder_keys",
            "vib_tgt" not in batch,
            "振动仅上下文（无 vib_tgt）",
        )
    )
    bad_keys = [
        k
        for k, v in batch.items()
        if torch.is_tensor(v) and v.is_floating_point() and not _tensor_finite(v)
    ]
    out.append(
        _check(
            "batch_finite",
            not bad_keys,
            "batch 无 NaN/Inf" if not bad_keys else f"非有限: {bad_keys}",
        )
    )
    return out


def check_lambda_schedule() -> List[Check]:
    mode = config.training_mode()
    start = int(config.HYPERPARAMS.get("physics_curriculum_start", 15))
    lam0 = config.get_lambdas(1)
    lam_on = config.get_lambdas(start + 1)
    phys0 = float(lam0["lambda_physics"])
    phys_on = float(lam_on["lambda_physics"])
    if mode == "data_driven":
        all_zero = all(
            float(lam0[k]) == 0.0 for k in ("lambda_physics", "lambda_strain", "lambda_temp")
        )
        return [
            _check("lambda_data_driven_zero", all_zero, "data_driven 物理 λ 全程为 0"),
            _check("select_from_epoch", True, "data_driven 从 epoch 1 起可用 val L_data 选模"),
        ]
    fixed = bool(config.HYPERPARAMS.get("physics_fixed_weights", False))
    if fixed:
        same = abs(phys0 - phys_on) < 1e-15 and phys0 > 0.0
        return [
            _check(
                "lambda_fixed_from_epoch1",
                same,
                f"固定权重：ep1 λ_physics={phys0}，ep{start + 1} λ_physics={phys_on}",
            ),
            _check(
                "select_from_matches_curriculum",
                start <= 1,
                "physics_guided 固定权重从 epoch 1 起可竞争 best.pt",
            ),
        ]
    return [
        _check("lambda_before_curriculum", phys0 == 0.0, f"ep1 物理 λ={phys0}（应=0）"),
        _check("lambda_at_curriculum_start", phys_on > 0.0, f"ep{start + 1} λ={phys_on}（应>0）"),
        _check("select_from_matches_curriculum", True, f"physics_guided 仅 epoch>={start} 可竞争 best.pt"),
    ]


def check_pe_timeline(model) -> List[Check]:
    cl, pl, patch = model.context_len, model.pred_len, model.patch_size
    divides = patch > 0 and cl % patch == 0 and pl % patch == 0
    out = [
        _check("no_pointwise_pe", not hasattr(model, "pos_enc"), "使用物理相位与相对时间"),
        _check("patch_divisibility", divides, f"context={cl}, pred={pl}, P={patch}"),
        _check("spindle_harmonics", model.spindle_harmonics == config.SPINDLE_HARMONICS,
               f"K={model.spindle_harmonics}"),
    ]
    if divides:
        force = next(model.parameters()).new_zeros(1, cl, 2)
        probe = {"force_ctx": force, "n_rpm": 1000.0, "fs_fc": config.FORCE_FS_HZ}
        ctx_steps = (torch.arange(cl // patch, device=force.device) + 0.5) * patch - cl
        pred_steps = (torch.arange(pl // patch, device=force.device) + 1) * patch
        ctx = model._phase_time_features(probe, ctx_steps)
        pred = model._phase_time_features(probe, pred_steps)
        out.append(_check("phase_time_finite", _tensor_finite(ctx) and _tensor_finite(pred),
                          "上下文块与预测节点的相位及时间特征均应有限"))
        out.append(_check("phase_time_distinct_starts",
                          not torch.allclose(ctx[:, 0, :-1], pred[:, 0, :-1])
                          and ctx[0, 0, -1].item() < 0 < pred[0, 0, -1].item(),
                          "编码起点与解码起点的相位不同，时间位于上下文边界两侧"))
    for name in ("vib_fusion_c", "vib_fusion_t"):
        fusion = getattr(model, name, None)
        params = list(fusion.parameters()) if fusion is not None else []
        ok = bool(params) and all(p.requires_grad and _tensor_finite(p) for p in params)
        out.append(_check(f"{name}_trainable", ok, f"{name} 参数应有限且可训练"))
    return out


@torch.no_grad()
def check_model_logic(model, batch: dict) -> List[Check]:
    model.eval()
    out: List[Check] = []
    b0 = _to_device(batch)

    required = {"v_f", "n_rpm_norm", "n_rpm"}
    missing = sorted(required.difference(b0))
    arch_ok = (model.arch_name == config.MODEL_ARCH and model.patch_size == config.PATCH_SIZE_FC
               and model.spindle_harmonics == config.SPINDLE_HARMONICS and model.out_force_dim == 2)
    out.append(_check("condition_channels", arch_ok and not missing,
                      f"arch={model.arch_name}, P={model.patch_size}, K={model.spindle_harmonics}, "
                      f"out={model.out_force_dim}, missing={missing}"))
    if missing:
        return out

    force_pred, eps, T, edot = model(b0, tf_ratio=1.0)
    shape_ok = (force_pred.shape == b0["force_tgt"].shape
                and eps.shape == T.shape == force_pred.shape[:2] and edot.shape == force_pred.shape[:1])
    out.append(
        _check(
            "forward_shape",
            shape_ok,
            f"pred={tuple(force_pred.shape)} edot={tuple(edot.shape)}",
        )
    )
    edot_lo, edot_hi = float(config.EPS_DOT_MIN), float(config.EPS_DOT_MAX)
    edot_ok = bool(((edot >= edot_lo) & (edot <= edot_hi)).all().item())
    out.append(_check("strain_rate_range", edot_ok, f"ε̇ 在 [{edot_lo:g}, {edot_hi:g}] s^-1"))
    out.append(
        _check(
            "pred_finite",
            _tensor_finite(force_pred) and _tensor_finite(eps) and _tensor_finite(T),
            "输出有限",
        )
    )
    out.append(
        _check(
            "heads_unit_interval",
            bool(((eps >= 0) & (eps <= 1)).all().item() and ((T >= 0) & (T <= 1)).all().item()),
            "ε/T 头落在 [0,1]（sigmoid）",
        )
    )

    # 预测窗的真实力不进入编码器，也不进入解码器
    mem1 = model._encode_memory(b0)
    b_fut = {k: v.clone() if torch.is_tensor(v) else v for k, v in b0.items()}
    b_fut["force_tgt"] = b_fut["force_tgt"] + 0.5
    mem2 = model._encode_memory(b_fut)
    enc_diff = float((mem1 - mem2).abs().max().item())
    out.append(
        _check(
            "encoder_ignores_force_tgt",
            enc_diff < 1e-4,
            f"改未来力后编码器最大差 {enc_diff:.3e}",
        )
    )
    fp_fut, eps_fut, T_fut, _ = model(b_fut, tf_ratio=1.0)
    pred_diff = max(
        float((force_pred - fp_fut).abs().max().item()),
        float((eps - eps_fut).abs().max().item()),
        float((T - T_fut).abs().max().item()),
    )
    out.append(
        _check(
            "pred_ignores_future_force",
            pred_diff < 1e-4,
            f"改未来力后预测最大差 {pred_diff:.3e}",
        )
    )

    # 分别扰动 c 路振动 Vc 与 t 路振动 Vt，确认两路均影响预测
    for idx, name in ((0, "Vc"), (1, "Vt")):
        b_vib = {k: v.clone() if torch.is_tensor(v) else v for k, v in b0.items()}
        b_vib["vib_ctx"] = b_vib["vib_ctx"].clone()
        b_vib["vib_ctx"][:, :, idx] = b_vib["vib_ctx"][:, :, idx] + 0.25
        fp_vib, _, _, _ = model(b_vib, tf_ratio=1.0)
        vib_used = bool((force_pred - fp_vib).abs().max().item() > 1e-6)
        out.append(_check(f"vib_{name}_affects_prediction", vib_used, f"扰动 {name} 会改变力预测"))

    # 以零力上下文固定一转锚点，单独检验原始 RPM 对相位特征的影响。
    phase_probe = {**b0, "force_ctx": torch.zeros_like(b0["force_ctx"])}
    fp_ref = model(phase_probe)[0]
    fp_rpm = model({**phase_probe, "n_rpm": b0["n_rpm"] * 1.1})[0]
    rpm_diff = (fp_ref - fp_rpm).abs().max().item()
    out.append(_check("phase_rpm_affects_prediction", rpm_diff > 1e-6,
                      f"锚点和归一化工况固定，转速改变后预测最大差 {rpm_diff:.3e}"))

    r = int(model.vib_ratio)
    out.append(
        _check(
            "patch_vib_ratio",
            r == config.VIB_RATIO_MODEL
            and b0["vib_ctx"].size(1) == b0["force_ctx"].size(1) * r,
            f"每个力块 {model.patch_size} 点对应 {model.patch_size * r} 个振动点，vib_len={b0['vib_ctx'].size(1)}",
        )
    )

    persist = b0["force_ctx"][:, -1:, :].expand_as(b0["force_tgt"])
    r2_chs = []
    for ch in (0, 1):
        yt = b0["force_tgt"][:, :, ch]
        yp = persist[:, :, ch]
        ss_tot = torch.sum((yt - yt.mean()) ** 2)
        ss_p = torch.sum((yt - yp) ** 2)
        r2_chs.append(float(1.0 - ss_p / ss_tot) if float(ss_tot) > 0 else float("nan"))
    persist_r2 = float(np.nanmean(r2_chs)) if any(np.isfinite(v) for v in r2_chs) else float("nan")
    out.append(
        _check(
            "task_not_trivial_persist",
            not (np.isfinite(persist_r2) and persist_r2 > 0.95),
            f"本 batch persistence R²={persist_r2:.4f} (Fc={r2_chs[0]:.4f}, Ft={r2_chs[1]:.4f})",
            warn=True,
        )
    )
    return out


def check_backward(model, batch: dict, scaler) -> List[Check]:
    from loss import L_total

    was_training = model.training
    model.eval()  # 关 dropout，避免随机把振动支路梯度打成 0
    b0 = _to_device(batch)
    model.zero_grad(set_to_none=True)
    force_pred, eps_u, T_u, edot = model(b0, tf_ratio=1.0)
    dt = b0.get("dt")
    dt_val = float(dt.reshape(-1)[0].item()) if torch.is_tensor(dt) else None
    loss, ld = L_total(
        force_pred=force_pred,
        epsilon_pred=config.eps_phys_from_unit(eps_u),
        epsilon_pred_norm=eps_u,
        T_pred=T_u,
        force_true=b0["force_tgt"],
        alpha_p_um=b0["alpha_p_um"].squeeze(-1),
        n_rpm=b0["n_rpm"].squeeze(-1),
        v_f_mm_min=b0["v_f_mm_min"].squeeze(-1),
        loss_mask=None,
        dt=dt_val,
        use_variance_penalty=config.HYPERPARAMS.get("use_variance_penalty", False),
        epoch=1,
        force_min=scaler.force_min,
        force_max=scaler.force_max,
        epsilon_dot=edot,
        T_ref_K=b0["T_ref_K"].squeeze(-1),
    )
    if not bool(torch.isfinite(loss).item()):
        model.train(was_training)
        return [_check("backward_loss_finite", False, f"loss={loss.item()}")]

    loss.backward()
    named = dict(model.named_parameters())
    required = [
        "tgt_embed.weight", "head_force.0.weight", "head_force.2.weight",
    ]
    for branch in ("c", "t"):
        required.extend([
            f"force_patch_{branch}.patch_conv.weight", f"force_patch_{branch}.local_conv.weight",
            f"force_patch_{branch}.cond_proj.weight", f"vib_patch_{branch}.sample_conv.weight",
            f"vib_patch_{branch}.patch_conv.weight", f"vib_patch_{branch}.env_proj.weight",
            f"vib_fusion_{branch}.gate_proj.weight", f"vib_fusion_{branch}.val_proj.weight",
        ])
    bad = []
    for name in required:
        param = named.get(name)
        if param is None or param.grad is None or not torch.any(param.grad != 0).item():
            bad.append(name)
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
    gn_f = float(gn.item()) if torch.is_tensor(gn) else float(gn)
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    return [
        _check("backward_loss_finite", True, f"loss={float(loss.item()):.6f} total={ld.get('total')}"),
        _check("required_grads", not bad, f"权重缺失、无梯度或梯度为零: {bad}" if bad else "各关键层梯度非零"),
        _check("grad_norm_finite", np.isfinite(gn_f), f"||g||={gn_f:.4g}"),
    ]


def print_report(checks: List[Check], title: str) -> None:
    print("=" * 70)
    print(title)
    print("=" * 70)
    n_err = sum(1 for c in checks if c.level == "error")
    n_warn = sum(1 for c in checks if c.level == "warn")
    for c in checks:
        tag = {"ok": "OK  ", "warn": "WARN", "error": "FAIL"}[c.level]
        print(f"  [{tag}] {c.name}: {c.message}")
    print(f"-- {len(checks)} checks, {n_err} error, {n_warn} warn --")
    print("=" * 70)


def save_report(checks: List[Check], path: Path, extra: Optional[Dict[str, Any]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "training_mode": config.training_mode(),
        "run_name": config.get_run_name(),
        "n_error": sum(1 for c in checks if c.level == "error"),
        "n_warn": sum(1 for c in checks if c.level == "warn"),
        "checks": [asdict(c) for c in checks],
    }
    if extra:
        payload.update(extra)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"诊断报告：{path}")


def run_preflight(model, train_loader, val_loader, scaler, save_dir: Optional[Path] = None) -> List[Check]:
    checks: List[Check] = []
    checks.extend(check_split())
    checks.extend(check_lambda_schedule())
    checks.extend(check_pe_timeline(model))

    n_train, n_val = len(train_loader.dataset), len(val_loader.dataset)
    checks.append(_check("nonempty_train_val", n_train > 0 and n_val > 0, f"train={n_train}, val={n_val}"))

    batch = next(iter(train_loader))
    checks.extend(check_batch_shapes(batch))
    checks.extend(check_model_logic(model, batch))
    checks.extend(check_backward(model, batch, scaler))

    print_report(checks, f"Dual c/t 开训诊断  mode={config.training_mode()}")
    if save_dir is not None:
        save_report(checks, Path(save_dir) / "diagnosis_preflight.json")

    errors = [c for c in checks if c.level == "error"]
    if errors:
        raise DiagnosisAbort(f"开训诊断失败（{len(errors)}）：" + ", ".join(c.name for c in errors))
    return checks


def assert_finite_loss(loss: torch.Tensor, *, epoch: int, batch_i: int) -> None:
    if not torch.isfinite(loss):
        raise DiagnosisAbort(f"NaN/Inf loss @ epoch {epoch} batch {batch_i}: {loss}")


def assert_finite_grad(grad_norm: float, *, epoch: int, batch_i: int) -> None:
    if not np.isfinite(grad_norm):
        raise DiagnosisAbort(f"非有限梯度 @ epoch {epoch} batch {batch_i}: {grad_norm}")


def check_epoch_health(
    *,
    epoch: int,
    train_ld: dict,
    val_ld: dict,
    val_r2: float,
    persist_r2: float,
    mean_grad_norm: float,
    force_pred_std: Optional[float] = None,
    win_std_ratio_fc: Optional[float] = None,
    win_std_ratio_ft: Optional[float] = None,
    win_ac_corr_fc: Optional[float] = None,
    win_ac_corr_ft: Optional[float] = None,
    warmup_epochs: int = 0,
    collapse_streak: Optional[Dict[str, int]] = None,
) -> List[Check]:
    mode = config.training_mode()
    start = int(config.HYPERPARAMS.get("physics_curriculum_start", 15))
    out: List[Check] = []
    for name, ld in (("train", train_ld), ("val", val_ld)):
        tot = float(ld.get("total", float("nan")))
        out.append(_check(f"epoch_{name}_finite", np.isfinite(tot), f"{name} total={tot}"))

    w_phys = float(train_ld.get("w_physics", 0.0))
    if mode == "data_driven":
        out.append(_check("epoch_phys_weight_zero", abs(w_phys) < 1e-12, f"data_driven w_physics={w_phys}（应为 0）"))
    elif bool(config.HYPERPARAMS.get("physics_fixed_weights", False)) or epoch > start:
        out.append(_check("epoch_phys_after_start", w_phys > 0.0, f"ep{epoch} w_physics={w_phys}（应>0）", warn=True))
    else:
        out.append(_check("epoch_phys_before_start", abs(w_phys) < 1e-12, f"ep{epoch}<=start={start} w_physics={w_phys}"))

    clip = float(config.HYPERPARAMS.get("grad_clip", 3.0))
    out.append(
        _check(
            "epoch_grad_not_exploding",
            np.isfinite(mean_grad_norm) and mean_grad_norm < max(50.0 * clip, 1.0),
            f"mean ||g||={mean_grad_norm:.4g} (clip={clip})",
            warn=True,
        )
    )
    if force_pred_std is not None:
        out.append(
            _check(
                "epoch_pred_not_collapsed",
                force_pred_std > 1e-6,
                f"val min-channel pred std={force_pred_std:.4g}",
                warn=True,
            )
        )
    for ch, ratio, corr in (
        ("Fc", win_std_ratio_fc, win_ac_corr_fc),
        ("Ft", win_std_ratio_ft, win_ac_corr_ft),
    ):
        if ratio is not None:
            if not np.isfinite(ratio):
                out.append(_check(f"epoch_win_ratio_{ch}_finite", False, f"{ch} 窗内 std 比值非有限: {ratio}", warn=True))
            elif epoch > warmup_epochs:
                streak = int((collapse_streak or {}).get(ch, 1 if ratio < 0.25 else 0))
                corr_str = f", r_ac={corr:.3f}" if (corr is not None and np.isfinite(corr)) else ""
                out.append(_check(
                    f"epoch_win_ac_not_collapsed_{ch}",
                    not (ratio < 0.25 and streak >= 3),
                    f"{ch} 窗内 std_ratio={ratio:.3f} (连续<0.25: {streak}轮{corr_str})",
                    warn=True,
                ))
                out.append(_check(
                    f"epoch_win_ac_not_overshooting_{ch}",
                    ratio <= 1.80,
                    f"{ch} 窗内 std_ratio={ratio:.3f} (>1.80 残差过冲风险{corr_str})",
                    warn=True,
                ))
    if np.isfinite(val_r2) and np.isfinite(persist_r2) and persist_r2 > 0.9 and val_r2 + 0.02 < persist_r2:
        out.append(
            _check(
                "epoch_vs_persist",
                False,
                f"val R²={val_r2:.4f} 低于 persist {persist_r2:.4f}",
                warn=True,
            )
        )
    errors = [c for c in out if c.level == "error"]
    if errors:
        raise DiagnosisAbort(f"epoch {epoch} 诊断失败: " + ", ".join(c.name for c in errors))
    for c in out:
        if c.level == "warn":
            print(f"  [DIAG WARN] {c.name}: {c.message}")
    return out


def append_epoch_log(path: Path, epoch: int, checks: List[Check], extra: dict) -> None:
    rec = {"epoch": epoch, "checks": [asdict(c) for c in checks], **extra}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    import sys

    from data_loader_dual import create_dataloaders_dual
    from model_transformer_dual import PINN_Transformer_Dual

    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    train_loader, val_loader, _, scaler = create_dataloaders_dual()
    model = PINN_Transformer_Dual().to(config.device)
    run_preflight(model, train_loader, val_loader, scaler, save_dir=_REPO_ROOT / "results")
    print("开训诊断通过。")


if __name__ == "__main__":
    main()
