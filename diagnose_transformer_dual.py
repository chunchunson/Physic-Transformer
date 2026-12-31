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
import formulas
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


def check_split(
    active_split: Optional[Dict[str, Any]] = None,
    *,
    train_files: Optional[List[str]] = None,
    val_files: Optional[List[str]] = None,
) -> List[Check]:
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
    if active_split is not None:
        active_train = list(active_split.get("train", []))
        active_val = list(active_split.get("val", split["val"]))
        active_test = list(active_split.get("test", split["test"]))
        active_groups = {experiment_stem(n) for n in active_train}
        non_train_files = set(active_val) | set(active_test) | sets["val"] | sets["test"]
        non_train_groups = {experiment_stem(n) for n in non_train_files}

        out.append(_check("active_train_nonempty", bool(active_train), f"训练文件数={len(active_train)}"))
        out.append(_check(
            "active_train_subset_of_full", set(active_train).issubset(sets["train"]),
            "检查活动训练文件是否全部属于完整训练集",
        ))
        out.append(_check(
            "active_train_disjoint_eval",
            not (set(active_train) & non_train_files) and not (active_groups & non_train_groups),
            "检查活动训练集与验证、测试集的文件和实验组是否互斥",
        ))
        if train_files is not None:
            out.append(_check(
                "loader_train_manifest_matches", list(train_files) == active_train,
                "检查训练加载器与活动训练文件清单是否一致",
            ))
        if val_files is not None:
            out.append(_check(
                "loader_val_manifest_matches", list(val_files) == active_val,
                "检查验证加载器与活动验证文件清单是否一致",
            ))
    else:
        if train_files is not None:
            out.append(_check(
                "loader_train_subset_of_full", bool(train_files) and set(train_files).issubset(sets["train"]),
                "检查训练加载器清单是否非空且属于完整训练集",
            ))
        if val_files is not None:
            out.append(_check(
                "loader_val_subset_of_full", bool(val_files) and set(val_files).issubset(sets["val"]),
                "检查验证加载器清单是否非空且属于完整验证集",
            ))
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
    spec = config.get_ablation_spec()
    use_phys_loss = spec["use_phys_loss"]
    expected_lp_zero = spec.get("lambda_physics_override") is not None and float(spec["lambda_physics_override"]) == 0.0
    start = int(config.HYPERPARAMS.get("physics_curriculum_start", 15))
    lam0 = config.get_lambdas(1)
    lam_on = config.get_lambdas(start + 1)
    phys0 = float(lam0["lambda_physics"])
    phys_on = float(lam_on["lambda_physics"])
    if spec.get("use_regen", False):
        expected = float(config.HYPERPARAMS["lambda_regen"]) if spec.get("lambda_regen_override") is None else 0.0
        zero = all(float(lam0[k]) == 0.0 for k in ("lambda_physics", "lambda_strain", "lambda_temp"))
        return [_check("lambda_regen", zero and config.get_lambda_regen(spec) == expected,
                       f"再生档位 λ_regen={config.get_lambda_regen(spec):g}，其余物理 λ 为 0")]
    if not use_phys_loss:
        all_zero = all(
            float(lam[k]) == 0.0 for lam in (lam0, lam_on) for k in ("lambda_physics", "lambda_strain", "lambda_temp")
        )
        return [
            _check("lambda_data_driven_zero", all_zero, "data_driven 物理 λ 全程为 0"),
            _check("select_from_epoch", True, "data_driven 从 epoch 1 起可用 val L_data 选模"),
        ]
    fixed = bool(config.HYPERPARAMS.get("physics_fixed_weights", False))
    if fixed:
        if expected_lp_zero:
            same = (
                abs(phys0) < 1e-15 and abs(phys_on) < 1e-15
                and (float(lam0["lambda_strain"]) > 0.0 or float(lam0["lambda_temp"]) > 0.0)
            )
        else:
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
        _check("no_pointwise_pe", not hasattr(model, "pos_enc"), f"PE={model.pe_kind}，包含相对时间"),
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
        varied = model._phase_time_features({**probe, "fs_fc": config.FORCE_FS_HZ * 1.1}, pred_steps)
        fs_ok = torch.equal(pred, varied) if model.pe_kind == "sinusoidal" else not torch.allclose(pred, varied)
        out.append(_check("pe_sampling_rate", fs_ok, f"采样率响应符合 {model.pe_kind}"))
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
    out.append(_check("no_head_edot", not hasattr(model, "head_edot"), "无可训练应变率头"))
    out.append(_check("forward_shape", force_pred.shape == b0["force_tgt"].shape, f"pred={tuple(force_pred.shape)}"))
    out.append(_check("pred_finite", _tensor_finite(force_pred), "预测力有限"))
    if model.use_phys_heads:
        for name, value in (("eps", eps), ("T", T)):
            ok = (value is not None and value.shape == force_pred.shape[:2] and _tensor_finite(value)
                  and bool(((value >= 0) & (value <= 1)).all()))
            out.append(_check(f"head_{name}_unit_interval", ok, f"{name} 逐点输出有限且位于 [0,1]"))
        expected = formulas.kinematic_strain_rate(b0["n_rpm"].reshape(-1), b0["alpha_p_um"].reshape(-1))
        fallback = model({k: v for k, v in b0.items() if k != "edot_kin"})[3]
        for name, value in (("edot_kin", edot), ("edot_fallback", fallback)):
            ok = (value is not None and value.shape == force_pred.shape[:1] and _tensor_finite(value)
                  and torch.allclose(value, expected.to(value), rtol=1e-5, atol=1e-6))
            out.append(_check(name, ok, "应变率与运动学公式一致"))
    else:
        out.append(_check("no_physics_outputs", eps is None and T is None and edot is None, "物理输出均为 None"))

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
    pred_diff = (force_pred - fp_fut).abs().max().item()
    if model.use_phys_heads:
        pred_diff = max(pred_diff, (eps - eps_fut).abs().max().item(), (T - T_fut).abs().max().item())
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

    force_ctx = b0["force_ctx"]
    warm = torch.ones_like(force_ctx[:, :1, :1], dtype=torch.bool)
    phase_probe = {**b0, "force_valid": warm}
    fixed_index = model.pe_kind == "sinusoidal" and model.anchor_kind == "window_mean"
    if fixed_index:
        phase_probe.pop("anchor_override", None)
        ramp = torch.linspace(-1, 1, force_ctx.size(1), device=force_ctx.device, dtype=force_ctx.dtype)
        phase_probe["force_ctx"] = ramp.view(1, -1, 1).expand_as(force_ctx)
    else:
        phase_probe["anchor_override"] = torch.zeros_like(force_ctx[:, :1, :])
    fp_ref = model(phase_probe)[0]
    fp_rpm = model({**phase_probe, "n_rpm": b0["n_rpm"] * 1.1})[0]
    rpm_diff = (fp_ref - fp_rpm).abs().max().item()
    out.append(_check("phase_rpm_response", rpm_diff < 1e-5 if fixed_index else rpm_diff > 1e-6,
                      f"归一化工况固定，转速改变后预测最大差 {rpm_diff:.3e}"))

    cold = {**b0, "force_valid": torch.zeros_like(warm)}
    cold_shifted = {**cold, "force_ctx": force_ctx + 1.23}
    cold_diff = (model(cold)[0] - model(cold_shifted)[0]).abs().max().item()
    out.append(_check("masked_force_zero_leakage", cold_diff < 1e-5, f"屏蔽力改变后预测最大差 {cold_diff:.3e}"))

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
    from model_transformer_dual import count_parameters

    was_training = model.training
    model.eval()  # 关 dropout，避免随机把振动支路梯度打成 0
    b0 = _to_device(batch)
    model.zero_grad(set_to_none=True)
    force_pred, eps_u, T_u, edot = model(b0, tf_ratio=1.0)
    dt = b0.get("dt")
    dt_val = float(dt.reshape(-1)[0].item()) if torch.is_tensor(dt) else None
    loss, ld = L_total(
        force_pred=force_pred,
        epsilon_pred=config.eps_phys_from_unit(eps_u) if eps_u is not None else None,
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
        T_ref_K=b0["T_ref_K"].squeeze(-1) if "T_ref_K" in b0 else None,
        force_regen=model.regen_force(b0) if model.use_regen else None,
    )
    if not bool(torch.isfinite(loss).item()):
        model.train(was_training)
        return [_check("backward_loss_finite", False, f"loss={loss.item()}")]

    checks = []
    if getattr(model, "detach_phys_heads", False) and model.use_phys_heads:
        upstream = tuple(
            (name, p) for name, p in model.named_parameters()
            if p.requires_grad and not name.startswith(("head_eps.", "head_t."))
        )
        aux_grads = torch.autograd.grad(
            eps_u.sum() + T_u.sum(),
            tuple(p for name, p in upstream),
            allow_unused=True,
            retain_graph=True,
        )
        leaked = [name for (name, p), g in zip(upstream, aux_grads) if g is not None]
        checks.append(_check(
            "detached_phys_heads_zero_trunk_grad", not leaked,
            f"辅助头梯度泄漏到主干: {leaked[:5]}" if leaked else "head_eps/head_t 已从解码主干 y 截断梯度",
        ))

    loss.backward()
    named = dict(model.named_parameters())
    required = [
        "tgt_embed.weight", "head_force.0.weight", "head_force.2.weight",
    ]
    if model.use_phys_heads:
        lam = config.get_lambdas(1)
        for head, key in (("head_eps", "lambda_strain"), ("head_t", "lambda_temp")):
            if lam["lambda_physics"] > 0 or lam[key] > 0:
                required.extend([f"{head}.0.weight", f"{head}.2.weight"])
    if model.use_regen:
        required.append("regen_coef")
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
    return checks + [
        _check("physics_head_modules", model.use_phys_heads or (model.head_eps is None and model.head_t is None),
               f"{model.ablation_mode} 参数量={count_parameters(model):,}"),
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
        "ablation_mode": config.ablation_mode(),
        "train_fraction": config.train_fraction(),
        "subset_seed": config.subset_seed(),
        "run_name": config.get_run_name(),
        "n_error": sum(1 for c in checks if c.level == "error"),
        "n_warn": sum(1 for c in checks if c.level == "warn"),
        "checks": [asdict(c) for c in checks],
    }
    if extra:
        payload.update(extra)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"诊断报告：{path}")


def run_preflight(
    model, train_loader, val_loader, scaler, save_dir: Optional[Path] = None,
    *, report_name: str = "diagnosis_preflight.json",
) -> List[Check]:
    active_split = getattr(train_loader.dataset, "active_split", None)
    train_files = getattr(train_loader.dataset, "file_names", None)
    val_files = getattr(val_loader.dataset, "file_names", None)
    checks: List[Check] = []
    checks.extend(check_split(active_split, train_files=train_files, val_files=val_files))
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
        if isinstance(active_split, dict):
            extra = {
                "n_train_groups": len(active_split["train_groups"]),
                "n_train_files": len(active_split["train"]),
            }
        else:
            extra = {
                "n_train_groups": len(getattr(train_loader.dataset, "experiment_groups", [])),
                "n_train_files": len(train_files) if train_files is not None else 0,
            }
        save_report(checks, Path(save_dir) / report_name, extra=extra)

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
    spec = config.get_ablation_spec()
    use_phys_loss = spec["use_phys_loss"]
    expected_lp_zero = spec.get("lambda_physics_override") is not None and float(spec["lambda_physics_override"]) == 0.0
    start = int(config.HYPERPARAMS.get("physics_curriculum_start", 15))
    out: List[Check] = []
    for name, ld in (("train", train_ld), ("val", val_ld)):
        tot = float(ld.get("total", float("nan")))
        out.append(_check(f"epoch_{name}_finite", np.isfinite(tot), f"{name} total={tot}"))

    if spec.get("use_regen", False):
        w_regen, lam_regen = float(train_ld.get("w_regen", 0.0)), config.get_lambda_regen(spec)
        out.append(_check("epoch_regen_weight", (w_regen > 0.0) == (lam_regen > 0.0),
                          f"ep{epoch} w_regen={w_regen:.3g}，λ_regen={lam_regen:g}"))

    w_phys = float(train_ld.get("w_physics", 0.0))
    if not use_phys_loss:
        out.append(_check("epoch_phys_weight_zero", abs(w_phys) < 1e-12, f"{spec['ablation_mode']} w_physics={w_phys}（应为 0）"))
    elif expected_lp_zero:
        out.append(_check("epoch_phys_weight_zero", abs(w_phys) < 1e-12, f"ep{epoch} w_physics={w_phys}（应为 0）"))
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
    import argparse
    import sys

    from data_loader_dual import create_dataloaders_dual
    from model_transformer_dual import PINN_Transformer_Dual

    parser = argparse.ArgumentParser(description="双速率 c/t Dual Transformer 诊断")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ablation-mode", choices=list(config.ABLATION_SPECS))
    group.add_argument("--training-mode", choices=["data_driven", "physics_guided"])
    parser.add_argument("--train-fraction", type=float, default=config.TRAIN_FRACTION)
    parser.add_argument("--subset-seed", type=int, default=config.SUBSET_SEED)
    args = parser.parse_args()
    config.set_ablation_mode(config.resolve_ablation_mode(
        training_mode=args.training_mode, ablation_mode=args.ablation_mode,
    ))

    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    config.set_train_subset(args.train_fraction, args.subset_seed)
    config.set_run_id(config.new_run_id())
    train_loader, val_loader, _, scaler = create_dataloaders_dual()
    model = PINN_Transformer_Dual().to(config.device)
    report_name = f"diagnosis_preflight{config._subset_run_tag()}{config._run_id_tag()}.json"
    run_preflight(model, train_loader, val_loader, scaler, save_dir=_REPO_ROOT / "results", report_name=report_name)
    print("开训诊断通过。")


if __name__ == "__main__":
    main()
