"""
loss.py — PINN-Transformer 双通道 (Fc, Ft) 四项损失函数

实现：
  L_data:    双通道数据残差项（Fc / Ft 归一化空间 MSE + 可选分通道方差惩罚）
  L_physics: 物理约束项（Fc / Ft 分通道微车削力，兼容合力与 Eq.15）
  L_strain:  应变约束项（Oxley 参考应变）
  L_temp:    温度约束项（范围 + 参考温度）

总损失：
  L_total = λ₁·L_data + λ₂·L_physics + λ₃·L_strain + λ₄·L_temp
"""

import math

import torch
import torch.nn.functional as F

import config
import formulas


def _normalize_alpha_p_batch(alpha_p_um, batch_size: int, device, dtype) -> torch.Tensor:
    """将 alpha_p 规范为 [B] 张量，支持标量 / [B] / [B,1]。"""
    if isinstance(alpha_p_um, torch.Tensor):
        ap = alpha_p_um.reshape(-1).to(device=device, dtype=dtype)
    else:
        ap = torch.full((batch_size,), float(alpha_p_um), device=device, dtype=dtype)
    if ap.numel() == 1 and batch_size > 1:
        ap = ap.expand(batch_size)
    return ap


def _masked_mean(err: torch.Tensor, loss_mask: torch.Tensor | None) -> torch.Tensor:
    if loss_mask is None:
        return err.mean()
    if err.dim() == 1 and loss_mask.dim() == 2:
        loss_mask = _valid_windows(loss_mask)
    m = loss_mask.unsqueeze(-1) if loss_mask.dim() == err.dim() - 1 else loss_mask
    m_exp = m.expand_as(err)
    denom = m_exp.sum()
    if denom > 0:
        return (err * m_exp).sum() / denom
    return err.sum() * 0.0


def _valid_windows(loss_mask):
    if loss_mask is None:
        return None
    return loss_mask.any(dim=1)


def _window_mean(values, loss_mask):
    if loss_mask is None:
        return values.mean(dim=1)
    if values.dim() == 3:
        loss_mask = loss_mask.unsqueeze(-1)
    return (values * loss_mask).sum(dim=1) / loss_mask.sum(dim=1)


def _resolve_force_bounds(force_min, force_max) -> tuple[float, float, float, float]:
    lo_fc = float(force_min["Fc"]) if isinstance(force_min, dict) else float(config.F_C_MIN)
    hi_fc = float(force_max["Fc"]) if isinstance(force_max, dict) else float(config.F_C_MAX)
    lo_ft = float(force_min["Ft"]) if isinstance(force_min, dict) else float(config.F_C_MIN)
    hi_ft = float(force_max["Ft"]) if isinstance(force_max, dict) else float(config.F_C_MAX)
    return lo_fc, hi_fc, lo_ft, hi_ft


# ============================================================================
# L_data：双通道数据残差项（Fc, Ft）
# ============================================================================

def L_data(force_pred, force_true, loss_mask=None, add_variance_penalty=False):
    """
    双通道 (Fc, Ft) 数据监督损失（归一化 [-1, 1] 空间 MSE）。

    force_pred / force_true: [B, W, 2] 或 [B, 2]（第 0 维 Fc，第 1 维 Ft）
    """
    error = (force_pred - force_true) ** 2
    if force_pred.dim() >= 2 and force_pred.shape[-1] == 2:
        mse_fc = _masked_mean(error[..., 0], loss_mask)
        mse_ft = _masked_mean(error[..., 1], loss_mask)
        w_fc = float(config.HYPERPARAMS.get("loss_weight_fc", 1.0))
        w_ft = float(config.HYPERPARAMS.get("loss_weight_ft", 1.0))
        loss = (w_fc * mse_fc + w_ft * mse_ft) / max(w_fc + w_ft, 1e-12)
    else:
        loss = _masked_mean(error, loss_mask)

    if add_variance_penalty:
        vp_w = float(config.HYPERPARAMS.get("variance_penalty_weight", 0.1))
        valid = loss_mask
        if loss_mask is not None and loss_mask.dim() == 2 and (
            force_pred.dim() != 2 or force_pred.shape[-1] == 2
        ):
            valid = _valid_windows(loss_mask)
        pred = force_pred[valid] if valid is not None else force_pred
        true = force_true[valid] if valid is not None else force_true
        if pred.numel() == 0:
            var_penalty = force_pred.sum() * 0.0
        elif force_pred.dim() == 3:
            mask = loss_mask[valid] if valid is not None else None
            pred_mean = _window_mean(pred, mask).unsqueeze(1)
            true_mean = _window_mean(true, mask).unsqueeze(1)
            std_pred = torch.sqrt(_window_mean((pred - pred_mean) ** 2, mask) + 1e-8)
            std_true = torch.sqrt(_window_mean((true - true_mean) ** 2, mask) + 1e-8)
            var_penalty = ((std_pred - std_true) ** 2).mean()
        elif force_pred.dim() >= 2 and force_pred.shape[-1] == 2:
            var_penalty = (pred.var(dim=0, unbiased=False) - true.var(dim=0, unbiased=False)).square().mean()
        else:
            var_penalty = (pred.var(unbiased=False) - true.var(unbiased=False)) ** 2
        loss = loss + vp_w * var_penalty

    return loss


# ============================================================================
# L_physics：物理约束项（合成力幅值 √(Fc²+Ft²) 与物理目标 F_i 一致）
# ============================================================================

def L_physics(
    force_pred,
    epsilon,
    T,
    alpha_p_um,
    epsilon_dot,
    dt=None,
    loss_mask=None,
    force_min=None,
    force_max=None,
    n_rpm=None,
    v_f_mm_min=None,
):
    """
    L_physics：将双通道预测力 (Fc, Ft) 可微反归一化回牛顿力，
    在各通道的力跨度下计算物理 MSE；合力模型使用合力跨度。
    不做 [-1.5, 1.5] 硬截断，保留 6–7 μm 外延梯度。
    """
    del dt
    if force_pred.shape[-1] != 2:
        raise ValueError(f"L_physics 期望 force_pred 最后一维为 2 (Fc, Ft)，收到 {tuple(force_pred.shape)}")

    if epsilon_dot.dim() == 1 and epsilon.dim() == 2:
        epsilon_dot = epsilon_dot.view(-1, 1)
    if epsilon.dim() == 2:
        epsilon_dot = epsilon_dot.expand_as(epsilon)
    epsilon_dot = torch.clamp(epsilon_dot, min=1e-8)

    # 反归一化温度：[0, 1] → [T_MIN, T_MAX] K
    T_raw = T * (config.T_MAX - config.T_MIN) + config.T_MIN

    batch_size = force_pred.shape[0]
    alpha_p_b = _normalize_alpha_p_batch(
        alpha_p_um, batch_size, force_pred.device, force_pred.dtype
    )
    model = config.HYPERPARAMS.get("physics_force_model", "legacy_eq15")
    micro_turning = model in ("micro_turning_dual", "micro_turning_res")
    if micro_turning:
        if n_rpm is None or v_f_mm_min is None:
            raise ValueError(f"{model} requires n_rpm and v_f_mm_min")
        n_rpm_b = _normalize_alpha_p_batch(n_rpm, batch_size, force_pred.device, force_pred.dtype)
        vf_b = _normalize_alpha_p_batch(v_f_mm_min, batch_size, force_pred.device, force_pred.dtype)
    elif model != "legacy_eq15":
        raise ValueError(f"Unknown physics_force_model: {model!r}")
    if force_pred.dim() == 3 and epsilon.dim() == T.dim() == 2:
        valid = _valid_windows(loss_mask)
        mask = None
        if valid is not None:
            if not valid.any():
                return force_pred.sum() * 0.0
            mask = loss_mask[valid]
            force_pred = force_pred[valid]
            epsilon = epsilon[valid]
            T_raw = T_raw[valid]
            epsilon_dot = epsilon_dot[valid]
            alpha_p_b = alpha_p_b[valid]
            if micro_turning:
                n_rpm_b = n_rpm_b[valid]
                vf_b = vf_b[valid]
        force_pred = _window_mean(force_pred, mask)
        epsilon = _window_mean(epsilon, mask)
        T_raw = _window_mean(T_raw, mask)
        epsilon_dot = _window_mean(epsilon_dot, mask)
        loss_mask = None

    sigma_ah = formulas.formula_2_sigma_ah(epsilon, epsilon_dot, T_raw)
    sigma_ath = formulas.formula_3_sigma_ath(T_raw)
    sigma_d = formulas.formula_4_sigma_d(epsilon_dot)
    if micro_turning:
        feed = formulas.feed_um_from_params(n_rpm_b, vf_b)

    lo_fc, hi_fc, lo_ft, hi_ft = _resolve_force_bounds(force_min, force_max)
    span_fc = max(hi_fc - lo_fc, 1e-12)
    span_ft = max(hi_ft - lo_ft, 1e-12)

    fc_n = (force_pred[..., 0] + 1.0) * 0.5 * span_fc + lo_fc
    ft_n = (force_pred[..., 1] + 1.0) * 0.5 * span_ft + lo_ft
    if model == "micro_turning_dual":
        fc_phys, ft_phys = formulas.formula_1_micro_turning_dual(alpha_p_b, feed, sigma_ah, sigma_ath, sigma_d)
        err_fc = ((fc_n - fc_phys.reshape_as(fc_n)) * (2.0 / span_fc)) ** 2
        err_ft = ((ft_n - ft_phys.reshape_as(ft_n)) * (2.0 / span_ft)) ** 2
        w_fc = float(config.HYPERPARAMS.get("loss_weight_fc", 0.5))
        w_ft = float(config.HYPERPARAMS.get("loss_weight_ft", 0.5))
        return (w_fc * _masked_mean(err_fc, loss_mask) + w_ft * _masked_mean(err_ft, loss_mask)) / max(w_fc + w_ft, 1e-12)

    if model == "micro_turning_res":
        F_i = formulas.formula_1_micro_turning_res(alpha_p_b, feed, sigma_ah, sigma_ath, sigma_d)
    else:
        F_i = formulas.formula_1_complete(alpha_p_b, sigma_ah, sigma_ath, sigma_d)
    f_res = formulas.resultant_force(fc_n, ft_n)

    if F_i.shape != f_res.shape and F_i.numel() == f_res.numel():
        F_i = F_i.reshape_as(f_res)

    scale = max(math.hypot(span_fc, span_ft), 1e-12)
    diff_norm = (f_res - F_i) * (2.0 / scale)
    error = diff_norm ** 2
    return _masked_mean(error, loss_mask)


# ============================================================================
# L_regen：再生延迟残差（逐点，与 L_data 同为归一化空间 MSE）
# ============================================================================

def L_regen(force_pred, force_regen, loss_mask=None):
    """约束预测力满足 δF(t) ≈ Σ a_k·δF(t − k·τ)。

    预测力 = 再生力 + 网络残差，所以该项等价于限制网络残差的大小；
    系数 a_k 主要由 L_data 辨识。
    """
    return L_data(force_pred, force_regen, loss_mask)


# ============================================================================
# L_strain：应变约束项（Oxley 参考应变，保持原有逻辑不变）
# ============================================================================

def epsilon_ref_unit() -> float:
    """Oxley 参考应变在 [0,1] 归一化空间的值。"""
    eps_ref = formulas.formula_6_epsilon_ref()
    return float(config.eps_unit_from_phys(eps_ref))


def L_strain(epsilon_pred_norm, loss_mask=None):
    """仅约束预测窗口的 ε 均值接近 ε_ref，允许窗口内时序波动。"""
    target = epsilon_ref_unit()

    if epsilon_pred_norm.dim() == 2:
        if loss_mask is not None:
            valid = _valid_windows(loss_mask)
            if not valid.any():
                return epsilon_pred_norm.sum() * 0.0
            eps_mean = _window_mean(epsilon_pred_norm[valid], loss_mask[valid])
        else:
            eps_mean = epsilon_pred_norm.mean(dim=-1)
        return ((eps_mean - target) ** 2).mean()

    return _masked_mean((epsilon_pred_norm - target) ** 2, loss_mask)


# ============================================================================
# L_temp：温度约束项（保持原有逻辑不变）
# ============================================================================

def L_temp(T_pred, lambda_range=1.0, lambda_cont=0.1, loss_mask=None, T_ref_K=None):
    """温度约束项（范围 + 参考温度）。"""
    T_pred = torch.clamp(T_pred, min=0.0, max=1.0)
    T_raw = T_pred * (config.T_MAX - config.T_MIN) + config.T_MIN

    L_range = _masked_mean(
        F.relu(config.T_MIN - T_raw) + F.relu(T_raw - config.T_MAX),
        loss_mask,
    )

    if T_ref_K is None:
        T_ref = float(getattr(config, "T_REF_K", 700.0))
    else:
        T_ref = T_ref_K
        if T_pred.dim() == 2 and T_ref.dim() == 1:
            T_ref = T_ref.view(-1, 1)
        elif T_pred.dim() == 2 and T_ref.dim() == 2 and T_ref.shape[-1] == 1:
            T_ref = T_ref.view(-1, 1)
    lambda_ref = float(
        config.HYPERPARAMS.get(
            "lambda_temp_ref_coeff",
            getattr(config, "LAMBDA_TEMP_REF_COEFF", 1.0),
        )
    )
    span = max(float(config.T_MAX - config.T_MIN), 1e-12)
    L_ref = _masked_mean(((T_raw - T_ref) / span) ** 2, loss_mask)
    L_cont = torch.tensor(0.0, device=T_pred.device)
    return lambda_range * L_range + lambda_ref * L_ref + lambda_cont * L_cont


# ============================================================================
# L_total：总损失函数
# ============================================================================

def L_total(
    force_pred,
    epsilon_pred,
    T_pred,
    force_true,
    alpha_p_um,
    dt=None,
    loss_mask=None,
    use_variance_penalty=False,
    epoch=1,
    force_min=None,
    force_max=None,
    epsilon_pred_norm=None,
    epsilon_dot=None,
    T_ref_K=None,
    n_rpm=None,
    v_f_mm_min=None,
    force_regen=None,
    regen_mask=None,
):
    """L_total = λ₁·L_data + λ₂·L_physics + λ₃·L_strain + λ₄·L_temp + λ₅·L_regen。"""
    lambdas = config.get_lambdas(epoch=epoch)
    lambda_data = lambdas["lambda_data"]
    lambda_physics = lambdas["lambda_physics"]
    lambda_strain = lambdas["lambda_strain"]
    lambda_temp_range = lambdas["lambda_temp_range"]

    loss_data = L_data(
        force_pred, force_true, loss_mask, add_variance_penalty=use_variance_penalty
    )
    with torch.no_grad():
        mse_fc = float(_masked_mean((force_pred[..., 0] - force_true[..., 0]) ** 2, loss_mask).item())
        mse_ft = float(_masked_mean((force_pred[..., 1] - force_true[..., 1]) ** 2, loss_mask).item())

    if lambda_physics > 0:
        loss_physics = L_physics(
            force_pred,
            epsilon_pred,
            T_pred,
            alpha_p_um,
            epsilon_dot,
            dt=dt,
            loss_mask=loss_mask,
            force_min=force_min,
            force_max=force_max,
            n_rpm=n_rpm,
            v_f_mm_min=v_f_mm_min,
        )
    else:
        loss_physics = torch.tensor(0.0, device=force_pred.device)

    if lambda_strain > 0:
        eps_norm = epsilon_pred_norm if epsilon_pred_norm is not None else config.eps_unit_from_phys(epsilon_pred)
        loss_strain = L_strain(eps_norm, loss_mask)
    else:
        loss_strain = torch.tensor(0.0, device=force_pred.device)

    if lambda_temp_range > 0:
        loss_temp = L_temp(
            T_pred,
            lambda_range=1.0,
            lambda_cont=0.0,
            loss_mask=loss_mask,
            T_ref_K=T_ref_K,
        )
    else:
        loss_temp = torch.tensor(0.0, device=force_pred.device)

    lambda_regen = config.get_lambda_regen()
    if force_regen is not None:
        mask = regen_mask if loss_mask is None else loss_mask if regen_mask is None else loss_mask & regen_mask
        loss_regen = L_regen(force_pred, force_regen, mask)
    elif lambda_regen > 0:
        raise ValueError("启用 L_regen 时必须提供 force_regen")
    else:
        loss_regen = torch.tensor(0.0, device=force_pred.device)

    w_data_t = lambda_data * loss_data
    w_physics_t = lambda_physics * loss_physics
    w_strain_t = lambda_strain * loss_strain
    w_temp_t = lambda_temp_range * loss_temp
    w_regen_t = lambda_regen * loss_regen
    loss = w_data_t + w_physics_t + w_strain_t + w_temp_t + w_regen_t

    losses_dict = {
        "total": loss.item(),
        "data": loss_data.item(),
        "data_fc": mse_fc,
        "data_ft": mse_ft,
        "physics": loss_physics.item(),
        "strain": loss_strain.item(),
        "temp": loss_temp.item(),
        "regen": loss_regen.item(),
        "w_data": w_data_t.item(),
        "w_physics": w_physics_t.item(),
        "w_strain": w_strain_t.item(),
        "w_temp": w_temp_t.item(),
        "w_regen": w_regen_t.item(),
    }
    return loss, losses_dict


def test_loss_functions():
    """双通道损失冒烟测试。"""
    print("测试双通道损失函数...")
    batch_size, window = 4, 16
    force_pred = torch.randn(batch_size, window, 2) * 0.3
    force_true = torch.randn(batch_size, window, 2) * 0.3
    eps_unit = torch.full((batch_size, window), 0.35)
    epsilon_pred = config.eps_phys_from_unit(eps_unit)
    T_pred = torch.full((batch_size, window), config.temp_unit_from_phys(700.0))
    alpha_p_um = torch.full((batch_size,), 3.0)
    n_rpm = torch.full((batch_size,), 1000.0)
    edot = formulas.kinematic_strain_rate(n_rpm, alpha_p_um)
    force_min = {"Fc": 0.15, "Ft": 0.30}
    force_max = {"Fc": 0.60, "Ft": 1.45}

    loss_total, losses_dict = L_total(
        force_pred,
        epsilon_pred,
        T_pred,
        force_true,
        alpha_p_um,
        use_variance_penalty=True,
        force_min=force_min,
        force_max=force_max,
        epsilon_pred_norm=eps_unit,
        epsilon_dot=edot,
        T_ref_K=torch.full((batch_size,), 700.0),
        n_rpm=n_rpm,
        v_f_mm_min=torch.full((batch_size,), 2.0),
    )
    print(f"L_total = {loss_total.item():.6f} | {losses_dict}")
    assert torch.isfinite(loss_total), "损失包含 NaN/Inf!"
    print("OK: 双通道损失函数测试通过")


if __name__ == "__main__":
    test_loss_functions()
