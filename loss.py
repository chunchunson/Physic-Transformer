"""
loss.py - PINN-LSTM 四项损失函数（支持时间序列输出）

实现：
  L_data: 数据残差项（监督学习）
  L_physics: 物理约束项（Z-A 本构一致性）
  L_strain: 应变约束项（Oxley 参考应变）
  L_temp: 温度约束项（范围 + 连续性）

总损失：
  L_total = λ₁·L_data + λ₂·L_physics + λ₃·L_strain + λ₄·L_temp

支持：
  - 损失掩码（用于段间缓冲区，权重=0）
  - 有限差分计算应变率（替代自动微分）
  - 时间序列输出 [B, W]
  - Apple Silicon MPS 加速

作者：PINN-LSTM Code Generator
创建日期：2026-03-25
修改日期：2026-04-18 - 添加时序损失函数
"""

import torch
import torch.nn.functional as F
import config
import formulas

# ============================================================================
# 辅助函数：有限差分计算应变率
# ============================================================================

def _smooth_epsilon_temporal(epsilon: torch.Tensor, kernel: int = 3) -> torch.Tensor:
    """仅 [B, W] 时序应变做滑动平均，降低差分噪声。"""
    if epsilon.dim() != 2 or kernel < 2:
        return epsilon
    pad = kernel // 2
    x = epsilon.unsqueeze(1)
    x = F.pad(x, (pad, pad), mode="replicate")
    return F.avg_pool1d(x, kernel_size=kernel, stride=1).squeeze(1)


def _normalize_alpha_p_batch(alpha_p_um, batch_size: int, device, dtype) -> torch.Tensor:
    """将 alpha_p 规范为 [B] 张量，支持标量 / [B] / [B,1]。"""
    if isinstance(alpha_p_um, torch.Tensor):
        ap = alpha_p_um.reshape(-1).to(device=device, dtype=dtype)
    else:
        ap = torch.full((batch_size,), float(alpha_p_um), device=device, dtype=dtype)
    if ap.numel() == 1 and batch_size > 1:
        ap = ap.expand(batch_size)
    return ap


def safe_geo_factor(alpha_p_um, batch_size=1):
    """逐样本几何因子 [B]。"""
    ap = _normalize_alpha_p_batch(alpha_p_um, batch_size, torch.device("cpu"), torch.float32)
    return formulas.formula_1_geo_factor(ap)


# ============================================================================
# L_data：数据残差项
# ============================================================================

def L_data(F_c_pred, F_c_true, loss_mask=None, add_variance_penalty=False):
    """
    L_data：数据残差项（监督学习）- 仅 F_c
    
    支持格式：
      - 标量：[batch]
      - 时序：[batch, window]

    L_data = MSE(F_c_pred, F_c_true)

    参数：
      F_c_pred: 预测的主切削力 [batch] 或 [batch, W] 或 [batch, 1]
      F_c_true: 真实的主切削力 [batch] 或 [batch, W] 或 [batch, 1]
      loss_mask: 损失掩码 [batch] 或 [batch, W]（可选，用于缓冲区权重=0）
      add_variance_penalty: 是否添加方差正则化（可选，帮助匹配方差）

    返回：
      loss: 数据残差损失 [scalar]

    物理意义：
      监督学习项，确保网络输出接近实验测量值

    修改：2026-03-26 - 仅使用 F_c
    新增：2026-04-09 - 可选方差正则化，防止预测方差过大
    新增：2026-04-18 - 支持时序输出 [B, W]

    注意：
      - 只约束 F_c（有实验测量值）
      - ε, T 无测量值，不用 L_data
    """
    # 确保形状一致：处理 [B, 1] → [B] 的情况
    if F_c_pred.dim() == 2 and F_c_pred.shape[1] == 1:
        F_c_pred = F_c_pred.squeeze(-1)
    if F_c_true.dim() == 2 and F_c_true.shape[1] == 1:
        F_c_true = F_c_true.squeeze(-1)

    # 逐元素平方误差
    error_c = (F_c_pred - F_c_true) ** 2

    # 应用损失掩码（如果有）
    if loss_mask is not None:
        mask_sum = loss_mask.sum()
        if mask_sum > 0:
            loss_c = (error_c * loss_mask).sum() / mask_sum
        else:
            loss_c = error_c.mean()
    else:
        loss_c = error_c.mean()

    loss = loss_c

    # 可选：添加方差正则化，防止预测方差过大
    if add_variance_penalty:
        var_pred = torch.var(F_c_pred)
        var_true = torch.var(F_c_true)
        var_penalty = (var_pred - var_true) ** 2
        vp_w = float(config.HYPERPARAMS.get("variance_penalty_weight", 0.1))
        loss = loss + vp_w * var_penalty

    return loss

# ============================================================================
# L_physics：物理约束项（Z-A 本构一致性）
# ============================================================================

def L_physics(
    F_c_pred,
    epsilon,
    T,
    alpha_p_um,
    epsilon_dot,
    dt=None,
    loss_mask=None,
    f_c_min=None,
    f_c_max=None,
):
    """
    L_physics：预测力与 ZA 本构力一致。

    应变率由网络根据前 1500 点给出，并已限制在 config 的范围内。
    dt 保留是为了兼容旧调用，这里不参与计算。
    """
    del dt
    if epsilon_dot.dim() == 1 and epsilon.dim() == 2:
        epsilon_dot = epsilon_dot.view(-1, 1).expand_as(epsilon)
    epsilon_dot = torch.clamp(epsilon_dot, min=1e-8)

    # 反归一化温度：[0, 1] → [T_MIN, T_MAX] K
    T_raw = T * (config.T_MAX - config.T_MIN) + config.T_MIN

    sigma_ah = formulas.formula_2_sigma_ah(epsilon, epsilon_dot, T_raw)
    
    # 公式 3: σ^ath
    sigma_ath = formulas.formula_3_sigma_ath(T_raw)
    
    # 公式 4: σ^d
    sigma_d = formulas.formula_4_sigma_d(epsilon_dot)
    
    # ========== 步骤 5: 公式 1 → F_ZA（逐样本 alpha_p） ==========
    batch_size = F_c_pred.shape[0]
    alpha_p_b = _normalize_alpha_p_batch(
        alpha_p_um, batch_size, F_c_pred.device, F_c_pred.dtype
    )
    F_ZA = formulas.formula_1_complete(alpha_p_b, sigma_ah, sigma_ath, sigma_d)

    # 确保形状一致：处理 [B, 1] → [B] 的情况
    if F_ZA.dim() == 2 and F_ZA.shape[1] == 1:
        F_ZA = F_ZA.squeeze(-1)

    # ========== 步骤 6: 计算残差（仅 F_c） ==========
    lo = float(f_c_min if f_c_min is not None else config.F_C_MIN)
    hi = float(f_c_max if f_c_max is not None else config.F_C_MAX)
    span = max(hi - lo, 1e-12)
    F_ZA_norm = (F_ZA - lo) / span * 2.0 - 1.0

    # 温和的 clamp，允许小的异常值但防止极端值
    F_ZA_norm = torch.clamp(F_ZA_norm, -1.5, 1.5)

    # 计算归一化后的残差
    error_c = (F_c_pred - F_ZA_norm) ** 2

    # 应用损失掩码
    if loss_mask is not None:
        error_c = error_c * loss_mask
        mask_sum = loss_mask.sum()
        if mask_sum > 0:
            loss = error_c.sum() / mask_sum
        else:
            loss = error_c.mean()
    else:
        loss = error_c.mean()

    return loss

# ============================================================================
# L_strain：应变约束项（Oxley 参考应变）
# ============================================================================

def epsilon_ref_unit() -> float:
    """Oxley 参考应变在 [0,1] 归一化空间的值。"""
    eps_ref = formulas.formula_6_epsilon_ref()
    return float(config.eps_unit_from_phys(eps_ref))


def L_strain(epsilon_pred_norm, loss_mask=None):
    """
    L_strain：应变约束项（Oxley 参考应变，[0,1] 空间）

    仅约束预测窗口的 ε 均值接近 ε_ref，允许窗口内时序波动。
    """
    target = epsilon_ref_unit()

    if epsilon_pred_norm.dim() == 2:
        if loss_mask is not None:
            msum = loss_mask.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            eps_mean = (epsilon_pred_norm * loss_mask).sum(dim=-1, keepdim=True) / msum
            eps_mean = eps_mean.squeeze(-1)
        else:
            eps_mean = epsilon_pred_norm.mean(dim=-1)
        loss = ((eps_mean - target) ** 2).mean()
    else:
        if loss_mask is not None:
            error = (epsilon_pred_norm - target) ** 2 * loss_mask
            mask_sum = loss_mask.sum()
            if mask_sum > 0:
                loss = error.sum() / mask_sum
            else:
                loss = error.mean()
        else:
            loss = ((epsilon_pred_norm - target) ** 2).mean()

    return loss

# ============================================================================
# L_temp：温度约束项（范围 + 连续性）
# ============================================================================

def L_temp(T_pred, lambda_range=1.0, lambda_cont=0.1, loss_mask=None, T_ref_K=None):
    """
    L_temp：温度约束项（范围 + 连续性）
    
    支持格式：
      - 标量：[batch]
      - 时序：[batch, window]

    L_temp = λ_range·L_range + λ_cont·L_cont

    L_range: 范围约束
      = ReLU(T_MIN - T) + ReLU(T - T_MAX)
      物理意义：温度必须在 [T_MIN, T_MAX] K 范围内

    L_cont: 连续性约束
      = MSE(∂T/∂t*, 0)
      物理意义：温度变化平滑（不是恒定，而是连续）

    参数：
      T_pred: 预测的温度（归一化后，范围 [0, 1]）[batch] 或 [batch, W]
      lambda_range: 范围约束权重
      lambda_cont: 连续性约束权重
      loss_mask: 损失掩码 [batch] 或 [batch, W]（可选）

    返回：
      loss: 温度约束损失 [scalar]

    注意：
      模型输出的是归一化温度 [0, 1]，反归一化到 [T_MIN, T_MAX] K
    
    修改：2026-04-18 - 支持时序输出 [B, W]，移除连续性约束
    """
    T_pred = torch.clamp(T_pred, min=0.0, max=1.0)
    # 反归一化温度：[0, 1] → [T_MIN, T_MAX] K
    T_raw = T_pred * (config.T_MAX - config.T_MIN) + config.T_MIN

    # ReLU 惩罚：超出 config 边界才产生损失
    L_range = F.relu(config.T_MIN - T_raw) + F.relu(T_raw - config.T_MAX)

    if loss_mask is not None:
        L_range = L_range * loss_mask
        mask_sum = loss_mask.sum()
        if mask_sum > 0:
            L_range = L_range.sum() / mask_sum
        else:
            L_range = L_range.mean()
    else:
        L_range = L_range.mean()

    # 窗口功率温度；未传入时仍用固定参考温度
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
    L_ref = ((T_raw - T_ref) / span) ** 2
    if loss_mask is not None:
        L_ref = L_ref * loss_mask
        mask_sum = loss_mask.sum()
        if mask_sum > 0:
            L_ref = L_ref.sum() / mask_sum
        else:
            L_ref = L_ref.mean()
    else:
        L_ref = L_ref.mean()

    # ========== L_cont: 连续性约束 ==========
    # 时序情况下，可以添加简单的平滑约束（相邻帧的差分）
    # 但目前禁用，避免与物理约束冲突
    L_cont = torch.tensor(0.0, device=T_pred.device)

    # ========== 总温度约束 ==========
    loss = lambda_range * L_range + lambda_ref * L_ref + lambda_cont * L_cont

    return loss

# ============================================================================
# L_total：总损失函数
# ============================================================================

def L_total(F_c_pred, epsilon_pred, T_pred,
            F_c_true, alpha_p_um,
            dt=None, loss_mask=None, use_variance_penalty=False,
            epoch=1,
            f_c_min=None, f_c_max=None,
            epsilon_pred_norm=None,
            epsilon_dot=None,
            T_ref_K=None):
    """
    L_total：总损失函数（支持时序和标量输出）

    L_total = λ₁·L_data + λ₂·L_physics + λ₃·L_strain + λ₄·L_temp

    参数：
      F_c_pred: 预测的切削力 [batch] 或 [batch, W]
      epsilon_pred: 物理应变 ε_abs（供 L_physics）[batch] 或 [batch, W]
      epsilon_pred_norm: head 归一化应变（供 L_strain）；缺省时由 epsilon_pred 反推
      T_pred: 预测的温度 [batch] 或 [batch, W]
      F_c_true: 真实的切削力 [batch] 或 [batch, W]
      alpha_p_um: 切削深度 (μm)，标量或 [batch]
      dt: 采样时间间隔（秒），标量或 [batch]（用于有限差分）
      loss_mask: 损失掩码 [batch] 或 [batch, W]（可选）
      use_variance_penalty: 是否使用方差正则化（可选，防止预测方差过大）
      epoch: 当前训练轮数（用于课程学习权重调度）

    返回：
      loss: 总损失 [scalar]
      losses_dict: 各分项损失字典（用于日志记录）

    修改：2026-04-18 - 支持时序输出，添加 dt 参数
    修改：2026-04-19 - 从 config.get_lambdas(epoch) 动态获取权重（支持模式切换）
    修改：2026-04-19 P2 - 移除 use_autograd 参数（有限差分是 PDE 标准方法）
    """
    # 2026-04-19 修改：从 config.get_lambdas(epoch) 动态获取权重
    lambdas = config.get_lambdas(epoch=epoch)
    
    lambda_data = lambdas['lambda_data']
    lambda_physics = lambdas['lambda_physics']
    lambda_strain = lambdas['lambda_strain']
    lambda_temp_range = lambdas['lambda_temp_range']
    lambda_temp_cont = lambdas['lambda_temp_cont']

    # P4 修复：仅当 lambda > 0 时才计算损失，避免 0 * NaN = NaN
    loss_data = L_data(F_c_pred, F_c_true, loss_mask, add_variance_penalty=use_variance_penalty)

    if lambda_physics > 0:
        # P2 修改：移除 use_autograd 参数（有限差分是 PDE 标准方法）
        loss_physics = L_physics(
            F_c_pred, epsilon_pred, T_pred, alpha_p_um, epsilon_dot,
            dt=dt, loss_mask=loss_mask, f_c_min=f_c_min, f_c_max=f_c_max,
        )
    else:
        loss_physics = torch.tensor(0.0, device=F_c_pred.device)

    if lambda_strain > 0:
        eps_norm = epsilon_pred_norm
        if eps_norm is None:
            eps_norm = config.eps_unit_from_phys(epsilon_pred)
        loss_strain = L_strain(eps_norm, loss_mask)
    else:
        loss_strain = torch.tensor(0.0, device=F_c_pred.device)

    if lambda_temp_range > 0:
        # 权重仅由 L_total 外层 lambda_temp_range 施加，避免 L_temp 内二次乘权
        loss_temp = L_temp(T_pred,
                           lambda_range=1.0,
                           lambda_cont=0.0,
                           loss_mask=loss_mask,
                           T_ref_K=T_ref_K)
    else:
        loss_temp = torch.tensor(0.0, device=F_c_pred.device)

    # 分项损失（tensor 加权，供缩放与日志）
    w_data_t = lambda_data * loss_data
    w_physics_t = lambda_physics * loss_physics
    w_strain_t = lambda_strain * loss_strain
    w_temp_t = lambda_temp_range * loss_temp

    losses_dict = {
        'total': 0.0,
        'data': loss_data.item(),
        'physics': loss_physics.item(),
        'strain': loss_strain.item(),
        'temp': loss_temp.item(),
        'w_data': w_data_t.item(),
        'w_physics': w_physics_t.item(),
        'w_strain': w_strain_t.item(),
        'w_temp': w_temp_t.item(),
    }

    loss = w_data_t + w_physics_t + w_strain_t + w_temp_t
    losses_dict['total'] = loss.item()

    return loss, losses_dict

# ============================================================================
# 测试函数
# ============================================================================

def test_loss_functions():
    """测试损失函数"""
    print("测试损失函数...")

    # 测试数据（使用合理的范围，模拟真实模型输出）
    batch_size = 4
    F_c_pred = torch.randn(batch_size) * 0.3 + 0.5
    eps_unit = torch.full((batch_size,), 0.35)
    epsilon_pred = config.eps_phys_from_unit(eps_unit)
    T_pred = torch.full((batch_size,), config.temp_unit_from_phys(700.0))
    F_c_true = torch.randn(batch_size) * 0.3 + 0.5
    alpha_p_um = 3.0

    # L_data
    loss_data = L_data(F_c_pred, F_c_true)
    print(f"L_data = {loss_data.item():.6f}")

    # L_physics
    loss_physics = L_physics(F_c_pred, epsilon_pred, T_pred, alpha_p_um, torch.full((batch_size,), 1.0e5))
    print(f"L_physics = {loss_physics.item():.6f}")

    # L_strain
    loss_strain = L_strain(eps_unit)
    print(f"L_strain = {loss_strain.item():.6f}")

    # L_temp
    loss_temp = L_temp(T_pred)
    print(f"L_temp = {loss_temp.item():.6f}")

    # L_total
    loss_total, losses_dict = L_total(
        F_c_pred, epsilon_pred, T_pred,
        F_c_true, alpha_p_um,
        epsilon_pred_norm=eps_unit,
        epsilon_dot=torch.full((batch_size,), 1.0e5),
        T_ref_K=torch.full((batch_size,), 700.0),
    )
    print(f"L_total = {loss_total.item():.6f}")
    print(f"分项损失：{losses_dict}")

    # 验证没有 NaN/Inf
    assert not torch.isnan(loss_total), "损失包含 NaN!"
    assert not torch.isinf(loss_total), "损失包含 Inf!"
    print("OK: 所有损失值有效（无 NaN/Inf）")

    print("损失函数测试完成！")

if __name__ == "__main__":
    test_loss_functions()
