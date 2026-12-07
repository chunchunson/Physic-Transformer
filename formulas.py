"""
formulas.py - 物理公式的 PyTorch 实现

实现 10 个物理公式（来自 FORMULAS_2026-03-19.md）：
  公式 1: 切削力总公式
  公式 2: 本构应力（修正 Z-A 模型）
  公式 3: 热激活应力（Hall-Petch + Taylor）
  公式 4: 动态应力（粘性阻尼）
  公式 5: 无量纲温度
  公式 6: 参考平均应变（Oxley）
  公式 7: 无量纲应变率
  公式 8: 剪切模量温度依赖
  公式 9: C₁ 计算公式（Hall-Petch）
  公式 10: C₂ 计算公式（应变率软化）

所有公式支持自动微分（用于 PINN 物理约束）

作者：PINN-LSTM Code Generator
创建日期：2026-03-25
"""

import math

import torch
import config

# ============================================================================
# 公式 5：无量纲温度定义
# ============================================================================

def formula_5_T_star(T):
    """
    公式 5：无量纲温度定义
    
    T* = (Tm - T) / (Tm - Tr)
    
    参数：
      T: 实际温度 (K) [tensor]
    
    返回：
      T_star: 无量纲温度 [tensor]，范围 [0, 1]
      
    特性：
      T = Tr → T* = 1（最"冷"）
      T = Tm → T* = 0（最"热"）
    """
    Tm = config.T_m_K
    Tr = config.T_r_K
    T_star = (Tm - T) / (Tm - Tr)
    return T_star

# ============================================================================
# 公式 7：无量纲应变率定义
# ============================================================================

def formula_7_epsilon_dot_star(epsilon_dot):
    """
    公式 7：无量纲应变率定义
    
    ε̇* = ε̇ / ε̇₀
    
    参数：
      epsilon_dot: 实际应变率 (s⁻¹) [tensor]
    
    返回：
      epsilon_dot_star: 无量纲应变率 [tensor]
    """
    epsilon_dot_0 = config.epsilon_dot_0
    epsilon_dot_star = epsilon_dot / epsilon_dot_0
    return epsilon_dot_star

# ============================================================================
# 公式 8：剪切模量温度依赖
# ============================================================================

def formula_8_G(T):
    """
    公式 8：剪切模量温度依赖
    
    G = 48.66 - 0.032223 * T
    
    参数：
      T: 实际温度 (K) [tensor]
    
    返回：
      G: 剪切模量 (GPa) [tensor]
      
    验证：
      T = 300K → G = 38.99 GPa
      T = 1300K → G = 6.77 GPa
    """
    G = 48.66 - 0.032223 * T
    return G

# ============================================================================
# 公式 9：C₁ 计算公式（Hall-Petch）
# ============================================================================

def formula_9_C1():
    """
    公式 9：C₁ 计算公式（Hall-Petch 型晶粒强化）
    
    C₁ = a + k / √d
    
    返回：
      C1: 基础强度系数 (MPa) [float]
      
    注意：
      这是常数，不依赖应变率或温度
    """
    a = config.a_MPa
    k = config.k_MPa_m05
    # 晶粒尺寸按 10 μm 的数值代入，不换算成 m。
    d = config.d_um
    C1 = a + k / math.sqrt(d)
    return float(C1)  # 返回 Python float

# ============================================================================
# 公式 10：C₂ 计算公式（应变率软化）
# ============================================================================

def formula_10_C2(epsilon_dot):
    """
    公式 10：C₂ 计算公式（应变率相关的硬化系数）
    
    C₂ = B * (1 - ln(ε̇) / ln(D₀))^n₁
    
    参数：
      epsilon_dot: 应变率 (s⁻¹) [tensor]
    
    返回：
      C2: 应变硬化系数 (MPa) [tensor]
      
    数值保护：
      当 ln(ε̇) → ln(D₀) 时，括号内→0，n₁<0 会导致发散
      使用截断保护：x = max(0.01, 1 - ln(ε̇)/ln(D₀))
    """
    B = config.B_MPa
    D0 = config.D0_s
    n1 = config.n1
    
    # 数值保护：截断
    # P1 修复：epsilon_dot 保护，避免 ln(0)
    epsilon_dot_safe = torch.clamp(epsilon_dot, min=1e-4)
    x = 1.0 - torch.log(epsilon_dot_safe) / math.log(D0)
    x = torch.clamp(x, min=0.01, max=10.0)  # 保证括号内为正且有上界
    
    C2 = B * torch.pow(x, n1)
    return C2

# ============================================================================
# 公式 2：本构应力（修正 Z-A 模型）
# ============================================================================

def formula_2_sigma_ah(epsilon, epsilon_dot, T):
    """
    公式 2：本构应力（修正 Z-A 模型）
    
    σ^ah = (C₁ + C₂·ε^n) · exp{-(C₃ + C₄·ε)·T* + (C₅ + C₆·T*)·ln(ε̇*)}
    
    参数：
      epsilon: 应变 [tensor]
      epsilon_dot: 应变率 (s⁻¹) [tensor]
      T: 温度 (K) [tensor]
    
    返回：
      sigma_ah: 本构应力 (MPa) [tensor]
      
    物理意义：
      流变应力 = 应变硬化 × exp(温度软化 + 应变率硬化)
      
    注意：
      C₂ 依赖应变率，需要动态计算（公式 10）
    """
    # 常数
    C1 = formula_9_C1()
    C2 = formula_10_C2(epsilon_dot)
    C3 = config.C3
    C4 = config.C4
    C5 = config.C5
    C6 = config.C6
    n = config.n
    
    # 无量纲量
    T_star = formula_5_T_star(T)
    epsilon_dot_star = formula_7_epsilon_dot_star(epsilon_dot)
    
    # 应变硬化项
    # P1 修复：epsilon 保护，避免负值导致复数
    epsilon_safe = torch.clamp(epsilon, min=1e-8)
    strain_hardening = C1 + C2 * torch.pow(epsilon_safe, n)
    
    # 指数项（温度软化 + 应变率硬化）
    # P1 修复：数值保护，避免 exp() 溢出
    log_epsilon_dot_star = torch.log(torch.clamp(epsilon_dot_star, min=1e-8))
    exp_arg = -(C3 + C4 * epsilon) * T_star + (C5 + C6 * T_star) * log_epsilon_dot_star
    # 限制指数参数范围，避免 overflow
    exp_arg = torch.clamp(exp_arg, min=-50.0, max=50.0)
    
    # 本构应力
    sigma_ah = strain_hardening * torch.exp(exp_arg)
    
    return sigma_ah

# ============================================================================
# 公式 3：热激活应力（Hall-Petch + Taylor）
# ============================================================================

def formula_3_sigma_ath(T):
    """
    公式 3：热激活应力（Hall-Petch 晶界强化 + Taylor 位错强化）
    
    σ^ath = (α_g·G·√b) / √d + α_ρ·G·b·√ρ
    
    参数：
      T: 温度 (K) [tensor]
    
    返回：
      sigma_ath: 热激活应力 (MPa) [tensor]
      
    物理意义：
      热激活应力 = 晶界强化 + 位错强化
      
    注意：
      G 依赖温度（公式 8），所以 σ^ath 也间接依赖温度
      计算结果从 GPa 转换为 MPa（×1000）
    """
    # 常数
    alpha_g = config.alpha_g
    alpha_rho = config.alpha_rho
    b = config.b_m
    d = config.d_m
    rho = config.rho
    
    # 剪切模量（依赖温度）
    G = formula_8_G(T)  # GPa
    # P1 修复：G 保护，避免负值（高温时 G 可能为负）
    G = torch.clamp(G, min=1.0, max=100.0)
    
    # 晶界强化项（Hall-Petch）
    hall_petch = (alpha_g * G * math.sqrt(b)) / math.sqrt(d)
    
    # 位错强化项（Taylor）
    taylor = alpha_rho * G * b * math.sqrt(rho)
    
    # 总热激活应力（GPa → MPa）
    sigma_ath = (hall_petch + taylor) * 1000.0
    
    return sigma_ath

# ============================================================================
# 公式 4：动态应力（粘性阻尼）
# ============================================================================

def formula_4_sigma_d(epsilon_dot):
    """
    公式 4：动态应力（粘性阻尼）
    
    σ^d = α_d · ε̇
    
    参数：
      epsilon_dot: 应变率 (s⁻¹) [tensor]
    
    返回：
      sigma_d: 动态应力 (MPa) [tensor]
      
    物理意义：
      动态应力 = 粘性系数 × 应变率
      
    注意：
      α_d = 0.0045 MPa·s（4.5 kPa·s）
    """
    alpha_d = config.alpha_d_MPa_s
    sigma_d = alpha_d * epsilon_dot
    return sigma_d

# ============================================================================
# 公式 6：参考平均应变（Oxley）
# ============================================================================

def formula_6_epsilon_ref():
    """
    公式 6：参考平均应变（基于切削几何）
    
    ε_ref = cos(α₀) / [2·sin(φ)·cos(φ - α₀)]
    
    返回：
      epsilon_ref: 参考应变 [float]
      
    注意：
      α₀ = 0°（刀具前角）
      φ = 45°（剪切角，因 α₀=0, α_t=α_p）
      
      简化：ε_ref = cos(0°) / [2·sin(45°)·cos(45°)] = 1.0
    """
    alpha_0 = config.alpha_0_rad
    phi = config.phi_rad
    
    epsilon_ref = math.cos(alpha_0) / (2.0 * math.sin(phi) * math.cos(phi - alpha_0))
    return float(epsilon_ref)


def window_temperature_k(feed_um, ap_um, f_mean_n):
    """剪切区温度 (K)。只依赖进给、切深和窗口平均力，不依赖转速。

    标量与原先 math 路径一致。张量用于滚动时按当前 0.15 s 力重算。
    温度限制在室温和熔点之间。
    """
    r_e = float(config.r_e_m)
    if isinstance(f_mean_n, torch.Tensor) or isinstance(feed_um, torch.Tensor):
        feed = feed_um if isinstance(feed_um, torch.Tensor) else torch.as_tensor(
            feed_um, dtype=torch.float32, device=f_mean_n.device
        )
        ap_in = ap_um if isinstance(ap_um, torch.Tensor) else torch.as_tensor(
            ap_um, dtype=feed.dtype, device=feed.device
        )
        force = f_mean_n if isinstance(f_mean_n, torch.Tensor) else torch.as_tensor(
            f_mean_n, dtype=feed.dtype, device=feed.device
        )
        feed = feed.reshape(-1).float()
        ap_in = ap_in.reshape(-1).to(device=feed.device, dtype=feed.dtype)
        force = force.reshape(-1).to(device=feed.device, dtype=feed.dtype)
        h = torch.clamp(feed, min=1e-6) * 1e-6
        ap = torch.clamp(ap_in, min=1e-6) * 1e-6
        width = 2.0 * torch.sqrt(torch.clamp(2.0 * r_e * ap - ap * ap, min=0.0))
        denom = (
            float(config.TC4_RHO_KG_M3)
            * float(config.TC4_CP_J_KG_K)
            * h
            * torch.clamp(width, min=1e-12)
        )
        rise = float(config.HEAT_TO_CHIP) * torch.clamp(force, min=0.0) / denom
        t_r = float(config.T_r_K)
        return torch.clamp(t_r + rise, min=t_r, max=float(config.T_m_K))

    h = max(float(feed_um), 1e-6) * 1e-6
    ap = max(float(ap_um), 1e-6) * 1e-6
    width = 2.0 * math.sqrt(max(2.0 * r_e * ap - ap * ap, 0.0))
    denom = (
        config.TC4_RHO_KG_M3
        * config.TC4_CP_J_KG_K
        * h
        * max(width, 1e-12)
    )
    rise = config.HEAT_TO_CHIP * max(float(f_mean_n), 0.0) / denom
    return min(float(config.T_m_K), max(float(config.T_r_K), float(config.T_r_K) + rise))


def window_physics_refs(feed_um: float, ap_um: float, f_mean_n: float):
    """过去 0.15 s 窗口的参考应变和温度。应变率由网络从这段上下文给出。"""
    alpha = float(config.alpha_0_rad)
    phi = float(config.phi_rad)
    eps = math.cos(alpha) / (2.0 * math.sin(phi) * math.cos(phi - alpha))
    temp = float(window_temperature_k(feed_um, ap_um, f_mean_n))
    return float(eps), temp

# ============================================================================
# 公式 1：切削力总公式
# ============================================================================

def formula_1_geo_factor(alpha_p_um):
    """
    公式 1 的几何因子（单独计算，便于重用）

    alpha_p_um: 标量或张量 [B]，返回同形状 geo_factor。
    """
    r_e = config.r_e_m * 1000.0
    denominator = (3 ** 0.5) * math.sin(config.phi_rad)

    if isinstance(alpha_p_um, torch.Tensor):
        ap = alpha_p_um.float()
        alpha_p = ap * 1e-3
        inside = torch.clamp(2.0 * r_e * alpha_p - alpha_p ** 2, min=1e-12)
        sqrt_term = torch.sqrt(inside)
        return 2.0 * alpha_p * sqrt_term / denominator

    alpha_p = float(alpha_p_um) * 1e-3
    sqrt_term = max(2.0 * r_e * alpha_p - alpha_p ** 2, 1e-12) ** 0.5
    return 2.0 * alpha_p * sqrt_term / denominator

def formula_1_complete(alpha_p_um, sigma_ah, sigma_ath, sigma_d):
    """
    公式 1（论文 Eq. 15）：剪切面内部剪切力 F_i 计算（几何因子 × 应力项）
    
    F_i = geo_factor × stress_sum
    stress_sum = (f_α·k_α + f_β·k_β)·σ^ah + σ^ath + σ^d
    
    参数：
      alpha_p_um: 切削深度 (μm)
      sigma_ah: 本构应力 (MPa) [tensor]
      sigma_ath: 热激活应力 (MPa) [tensor]
      sigma_d: 动态应力 (MPa) [tensor]
    
    返回：
      F_i: 剪切面内部剪切力 (N) [tensor]
    """
    # 体积分数加权系数
    weighted_coeff = config.f_alpha * config.k_alpha + config.f_beta * config.k_beta
    
    # 应力和
    stress_sum = weighted_coeff * sigma_ah + sigma_ath + sigma_d
    
    geo_factor = formula_1_geo_factor(alpha_p_um)
    if isinstance(geo_factor, torch.Tensor):
        if geo_factor.dim() == 1 and stress_sum.dim() == 2:
            geo_factor = geo_factor.unsqueeze(-1)
        return geo_factor * stress_sum
    coeff = torch.tensor(float(geo_factor), device=stress_sum.device, dtype=stress_sum.dtype)
    return coeff * stress_sum


def feed_um_from_params(n_rpm, v_f_mm_min):
    """每转进给量 f（μm/rev）。"""
    rpm = n_rpm.clamp_min(1e-6) if torch.is_tensor(n_rpm) else max(n_rpm, 1e-6)
    return 1000.0 * v_f_mm_min / rpm


def tool_contact_arc_mm(alpha_p_um):
    """刀尖接触长度 Le（mm），切深输入为 μm。"""
    ap_mm = alpha_p_um * 1e-3
    r_e_mm = config.r_e_m * 1000.0
    inside = 2.0 * r_e_mm * ap_mm - ap_mm ** 2
    if torch.is_tensor(inside):
        return torch.sqrt(inside.clamp_min(1e-12))
    return math.sqrt(max(inside, 1e-12))


def kinematic_strain_rate(n_rpm, alpha_p_um):
    """剪切区运动学应变率（s⁻¹）。"""
    if torch.is_tensor(n_rpm) or torch.is_tensor(alpha_p_um):
        ref = n_rpm if torch.is_tensor(n_rpm) else alpha_p_um
        dtype = ref.dtype if ref.is_floating_point() else torch.float32
        rpm = torch.as_tensor(n_rpm, device=ref.device, dtype=dtype).clamp_min(1e-6)
        alpha_p_um = torch.as_tensor(alpha_p_um, device=ref.device, dtype=dtype)
    else:
        rpm = max(float(n_rpm), 1e-6)

    vc_mm_s = math.pi * config.workpiece_diameter_mm * rpm / 60.0
    vs_mm_s = vc_mm_s * math.cos(config.alpha_0_rad) / math.cos(config.phi_rad - config.alpha_0_rad)
    le_mm = tool_contact_arc_mm(alpha_p_um)
    return vs_mm_s / (math.sqrt(3.0) * le_mm)


def stress_sum_total(sigma_ah, sigma_ath, sigma_d):
    """与 Eq. 15 相同的体积分数加权总应力（MPa）。"""
    weight = config.f_alpha * config.k_alpha + config.f_beta * config.k_beta
    return weight * sigma_ah + sigma_ath + sigma_d


def _broadcast_geometry(geometry, stress_or_force):
    """每窗几何量 [B] 与逐时刻应力或力 [B,W] 对齐。"""
    if torch.is_tensor(geometry) and geometry.ndim == 1 and getattr(stress_or_force, "ndim", 0) == 2:
        return geometry.unsqueeze(-1)
    return geometry


def formula_1_turning_shear(alpha_p_um, feed_um, sigma_ah, sigma_ath, sigma_d):
    """车削剪切力（N）。每转进给 f 取代原式的 alpha_t = ap。"""
    le = tool_contact_arc_mm(alpha_p_um)
    geometry = 2.0 * (feed_um * 1e-3) * le / (math.sqrt(3.0) * math.sin(config.phi_rad))
    stress = stress_sum_total(sigma_ah, sigma_ath, sigma_d)
    return _broadcast_geometry(geometry, stress) * stress


def formula_1_micro_turning_res(alpha_p_um, feed_um, sigma_ah, sigma_ath, sigma_d, c_s=None, k_p=None):
    """微车削合力（N）。c_s ≈ 0.5 表示刀尖单侧参与切削，k_p·Le 为刃口犁削力（Albrecht）。"""
    if c_s is None or k_p is None:
        calibration = config.get_physics_calibration()
        c_s = calibration["c_s"] if c_s is None else c_s
        k_p = calibration["k_p"] if k_p is None else k_p
    shear = formula_1_turning_shear(alpha_p_um, feed_um, sigma_ah, sigma_ath, sigma_d)
    le = _broadcast_geometry(tool_contact_arc_mm(alpha_p_um), shear)
    return c_s * shear + k_p * le


def formula_1_micro_turning_dual(
    alpha_p_um, feed_um, sigma_ah, sigma_ath, sigma_d, *,
    c_s_fc=None, k_p_fc=None, c_s_ft=None, k_p_ft=None, calibration=None,
):
    """微车削主切削力和推力（N）。"""
    if any(coefficient is None for coefficient in (c_s_fc, k_p_fc, c_s_ft, k_p_ft)):
        calibration = calibration or config.get_dual_physics_calibration()
        c_s_fc = calibration["c_s_fc"] if c_s_fc is None else c_s_fc
        k_p_fc = calibration["k_p_fc"] if k_p_fc is None else k_p_fc
        c_s_ft = calibration["c_s_ft"] if c_s_ft is None else c_s_ft
        k_p_ft = calibration["k_p_ft"] if k_p_ft is None else k_p_ft
    shear = formula_1_turning_shear(alpha_p_um, feed_um, sigma_ah, sigma_ath, sigma_d)
    le = _broadcast_geometry(tool_contact_arc_mm(alpha_p_um), shear)
    return c_s_fc * shear + k_p_fc * le, c_s_ft * shear + k_p_ft * le


def solve_process_refs(
    alpha_p_um: float, n_rpm: float, v_f_mm_min: float, *,
    calibration: dict | None = None, tol: float = 1e-6, max_iter: int = 80,
) -> dict:
    """仅用工艺参数和校准系数求解应变、温度及力参考值。"""
    for name, value in (("alpha_p_um", alpha_p_um), ("n_rpm", n_rpm), ("v_f_mm_min", v_f_mm_min)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")

    alpha_p_um = float(alpha_p_um)
    eps_ref = formula_6_epsilon_ref()
    edot_kin = float(kinematic_strain_rate(float(n_rpm), alpha_p_um))
    feed_um = float(feed_um_from_params(float(n_rpm), float(v_f_mm_min)))
    t_lo, t_hi = float(config.T_MIN), float(config.T_MAX)
    calibration = calibration or config.get_dual_physics_calibration()

    with torch.no_grad():
        eps = torch.tensor(eps_ref, dtype=torch.float64)
        edot = torch.tensor(edot_kin, dtype=torch.float64)
        sigma_d = formula_4_sigma_d(edot)

        def forces_at(t_k: float) -> tuple[float, float]:
            temp = torch.tensor(t_k, dtype=torch.float64)
            fc, ft = formula_1_micro_turning_dual(
                alpha_p_um, feed_um, formula_2_sigma_ah(eps, edot, temp),
                formula_3_sigma_ath(temp), sigma_d, calibration=calibration,
            )
            return float(fc), float(ft)

        def t_map(t_k: float) -> float:
            fc, _ = forces_at(t_k)
            return min(t_hi, max(t_lo, window_temperature_k(feed_um, alpha_p_um, fc)))

        if t_lo == t_map(t_lo):
            t_ref = t_lo
        elif t_hi == t_map(t_hi):
            t_ref = t_hi
        else:
            lo, hi = t_lo, t_hi
            for _ in range(max_iter):
                mid = 0.5 * (lo + hi)
                g_mid = mid - t_map(mid)
                if hi - lo <= tol or abs(g_mid) <= tol:
                    break
                if g_mid < 0:
                    lo = mid
                else:
                    hi = mid
            t_ref = 0.5 * (lo + hi)

        fc_mech_n, ft_mech_n = forces_at(t_ref)
        residual_k = abs(t_ref - t_map(t_ref))

    return {
        "eps_ref": float(eps_ref),
        "T_ref_K": float(t_ref),
        "edot_kin": float(edot_kin),
        "Fc_mech_N": float(fc_mech_n),
        "Ft_mech_N": float(ft_mech_n),
        "residual_K": float(residual_k),
        "temp_saturated": t_ref <= t_lo + 1e-6 or t_ref >= t_hi - 1e-6,
    }


def resultant_force(fc: torch.Tensor, ft: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """正交切削分力 (Fc, Ft) 的合成力幅值 √(Fc² + Ft²)，用于与 Eq.(15) 剪切面内力 F_i 对齐。"""
    return torch.sqrt(fc * fc + ft * ft + eps)

# ============================================================================
# 测试函数
# ============================================================================

def test_formulas():
    """测试所有公式"""
    print("测试物理公式...")
    
    # 测试值
    epsilon = torch.tensor(0.5)
    epsilon_dot = torch.tensor(100.0)
    T = torch.tensor(500.0)
    alpha_p_um = 3.0
    
    # 公式 5
    T_star = formula_5_T_star(T)
    print(f"公式 5: T* = {T_star:.4f} (T={T.item()}K)")
    
    # 公式 7
    epsilon_dot_star = formula_7_epsilon_dot_star(epsilon_dot)
    print(f"公式 7: ε̇* = {epsilon_dot_star:.4f} (ε̇={epsilon_dot.item()}s⁻¹)")
    
    # 公式 8
    G = formula_8_G(T)
    print(f"公式 8: G = {G:.2f} GPa (T={T.item()}K)")
    
    # 公式 9
    C1 = formula_9_C1()
    print(f"公式 9: C₁ = {C1:.2f} MPa")
    
    # 公式 10
    C2 = formula_10_C2(epsilon_dot)
    print(f"公式 10: C₂ = {C2:.2f} MPa (ε̇={epsilon_dot.item()}s⁻¹)")
    
    # 公式 2
    sigma_ah = formula_2_sigma_ah(epsilon, epsilon_dot, T)
    print(f"公式 2: σ^ah = {sigma_ah.item():.2f} MPa")
    
    # 公式 3
    sigma_ath = formula_3_sigma_ath(T)
    print(f"公式 3: σ^ath = {sigma_ath.item():.2f} MPa")
    
    # 公式 4
    sigma_d = formula_4_sigma_d(epsilon_dot)
    print(f"公式 4: σ^d = {sigma_d.item():.4f} MPa")
    
    # 公式 6
    epsilon_ref = formula_6_epsilon_ref()
    print(f"公式 6: ε_ref = {epsilon_ref:.4f}")
    
    # 公式 1
    F = formula_1_complete(alpha_p_um, sigma_ah, sigma_ath, sigma_d)
    print(f"公式 1: F = {F.item():.4f} N (α_p={alpha_p_um}μm)")
    
    print("公式测试完成！")

if __name__ == "__main__":
    test_formulas()
