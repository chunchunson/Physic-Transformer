"""
scaler.py - 特征归一化/反归一化器

实现混合归一化策略：
  - F_c: Min-Max 归一化到 [-1, 1]
  - ε: Z-score 归一化（均值 0，方差 1）
  - T: Min-Max 归一化到 [0, 1]
  - α_p: Min-Max 归一化到 [0, 1]
  - t*: Min-Max 归一化到 [0, 1]

所有归一化参数基于训练集统计量（防止数据泄露）

作者：PINN-LSTM Code Generator
创建日期：2026-03-25
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Union

import torch
import numpy as np
import config


def _minmax_norm(arr, vmin: float, vmax: float, out_range: tuple = (-1.0, 1.0)):
    """通用 Min-Max 归一化。"""
    lo, hi = out_range
    is_tensor = isinstance(arr, torch.Tensor)
    span = vmax - vmin
    if span <= 0:
        mid = (lo + hi) / 2
        return torch.full_like(arr, mid) if is_tensor else np.full_like(arr, mid)
    if is_tensor:
        vmin_t = torch.tensor(vmin, device=arr.device, dtype=arr.dtype)
        vmax_t = torch.tensor(vmax, device=arr.device, dtype=arr.dtype)
        scaled = (arr - vmin_t) / (vmax_t - vmin_t)
        return scaled * (hi - lo) + lo
    scaled = (arr - vmin) / span
    return scaled * (hi - lo) + lo


def _minmax_denorm(arr, vmin: float, vmax: float, in_range: tuple = (-1.0, 1.0)):
    lo, hi = in_range
    is_tensor = isinstance(arr, torch.Tensor)
    if is_tensor:
        vmin_t = torch.tensor(vmin, device=arr.device, dtype=arr.dtype)
        vmax_t = torch.tensor(vmax, device=arr.device, dtype=arr.dtype)
        scaled = (arr - lo) / (hi - lo)
        return scaled * (vmax_t - vmin_t) + vmin_t
    scaled = (arr - lo) / (hi - lo)
    return scaled * (vmax - vmin) + vmin


class FeatureScaler:
    """特征归一化/反归一化器"""
    
    def __init__(self, train_data=None, norm_stats: Optional[Dict] = None):
        """
        用训练集统计量初始化
        
        参数：
          train_data: dict（可选）
            - 'F_c': 训练集主切削力数组
            如果为 None，使用 config 或 norm_stats 中的默认范围
          norm_stats: compute_aligned_norm_stats() 的输出（优先于 config 默认 F_c）
        """
        if train_data is not None:
            self.F_c_min = float(np.min(train_data["F_c"]))
            self.F_c_max = float(np.max(train_data["F_c"]))
        elif norm_stats is not None and "F_c" in norm_stats:
            self.F_c_min = float(norm_stats["F_c"]["F_C_MIN"])
            self.F_c_max = float(norm_stats["F_c"]["F_C_MAX"])
        else:
            self.F_c_min = config.F_C_MIN
            self.F_c_max = config.F_C_MAX

        self.vib_min = {"x": -1.0, "y": -1.0, "z": -1.0}
        self.vib_max = {"x": 1.0, "y": 1.0, "z": 1.0}
        if norm_stats is not None and "vibration" in norm_stats:
            for ax in ("x", "y", "z"):
                self.vib_min[ax] = float(norm_stats["vibration"][ax]["min"])
                self.vib_max[ax] = float(norm_stats["vibration"][ax]["max"])
        
        # ε 的 Min-Max 参数（[EPS_MIN, EPS_MAX] → [0, 1]）
        self.epsilon_ref = config.EPS_MIN
        self.epsilon_std = config.eps_span()
        
        # T 的范围（物理约束）
        self.T_min = config.T_MIN
        self.T_max = config.T_MAX
        
        # α_p / v_f / n 的范围（实验范围，非训练集统计）
        self.alpha_p_min = config.ALPHA_P_MIN
        self.alpha_p_max = config.ALPHA_P_MAX
        self.v_f_min = float(getattr(config, "V_F_MIN", 1.0))
        self.v_f_max = float(getattr(config, "V_F_MAX", 2.0))
        self.n_rpm_min = float(getattr(config, "N_RPM_MIN", 800.0))
        self.n_rpm_max = float(getattr(config, "N_RPM_MAX", 1500.0))

    @classmethod
    def from_train_aligned_files(
        cls,
        train_files: List[str],
        aligned_dir: Union[str, Path],
    ) -> "FeatureScaler":
        """仅从训练集对齐数据（CSV 优先）拟合 F_c / 振动归一化参数。"""
        from data_utils import compute_aligned_norm_stats

        stats = compute_aligned_norm_stats(train_files, Path(aligned_dir))
        return cls(norm_stats=stats)

    @classmethod
    def from_norm_stats_json(cls, path: Union[str, Path]) -> "FeatureScaler":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(norm_stats=data)

    def to_dict(self) -> dict:
        """序列化，用于写入 checkpoint。"""
        return {
            "F_c_min": self.F_c_min,
            "F_c_max": self.F_c_max,
            "vib_min": self.vib_min,
            "vib_max": self.vib_max,
            "epsilon_ref": self.epsilon_ref,
            "epsilon_std": self.epsilon_std,
            "T_min": self.T_min,
            "T_max": self.T_max,
            "alpha_p_min": self.alpha_p_min,
            "alpha_p_max": self.alpha_p_max,
            "v_f_min": self.v_f_min,
            "v_f_max": self.v_f_max,
            "n_rpm_min": self.n_rpm_min,
            "n_rpm_max": self.n_rpm_max,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FeatureScaler":
        """从 checkpoint 恢复，与训练时归一化一致。"""
        obj = cls(train_data=None)
        obj.F_c_min = float(data["F_c_min"])
        obj.F_c_max = float(data["F_c_max"])
        obj.vib_min = dict(data.get("vib_min", {"x": -1.0, "y": -1.0, "z": -1.0}))
        obj.vib_max = dict(data.get("vib_max", {"x": 1.0, "y": 1.0, "z": 1.0}))
        obj.epsilon_ref = float(data.get("epsilon_ref", config.EPS_MIN))
        obj.epsilon_std = float(data.get("epsilon_std", config.eps_span()))
        obj.T_min = float(data.get("T_min", config.T_MIN))
        obj.T_max = float(data.get("T_max", config.T_MAX))
        obj.alpha_p_min = float(data.get("alpha_p_min", config.ALPHA_P_MIN))
        obj.alpha_p_max = float(data.get("alpha_p_max", config.ALPHA_P_MAX))
        obj.v_f_min = float(data.get("v_f_min", getattr(config, "V_F_MIN", 1.0)))
        obj.v_f_max = float(data.get("v_f_max", getattr(config, "V_F_MAX", 2.0)))
        obj.n_rpm_min = float(data.get("n_rpm_min", getattr(config, "N_RPM_MIN", 800.0)))
        obj.n_rpm_max = float(data.get("n_rpm_max", getattr(config, "N_RPM_MAX", 1500.0)))
        return obj

    def normalize_vib(self, vib: np.ndarray, axis: str) -> np.ndarray:
        """振动单轴 Min-Max → [-1, 1]（参数来自训练集）。"""
        return _minmax_norm(vib, self.vib_min[axis], self.vib_max[axis])

    def denormalize_vib(self, vib_norm: np.ndarray, axis: str) -> np.ndarray:
        return _minmax_denorm(vib_norm, self.vib_min[axis], self.vib_max[axis])
    
    # ========================================================================
    # 切削力归一化（Min-Max → [-1, 1]）- 仅 F_c
    # ========================================================================
    
    def normalize_F_c(self, F_c):
        """
        归一化主切削力 F_c 到 [-1, 1]
        
        参数：
          F_c: 主切削力 (N) [numpy array 或 torch tensor]
        
        返回：
          F_c_norm: 归一化后的 F_c

        修改：2026-03-26 - 仅处理 F_c
        """
        # 范围检查（numpy 数组）
        if isinstance(F_c, np.ndarray):
            if np.any(F_c < self.F_c_min) or np.any(F_c > self.F_c_max):
                if not getattr(self, "_warned_fc_range", False):
                    print(f"[WARN] F_c 超出训练集范围 [{self.F_c_min:.3f}, {self.F_c_max:.3f}]，"
                          f"实际 [{F_c.min():.3f}, {F_c.max():.3f}]（后续同类警告省略）")
                    self._warned_fc_range = True

        is_tensor = isinstance(F_c, torch.Tensor)
        
        if is_tensor:
            F_c_min = torch.tensor(self.F_c_min, device=F_c.device, dtype=F_c.dtype)
            F_c_max = torch.tensor(self.F_c_max, device=F_c.device, dtype=F_c.dtype)
            F_c_norm = (F_c - F_c_min) / (F_c_max - F_c_min) * 2 - 1
        else:
            F_c_norm = (F_c - self.F_c_min) / (self.F_c_max - self.F_c_min) * 2 - 1
        
        return F_c_norm
    
    def denormalize_F_c(self, F_c_norm):
        """
        反归一化主切削力 F_c
        
        参数：
          F_c_norm: 归一化的 F_c [-1, 1]
        
        返回：
          F_c: 原始切削力 (N)
        """
        is_tensor = isinstance(F_c_norm, torch.Tensor)
        
        if is_tensor:
            F_c_min = torch.tensor(self.F_c_min, device=F_c_norm.device, dtype=F_c_norm.dtype)
            F_c_max = torch.tensor(self.F_c_max, device=F_c_norm.device, dtype=F_c_norm.dtype)
            F_c = (F_c_norm + 1) / 2 * (F_c_max - F_c_min) + F_c_min
        else:
            F_c = (F_c_norm + 1) / 2 * (self.F_c_max - self.F_c_min) + self.F_c_min
        
        return F_c
    
    def normalize_F(self, F_c):
        """
        归一化切削力到 [-1, 1]
        
        修改：2026-03-26 - 仅使用 F_c
        """
        F_c_norm = self.normalize_F_c(F_c)
        return F_c_norm
    
    def denormalize_F(self, F_c_norm,):
        """
        反归一化切削力
        
        参数：
          F_c_norm: 归一化的主切削力 [-1, 1]        
        返回：
          F_c： 原始切削力 (N)
        """
        is_tensor = isinstance(F_c_norm, torch.Tensor)
        
        if is_tensor:
            F_c_min = torch.tensor(self.F_c_min, device=F_c_norm.device, dtype=F_c_norm.dtype)
            F_c_max = torch.tensor(self.F_c_max, device=F_c_norm.device, dtype=F_c_norm.dtype)
            
            F_c = (F_c_norm + 1) / 2 * (F_c_max - F_c_min) + F_c_min
        else:
            F_c = (F_c_norm + 1) / 2 * (self.F_c_max - self.F_c_min) + self.F_c_min
        
        return F_c

    # ========================================================================
    # 应变归一化（Z-score）
    # ========================================================================
    
    def normalize_epsilon(self, epsilon):
        """
        归一化应变到 [0, 1]（Min-Max，范围 [EPS_MIN, EPS_MAX]）
        """
        is_tensor = isinstance(epsilon, torch.Tensor)
        
        if is_tensor:
            epsilon_ref = torch.tensor(self.epsilon_ref, device=epsilon.device, dtype=epsilon.dtype)
            epsilon_std = torch.tensor(self.epsilon_std, device=epsilon.device, dtype=epsilon.dtype)
            epsilon_norm = (epsilon - epsilon_ref) / epsilon_std
        else:
            epsilon_norm = (epsilon - self.epsilon_ref) / self.epsilon_std
        
        return epsilon_norm
    
    def denormalize_epsilon(self, epsilon_norm):
        """
        反归一化应变
        
        参数：
          epsilon_norm: 归一化应变
        
        返回：
          epsilon: 原始应变
        """
        is_tensor = isinstance(epsilon_norm, torch.Tensor)
        
        if is_tensor:
            epsilon_ref = torch.tensor(self.epsilon_ref, device=epsilon_norm.device, dtype=epsilon_norm.dtype)
            epsilon_std = torch.tensor(self.epsilon_std, device=epsilon_norm.device, dtype=epsilon_norm.dtype)
            epsilon = epsilon_norm * epsilon_std + epsilon_ref
        else:
            epsilon = epsilon_norm * self.epsilon_std + self.epsilon_ref
        
        return epsilon
    
    # ========================================================================
    # 温度归一化（Min-Max → [0, 1]）
    # ========================================================================
    
    def normalize_T(self, T):
        """
        归一化温度到 [0, 1]
        
        参数：
          T: 温度 (K)
        
        返回：
          T_norm: 归一化温度 [0, 1]
        """
        is_tensor = isinstance(T, torch.Tensor)
        
        if is_tensor:
            T_min = torch.tensor(self.T_min, device=T.device, dtype=T.dtype)
            T_max = torch.tensor(self.T_max, device=T.device, dtype=T.dtype)
            T_norm = (T - T_min) / (T_max - T_min)
        else:
            T_norm = (T - self.T_min) / (self.T_max - self.T_min)
        
        return T_norm
    
    def denormalize_T(self, T_norm):
        """
        反归一化温度
        
        参数：
          T_norm: 归一化温度 [0, 1]
        
        返回：
          T: 原始温度 (K)
        """
        is_tensor = isinstance(T_norm, torch.Tensor)
        
        if is_tensor:
            T_min = torch.tensor(self.T_min, device=T_norm.device, dtype=T_norm.dtype)
            T_max = torch.tensor(self.T_max, device=T_norm.device, dtype=T_norm.dtype)
            T = T_norm * (T_max - T_min) + T_min
        else:
            T = T_norm * (self.T_max - self.T_min) + self.T_min
        
        return T
    
    # ========================================================================
    # 切削深度归一化（Min-Max → [0, 1]）
    # ========================================================================
    
    def normalize_alpha_p(self, alpha_p):
        """
        归一化切削深度到 [0, 1]
        
        参数：
          alpha_p: 切削深度 (μm)
        
        返回：
          alpha_p_norm: 归一化切削深度 [0, 1]
        """
        is_tensor = isinstance(alpha_p, torch.Tensor)
        
        if is_tensor:
            alpha_p_min = torch.tensor(self.alpha_p_min, device=alpha_p.device, dtype=alpha_p.dtype)
            alpha_p_max = torch.tensor(self.alpha_p_max, device=alpha_p.device, dtype=alpha_p.dtype)
            alpha_p_norm = (alpha_p - alpha_p_min) / (alpha_p_max - alpha_p_min)
        else:
            alpha_p_norm = (alpha_p - self.alpha_p_min) / (self.alpha_p_max - self.alpha_p_min)
        
        return alpha_p_norm

    def normalize_v_f(self, v_f):
        """进给 mm/min → [0, 1]。"""
        return _minmax_norm(v_f, self.v_f_min, self.v_f_max, out_range=(0.0, 1.0))

    def normalize_n_rpm(self, n_rpm):
        """转速 rpm → [0, 1]。"""
        return _minmax_norm(n_rpm, self.n_rpm_min, self.n_rpm_max, out_range=(0.0, 1.0))
    
    def denormalize_alpha_p(self, alpha_p_norm):
        """
        反归一化切削深度
        
        参数：
          alpha_p_norm: 归一化切削深度 [0, 1]
        
        返回：
          alpha_p: 原始切削深度 (μm)
        """
        is_tensor = isinstance(alpha_p_norm, torch.Tensor)
        
        if is_tensor:
            alpha_p_min = torch.tensor(self.alpha_p_min, device=alpha_p_norm.device, dtype=alpha_p_norm.dtype)
            alpha_p_max = torch.tensor(self.alpha_p_max, device=alpha_p_norm.device, dtype=alpha_p_norm.dtype)
            alpha_p = alpha_p_norm * (alpha_p_max - alpha_p_min) + alpha_p_min
        else:
            alpha_p = alpha_p_norm * (self.alpha_p_max - self.alpha_p_min) + self.alpha_p_min
        
        return alpha_p
    
# ============================================================================
# 测试函数
# ============================================================================

def test_scaler():
    """测试归一化器"""
    print("测试 FeatureScaler...")
    
    scaler = FeatureScaler()
    
    # 测试切削力归一化
    F_c = np.array([2.0, 3.0, 4.0, 5.0])
    
    F_c_norm = scaler.normalize_F(F_c)
    print(f"F_c: {F_c} → {F_c_norm}")
    
    F_c_back = scaler.denormalize_F(F_c_norm)
    print(f"反归一化：F_c={F_c_back}, ")    
    # 测试温度归一化
    T = np.array([300, 500, 800, 1300])
    T_norm = scaler.normalize_T(T)
    print(f"T: {T} → {T_norm}")
    
    T_back = scaler.denormalize_T(T_norm)
    print(f"反归一化：T={T_back}")
    
    # 测试切削深度归一化
    alpha_p = np.array([1, 3, 5])
    alpha_p_norm = scaler.normalize_alpha_p(alpha_p)
    print(f"α_p: {alpha_p} → {alpha_p_norm}")
    
    alpha_p_back = scaler.denormalize_alpha_p(alpha_p_norm)
    print(f"反归一化：α_p={alpha_p_back}")
    
    print("FeatureScaler 测试完成！")

if __name__ == "__main__":
    test_scaler()
