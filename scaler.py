"""
scaler.py — 特征归一化 / 反归一化（c/t 四通道独立 Min-Max）

通道约定：
  - 力：FORCE_CHANNELS = ("Fc", "Ft")，各自按训练集 Min-Max → [-1, 1]
  - 振：VIB_CHANNELS   = ("Vc", "Vt")，各自按训练集 Min-Max → [-1, 1]
  - ε / T / α_p / v_f / n_rpm：按物理或实验范围 Min-Max → [0, 1]
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Union

import numpy as np
import torch

import config

FORCE_CHANNELS: tuple[str, str] = ("Fc", "Ft")
VIB_CHANNELS: tuple[str, str] = ("Vc", "Vt")


def _minmax_norm(arr, vmin, vmax, out_range: tuple[float, float] = (-1.0, 1.0)):
    lo, hi = out_range
    if isinstance(arr, torch.Tensor):
        vmin_t = torch.as_tensor(vmin, device=arr.device, dtype=arr.dtype)
        vmax_t = torch.as_tensor(vmax, device=arr.device, dtype=arr.dtype)
        span = torch.clamp(vmax_t - vmin_t, min=1e-12)
        return (arr - vmin_t) / span * (hi - lo) + lo
    vmin_a = np.asarray(vmin, dtype=np.float64)
    vmax_a = np.asarray(vmax, dtype=np.float64)
    span = np.maximum(vmax_a - vmin_a, 1e-12)
    return (arr - vmin_a) / span * (hi - lo) + lo


def _minmax_denorm(arr, vmin, vmax, in_range: tuple[float, float] = (-1.0, 1.0)):
    lo, hi = in_range
    if isinstance(arr, torch.Tensor):
        vmin_t = torch.as_tensor(vmin, device=arr.device, dtype=arr.dtype)
        vmax_t = torch.as_tensor(vmax, device=arr.device, dtype=arr.dtype)
        return (arr - lo) / (hi - lo) * (vmax_t - vmin_t) + vmin_t
    vmin_a = np.asarray(vmin, dtype=np.float64)
    vmax_a = np.asarray(vmax, dtype=np.float64)
    return (arr - lo) / (hi - lo) * (vmax_a - vmin_a) + vmin_a


class FeatureScaler:
    """c/t 四通道及物理条件归一化器（统计量仅来自训练集）。"""

    def __init__(self, norm_stats: Optional[Dict] = None) -> None:
        self.force_min: Dict[str, float] = {
            "Fc": float(config.F_C_MIN),
            "Ft": float(config.F_C_MIN),
        }
        self.force_max: Dict[str, float] = {
            "Fc": float(config.F_C_MAX),
            "Ft": float(config.F_C_MAX),
        }
        self.vib_min: Dict[str, float] = {"Vc": -1.0, "Vt": -1.0}
        self.vib_max: Dict[str, float] = {"Vc": 1.0, "Vt": 1.0}

        if norm_stats is not None:
            if "force" in norm_stats:
                for ch in FORCE_CHANNELS:
                    self.force_min[ch] = float(norm_stats["force"][ch]["min"])
                    self.force_max[ch] = float(norm_stats["force"][ch]["max"])
            if "vibration" in norm_stats:
                for ch in VIB_CHANNELS:
                    self.vib_min[ch] = float(norm_stats["vibration"][ch]["min"])
                    self.vib_max[ch] = float(norm_stats["vibration"][ch]["max"])

        self.eps_min = float(config.EPS_MIN)
        self.eps_max = float(config.EPS_MAX)
        self.T_min = float(config.T_MIN)
        self.T_max = float(config.T_MAX)
        self.alpha_p_min = float(config.ALPHA_P_MIN)
        self.alpha_p_max = float(config.ALPHA_P_MAX)
        self.v_f_min = float(config.V_F_MIN)
        self.v_f_max = float(config.V_F_MAX)
        self.n_rpm_min = float(config.N_RPM_MIN)
        self.n_rpm_max = float(config.N_RPM_MAX)

    @classmethod
    def from_norm_stats_json(cls, path: Union[str, Path]) -> "FeatureScaler":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(norm_stats=data)

    def to_dict(self) -> Dict:
        return {
            "force_channels": list(FORCE_CHANNELS),
            "vib_channels": list(VIB_CHANNELS),
            "force_min": dict(self.force_min),
            "force_max": dict(self.force_max),
            "vib_min": dict(self.vib_min),
            "vib_max": dict(self.vib_max),
            "eps_min": self.eps_min,
            "eps_max": self.eps_max,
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
    def from_dict(cls, data: Dict) -> "FeatureScaler":
        obj = cls()
        obj.force_min = {ch: float(data["force_min"][ch]) for ch in FORCE_CHANNELS}
        obj.force_max = {ch: float(data["force_max"][ch]) for ch in FORCE_CHANNELS}
        obj.vib_min = {ch: float(data["vib_min"][ch]) for ch in VIB_CHANNELS}
        obj.vib_max = {ch: float(data["vib_max"][ch]) for ch in VIB_CHANNELS}
        obj.eps_min = float(data.get("eps_min", config.EPS_MIN))
        obj.eps_max = float(data.get("eps_max", config.EPS_MAX))
        obj.T_min = float(data.get("T_min", config.T_MIN))
        obj.T_max = float(data.get("T_max", config.T_MAX))
        obj.alpha_p_min = float(data.get("alpha_p_min", config.ALPHA_P_MIN))
        obj.alpha_p_max = float(data.get("alpha_p_max", config.ALPHA_P_MAX))
        obj.v_f_min = float(data.get("v_f_min", config.V_F_MIN))
        obj.v_f_max = float(data.get("v_f_max", config.V_F_MAX))
        obj.n_rpm_min = float(data.get("n_rpm_min", config.N_RPM_MIN))
        obj.n_rpm_max = float(data.get("n_rpm_max", config.N_RPM_MAX))
        return obj

    def _bounds(
        self,
        min_map: Dict[str, float],
        max_map: Dict[str, float],
        order: Sequence[str],
        channel: Optional[str],
    ):
        if channel is not None:
            return min_map[channel], max_map[channel]
        return [min_map[ch] for ch in order], [max_map[ch] for ch in order]

    def normalize_force(self, force, channel: Optional[str] = None):
        """切削力归一化 → [-1, 1]。channel=None 时最后一维按 (Fc, Ft) 批量处理。"""
        lo, hi = self._bounds(self.force_min, self.force_max, FORCE_CHANNELS, channel)
        return _minmax_norm(force, lo, hi, out_range=(-1.0, 1.0))

    def denormalize_force(self, force_norm, channel: Optional[str] = None):
        """切削力反归一化 [-1, 1] → N。channel=None 时最后一维按 (Fc, Ft) 批量处理。"""
        lo, hi = self._bounds(self.force_min, self.force_max, FORCE_CHANNELS, channel)
        return _minmax_denorm(force_norm, lo, hi, in_range=(-1.0, 1.0))

    def normalize_vib(self, vib, channel: Optional[str] = None):
        """振动归一化 → [-1, 1]。channel=None 时最后一维按 (Vc, Vt) 批量处理。"""
        lo, hi = self._bounds(self.vib_min, self.vib_max, VIB_CHANNELS, channel)
        return _minmax_norm(vib, lo, hi, out_range=(-1.0, 1.0))

    def denormalize_vib(self, vib_norm, channel: Optional[str] = None):
        """振动反归一化 [-1, 1] → g。channel=None 时最后一维按 (Vc, Vt) 批量处理。"""
        lo, hi = self._bounds(self.vib_min, self.vib_max, VIB_CHANNELS, channel)
        return _minmax_denorm(vib_norm, lo, hi, in_range=(-1.0, 1.0))

    def normalize_epsilon(self, epsilon):
        return _minmax_norm(epsilon, self.eps_min, self.eps_max, out_range=(0.0, 1.0))

    def denormalize_epsilon(self, epsilon_norm):
        return _minmax_denorm(epsilon_norm, self.eps_min, self.eps_max, in_range=(0.0, 1.0))

    def normalize_T(self, T):
        return _minmax_norm(T, self.T_min, self.T_max, out_range=(0.0, 1.0))

    def denormalize_T(self, T_norm):
        return _minmax_denorm(T_norm, self.T_min, self.T_max, in_range=(0.0, 1.0))

    def normalize_alpha_p(self, alpha_p):
        return _minmax_norm(alpha_p, self.alpha_p_min, self.alpha_p_max, out_range=(0.0, 1.0))

    def denormalize_alpha_p(self, alpha_p_norm):
        return _minmax_denorm(alpha_p_norm, self.alpha_p_min, self.alpha_p_max, in_range=(0.0, 1.0))

    def normalize_v_f(self, v_f):
        return _minmax_norm(v_f, self.v_f_min, self.v_f_max, out_range=(0.0, 1.0))

    def normalize_n_rpm(self, n_rpm):
        return _minmax_norm(n_rpm, self.n_rpm_min, self.n_rpm_max, out_range=(0.0, 1.0))
