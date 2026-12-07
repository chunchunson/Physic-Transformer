# -*- coding: utf-8 -*-
"""双速率 Slim P2-A：局部力–振块融合、主轴相位条件与线性插值预测。"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import config
import formulas


class ForcePatchTokenizer(nn.Module):
    def __init__(self, patch_size: int, width: int, cond_dim: int, in_channels: int = 3):
        super().__init__()
        self.patch_conv = nn.Conv1d(in_channels, width, kernel_size=patch_size, stride=patch_size)
        self.local_conv = nn.Conv1d(width, width, kernel_size=3, padding=1)
        self.cond_proj = nn.Linear(cond_dim, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, sequence: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        patches = self.local_conv(F.gelu(self.patch_conv(sequence))).transpose(1, 2)
        return self.norm(patches + self.cond_proj(condition))


class VibPatchTokenizer(nn.Module):
    def __init__(self, patch_size: int, vib_ratio: int, width: int):
        super().__init__()
        self.samples_per_patch = patch_size * vib_ratio
        self.sample_conv = nn.Conv1d(2, width // 2, kernel_size=5, stride=vib_ratio, padding=2)
        self.patch_conv = nn.Conv1d(width // 2, width, kernel_size=patch_size, stride=patch_size)
        self.env_proj = nn.Linear(2, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, vib: torch.Tensor) -> torch.Tensor:
        signal = torch.cat([vib, vib.abs()], dim=-1).transpose(1, 2)
        features = F.gelu(self.sample_conv(signal))
        features = F.gelu(self.patch_conv(features)).transpose(1, 2)
        patches = vib.reshape(vib.size(0), -1, self.samples_per_patch)
        mean_abs = patches.abs().mean(dim=-1)
        rms = (patches.square().mean(dim=-1) + 1e-8).sqrt()
        envelope = torch.stack([mean_abs, rms], dim=-1)
        return self.norm(features + self.env_proj(envelope))


class LocalGatedVibFusion(nn.Module):
    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.gate_proj = nn.Linear(2 * width, width)
        self.val_proj = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(width)

    def forward(self, force_h: torch.Tensor, vib_h: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.gate_proj(torch.cat([force_h, vib_h], dim=-1)))
        return self.norm(force_h + self.dropout(gate * self.val_proj(vib_h)))


class PINN_Transformer_Dual(nn.Module):
    def __init__(self, ablation_mode: str | None = None) -> None:
        super().__init__()
        spec = config.get_ablation_spec(ablation_mode)
        self.ablation_mode = spec["ablation_mode"]
        self.pe_kind = spec["pe_kind"]
        self.anchor_kind = spec["anchor_kind"]
        self.force_in_channels = spec["force_in_channels"]
        self.use_phys_ctx = spec["use_phys_ctx"]
        self.use_phys_heads = spec["use_phys_heads"]
        self.use_prior_discrepancy = spec["use_prior_discrepancy"]
        self.cold_anchor_kind = spec["cold_anchor_kind"]
        self.arch_name = str(config.MODEL_ARCH)
        self.context_len = int(config.CONTEXT_LEN_FC)
        self.pred_len = int(config.PRED_LEN_FC)
        self.vib_ratio = int(config.VIB_RATIO_MODEL)
        self.patch_size = int(config.PATCH_SIZE_FC)
        self.spindle_harmonics = int(config.SPINDLE_HARMONICS)
        self.d_model = int(config.D_MODEL)
        nhead = int(config.NHEAD)
        if (self.patch_size <= 0 or self.context_len % self.patch_size
                or self.pred_len % self.patch_size):
            raise ValueError("patch_size must be positive and divide context_len and pred_len")
        if nhead <= 0 or self.d_model % 2 or self.d_model % nhead:
            raise ValueError("d_model must be even and divisible by a positive nhead")
        self.d_branch = self.d_model // 2
        self.n_ctx_patches = self.context_len // self.patch_size
        self.n_pred_patches = self.pred_len // self.patch_size
        self.out_force_dim = 2

        phase_dim = 2 * self.spindle_harmonics + 1
        dropout = float(config.HYPERPARAMS.get("dropout", 0.1))
        self.force_patch_c = ForcePatchTokenizer(self.patch_size, self.d_branch, 4 + phase_dim,
                                                 in_channels=self.force_in_channels)
        self.force_patch_t = ForcePatchTokenizer(self.patch_size, self.d_branch, 4 + phase_dim,
                                                 in_channels=self.force_in_channels)
        self.vib_patch_c = VibPatchTokenizer(self.patch_size, self.vib_ratio, self.d_branch)
        self.vib_patch_t = VibPatchTokenizer(self.patch_size, self.vib_ratio, self.d_branch)
        self.vib_fusion_c = LocalGatedVibFusion(self.d_branch, dropout)
        self.vib_fusion_t = LocalGatedVibFusion(self.d_branch, dropout)

        self.tgt_embed = nn.Linear(7 + phase_dim, self.d_model)
        layer_args = dict(
            d_model=self.d_model,
            nhead=nhead,
            dim_feedforward=config.DIM_FF,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.force_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(**layer_args), num_layers=config.NUM_LAYERS
        )
        self.force_decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(**layer_args), num_layers=config.NUM_LAYERS
        )
        self.norm = nn.LayerNorm(self.d_model)

        self.head_force = nn.Sequential(
            nn.Linear(self.d_model, self.d_branch),
            nn.GELU(),
            nn.Linear(self.d_branch, self.out_force_dim),
        )
        self.head_eps = nn.Sequential(
            nn.Linear(self.d_model, self.d_branch),
            nn.GELU(),
            nn.Linear(self.d_branch, 1),
            nn.Sigmoid(),
        ) if self.use_phys_heads else None
        self.head_t = nn.Sequential(
            nn.Linear(self.d_model, self.d_branch),
            nn.GELU(),
            nn.Linear(self.d_branch, 1),
            nn.Sigmoid(),
        ) if self.use_phys_heads else None
        self._init_weights()

    def _init_weights(self) -> None:
        for name, p in self.named_parameters():
            if p.dim() >= 2 and "weight" in name:
                nn.init.xavier_uniform_(p)
            elif "bias" in name:
                nn.init.zeros_(p)

        nn.init.normal_(self.head_force[-1].weight, mean=0.0, std=5e-3)
        if self.head_force[-1].bias is not None:
            nn.init.zeros_(self.head_force[-1].bias)

    def _phase_time_features(self, batch: dict, rel_steps_1d: torch.Tensor) -> torch.Tensor:
        force = batch["force_ctx"]
        device = force.device
        if self.pe_kind == "sinusoidal":
            steps = rel_steps_1d.to(device=device, dtype=torch.float32)
            pos = steps / float(self.patch_size)
            k = torch.arange(self.spindle_harmonics, device=device, dtype=torch.float32)
            inv_freq = 10000.0 ** (-2.0 * k / float(2 * self.spindle_harmonics))
            angles = pos.unsqueeze(-1) * inv_freq
            harmonics = torch.stack([angles.sin(), angles.cos()], dim=-1).flatten(-2)
            rel_time = (steps / float(self.context_len)).unsqueeze(-1)
            return torch.cat([harmonics, rel_time], dim=-1).unsqueeze(0).expand(force.size(0), -1, -1).to(force.dtype)

        def positive_scalar(key: str, fallback: float) -> torch.Tensor:
            value = batch.get(key)
            value = torch.as_tensor(
                fallback if value is None else value, device=device, dtype=torch.float32
            )
            value = value.reshape(-1, 1).expand(force.size(0), 1)
            return torch.where(torch.isfinite(value) & (value > 0), value, fallback)

        rpm = positive_scalar("n_rpm", 1000.0)
        fs = positive_scalar("fs_fc", float(config.FORCE_FS_HZ))
        steps = rel_steps_1d.to(device=device, dtype=torch.float32)
        dt_sec = steps / fs
        phase = (2 * math.pi * (rpm / 60.0)) * dt_sec
        orders = torch.arange(1, self.spindle_harmonics + 1, device=device, dtype=torch.float32)
        angles = phase.unsqueeze(-1) * orders
        harmonics = torch.stack([angles.sin(), angles.cos()], dim=-1).flatten(-2)
        rel_time = (steps / float(self.context_len)).expand_as(phase).unsqueeze(-1)
        return torch.cat([harmonics, rel_time], dim=-1).to(force.dtype)

    def _patch_conditions(self, batch: dict, steps: torch.Tensor) -> torch.Tensor:
        phase_time = self._phase_time_features(batch, steps)
        scalars = torch.stack([
            batch[key].reshape(phase_time.size(0)) for key in ("alpha_p", "n_rpm_norm", "v_f")
        ], dim=-1)
        return torch.cat([scalars[:, None, :].expand(-1, steps.numel(), -1), phase_time], dim=-1)

    def _resolve_force_state(self, batch: dict):
        force_ctx = batch["force_ctx"]
        bs = force_ctx.size(0)
        device, dtype = force_ctx.device, force_ctx.dtype
        fv = batch.get("force_valid")
        if fv is None:
            fv = torch.ones((bs, 1, 1), device=device, dtype=torch.bool)
        else:
            fv = torch.as_tensor(fv, device=device, dtype=torch.bool).reshape(bs, 1, 1)

        if batch.get("anchor_override") is not None:
            anchor_obs = torch.as_tensor(batch["anchor_override"], device=device, dtype=dtype).reshape(bs, 1, 2)
        elif self.anchor_kind == "window_mean":
            anchor_obs = force_ctx.mean(dim=1, keepdim=True)
        else:
            anchor_obs = self._compute_anchor(batch)
        if self.cold_anchor_kind == "physics_prior":
            if batch.get("P_mech_norm") is None:
                raise ValueError("P_mech_norm is required for the physics prior anchor")
            anchor_cold = torch.as_tensor(batch["P_mech_norm"], device=device, dtype=dtype).reshape(bs, 1, 2)
        else:
            anchor_cold = torch.zeros_like(anchor_obs)

        effective_anchor = torch.where(fv, anchor_obs, anchor_cold)
        force_ctx_rel = torch.where(fv, force_ctx - effective_anchor, torch.zeros_like(force_ctx))
        last_rel = torch.where(fv, force_ctx[:, -1:, :] - effective_anchor, torch.zeros_like(effective_anchor))
        return effective_anchor, force_ctx_rel, last_rel, fv

    def _encode_memory(self, batch: dict, anchor: torch.Tensor | None = None,
                       force_ctx_rel: torch.Tensor | None = None) -> torch.Tensor:
        force_ctx, vib_ctx = batch["force_ctx"], batch["vib_ctx"]
        if force_ctx.ndim != 3 or force_ctx.shape[1:] != (self.context_len, 2):
            raise ValueError(f"Expected force_ctx [B, {self.context_len}, 2], got {force_ctx.shape}")
        vib_len = self.context_len * self.vib_ratio
        if vib_ctx.shape != (force_ctx.size(0), vib_len, 2):
            raise ValueError(f"Expected vib_ctx [B, {vib_len}, 2], got {vib_ctx.shape}")
        if anchor is None or force_ctx_rel is None:
            anchor, force_ctx_rel, _, _ = self._resolve_force_state(batch)
        if self.force_in_channels == 1:
            seq_c = force_ctx_rel[:, :, 0:1].transpose(1, 2)
            seq_t = force_ctx_rel[:, :, 1:2].transpose(1, 2)
        else:
            eps = batch.get("eps_ctx")
            temp = batch.get("T_ctx")
            if eps is None:
                eps = torch.full_like(force_ctx[:, :, 0], 0.5)
            if temp is None:
                temp = torch.full_like(force_ctx[:, :, 0], 0.5)
            seq_c = torch.stack([force_ctx_rel[:, :, 0], eps, temp], dim=1)
            seq_t = torch.stack([force_ctx_rel[:, :, 1], eps, temp], dim=1)

        indices = torch.arange(self.n_ctx_patches, device=force_ctx.device)
        steps = (indices + 0.5) * self.patch_size - self.context_len
        cond = self._patch_conditions(batch, steps)
        patch_anchor = anchor.expand(-1, self.n_ctx_patches, -1)
        h_c = self.force_patch_c(
            seq_c,
            torch.cat([patch_anchor[:, :, :1], cond], dim=-1),
        )
        h_t = self.force_patch_t(
            seq_t,
            torch.cat([patch_anchor[:, :, 1:], cond], dim=-1),
        )
        h_c = self.vib_fusion_c(h_c, self.vib_patch_c(vib_ctx[:, :, :1]))
        h_t = self.vib_fusion_t(h_t, self.vib_patch_t(vib_ctx[:, :, 1:]))
        return self.force_encoder(torch.cat([h_c, h_t], dim=-1))

    def _compute_anchor(self, batch: dict) -> torch.Tensor:
        force_ctx = batch["force_ctx"]
        cl = force_ctx.size(1)
        fallback_win = min(self.pred_len, cl)
        n_rpm = batch.get("n_rpm")
        fs_fc = batch.get("fs_fc")
        if n_rpm is None:
            return force_ctx[:, -fallback_win:, :].mean(dim=1, keepdim=True)
        if fs_fc is None:
            fs_fc = float(config.FORCE_FS_HZ)

        batch_size = force_ctx.size(0)
        n_rpm = torch.as_tensor(n_rpm, device=force_ctx.device, dtype=force_ctx.dtype)
        fs_fc = torch.as_tensor(fs_fc, device=force_ctx.device, dtype=force_ctx.dtype)
        n_rpm = n_rpm.reshape(-1).expand(batch_size)
        fs_fc = fs_fc.reshape(-1).expand(batch_size)
        valid = torch.isfinite(n_rpm) & (n_rpm > 0) & torch.isfinite(fs_fc) & (fs_fc > 0)
        calc_dtype = torch.promote_types(force_ctx.dtype, torch.float32)
        rev_pts = (60.0 * fs_fc.to(calc_dtype) / n_rpm.to(calc_dtype)).round()
        rev_pts = torch.where(valid, rev_pts, fallback_win).clamp(1, cl).long()

        positions = torch.arange(cl, device=force_ctx.device)
        trailing = positions >= (cl - rev_pts[:, None])
        trailing_force = force_ctx.masked_fill(~trailing.unsqueeze(-1), 0)
        return (trailing_force.sum(dim=1, keepdim=True, dtype=calc_dtype)
                / rev_pts[:, None, None]).to(force_ctx.dtype)

    def _resolve_edot_kin(self, batch: dict, device, dtype) -> torch.Tensor:
        if batch.get("edot_kin") is not None:
            return torch.as_tensor(batch["edot_kin"], device=device, dtype=dtype).reshape(-1)
        return formulas.kinematic_strain_rate(
            batch["n_rpm"].reshape(-1), batch["alpha_p_um"].reshape(-1)
        ).to(device=device, dtype=dtype)

    def forward(
        self,
        batch: dict,
        tf_ratio: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        del tf_ratio
        effective_anchor, force_ctx_rel, last_rel, _ = self._resolve_force_state(batch)
        memory = self._encode_memory(batch, effective_anchor, force_ctx_rel)
        decoder_anchor = effective_anchor
        if self.use_prior_discrepancy:
            if batch.get("P_mech_norm") is None:
                raise ValueError("P_mech_norm is required for the decoder prior discrepancy")
            p_mech = torch.as_tensor(batch["P_mech_norm"], device=memory.device, dtype=effective_anchor.dtype)
            decoder_anchor = effective_anchor - p_mech.reshape_as(effective_anchor)
        steps = (torch.arange(self.n_pred_patches, device=memory.device) + 1) * self.patch_size
        endpoints = torch.cat([last_rel, decoder_anchor], dim=-1).expand(-1, self.n_pred_patches, -1)
        queries = torch.cat([endpoints, self._patch_conditions(batch, steps)], dim=-1)
        y = self.norm(self.force_decoder(self.tgt_embed(queries), memory))

        knots = torch.cat([last_rel, self.head_force(y)], dim=1)
        force_delta = F.interpolate(knots.transpose(1, 2), size=self.pred_len + 1,
                                    mode="linear", align_corners=True).transpose(1, 2)[:, 1:, :]
        force_pred = effective_anchor + force_delta
        if not self.use_phys_heads:
            return force_pred, None, None, None
        eps_pred = F.interpolate(self.head_eps(y).transpose(1, 2), size=self.pred_len,
                                 mode="linear", align_corners=False).squeeze(1)
        T_pred = F.interpolate(self.head_t(y).transpose(1, 2), size=self.pred_len,
                               mode="linear", align_corners=False).squeeze(1)

        return force_pred, eps_pred, T_pred, self._resolve_edot_kin(batch, force_pred.device, force_pred.dtype)

    @torch.no_grad()
    def predict_block(
        self,
        batch: dict,
        mode: str = "tf",
    ) -> Tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if mode != "tf":
            raise ValueError(f"只支持 mode=tf，收到 mode={mode}")
        return self.forward(batch)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _smoke() -> None:
    from data_loader_dual import create_dataloaders_dual

    train_loader, _, _, _ = create_dataloaders_dual()
    model = PINN_Transformer_Dual().to(config.device)
    batch = next(iter(train_loader))
    batch = {k: v.to(config.device) if torch.is_tensor(v) else v for k, v in batch.items()}
    force, eps, T, edot = model(batch, tf_ratio=1.0)
    print(
        f"params={count_parameters(model):,} | "
        f"force={tuple(force.shape)} eps={None if eps is None else tuple(eps.shape)} "
        f"T={None if T is None else tuple(T.shape)} edot={None if edot is None else tuple(edot.shape)} | "
        f"vib={tuple(batch['vib_ctx'].shape)}"
    )
    assert force.shape == batch["force_tgt"].shape
    print("model dual smoke OK")


if __name__ == "__main__":
    _smoke()
