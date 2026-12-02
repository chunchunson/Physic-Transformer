# -*- coding: utf-8 -*-
"""
model_transformer_dual.py — 双速率 c/t 双分支力–振 Seq2Seq（Fusion 方案 B）

Encoder：
  c 路：力 (Fc, ε, T, α_p, n, v_f) @ context_len ↔ 振动 (Vc) @ context_len * vib_ratio → LocalCrossAttn (d=128)
  t 路：力 (Ft, ε, T, α_p, n, v_f) @ context_len ↔ 振动 (Vt) @ context_len * vib_ratio → LocalCrossAttn (d=128)
  两路沿特征维拼接为 d_model=256 → 共享 Transformer Encoder
  应变率由编码器对这 1500 点的汇总给出，不作为输入
Decoder：
  上下文最后一步 [Fc, Ft] 复制 pred_len 步 + 工况条件 (α_p, n, v_f)，预测 [Fc, Ft] / ε / T
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn

import config


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 4096):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        if offset < 0 or offset + x.size(1) > self.pe.size(1):
            raise ValueError(f"位置编码超出范围: offset={offset}, len={x.size(1)}, max_len={self.pe.size(1)}")
        x = x + self.pe[:, offset : offset + x.size(1), :]
        return self.dropout(x)


class LocalForceVibCrossAttention(nn.Module):
    """每个力时刻只看对应的 r 个振动点，用可学习的位置嵌入区分窗口内的振动子步。"""

    def __init__(self, d_model: int, nhead: int, vib_ratio: int, dropout: float):
        super().__init__()
        self.vib_ratio = int(vib_ratio)
        self.substep_pos = nn.Parameter(torch.zeros(1, self.vib_ratio, d_model))
        nn.init.normal_(self.substep_pos, mean=0.0, std=0.02)
        self.attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, force_h: torch.Tensor, vib_h: torch.Tensor) -> torch.Tensor:
        # force_h: [B, L, D], vib_h: [B, L*r, D]
        b, length, d_model = force_h.shape
        r = self.vib_ratio
        if vib_h.size(1) != length * r:
            raise ValueError(
                f"vib 长度 {vib_h.size(1)} 与 force*{r}={length * r} 不一致"
            )
        q = force_h.reshape(b * length, 1, d_model)
        kv = vib_h.reshape(b * length, r, d_model) + self.substep_pos
        out, _ = self.attn(q, kv, kv, need_weights=False)
        out = out.reshape(b, length, d_model)
        return self.norm(force_h + self.dropout(out))


class PINN_Transformer_Dual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.context_len = config.CONTEXT_LEN_FC
        self.pred_len = config.PRED_LEN_FC
        self.vib_ratio = config.VIB_RATIO_MODEL

        d_model = 256
        nhead = 8
        d_branch = d_model // 2   # 128
        nhead_branch = nhead // 2  # 4
        num_layers = 3
        dim_ff = 512
        dropout = float(config.HYPERPARAMS.get("dropout", 0.1))

        self.src_dim = 6        # 单路力特征: F_ch, eps, T, alpha_p, n_rpm, v_f
        self.vib_dim = 1        # 单路振动特征: Vc 或 Vt
        self.tgt_dim = 5        # Decoder: Fc_shift, Ft_shift, alpha_p, n_rpm, v_f
        self.out_force_dim = 2  # 输出两路力: (Fc, Ft)

        # c 路（Fc ↔ Vc）与 t 路（Ft ↔ Vt）独立嵌入及局部融合
        self.src_embed_c = nn.Linear(self.src_dim, d_branch)
        self.vib_embed_c = nn.Linear(self.vib_dim, d_branch)
        self.cross_fusion_c = LocalForceVibCrossAttention(
            d_model=d_branch, nhead=nhead_branch, vib_ratio=self.vib_ratio, dropout=dropout
        )

        self.src_embed_t = nn.Linear(self.src_dim, d_branch)
        self.vib_embed_t = nn.Linear(self.vib_dim, d_branch)
        self.cross_fusion_t = LocalForceVibCrossAttention(
            d_model=d_branch, nhead=nhead_branch, vib_ratio=self.vib_ratio, dropout=dropout
        )

        self.tgt_embed = nn.Linear(self.tgt_dim, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(
            d_model=d_model, dropout=dropout, max_len=4096
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.force_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.force_decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

        self.head_force = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, self.out_force_dim),
        )
        self.head_eps = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid(),
        )
        self.head_t = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid(),
        )
        self.head_edot = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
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

    @staticmethod
    def _expand_scalar(x: torch.Tensor, seq_len: int) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(1)
        if x.dim() == 2 and x.size(1) == 1:
            return x.repeat(1, seq_len)
        return x

    def _encode_memory(self, batch: dict) -> torch.Tensor:
        force_ctx = batch["force_ctx"]  # [B, cl, 2] -> (Fc, Ft)
        vib_ctx = batch["vib_ctx"]      # [B, cl*r, 2] -> (Vc, Vt)
        if force_ctx.dim() != 3 or force_ctx.size(-1) != 2:
            raise ValueError(f"期望 force_ctx 为 [B, L, 2]，收到 {tuple(force_ctx.shape)}")
        if vib_ctx.dim() != 3 or vib_ctx.size(-1) != 2:
            raise ValueError(f"期望 vib_ctx 为 [B, L*r, 2]，收到 {tuple(vib_ctx.shape)}")

        fc = force_ctx[:, :, 0]
        ft = force_ctx[:, :, 1]
        cl = fc.size(1)
        eps = batch.get("eps_ctx", torch.full_like(fc, 0.5))
        T = batch.get("T_ctx", torch.full_like(fc, 0.5))
        alpha_p = self._expand_scalar(batch["alpha_p"], cl)
        n_rpm = self._expand_scalar(batch["n_rpm_norm"], cl)
        v_f = self._expand_scalar(batch["v_f"], cl)

        src_c = torch.stack([fc, eps, T, alpha_p, n_rpm, v_f], dim=-1)
        src_t = torch.stack([ft, eps, T, alpha_p, n_rpm, v_f], dim=-1)
        vc = vib_ctx[:, :, 0:1]
        vt = vib_ctx[:, :, 1:2]

        h_c = self.cross_fusion_c(self.src_embed_c(src_c), self.vib_embed_c(vc))
        h_t = self.cross_fusion_t(self.src_embed_t(src_t), self.vib_embed_t(vt))
        fused = self.pos_enc(torch.cat([h_c, h_t], dim=-1), offset=0)
        return self.force_encoder(fused)

    def _build_decoder_features(
        self,
        force_shift: torch.Tensor,
        batch: dict,
        seq_len: int,
        offset: int,
    ) -> torch.Tensor:
        alpha_p = self._expand_scalar(batch["alpha_p"], seq_len)
        n_rpm = self._expand_scalar(batch["n_rpm_norm"], seq_len)
        v_f = self._expand_scalar(batch["v_f"], seq_len)
        cond = torch.stack([alpha_p, n_rpm, v_f], dim=-1)
        tgt = torch.cat([force_shift, cond], dim=-1)
        return self.pos_enc(self.tgt_embed(tgt), offset=offset)

    def _decode_from_memory(
        self,
        memory: torch.Tensor,
        decoder_input: torch.Tensor,
        batch: dict,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pl = decoder_input.size(1)
        tgt = self._build_decoder_features(decoder_input, batch, pl, offset=memory.size(1))
        y = self.force_decoder(tgt, memory)
        y = self.norm(y)
        force = self.head_force(y)        # [B, pl, 2]: (Fc, Ft)
        eps = self.head_eps(y).squeeze(-1)
        T = self.head_t(y).squeeze(-1)
        return force, eps, T

    def _strain_rate_from_context(self, memory: torch.Tensor) -> torch.Tensor:
        """前 1500 点的编码器状态汇总成一个应变率，限制在 [EPS_DOT_MIN, EPS_DOT_MAX]。"""
        pooled = memory.mean(dim=1)
        unit = torch.sigmoid(self.head_edot(pooled).squeeze(-1))
        log_min = math.log(float(config.EPS_DOT_MIN))
        log_max = math.log(float(config.EPS_DOT_MAX))
        return torch.exp(log_min + unit * (log_max - log_min))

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

    def forward(
        self,
        batch: dict,
        tf_ratio: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del tf_ratio
        memory = self._encode_memory(batch)
        epsilon_dot = self._strain_rate_from_context(memory)
        # 只用上下文最后一个时刻的 [Fc, Ft]，复制到整个预测段，不读取未来真实力
        last = batch["force_ctx"][:, -1:, :]          # [B, 1, 2]
        dec_in = last.expand(-1, self.pred_len, -1)   # [B, pred_len, 2]
        anchor = self._compute_anchor(batch)
        force_delta, eps_pred, T_pred = self._decode_from_memory(memory, dec_in, batch)
        force_pred = anchor + force_delta
        return force_pred, eps_pred, T_pred, epsilon_dot

    @torch.no_grad()
    def predict_block(
        self,
        batch: dict,
        mode: str = "tf",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
        f"force={tuple(force.shape)} eps={tuple(eps.shape)} T={tuple(T.shape)} "
        f"edot={tuple(edot.shape)} | "
        f"vib={tuple(batch['vib_ctx'].shape)}"
    )
    assert force.shape == batch["force_tgt"].shape
    print("model dual smoke OK")


if __name__ == "__main__":
    _smoke()
