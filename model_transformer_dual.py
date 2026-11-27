# -*- coding: utf-8 -*-
"""
model_transformer_dual.py — 双速率力–振 Seq2Seq（方案 B：local cross-attention）

Encoder：
  力支路（Fx, ε, T, α_p, n, 进给量）@ context_len；时间顺序由正弦位置编码表示
  应变率由编码器对这 1500 点的汇总给出，不作为输入
  振动支路（vib_x）@ context_len * vib_ratio（默认 2）
  每个力时刻 Query，对应 r 个振动点 Key/Value → 融合后再进 Transformer Encoder
Decoder：力移位 + 工况条件（α_p, n, v_f），预测 pred_len 步 F_c / ε / T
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


def _causal_mask(sz: int, device: torch.device) -> torch.Tensor:
    return torch.triu(torch.full((sz, sz), float("-inf"), device=device), diagonal=1)


class LocalForceVibCrossAttention(nn.Module):
    """每个力时刻只看对应的 r 个振动点（方案 B）。"""

    def __init__(self, d_model: int, nhead: int, vib_ratio: int, dropout: float):
        super().__init__()
        self.vib_ratio = int(vib_ratio)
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
        kv = vib_h.view(b, length, r, d_model).reshape(b * length, r, d_model)
        out, _ = self.attn(q, kv, kv, need_weights=False)
        out = out.view(b, length, d_model)
        return self.norm(force_h + self.dropout(out))


class PINN_Transformer_Dual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.context_len = config.CONTEXT_LEN_FC
        self.pred_len = config.PRED_LEN_FC
        self.vib_ratio = config.VIB_RATIO_MODEL

        d_model = 256
        nhead = 8
        num_layers = 3
        dim_ff = 512
        dropout = float(config.HYPERPARAMS.get("dropout", 0.1))

        self.src_dim = 6  # F_c, eps, T, alpha_p, n_rpm, v_f
        self.tgt_dim = 4  # F_c_shift, alpha_p, n_rpm, v_f
        self.vib_dim = 1

        self.src_embed = nn.Linear(self.src_dim, d_model)
        self.vib_embed = nn.Linear(self.vib_dim, d_model)
        self.tgt_embed = nn.Linear(self.tgt_dim, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(
            d_model=d_model, dropout=dropout, max_len=4096
        )

        self.cross_fusion = LocalForceVibCrossAttention(
            d_model=d_model, nhead=nhead, vib_ratio=self.vib_ratio, dropout=dropout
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

        self.head_fc = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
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
        for n, p in self.named_parameters():
            if p.dim() >= 2 and "weight" in n:
                nn.init.xavier_uniform_(p)
            elif "bias" in n:
                nn.init.zeros_(p)

    @staticmethod
    def _expand_scalar(x: torch.Tensor, seq_len: int) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(1)
        if x.dim() == 2 and x.size(1) == 1:
            return x.repeat(1, seq_len)
        return x

    def _encode_memory(self, batch: dict) -> torch.Tensor:
        f_c = batch["F_c_ctx"]
        b, cl = f_c.shape
        eps = batch.get("eps_ctx", torch.full_like(f_c, 0.5))
        T = batch.get("T_ctx", torch.full_like(f_c, 0.5))
        alpha_p = self._expand_scalar(batch["alpha_p"], cl)
        n_rpm = self._expand_scalar(batch["n_rpm_norm"], cl)
        v_f = self._expand_scalar(batch["v_f"], cl)
        src = torch.stack([f_c, eps, T, alpha_p, n_rpm, v_f], dim=-1)
        force_h = self.pos_enc(self.src_embed(src))

        vib = batch["vib_x_ctx"]
        if vib.dim() == 2:
            vib = vib.unsqueeze(-1)
        vib_h = self.pos_enc(self.vib_embed(vib))
        fused = self.cross_fusion(force_h, vib_h)
        return self.force_encoder(fused)

    def _build_decoder_features(
        self,
        f_c_shift: torch.Tensor,
        batch: dict,
        seq_len: int,
    ) -> torch.Tensor:
        alpha_p = self._expand_scalar(batch["alpha_p"], seq_len)
        n_rpm = self._expand_scalar(batch["n_rpm_norm"], seq_len)
        v_f = self._expand_scalar(batch["v_f"], seq_len)
        tgt = torch.stack([f_c_shift, alpha_p, n_rpm, v_f], dim=-1)
        return self.pos_enc(self.tgt_embed(tgt))

    def _decode_from_memory(
        self,
        memory: torch.Tensor,
        decoder_input: torch.Tensor,
        batch: dict,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pl = decoder_input.size(1)
        tgt = self._build_decoder_features(decoder_input, batch, pl)
        tgt_mask = _causal_mask(pl, tgt.device)
        y = self.force_decoder(tgt, memory, tgt_mask=tgt_mask)
        y = self.norm(y)
        fc = self.head_fc(y).squeeze(-1)
        eps = self.head_eps(y).squeeze(-1)
        T = self.head_t(y).squeeze(-1)
        return fc, eps, T

    def _strain_rate_from_context(self, memory: torch.Tensor) -> torch.Tensor:
        """前 1500 点的编码器状态汇总成一个应变率，限制在 [EPS_DOT_MIN, EPS_DOT_MAX]。"""
        pooled = memory.mean(dim=1)
        unit = torch.sigmoid(self.head_edot(pooled).squeeze(-1))
        log_min = math.log(float(config.EPS_DOT_MIN))
        log_max = math.log(float(config.EPS_DOT_MAX))
        return torch.exp(log_min + unit * (log_max - log_min))

    def forward(
        self,
        batch: dict,
        tf_ratio: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del tf_ratio
        memory = self._encode_memory(batch)
        epsilon_dot = self._strain_rate_from_context(memory)
        # 只用上下文最后一个力，复制到整个预测段，不读取未来真实力
        last = batch["F_c_ctx"][:, -1:]
        dec_in = last.expand(-1, self.pred_len)
        fc_pred, eps_pred, T_pred = self._decode_from_memory(memory, dec_in, batch)
        fc_pred = torch.clamp(fc_pred, -1.5, 1.5)
        return fc_pred, eps_pred, T_pred, epsilon_dot

    @torch.no_grad()
    def predict_block(
        self,
        batch: dict,
        mode: str = "tf",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if mode != "tf":
            raise ValueError(f"只支持 Teacher Forcing，收到 mode={mode}")
        return self.forward(batch)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _smoke() -> None:
    from data_loader_dual import create_dataloaders_dual

    train_loader, _, _, _ = create_dataloaders_dual()
    model = PINN_Transformer_Dual().to(config.device)
    batch = next(iter(train_loader))
    batch = {k: v.to(config.device) if torch.is_tensor(v) else v for k, v in batch.items()}
    fc, eps, T, edot = model(batch, tf_ratio=1.0)
    print(
        f"params={count_parameters(model):,} | "
        f"fc={tuple(fc.shape)} eps={tuple(eps.shape)} T={tuple(T.shape)} "
        f"edot={tuple(edot.shape)} | "
        f"vib={tuple(batch['vib_x_ctx'].shape)}"
    )
    assert fc.shape == batch["F_c_tgt"].shape
    print("model dual smoke OK")


if __name__ == "__main__":
    _smoke()
