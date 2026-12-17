"""2-layer Transformer prompt encoder for 64x64 UI style conditioning."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from pixel_ui.model.tokenizer import BOS_ID, PAD_ID


class _EncoderBlock(nn.Module):
    """Pre-norm multi-head self-attention + GELU MLP Transformer block."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        hidden = d_model * mlp_ratio
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, L, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Expand key mask [B, L] -> [B, 1, 1, L] (`True` = valid key)
        sdpa_mask = attn_mask[:, None, None, :]
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)

        x = x + self.proj(attn_out)
        x = x + self.mlp(self.norm2(x))
        return x


class TinyPromptEncoder(nn.Module):
    """Compact 2-layer Transformer encoding prompt IDs into `(token_seq, pooled_cond)`."""

    def __init__(
        self,
        vocab_size: int = 1024,
        max_len: int = 24,
        d_model: int = 192,
        n_heads: int = 4,
        n_layers: int = 2,
        mlp_ratio: int = 4,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.max_len = int(max_len)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.mlp_ratio = int(mlp_ratio)

        self.token_emb = nn.Embedding(self.vocab_size, self.d_model, padding_idx=PAD_ID)
        self.pos_emb = nn.Parameter(torch.zeros(1, self.max_len, self.d_model))
        self.blocks = nn.ModuleList(
            [_EncoderBlock(self.d_model, self.n_heads, self.mlp_ratio) for _ in range(self.n_layers)]
        )
        self.final_norm = nn.LayerNorm(self.d_model)
        self.pool_proj = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.token_emb.weight[PAD_ID].zero_()
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

    @staticmethod
    def apply_cfg_dropout(
        token_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        drop_prob: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Randomly replace a fraction `drop_prob` of prompts with the null prompt `[BOS, PAD, ...]`."""
        if drop_prob <= 0.0:
            return token_ids, attn_mask
        bsz = token_ids.shape[0]
        drop = torch.rand(bsz, device=token_ids.device) < drop_prob
        if not bool(drop.any()):
            return token_ids, attn_mask

        ids_out = token_ids.clone()
        mask_out = attn_mask.clone()
        ids_out[drop] = PAD_ID
        ids_out[drop, 0] = BOS_ID
        mask_out[drop] = False
        mask_out[drop, 0] = True
        return ids_out, mask_out

    def forward(
        self,
        token_ids: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if token_ids.ndim != 2:
            raise ValueError(f"Expected 2D token_ids [B, L], got shape {tuple(token_ids.shape)}")
        _, seq_len = token_ids.shape
        if seq_len > self.max_len:
            token_ids = token_ids[:, : self.max_len]
            if attn_mask is not None:
                attn_mask = attn_mask[:, : self.max_len]
            seq_len = self.max_len

        if attn_mask is None:
            attn_mask = token_ids != PAD_ID
        else:
            attn_mask = attn_mask.to(dtype=torch.bool)

        # Guarantee at least token 0 (<bos>) is active so attention never sees an all-False row
        if not bool(attn_mask[:, 0].all()):
            attn_mask = attn_mask.clone()
            attn_mask[:, 0] = True

        h = self.token_emb(token_ids) + self.pos_emb[:, :seq_len, :]
        for blk in self.blocks:
            h = blk(h, attn_mask)
        token_seq = self.final_norm(h)

        weights = attn_mask.unsqueeze(-1).to(dtype=token_seq.dtype)
        token_seq = token_seq * weights
        pooled = token_seq.sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        pooled_cond = self.pool_proj(pooled)
        return token_seq, pooled_cond

    def get_config(self) -> Dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "max_len": self.max_len,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "mlp_ratio": self.mlp_ratio,
        }
