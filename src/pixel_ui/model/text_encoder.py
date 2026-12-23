"""4-layer Relative-Positional GEGLU Transformer prompt encoder with Lexical Highway & Attentive Pooling."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from pixel_ui.model.tokenizer import BOS_ID, PAD_ID


def _resolve_heads(dim: int, preferred_heads: int) -> int:
    if preferred_heads < 1:
        raise ValueError(f"n_heads ({preferred_heads}) must be >= 1")
    for h in range(min(int(preferred_heads), int(dim)), 0, -1):
        if dim % h == 0:
            return h
    return 1


class _GEGLUFeedForward(nn.Module):
    """Depth-scaled Gated Linear Unit FFN (`val * GELU(gate)`) for multiplicative modifier composition."""

    def __init__(self, d_model: int, hidden_dim: int, n_layers: int = 4) -> None:
        super().__init__()
        self.proj_in = nn.Linear(d_model, 2 * hidden_dim)
        self.proj_out = nn.Linear(hidden_dim, d_model)
        std = (1.0 / math.sqrt(float(hidden_dim))) / math.sqrt(2.0 * max(1, int(n_layers)))
        nn.init.normal_(self.proj_out.weight, mean=0.0, std=std)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        val, gate = self.proj_in(x).chunk(2, dim=-1)
        return self.proj_out(val * F.gelu(gate))


class _EncoderBlock(nn.Module):
    """Pre-Norm Multi-Head Self-Attention (with learned relative offset bias) + GEGLU/GELU FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        max_len: int = 36,
        mlp_ratio: int = 4,
        n_layers: int = 4,
        use_rel_pos: bool = True,
        use_geglu: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = _resolve_heads(self.d_model, int(n_heads))
        self.head_dim = self.d_model // self.n_heads
        self.max_len = max(4, int(max_len))
        self.use_rel_pos = bool(use_rel_pos)
        self.use_geglu = bool(use_geglu)

        self.norm1 = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.proj = nn.Linear(self.d_model, self.d_model)

        if self.use_rel_pos:
            # Learned relative positional offset bias binds adjacent modifier->noun pairs order-invariantly
            self.rel_bias = nn.Parameter(torch.zeros(self.n_heads, 2 * self.max_len - 1))
            nn.init.normal_(self.rel_bias, mean=0.0, std=0.02)
            proj_std = (1.0 / math.sqrt(float(self.d_model))) / math.sqrt(2.0 * max(1, int(n_layers)))
            nn.init.normal_(self.proj.weight, mean=0.0, std=proj_std)
            nn.init.zeros_(self.proj.bias)

        self.norm2 = nn.LayerNorm(self.d_model)
        if self.use_geglu:
            geglu_hidden = max(self.d_model, (self.d_model * int(mlp_ratio) * 2) // 3)
            self.ffn: nn.Module = _GEGLUFeedForward(self.d_model, geglu_hidden, n_layers=n_layers)
        else:
            # Exact legacy v1 attribute layout (`self.mlp`) for backward-compatible v1 checkpoint loading
            hidden = self.d_model * int(mlp_ratio)
            self.mlp = nn.Sequential(
                nn.Linear(self.d_model, hidden),
                nn.GELU(),
                nn.Linear(hidden, self.d_model),
            )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, L, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.use_rel_pos:
            pos = torch.arange(seq_len, device=x.device)
            rel_idx = (pos[:, None] - pos[None, :]) + (self.max_len - 1)
            rel_idx = rel_idx.clamp(0, 2 * self.max_len - 2)
            bias = self.rel_bias[:, rel_idx].unsqueeze(0).to(dtype=q.dtype)  # [1, H, L, L]
            bias = bias.masked_fill(~attn_mask[:, None, None, :], float("-inf"))
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        else:
            sdpa_mask = attn_mask[:, None, None, :]
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask)

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        x = x + self.proj(attn_out)

        if self.use_geglu:
            x = x + self.ffn(self.norm2(x))
        else:
            x = x + self.mlp(self.norm2(x))
        return x


class TinyPromptEncoder(nn.Module):
    """4-layer Relative-Positional GEGLU Transformer encoding prompt IDs into `(token_seq, pooled_cond)`."""

    def __init__(
        self,
        vocab_size: int = 1536,
        max_len: int = 36,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        mlp_ratio: int = 4,
        use_rel_pos: bool = True,
        use_geglu: bool = True,
        use_lexical_skip: bool = True,
        num_pool_queries: int = 4,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.max_len = int(max_len)
        self.d_model = int(d_model)
        self.n_heads = _resolve_heads(self.d_model, int(n_heads))
        self.n_layers = int(n_layers)
        self.mlp_ratio = int(mlp_ratio)
        self.use_rel_pos = bool(use_rel_pos)
        self.use_geglu = bool(use_geglu)
        self.use_lexical_skip = bool(use_lexical_skip)
        self.num_pool_queries = max(0, int(num_pool_queries))

        self.token_emb = nn.Embedding(self.vocab_size, self.d_model, padding_idx=PAD_ID)
        self.pos_emb = nn.Parameter(torch.zeros(1, self.max_len, self.d_model))
        if self.use_lexical_skip:
            # Direct normalized lexical skip preserves exact token identity (hue/shape) across deep layers
            self.lex_norm: Optional[nn.LayerNorm] = nn.LayerNorm(self.d_model)
        else:
            self.lex_norm = None

        self.blocks = nn.ModuleList(
            [
                _EncoderBlock(
                    self.d_model,
                    self.n_heads,
                    max_len=self.max_len,
                    mlp_ratio=self.mlp_ratio,
                    n_layers=self.n_layers,
                    use_rel_pos=self.use_rel_pos,
                    use_geglu=self.use_geglu,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.d_model)
        self.pool_proj = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )

        if self.num_pool_queries > 0:
            # QK-normalized multi-aspect attentive pooling residually enriches the mean-pool highway
            self.pool_queries = nn.Parameter(torch.zeros(1, self.num_pool_queries, self.d_model))
            self.pool_kv = nn.Linear(self.d_model, 2 * self.d_model)
            self.attn_pool_proj = nn.Sequential(
                nn.Linear(self.num_pool_queries * self.d_model, self.d_model),
                nn.SiLU(),
                nn.Linear(self.d_model, self.d_model),
            )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.token_emb.weight[PAD_ID].zero_()
        pos_std = 0.01 if self.use_lexical_skip else 0.02
        nn.init.normal_(self.pos_emb, mean=0.0, std=pos_std)
        if self.num_pool_queries > 0:
            nn.init.normal_(self.pool_queries, mean=0.0, std=0.25)
            nn.init.normal_(self.attn_pool_proj[-1].weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.attn_pool_proj[-1].bias)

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
        if token_ids.ndim != 2 or token_ids.shape[1] < 1:
            raise ValueError(f"Expected non-empty 2D token_ids [B, L], got shape {tuple(token_ids.shape)}")
        bsz, seq_len = token_ids.shape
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

        raw_tok = self.token_emb(token_ids)
        h = raw_tok + self.pos_emb[:, :seq_len, :]
        for blk in self.blocks:
            h = blk(h, attn_mask)

        token_seq = self.final_norm(h)
        if self.lex_norm is not None:
            token_seq = token_seq + 0.5 * self.lex_norm(raw_tok)

        weights = attn_mask.unsqueeze(-1).to(dtype=token_seq.dtype)
        token_seq = token_seq * weights
        mean_pooled = token_seq.sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        pooled_cond = self.pool_proj(mean_pooled)

        if self.num_pool_queries > 0:
            head_dim = self.d_model // self.n_heads
            q = (
                self.pool_queries.expand(bsz, -1, -1)
                .view(bsz, self.num_pool_queries, self.n_heads, head_dim)
                .transpose(1, 2)
            )
            q = F.normalize(q, dim=-1) * math.sqrt(float(head_dim))
            k, v = (
                self.pool_kv(token_seq)
                .view(bsz, seq_len, 2, self.n_heads, head_dim)
                .unbind(dim=2)
            )
            k = F.normalize(k.transpose(1, 2), dim=-1)
            sdpa_mask = attn_mask[:, None, None, :]
            attn_pooled = F.scaled_dot_product_attention(
                q, k, v.transpose(1, 2), attn_mask=sdpa_mask
            )
            attn_flat = attn_pooled.transpose(1, 2).contiguous().view(bsz, self.num_pool_queries * self.d_model)
            pooled_cond = pooled_cond + self.attn_pool_proj(attn_flat)

        return token_seq, pooled_cond

    def get_config(self) -> Dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "max_len": self.max_len,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "mlp_ratio": self.mlp_ratio,
            "use_rel_pos": self.use_rel_pos,
            "use_geglu": self.use_geglu,
            "use_lexical_skip": self.use_lexical_skip,
            "num_pool_queries": self.num_pool_queries,
        }
