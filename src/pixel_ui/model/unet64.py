"""Native 64x64 RGBA Conditional Rectified-Flow UNet with AdaGN and Cross-Attention."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_count(channels: int, max_groups: int = 16) -> int:
    for g in (max_groups, 8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class SinusoidalTimeEmbedding(nn.Module):
    """Continuous flow-time `t in [0, 1]` sinusoidal Fourier embedding."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.ndim != 1:
            t = t.view(-1)
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(0, half, dtype=torch.float32, device=t.device)
            / max(1, half - 1)
        )
        # Scale t in [0, 1] by 1000 for rich multi-frequency resolution
        args = (t.to(torch.float32) * 1000.0)[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb.to(dtype=t.dtype if t.is_floating_point() else torch.float32)


class AdaGNResBlock(nn.Module):
    """Residual conv block modulated by global time+style vector via Adaptive GroupNorm."""

    def __init__(self, in_ch: int, out_ch: int, emb_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_group_count(in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)

        self.norm2 = nn.GroupNorm(_group_count(out_ch), out_ch)
        self.ada_proj = nn.Linear(emb_dim, 2 * out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)

        self.skip: nn.Module = (
            nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, kernel_size=1)
        )

        # Initialize residual modulation & final block conv near zero for stable flow training
        nn.init.zeros_(self.ada_proj.weight)
        nn.init.zeros_(self.ada_proj.bias)
        nn.init.normal_(self.conv2.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.ada_proj(F.silu(emb)).chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(F.silu(h))
        return self.skip(x) + h


class SpatialSelfAttention(nn.Module):
    """2D multi-head spatial self-attention for global bottleneck symmetry & coherence."""

    def __init__(self, channels: int, n_heads: int = 4) -> None:
        super().__init__()
        self.channels = channels
        self.n_heads = n_heads
        self.head_dim = channels // n_heads

        self.norm = nn.GroupNorm(_group_count(channels), channels)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.proj = nn.Linear(channels, channels)
        nn.init.normal_(self.proj.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, ch, height, width = x.shape
        n_tok = height * width
        h = self.norm(x).flatten(2).transpose(1, 2)  # [B, HW, C]
        qkv = self.qkv(h).view(bsz, n_tok, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).contiguous().view(bsz, n_tok, ch)
        out = self.proj(out).transpose(1, 2).view(bsz, ch, height, width)
        return x + out


class SpatialCrossAttention(nn.Module):
    """2D multi-head cross-attention binding prompt tokens to spatial UI regions."""

    def __init__(self, channels: int, context_dim: int, n_heads: int = 4) -> None:
        super().__init__()
        self.channels = channels
        self.n_heads = n_heads
        self.head_dim = channels // n_heads

        self.norm = nn.GroupNorm(_group_count(channels), channels)
        self.ctx_norm = nn.LayerNorm(context_dim)
        self.to_q = nn.Linear(channels, channels)
        self.to_k = nn.Linear(context_dim, channels)
        self.to_v = nn.Linear(context_dim, channels)
        self.proj = nn.Linear(channels, channels)
        nn.init.normal_(self.proj.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, ch, height, width = x.shape
        n_spatial = height * width
        seq_len = context.shape[1]

        h = self.norm(x).flatten(2).transpose(1, 2)  # [B, HW, C]
        ctx = self.ctx_norm(context)

        q = self.to_q(h).view(bsz, n_spatial, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.to_k(ctx).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.to_v(ctx).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        sdpa_mask = context_mask[:, None, None, :] if context_mask is not None else None
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask)
        out = out.transpose(1, 2).contiguous().view(bsz, n_spatial, ch)
        out = self.proj(out).transpose(1, 2).view(bsz, ch, height, width)
        return x + out


class NearestUpsampleConv(nn.Module):
    """Channel projection + nearest-neighbor 2x upsample + 3x3 smoothing conv."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()
        self.conv = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        up = F.interpolate(h, scale_factor=2.0, mode="nearest")
        return self.conv(up)


class ConditionalUNet64(nn.Module):
    """Native 64x64x4 Conditional Rectified-Flow UNet (~7.5M params)."""

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        base_channels: int = 48,
        channel_mults: Tuple[int, int, int, int] = (1, 2, 4, 5),
        cond_dim: int = 192,
        emb_dim: int = 256,
        n_heads: int = 4,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.base_channels = int(base_channels)
        self.channel_mults = tuple(int(m) for m in channel_mults)
        self.cond_dim = int(cond_dim)
        self.emb_dim = int(emb_dim)
        self.n_heads = int(n_heads)

        c0, c1, c2, c3 = [self.base_channels * m for m in self.channel_mults]

        # Fixed 64x64 normalized spatial coordinate grid (x, |x|, y, max(|x|,|y|))
        self.register_buffer("_coord_grid", self._build_coord_grid(64), persistent=False)

        # Global flow-time + pooled prompt conditioning fusion
        self.time_sin = SinusoidalTimeEmbedding(cond_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(cond_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )

        # Encoder: 64x64 -> 32x32 -> 16x16 -> 8x8
        self.in_conv = nn.Conv2d(self.in_channels + 4, c0, kernel_size=3, padding=1)
        self.enc0 = AdaGNResBlock(c0, c0, emb_dim)
        self.down0 = nn.Conv2d(c0, c1, kernel_size=3, stride=2, padding=1)

        self.enc1 = AdaGNResBlock(c1, c1, emb_dim)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)

        self.enc2 = AdaGNResBlock(c2, c2, emb_dim)
        self.enc2_attn = SpatialCrossAttention(c2, cond_dim, n_heads=n_heads)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)

        # Bottleneck at 8x8
        self.mid1 = AdaGNResBlock(c3, c3, emb_dim)
        self.mid_self_attn = SpatialSelfAttention(c3, n_heads=n_heads)
        self.mid_cross_attn = SpatialCrossAttention(c3, cond_dim, n_heads=n_heads)
        self.mid2 = AdaGNResBlock(c3, c3, emb_dim)

        # Decoder: 8x8 -> 16x16 -> 32x32 -> 64x64
        self.up2 = NearestUpsampleConv(c3, c2)
        self.dec2 = AdaGNResBlock(c2 + c2, c2, emb_dim)
        self.dec2_attn = SpatialCrossAttention(c2, cond_dim, n_heads=n_heads)

        self.up1 = NearestUpsampleConv(c2, c1)
        self.dec1 = AdaGNResBlock(c1 + c1, c1, emb_dim)

        self.up0 = NearestUpsampleConv(c1, c0)
        self.dec0 = AdaGNResBlock(c0 + c0, c0, emb_dim)

        # Crisp 64x64 pixel output head
        self.out_head = nn.Sequential(
            nn.GroupNorm(_group_count(c0), c0),
            nn.SiLU(),
            nn.Conv2d(c0, self.out_channels, kernel_size=3, padding=1),
        )
        nn.init.normal_(self.out_head[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.out_head[-1].bias)

    @staticmethod
    def _build_coord_grid(resolution: int) -> torch.Tensor:
        lin = torch.linspace(-1.0, 1.0, resolution, dtype=torch.float32)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")
        abs_x = xx.abs() * 2.0 - 1.0
        box_d = torch.maximum(xx.abs(), yy.abs()) * 2.0 - 1.0
        grid = torch.stack([xx, abs_x, yy, box_d], dim=0).unsqueeze(0)  # [1, 4, H, W]
        return grid

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        token_seq: torch.Tensor,
        pooled_cond: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels or x.shape[2:] != (64, 64):
            raise ValueError(
                f"Expected input x of shape [B, {self.in_channels}, 64, 64], got {tuple(x.shape)}"
            )
        bsz = x.shape[0]
        if t.ndim == 0:
            t = t.expand(bsz)
        elif t.ndim > 1:
            t = t.view(bsz)

        emb = self.time_mlp(self.time_sin(t)) + self.cond_proj(pooled_cond)

        coords = self._coord_grid.to(dtype=x.dtype, device=x.device).expand(bsz, -1, -1, -1)
        h_in = torch.cat([x, coords], dim=1)

        s0 = self.enc0(self.in_conv(h_in), emb)  # [B, 64, 64, 64]
        s1 = self.enc1(self.down0(s0), emb)      # [B, 128, 32, 32]

        h2 = self.enc2(self.down1(s1), emb)
        s2 = self.enc2_attn(h2, token_seq, attn_mask)  # [B, 192, 16, 16]

        hm = self.mid1(self.down2(s2), emb)            # [B, 256, 8, 8]
        hm = self.mid_self_attn(hm)
        hm = self.mid_cross_attn(hm, token_seq, attn_mask)
        hm = self.mid2(hm, emb)

        d2 = self.up2(hm)
        d2 = self.dec2(torch.cat([d2, s2], dim=1), emb)
        d2 = self.dec2_attn(d2, token_seq, attn_mask)

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, s1], dim=1), emb)

        d0 = self.up0(d1)
        d0 = self.dec0(torch.cat([d0, s0], dim=1), emb)

        return self.out_head(d0)

    def get_config(self) -> Dict[str, Any]:
        return {
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "base_channels": self.base_channels,
            "channel_mults": list(self.channel_mults),
            "cond_dim": self.cond_dim,
            "emb_dim": self.emb_dim,
            "n_heads": self.n_heads,
        }
