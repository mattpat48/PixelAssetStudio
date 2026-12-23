"""Native 64x64 RGBA Conditional Rectified-Flow UNet (v2) with Multi-Scale SE-AdaGN, Spatial GEGLU Transformers, 32x32 Detail Cross-Attention, and 4x4 Global Layout Context."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from pixel_ui.components import PART_TYPES


def _group_count(channels: int, max_groups: int = 16) -> int:
    for g in (max_groups, 8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


def _resolve_heads(channels: int, preferred_heads: int) -> int:
    for h in range(min(max(1, int(preferred_heads)), int(channels)), 0, -1):
        if channels % h == 0:
            return h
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
        args = (t.to(torch.float32) * 1000.0)[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb.to(dtype=t.dtype if t.is_floating_point() else torch.float32)


class AdaGNResBlock(nn.Module):
    """Residual conv block with Adaptive GroupNorm and optional depthwise 5x5 + SE + adaLN gating."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        emb_dim: int,
        multiscale: bool = False,
    ) -> None:
        super().__init__()
        self.multiscale = bool(multiscale)
        self.norm1 = nn.GroupNorm(_group_count(in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)

        if self.multiscale:
            self.dw5: Optional[nn.Conv2d] = nn.Conv2d(
                out_ch, out_ch, kernel_size=5, padding=2, groups=out_ch
            )
            self.ada_proj = nn.Linear(emb_dim, 3 * out_ch)
            se_hidden = max(8, out_ch // 4)
            self.se_fc1: Optional[nn.Conv2d] = nn.Conv2d(out_ch, se_hidden, kernel_size=1)
            self.se_fc2: Optional[nn.Conv2d] = nn.Conv2d(se_hidden, out_ch, kernel_size=1)
        else:
            self.dw5 = None
            self.ada_proj = nn.Linear(emb_dim, 2 * out_ch)
            self.se_fc1 = None
            self.se_fc2 = None

        self.norm2 = nn.GroupNorm(_group_count(out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)

        self.skip: nn.Module = (
            nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, kernel_size=1)
        )

        # Initialize residual modulation & final block conv near zero for stable flow training
        # while ensuring non-zero step-1 gradient propagation into time/cond/SE branches
        nn.init.normal_(self.ada_proj.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.ada_proj.bias)
        if self.multiscale:
            assert self.dw5 is not None and self.se_fc2 is not None
            nn.init.zeros_(self.dw5.weight)
            nn.init.zeros_(self.dw5.bias)
            with torch.no_grad():
                self.ada_proj.bias[2 * out_ch :].fill_(1.0)
            nn.init.normal_(self.se_fc2.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.se_fc2.bias)
        nn.init.normal_(self.conv2.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        if self.multiscale:
            assert self.dw5 is not None and self.se_fc1 is not None and self.se_fc2 is not None
            h = h + self.dw5(F.silu(h))
            scale, shift, gate = self.ada_proj(F.silu(emb)).chunk(3, dim=1)
            h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
            h = self.conv2(F.silu(h))
            # Identity-centered (2 * sigmoid(0) == 1.0) channel squeeze-and-excitation
            se_w = 2.0 * torch.sigmoid(self.se_fc2(F.silu(self.se_fc1(h.mean(dim=(2, 3), keepdim=True)))))
            h = h * se_w
            return self.skip(x) + gate[:, :, None, None] * h

        scale, shift = self.ada_proj(F.silu(emb)).chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(F.silu(h))
        return self.skip(x) + h


class SpatialSelfAttention(nn.Module):
    """2D multi-head spatial self-attention for global symmetry & border/corner coherence."""

    def __init__(self, channels: int, n_heads: int = 4) -> None:
        super().__init__()
        self.channels = int(channels)
        self.n_heads = _resolve_heads(self.channels, n_heads)
        self.head_dim = self.channels // self.n_heads

        self.norm = nn.GroupNorm(_group_count(self.channels), self.channels)
        self.qkv = nn.Linear(self.channels, 3 * self.channels)
        self.proj = nn.Linear(self.channels, self.channels)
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
        self.channels = int(channels)
        self.n_heads = _resolve_heads(self.channels, n_heads)
        self.head_dim = self.channels // self.n_heads

        self.norm = nn.GroupNorm(_group_count(self.channels), self.channels)
        self.ctx_norm = nn.LayerNorm(context_dim)
        self.to_q = nn.Linear(self.channels, self.channels)
        self.to_k = nn.Linear(context_dim, self.channels)
        self.to_v = nn.Linear(context_dim, self.channels)
        self.proj = nn.Linear(self.channels, self.channels)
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


class SpatialGEGLUFFN(nn.Module):
    """Per-pixel Gated Linear Unit FFN (`h * GELU(gate)`) after spatial attention."""

    def __init__(self, channels: int, mult: float = 1.5) -> None:
        super().__init__()
        self.channels = int(channels)
        hidden = max(self.channels, int(round(self.channels * mult)))
        self.norm = nn.GroupNorm(_group_count(self.channels), self.channels)
        self.proj_in = nn.Linear(self.channels, 2 * hidden)
        self.proj_out = nn.Linear(hidden, self.channels)
        nn.init.normal_(self.proj_out.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, ch, height, width = x.shape
        h = self.norm(x).flatten(2).transpose(1, 2)
        val, gate = self.proj_in(h).chunk(2, dim=-1)
        out = self.proj_out(val * F.gelu(gate))
        return x + out.transpose(1, 2).view(bsz, ch, height, width)


class ResDownsample(nn.Module):
    """Strided 3x3 conv + variance-preserving AvgPool2d + 1x1 residual shortcut."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1)
        self.skip: nn.Module = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
            if in_ch != out_ch
            else nn.Identity()
        )
        self.scale = 1.0 / math.sqrt(2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.conv(x) + self.skip(F.avg_pool2d(x, kernel_size=2, stride=2))) * self.scale


class NearestUpsampleConv(nn.Module):
    """Channel projection + nearest-neighbor 2x upsample + optional residual 3x3 crisp conv."""

    def __init__(self, in_ch: int, out_ch: int, residual: bool = True) -> None:
        super().__init__()
        self.residual = bool(residual)
        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()
        self.conv = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        if self.residual:
            nn.init.normal_(self.conv.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        up = F.interpolate(h, scale_factor=2.0, mode="nearest")
        if self.residual:
            return up + self.conv(F.silu(up))
        return self.conv(up)


class Global4x4ContextBlock(nn.Module):
    """4x4 global 9-slice structural Spatial Transformer fused back into the 8x8 bottleneck."""

    def __init__(self, channels: int, cond_dim: int, n_heads: int) -> None:
        super().__init__()
        self.self_attn = SpatialSelfAttention(channels, n_heads=n_heads)
        self.cross_attn = SpatialCrossAttention(channels, cond_dim, n_heads=n_heads)
        self.ffn = SpatialGEGLUFFN(channels, mult=1.5)
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.gate = nn.Parameter(torch.full((1, channels, 1, 1), 0.15))
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        x8: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h4 = F.avg_pool2d(x8, kernel_size=2, stride=2)  # [B, C, 4, 4]
        h4 = self.self_attn(h4)
        h4 = self.cross_attn(h4, context, context_mask)
        h4 = self.ffn(h4)
        h4_up = F.interpolate(self.out_proj(h4), scale_factor=2.0, mode="nearest")
        return x8 + self.gate * h4_up


class ConditionalUNet64(nn.Module):
    """Native 64x64x4 Conditional Rectified-Flow UNet (~14.5M UNet / ~17.9M total with v2 TextEncoder)."""

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        base_channels: int = 64,
        channel_mults: Tuple[int, int, int, int] = (1, 2, 3, 4),
        cond_dim: int = 256,
        emb_dim: int = 320,
        n_heads: int = 8,
        blocks_per_stage: int = 2,
        coord_channels: int = 8,
        multiscale_context: bool = True,
        use_dec1_cross_attn: bool = True,
        use_spatial_ffn: bool = True,
        use_global_context: bool = True,
        res_down_up: bool = True,
        use_ref_cond: Optional[bool] = None,
        num_part_types: Optional[int] = None,
    ) -> None:
        super().__init__()
        if coord_channels not in (4, 8):
            raise ValueError(f"coord_channels ({coord_channels}) must be 4 or 8")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.base_channels = int(base_channels)
        self.channel_mults = tuple(int(m) for m in channel_mults)
        self.cond_dim = int(cond_dim)
        self.emb_dim = int(emb_dim)
        self.n_heads = int(n_heads)
        self.blocks_per_stage = max(1, int(blocks_per_stage))
        self.coord_channels = int(coord_channels)
        self.multiscale_context = bool(multiscale_context)
        self.use_dec1_cross_attn = bool(use_dec1_cross_attn)
        self.use_spatial_ffn = bool(use_spatial_ffn)
        self.use_global_context = bool(use_global_context)
        self.res_down_up = bool(res_down_up)
        is_modern = bool(self.multiscale_context or self.res_down_up or self.blocks_per_stage > 1)
        self.use_ref_cond = is_modern if use_ref_cond is None else bool(use_ref_cond)
        self.num_part_types = (
            (len(PART_TYPES) if is_modern else 0)
            if num_part_types is None
            else max(0, int(num_part_types))
        )

        c0, c1, c2, c3 = [self.base_channels * m for m in self.channel_mults]

        # Fixed 64x64 normalized spatial coordinate grid (8-ch geometric prior in v2, 4-ch in legacy v1)
        self.register_buffer(
            "_coord_grid",
            self._build_coord_grid(64, self.coord_channels),
            persistent=False,
        )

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

        # Explicit component part/state embeddings (v3): global AdaGN + dedicated cross-attention token
        if self.num_part_types > 0:
            self.part_emb: Optional[nn.Embedding] = nn.Embedding(self.num_part_types, emb_dim)
            self.part_cond_token: Optional[nn.Embedding] = nn.Embedding(self.num_part_types, cond_dim)
            nn.init.normal_(self.part_emb.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.part_cond_token.weight, mean=0.0, std=0.02)
        else:
            self.part_emb = None
            self.part_cond_token = None

        # Encoder: 64x64 -> 32x32 -> 16x16 -> 8x8 (+ 4x4 global context bottleneck)
        ref_extra_ch = (self.in_channels + 1) if self.use_ref_cond else 0
        self.in_conv = nn.Conv2d(
            self.in_channels + ref_extra_ch + self.coord_channels, c0, kernel_size=3, padding=1
        )

        if self.blocks_per_stage == 1 and not self.multiscale_context:
            # Preserve exact legacy attribute layout for single-block v1 checkpoints
            self.enc0: nn.Module = AdaGNResBlock(c0, c0, emb_dim, multiscale=False)
            self.enc1: nn.Module = AdaGNResBlock(c1, c1, emb_dim, multiscale=False)
            self.enc2: nn.Module = AdaGNResBlock(c2, c2, emb_dim, multiscale=False)
            self.dec2: nn.Module = AdaGNResBlock(c2 + c2, c2, emb_dim, multiscale=False)
            self.dec1: nn.Module = AdaGNResBlock(c1 + c1, c1, emb_dim, multiscale=False)
            self.dec0: nn.Module = AdaGNResBlock(c0 + c0, c0, emb_dim, multiscale=False)
            self.enc2_self_attn: Optional[nn.Module] = None
            self.dec2_self_attn: Optional[nn.Module] = None
        else:
            # Keep 64x64 & 32x32 activation-lean for 4 GB VRAM GPUs; enable multiscale SE+dw5 at 16x16 & 8x8
            self.enc0 = nn.ModuleList(
                [AdaGNResBlock(c0, c0, emb_dim, multiscale=False) for _ in range(self.blocks_per_stage)]
            )
            self.enc1 = nn.ModuleList(
                [AdaGNResBlock(c1, c1, emb_dim, multiscale=False) for _ in range(self.blocks_per_stage)]
            )
            self.enc2 = nn.ModuleList(
                [
                    AdaGNResBlock(c2, c2, emb_dim, multiscale=self.multiscale_context)
                    for _ in range(self.blocks_per_stage)
                ]
            )
            self.enc2_self_attn = SpatialSelfAttention(c2, n_heads=n_heads)

            self.dec2 = nn.ModuleList(
                [AdaGNResBlock(c2 + c2, c2, emb_dim, multiscale=self.multiscale_context)]
                + [
                    AdaGNResBlock(c2, c2, emb_dim, multiscale=self.multiscale_context)
                    for _ in range(self.blocks_per_stage - 1)
                ]
            )
            self.dec2_self_attn = SpatialSelfAttention(c2, n_heads=n_heads)
            self.dec1 = nn.ModuleList(
                [AdaGNResBlock(c1 + c1, c1, emb_dim, multiscale=False)]
                + [AdaGNResBlock(c1, c1, emb_dim, multiscale=False) for _ in range(self.blocks_per_stage - 1)]
            )
            self.dec0 = nn.ModuleList(
                [AdaGNResBlock(c0 + c0, c0, emb_dim, multiscale=False)]
                + [AdaGNResBlock(c0, c0, emb_dim, multiscale=False) for _ in range(self.blocks_per_stage - 1)]
            )

        if self.res_down_up:
            self.down0: nn.Module = ResDownsample(c0, c1)
            self.down1: nn.Module = ResDownsample(c1, c2)
            self.down2: nn.Module = ResDownsample(c2, c3)
        else:
            self.down0 = nn.Conv2d(c0, c1, kernel_size=3, stride=2, padding=1)
            self.down1 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)
            self.down2 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)

        self.enc2_attn = SpatialCrossAttention(c2, cond_dim, n_heads=n_heads)
        self.enc2_ffn: Optional[nn.Module] = (
            SpatialGEGLUFFN(c2, mult=1.5) if self.use_spatial_ffn else None
        )

        # Bottleneck at 8x8 + 4x4 global structural layout transformer
        self.mid1 = AdaGNResBlock(c3, c3, emb_dim, multiscale=self.multiscale_context)
        self.mid_self_attn = SpatialSelfAttention(c3, n_heads=n_heads)
        self.mid_cross_attn = SpatialCrossAttention(c3, cond_dim, n_heads=n_heads)
        self.mid_ffn: Optional[nn.Module] = (
            SpatialGEGLUFFN(c3, mult=1.5) if self.use_spatial_ffn else None
        )
        self.global_ctx: Optional[Global4x4ContextBlock] = (
            Global4x4ContextBlock(c3, cond_dim, n_heads=n_heads)
            if self.use_global_context
            else None
        )
        self.mid2 = AdaGNResBlock(c3, c3, emb_dim, multiscale=self.multiscale_context)

        # Decoder: 8x8 -> 16x16 -> 32x32 -> 64x64
        self.up2 = NearestUpsampleConv(c3, c2, residual=self.res_down_up)
        self.dec2_attn = SpatialCrossAttention(c2, cond_dim, n_heads=n_heads)
        self.dec2_ffn: Optional[nn.Module] = (
            SpatialGEGLUFFN(c2, mult=1.5) if self.use_spatial_ffn else None
        )

        self.up1 = NearestUpsampleConv(c2, c1, residual=self.res_down_up)
        self.dec1_attn: Optional[SpatialCrossAttention] = (
            SpatialCrossAttention(c1, cond_dim, n_heads=n_heads)
            if self.use_dec1_cross_attn
            else None
        )
        self.up0 = NearestUpsampleConv(c1, c0, residual=self.res_down_up)

        # Crisp 64x64 pixel output head
        self.out_head = nn.Sequential(
            nn.GroupNorm(_group_count(c0), c0),
            nn.SiLU(),
            nn.Conv2d(c0, self.out_channels, kernel_size=3, padding=1),
        )
        nn.init.normal_(self.out_head[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.out_head[-1].bias)

    @staticmethod
    def _build_coord_grid(resolution: int, coord_channels: int = 8) -> torch.Tensor:
        lin = torch.linspace(-1.0, 1.0, resolution, dtype=torch.float32)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")
        abs_x = xx.abs() * 2.0 - 1.0
        box_d = torch.maximum(xx.abs(), yy.abs()) * 2.0 - 1.0
        if coord_channels == 4:
            return torch.stack([xx, abs_x, yy, box_d], dim=0).unsqueeze(0)

        abs_y = yy.abs() * 2.0 - 1.0
        # Euclidean radial distance (medallions / rounded corners) normalized to [-1, 1]
        rad_d = (torch.sqrt(xx * xx + yy * yy) / math.sqrt(2.0)).clamp(0.0, 1.0) * 2.0 - 1.0
        # Manhattan L1 diamond distance (chamfered / octagon / diamond shapes) in [-1, 1]
        dia_d = (xx.abs() + yy.abs()) - 1.0
        # Exact 1px transparent outer margin & 62x62 active contour indicator
        margin_ring = torch.full((resolution, resolution), -1.0, dtype=torch.float32)
        margin_ring[1 : resolution - 1, 1 : resolution - 1] = -1.0
        margin_ring[1, 1 : resolution - 1] = 0.0
        margin_ring[resolution - 2, 1 : resolution - 1] = 0.0
        margin_ring[1 : resolution - 1, 1] = 0.0
        margin_ring[1 : resolution - 1, resolution - 2] = 0.0
        margin_ring[0, :] = 1.0
        margin_ring[resolution - 1, :] = 1.0
        margin_ring[:, 0] = 1.0
        margin_ring[:, resolution - 1] = 1.0

        grid = torch.stack(
            [xx, yy, abs_x, abs_y, box_d, rad_d, dia_d, margin_ring], dim=0
        ).unsqueeze(0)  # [1, 8, H, W]
        return grid

    @staticmethod
    def _run_stage(stage: nn.Module, h: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        if isinstance(stage, nn.ModuleList):
            for blk in stage:
                h = blk(h, emb)
            return h
        return stage(h, emb)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        token_seq: torch.Tensor,
        pooled_cond: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        ref_x: Optional[torch.Tensor] = None,
        ref_mask: Optional[torch.Tensor] = None,
        part_id: Optional[torch.Tensor] = None,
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

        if self.part_emb is not None and self.part_cond_token is not None:
            if part_id is None:
                p_idx = torch.zeros(bsz, dtype=torch.long, device=x.device)
            else:
                p_idx = part_id.to(dtype=torch.long, device=x.device)
                if p_idx.ndim == 0:
                    p_idx = p_idx.expand(bsz)
                elif p_idx.ndim > 1:
                    p_idx = p_idx.view(bsz)
                p_idx = p_idx.clamp(0, self.num_part_types - 1)
            emb = emb + self.part_emb(p_idx).to(dtype=emb.dtype)
            part_tok = self.part_cond_token(p_idx).to(dtype=token_seq.dtype).unsqueeze(1)
            token_seq = torch.cat([part_tok, token_seq], dim=1)
            if attn_mask is not None:
                true_col = torch.ones((bsz, 1), dtype=torch.bool, device=attn_mask.device)
                attn_mask = torch.cat([true_col, attn_mask.to(dtype=torch.bool)], dim=1)

        coords = self._coord_grid.to(dtype=x.dtype, device=x.device).expand(bsz, -1, -1, -1)
        if self.use_ref_cond:
            if ref_x is None:
                r_img = torch.zeros_like(x)
                r_mask = torch.zeros((bsz, 1, 64, 64), dtype=x.dtype, device=x.device)
            else:
                if ref_x.ndim != 4 or ref_x.shape[1] != self.in_channels or ref_x.shape[2:] != (64, 64):
                    raise ValueError(
                        f"Expected ref_x of shape [B, {self.in_channels}, 64, 64], got {tuple(ref_x.shape)}"
                    )
                r_img = ref_x.to(dtype=x.dtype, device=x.device)
                if ref_mask is None:
                    r_mask = torch.ones((bsz, 1, 64, 64), dtype=x.dtype, device=x.device)
                elif ref_mask.ndim == 1:
                    r_mask = ref_mask.to(dtype=x.dtype, device=x.device).view(bsz, 1, 1, 1).expand(bsz, 1, 64, 64)
                elif ref_mask.ndim == 4:
                    r_mask = ref_mask.to(dtype=x.dtype, device=x.device)
                    if r_mask.shape[2:] == (1, 1):
                        r_mask = r_mask.expand(bsz, 1, 64, 64)
                else:
                    r_mask = ref_mask.to(dtype=x.dtype, device=x.device).view(bsz, 1, 1, 1).expand(bsz, 1, 64, 64)
                r_img = r_img * r_mask
            h_in = torch.cat([x, r_img, r_mask, coords], dim=1)
        else:
            h_in = torch.cat([x, coords], dim=1)

        s0 = self._run_stage(self.enc0, self.in_conv(h_in), emb)  # [B, c0, 64, 64]
        s1 = self._run_stage(self.enc1, self.down0(s0), emb)      # [B, c1, 32, 32]

        h2 = self._run_stage(self.enc2, self.down1(s1), emb)      # [B, c2, 16, 16]
        if self.enc2_self_attn is not None:
            h2 = self.enc2_self_attn(h2)
        s2 = self.enc2_attn(h2, token_seq, attn_mask)
        if self.enc2_ffn is not None:
            s2 = self.enc2_ffn(s2)

        hm = self.mid1(self.down2(s2), emb)                       # [B, c3, 8, 8]
        hm = self.mid_self_attn(hm)
        hm = self.mid_cross_attn(hm, token_seq, attn_mask)
        if self.mid_ffn is not None:
            hm = self.mid_ffn(hm)
        if self.global_ctx is not None:
            hm = self.global_ctx(hm, token_seq, attn_mask)
        hm = self.mid2(hm, emb)

        d2 = self._run_stage(self.dec2, torch.cat([self.up2(hm), s2], dim=1), emb)
        if self.dec2_self_attn is not None:
            d2 = self.dec2_self_attn(d2)
        d2 = self.dec2_attn(d2, token_seq, attn_mask)
        if self.dec2_ffn is not None:
            d2 = self.dec2_ffn(d2)

        d1 = self._run_stage(self.dec1, torch.cat([self.up1(d2), s1], dim=1), emb)
        if self.dec1_attn is not None:
            d1 = self.dec1_attn(d1, token_seq, attn_mask)
        d0 = self._run_stage(self.dec0, torch.cat([self.up0(d1), s0], dim=1), emb)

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
            "blocks_per_stage": self.blocks_per_stage,
            "coord_channels": self.coord_channels,
            "multiscale_context": self.multiscale_context,
            "use_dec1_cross_attn": self.use_dec1_cross_attn,
            "use_spatial_ffn": self.use_spatial_ffn,
            "use_global_context": self.use_global_context,
            "res_down_up": self.res_down_up,
            "use_ref_cond": self.use_ref_cond,
            "num_part_types": self.num_part_types,
        }
