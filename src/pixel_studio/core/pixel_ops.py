"""Pixel-aligned post-processing operations: outlines, drop shadows, and procedural overlays."""

from __future__ import annotations

from typing import Literal, Sequence, Tuple
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt

from .color_space import srgb_to_lab, lab_to_srgb


def apply_pixel_outline(
    img: Image.Image,
    color_mode: Literal["dark_tint", "auto_dark", "fixed", "fixed_hex"] = "dark_tint",
    fixed_color: Sequence[int] = (30, 21, 42, 255),
    thickness: int = 1,
    eight_connected: bool = False,
) -> Image.Image:
    """
    Add a crisp pixel-art outline around opaque pixels of `img`.
    - `color_mode="dark_tint"` or `"auto_dark"`: darkens the adjacent sprite pixel in CIELAB space.
    - `color_mode="fixed"` or `"fixed_hex"`: uses `fixed_color` (R, G, B[, A]).
    """
    thickness = int(np.clip(thickness, 0, 4))
    if thickness == 0:
        return img.convert("RGBA")

    rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8).copy()
    opaque = rgba[..., 3] >= 128
    if not np.any(opaque):
        return Image.fromarray(rgba, mode="RGBA")

    if eight_connected:
        struct = np.ones((3, 3), dtype=bool)
    else:
        struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)

    dilated = binary_dilation(opaque, structure=struct, iterations=thickness)
    outline_mask = dilated & (~opaque)
    if not np.any(outline_mask):
        return Image.fromarray(rgba, mode="RGBA")

    if color_mode in {"fixed", "fixed_hex"}:
        r, g, b = int(fixed_color[0]), int(fixed_color[1]), int(fixed_color[2])
        a = int(fixed_color[3]) if len(fixed_color) > 3 else 255
        rgba[outline_mask] = (r, g, b, a)
        return Image.fromarray(rgba, mode="RGBA")

    # Adaptive dark tint from nearest opaque pixel
    _, indices = distance_transform_edt(~opaque, return_indices=True)
    ny = indices[0][outline_mask]
    nx = indices[1][outline_mask]
    neighbor_rgb = rgba[ny, nx, :3]

    lab = srgb_to_lab(neighbor_rgb)
    lab[:, 0] = np.clip(lab[:, 0] * 0.35 - 12.0, 5.0, 40.0)
    lab[:, 1] *= 0.75
    lab[:, 2] *= 0.75
    dark_rgb = lab_to_srgb(lab)

    rgba[outline_mask, :3] = dark_rgb
    rgba[outline_mask, 3] = 255
    return Image.fromarray(rgba, mode="RGBA")


def apply_drop_shadow(
    img: Image.Image,
    offset: Tuple[int, int] = (0, 3),
    color: Sequence[int] = (20, 15, 30, 255),
) -> Image.Image:
    """
    Apply a crisp pixel-aligned drop shadow behind opaque pixels of `img`.
    Note: defaults to opaque dark shadow or composites cleanly beneath the sprite.
    """
    rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8).copy()
    h, w, _ = rgba.shape
    dx, dy = int(offset[0]), int(offset[1])
    if dx == 0 and dy == 0:
        return Image.fromarray(rgba, mode="RGBA")

    opaque = rgba[..., 3] >= 128
    shadow_mask = np.zeros((h, w), dtype=bool)

    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)

    dst_y0 = max(0, dy)
    dst_y1 = min(h, h + dy)
    dst_x0 = max(0, dx)
    dst_x1 = min(w, w + dx)

    if src_y1 > src_y0 and src_x1 > src_x0:
        shadow_mask[dst_y0:dst_y1, dst_x0:dst_x1] = opaque[src_y0:src_y1, src_x0:src_x1]

    only_shadow = shadow_mask & (~opaque)
    r, g, b = int(color[0]), int(color[1]), int(color[2])
    a = int(color[3]) if len(color) > 3 else 255
    rgba[only_shadow] = (r, g, b, a)
    return Image.fromarray(rgba, mode="RGBA")


def apply_overlay_effect(
    img: Image.Image,
    effect_kind: str,
    intensity: float = 0.7,
    seed: int = 42,
    glow_color: Sequence[int] = (255, 224, 102),
    drip_color: Sequence[int] = (255, 122, 200),
) -> Image.Image:
    """
    Apply pixel-aligned procedural overlays for equipment/UI variants:
      - "none": unchanged
      - "frost": ice crystal highlights along top-facing edges + cyan sheen
      - "drip": syrup/glaze droplets hanging from bottom edges
      - "glow": 1-2px outer colored pixel aura for rare/epic items
      - "metallic": diagonal specular reflection bands + contrast boost
    """
    kind = effect_kind.strip().lower()
    intensity = float(np.clip(intensity, 0.0, 1.0))
    if kind in {"none", ""} or intensity <= 0.01:
        return img.convert("RGBA")

    rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8).copy()
    h, w, _ = rgba.shape
    opaque = rgba[..., 3] >= 128
    if not np.any(opaque):
        return Image.fromarray(rgba, mode="RGBA")

    rng = np.random.default_rng(seed)

    if kind == "frost":
        # Top-facing opaque pixels (where pixel above is transparent or is top edge of interior)
        padded = np.pad(opaque, ((1, 1), (1, 1)), mode="constant", constant_values=False)
        top_edge = opaque & (~padded[:-2, 1:-1])
        second_row = opaque & (~top_edge) & np.roll(top_edge, 1, axis=0)

        # Tint entire opaque area slightly toward cool cyan
        frost_tint = np.array([190.0, 245.0, 255.0], dtype=np.float32)
        mix = 0.22 * intensity
        rgba[opaque, :3] = np.clip(
            np.rint(rgba[opaque, :3].astype(np.float32) * (1.0 - mix) + frost_tint * mix),
            0,
            255,
        ).astype(np.uint8)

        # Place crisp white/cyan ice crystals along top edges
        rgba[top_edge, :3] = np.array([232, 252, 255], dtype=np.uint8)
        crystal_noise = rng.random((h, w)) < (0.45 * intensity)
        rgba[second_row & crystal_noise, :3] = np.array([150, 232, 255], dtype=np.uint8)
        return Image.fromarray(rgba, mode="RGBA")

    if kind == "drip":
        # Find bottom-facing edges and grow small 1-4px vertical drips downward
        padded = np.pad(opaque, ((1, 1), (1, 1)), mode="constant", constant_values=False)
        bottom_edge = opaque & (~padded[2:, 1:-1])
        ys, xs = np.where(bottom_edge)

        dc = np.array([int(drip_color[0]), int(drip_color[1]), int(drip_color[2])], dtype=np.uint8)
        hi = np.clip(dc.astype(np.int32) + 45, 0, 255).astype(np.uint8)

        for y, x in zip(ys, xs):
            # Coat the bottom edge pixel
            if rng.random() < (0.75 * intensity):
                rgba[y, x, :3] = dc
            # Spawn hanging droplet every few columns
            if (x + seed) % 3 == 0 and rng.random() < (0.65 * intensity):
                drip_len = int(rng.integers(1, max(2, int(round(4 * intensity)) + 1)))
                for dy in range(1, drip_len + 1):
                    ny = y + dy
                    if ny < h and not opaque[ny, x]:
                        rgba[ny, x, :3] = hi if dy == drip_len else dc
                        rgba[ny, x, 3] = 255
        return Image.fromarray(rgba, mode="RGBA")

    if kind == "glow":
        struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
        struct8 = np.ones((3, 3), dtype=bool)
        ring1 = binary_dilation(opaque, structure=struct4, iterations=1) & (~opaque)
        ring2 = binary_dilation(opaque, structure=struct8, iterations=1) & (~opaque) & (~ring1)

        gc = np.array([int(glow_color[0]), int(glow_color[1]), int(glow_color[2])], dtype=np.uint8)
        gc_outer = np.clip(gc.astype(np.int32) - 35, 0, 255).astype(np.uint8)

        rgba[ring1, :3] = gc
        rgba[ring1, 3] = 255
        if intensity >= 0.55:
            checker = (np.indices((h, w)).sum(axis=0) % 2) == 0
            outer_mask = ring2 & checker
            rgba[outer_mask, :3] = gc_outer
            rgba[outer_mask, 3] = 255
        return Image.fromarray(rgba, mode="RGBA")

    if kind == "metallic":
        yy, xx = np.indices((h, w))
        diag = (xx + yy) % 10
        band_hi = opaque & ((diag == 1) | (diag == 2))
        band_lo = opaque & ((diag == 6) | (diag == 7))

        lab = srgb_to_lab(rgba[..., :3])
        # Increase contrast around midpoint
        lab[opaque, 0] = np.clip(50.0 + (lab[opaque, 0] - 50.0) * (1.0 + 0.35 * intensity), 5.0, 98.0)
        lab[band_hi, 0] = np.clip(lab[band_hi, 0] + 22.0 * intensity, 0.0, 100.0)
        lab[band_lo, 0] = np.clip(lab[band_lo, 0] - 12.0 * intensity, 0.0, 100.0)
        rgba[..., :3] = lab_to_srgb(lab)
        return Image.fromarray(rgba, mode="RGBA")

    return Image.fromarray(rgba, mode="RGBA")
