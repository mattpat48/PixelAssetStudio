"""Procedural full-canvas 64x64 RGBA pixel-art UI dataset bootstrapper.

Every generated asset fills the 64x64 texture cleanly (leaving a 1px transparent
outer margin in 1x crisp mode — 62x62 active pixels — or 1 chunky pixel = 2px
margin in 2x retro mode — 60x60 active pixels) with hue-shifted pixel-art color
ramps, sculpted multi-step bevels, inner cast shadows, rich material textures,
and ornate/riveted corner detailing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Union

import numpy as np
from PIL import Image

# 20 named pixel-art base RGB hues (tuned for vibrant, clean pixel-art ramps)
NAMED_COLORS: Dict[str, Tuple[int, int, int]] = {
    "pink": (244, 132, 176),
    "cream": (246, 232, 202),
    "gold": (238, 184, 48),
    "crimson": (200, 46, 68),
    "emerald": (46, 182, 108),
    "cyan": (52, 216, 236),
    "violet": (150, 90, 228),
    "brown": (142, 86, 48),
    "slate": (106, 120, 142),
    "blue": (58, 124, 224),
    "navy": (38, 56, 112),
    "mint": (132, 230, 184),
    "amber": (234, 146, 42),
    "orange": (238, 112, 48),
    "lavender": (188, 156, 238),
    "teal": (40, 158, 166),
    "coral": (242, 116, 106),
    "white": (236, 240, 248),
    "charcoal": (50, 54, 66),
    "magenta": (226, 64, 170),
}

CATEGORIES: Tuple[str, ...] = ("panel", "button", "slot", "badge", "bar")

MATERIALS: Tuple[str, ...] = (
    "wood",
    "stone",
    "gold",
    "iron",
    "pastel",
    "cyberpunk",
    "minimal",
    "crystal",
    "obsidian",
    "parchment",
)

CORNER_STYLES: Tuple[str, ...] = ("sharp", "rounded", "chamfered", "ornate", "riveted")
BORDER_WEIGHTS: Tuple[str, ...] = ("thin", "thick", "double")
SHADING_STYLES: Tuple[str, ...] = ("glossy", "matte", "beveled", "glowing")

# Natural default color affinities per material (overridden stochastically for diversity)
MATERIAL_PALETTES: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...], str]] = {
    # material -> (typical_fills, typical_borders, primary_theme_tag)
    "wood": (("brown", "amber", "cream", "charcoal"), ("gold", "brown", "iron", "amber", "bronze"), "fantasy"),
    "stone": (("slate", "charcoal", "white"), ("slate", "gold", "cyan", "emerald"), "fantasy"),
    "gold": (("navy", "crimson", "violet", "charcoal", "emerald", "cream"), ("gold", "amber"), "royal"),
    "iron": (("charcoal", "slate", "navy", "brown"), ("slate", "white", "gold", "amber"), "fantasy"),
    "pastel": (("pink", "cream", "mint", "lavender", "coral", "cyan"), ("cream", "pink", "lavender", "mint", "white"), "gelato"),
    "cyberpunk": (("charcoal", "navy"), ("cyan", "magenta", "violet", "emerald", "amber"), "neon"),
    "minimal": (("white", "cream", "charcoal", "slate", "blue", "pink", "mint"), ("charcoal", "slate", "blue", "white", "teal"), "flat"),
    "crystal": (("cyan", "blue", "lavender", "mint", "pink", "violet"), ("white", "cyan", "lavender", "gold"), "ice"),
    "obsidian": (("charcoal", "navy", "violet"), ("violet", "crimson", "gold", "cyan", "magenta"), "dark"),
    "parchment": (("cream", "amber"), ("brown", "gold", "crimson", "charcoal"), "fantasy"),
}

# Secondary compatible theme tags to improve cross-theme prompt generalization
SECONDARY_THEMES: Dict[str, Tuple[str, ...]] = {
    "gold": ("fantasy",),
    "obsidian": ("fantasy",),
    "crystal": ("fantasy",),
    "wood": ("royal",),
    "iron": ("dark",),
    "cyberpunk": ("dark",),
}

# 4x4 Bayer ordered dithering threshold matrix normalized to [0, 15]
_BAYER4 = np.array(
    [
        [0, 8, 2, 10],
        [12, 4, 14, 6],
        [3, 11, 1, 9],
        [15, 7, 13, 5],
    ],
    dtype=np.int32,
)


@dataclass(frozen=True)
class UIAssetSpec:
    category: str
    material: str
    fill_color: str
    border_color: str
    corner_style: str
    border_weight: str
    shading: str
    pixel_scale: int  # 1 = crisp 1x (62x62 active), 2 = chunky 2x (60x60 active)
    subshape: str
    has_header: bool
    fill_ratio: float


def _clamp_rgb(rgb: Tuple[float, float, float]) -> Tuple[int, int, int]:
    return (
        int(max(0, min(255, round(rgb[0])))),
        int(max(0, min(255, round(rgb[1])))),
        int(max(0, min(255, round(rgb[2])))),
    )


def _shade_hue_shifted(
    rgb: Tuple[int, int, int],
    factor: float,
    lift: float = 0.0,
    warm_shift: float = 0.0,
    cool_b_boost: float = 0.0,
) -> Tuple[int, int, int]:
    """Pixel-art hue-shifted ramp step: cooler/deeper shadows, warmer/crisp highlights."""
    r = rgb[0] * factor + lift + warm_shift
    g = rgb[1] * factor + lift + warm_shift * 0.35
    b = rgb[2] * factor + lift - warm_shift * 0.65 + cool_b_boost
    return _clamp_rgb((r, g, b))


def _make_ramp(
    color_name: str,
    pastel_mode: bool = False,
) -> Dict[str, Tuple[int, int, int]]:
    base = NAMED_COLORS.get(color_name, (140, 140, 150))
    if pastel_mode:
        outline = _shade_hue_shifted(base, 0.38, lift=10.0, warm_shift=-4.0, cool_b_boost=12.0)
        shadow = _shade_hue_shifted(base, 0.72, lift=4.0, warm_shift=-4.0, cool_b_boost=8.0)
        dark = _shade_hue_shifted(base, 0.86, lift=2.0, warm_shift=-2.0, cool_b_boost=4.0)
        mid_light = _shade_hue_shifted(base, 1.03, lift=12.0, warm_shift=5.0)
        light = _shade_hue_shifted(base, 1.06, lift=26.0, warm_shift=8.0)
        spec = _shade_hue_shifted(base, 1.08, lift=52.0, warm_shift=10.0)
    else:
        outline = _shade_hue_shifted(base, 0.20, lift=3.0, warm_shift=-5.0, cool_b_boost=10.0)
        shadow = _shade_hue_shifted(base, 0.54, lift=0.0, warm_shift=-8.0, cool_b_boost=10.0)
        dark = _shade_hue_shifted(base, 0.76, lift=0.0, warm_shift=-4.0, cool_b_boost=5.0)
        mid_light = _shade_hue_shifted(base, 1.09, lift=10.0, warm_shift=5.0)
        light = _shade_hue_shifted(base, 1.18, lift=24.0, warm_shift=9.0)
        spec = _shade_hue_shifted(base, 1.26, lift=54.0, warm_shift=12.0)
    return {
        "outline": outline,
        "shadow": shadow,
        "dark": dark,
        "base": base,
        "mid_light": mid_light,
        "light": light,
        "spec": spec,
    }


def _compute_shape_depth(
    size: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    corner_style: str,
    subshape: str,
) -> np.ndarray:
    """Compute integer inward pixel depth (`-1` outside, `0` on outer contour, `>0` inside)."""
    yy, xx = np.mgrid[0:size, 0:size]
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    rx = 0.5 * (x1 - x0)
    ry = 0.5 * (y1 - y0)

    if subshape == "diamond":
        # Symmetric Manhattan distance around exact center (cx, cy) so diamond touches [x0..x1, y0..y1]
        rad = min(rx, ry)
        dist = np.abs(xx - cx) + np.abs(yy - cy)
        return np.floor(rad - dist + 0.5).astype(np.int32)

    if subshape == "medallion":
        rad = min(rx, ry)
        dist = np.floor(np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) + 0.25)
        return np.floor(rad - dist).astype(np.int32)

    if subshape == "octagon":
        dx = np.minimum(xx - x0, x1 - xx)
        dy = np.minimum(yy - y0, y1 - yy)
        cut = max(2, int(round(min(rx, ry) * 0.48)))
        c1 = (xx - x0) + (yy - y0) - cut
        c2 = (x1 - xx) + (yy - y0) - cut
        c3 = (xx - x0) + (y1 - yy) - cut
        c4 = (x1 - xx) + (y1 - yy) - cut
        return np.minimum.reduce([dx, dy, c1, c2, c3, c4]).astype(np.int32)

    if subshape == "shield":
        # Full-canvas RPG crest shield: wide chamfered shoulders tapering cleanly to bottom tip
        top_d = yy - y0
        mid_y = y0 + 0.44 * (y1 - y0)
        t = np.clip((yy - mid_y) / max(1.0, (y1 - mid_y)), 0.0, 1.0)
        half_w = rx * (1.0 - 0.88 * (t ** 1.38))
        side_d = np.floor(half_w - np.abs(xx - cx))
        bot_d = y1 - yy
        cut = max(1, int(round(rx * 0.18)))
        top_c1 = (xx - x0) + (yy - y0) - cut
        top_c2 = (x1 - xx) + (yy - y0) - cut
        return np.minimum.reduce([top_d, bot_d, side_d, top_c1, top_c2]).astype(np.int32)

    # Standard rectangular / pill / rounded / chamfered box
    dx = np.minimum(xx - x0, x1 - xx)
    dy = np.minimum(yy - y0, y1 - yy)
    rect_d = np.minimum(dx, dy)

    if subshape == "pill":
        r = max(3, int(round(min(rx, ry) * 0.56)))
    elif corner_style == "rounded":
        r = max(2, int(round(min(rx, ry) * 0.28)))
    else:
        r = 0

    if r > 0:
        ix = np.clip(xx, x0 + r, x1 - r)
        iy = np.clip(yy, y0 + r, y1 - r)
        in_corner = ((xx < x0 + r) | (xx > x1 - r)) & ((yy < y0 + r) | (yy > y1 - r))
        cdist = np.floor(np.sqrt((xx - ix) ** 2 + (yy - iy) ** 2) + 0.25).astype(np.int32)
        round_d = r - cdist
        return np.where(in_corner, np.minimum(rect_d, round_d), rect_d).astype(np.int32)

    if corner_style == "chamfered":
        cut = max(2, int(round(min(rx, ry) * 0.26)))
        c1 = (xx - x0) + (yy - y0) - cut
        c2 = (x1 - xx) + (yy - y0) - cut
        c3 = (xx - x0) + (y1 - yy) - cut
        c4 = (x1 - xx) + (y1 - yy) - cut
        return np.minimum.reduce([rect_d, c1, c2, c3, c4]).astype(np.int32)

    return rect_d.astype(np.int32)


def _paint_rgb(canvas: np.ndarray, mask: np.ndarray, rgb: Tuple[int, int, int]) -> None:
    if not np.any(mask):
        return
    canvas[mask, 0] = rgb[0]
    canvas[mask, 1] = rgb[1]
    canvas[mask, 2] = rgb[2]


def render_ui_spec(spec: UIAssetSpec, rng: np.random.Generator) -> Image.Image:
    """Render a strictly 64x64 RGBA full-coverage crisp pixel-art UI texture matching `spec`."""
    scale = spec.pixel_scale
    size = 64 // scale  # 64 for 1x crisp, 32 for 2x chunky
    canvas = np.zeros((size, size, 4), dtype=np.uint8)

    pastel_mode = spec.material == "pastel"
    fill_ramp = _make_ramp(spec.fill_color, pastel_mode=pastel_mode)
    border_color_key = (
        "slate"
        if spec.border_color in ("iron", "steel")
        else ("amber" if spec.border_color == "bronze" else spec.border_color)
    )
    border_ramp = _make_ramp(border_color_key, pastel_mode=pastel_mode)

    def sc(v: int) -> int:
        return max(1, int(round(v / scale)))

    # Full-canvas optimized bounding box: exactly 1px outer margin per side (62x62 in 1x, 60x60 in 2x)
    margin = 1
    ledge_h = sc(4) if spec.category == "button" else 0
    x0, x1 = margin, size - 1 - margin
    y0 = margin
    y1 = size - 1 - margin - ledge_h

    depth = _compute_shape_depth(
        size=size,
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        corner_style=spec.corner_style,
        subshape=spec.subshape,
    )

    if spec.border_weight == "thin":
        bw = 2 if scale == 2 else 3
    elif spec.border_weight == "thick":
        bw = 3 if scale == 2 else 5
    else:  # double
        bw = 4 if scale == 2 else 7

    yy, xx = np.mgrid[0:size, 0:size]
    bayer = _BAYER4[yy % 4, xx % 4]
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    half_w = max(1.0, 0.5 * (x1 - x0))
    half_h = max(1.0, 0.5 * (y1 - y0))

    # Directional top-left lighting field & vertical progress [0..1]
    light_dir = ((cx - xx) / (2.0 * half_w)) * 0.60 + ((cy - yy) / (2.0 * half_h)) * 1.15
    v_norm = np.clip((yy - (y0 + bw)) / max(1.0, float((y1 - bw) - (y0 + bw))), 0.0, 1.0)
    radial_norm = np.sqrt(((xx - cx) / half_w) ** 2 + ((yy - cy) / half_h) ** 2)

    inside = depth >= 0
    outline_mask = depth == 0
    border_mask = (depth >= 1) & (depth <= bw)
    inner_lip_mask = depth == (bw + 1)
    fill_mask = depth >= (bw + 1)

    outline_rgb = border_ramp["outline"]
    if spec.material == "cyberpunk":
        outline_rgb = _shade_hue_shifted(border_ramp["dark"], 0.55, cool_b_boost=8.0)

    # 1. Base interior fill with subtle vertical Bayer-dithered lighting gradient
    _paint_rgb(canvas, inside, fill_ramp["base"])
    canvas[inside, 3] = 255

    if spec.category not in ("bar", "slot"):
        # Gentle vertical gradient across interior using clean 4x4 Bayer dithering
        top_band = fill_mask & (v_norm < 0.34) & ((v_norm * 42.0) < (15 - bayer))
        bot_band = fill_mask & (v_norm > 0.66) & (((1.0 - v_norm) * 42.0) < bayer)
        _paint_rgb(canvas, top_band, fill_ramp["mid_light"])
        _paint_rgb(canvas, bot_band, fill_ramp["dark"])

    # 2. Rich material-specific interior textures
    if spec.material == "wood":
        plank_h = max(4, sc(9))
        plank_idx = (yy - y0) // plank_h
        rel_y = (yy - y0) % plank_h
        seam_dark = (rel_y == 0) & fill_mask
        seam_hi = (rel_y == 1) & fill_mask
        # Staggered vertical plank joints + subtle wood fiber grain + wooden peg dots
        joint_x = ((plank_idx * 17 + int(rng.integers(5, 19))) % max(8, sc(26))) + x0 + bw + sc(4)
        vert_joint = (xx == joint_x) & fill_mask & (rel_y > 0)
        vert_joint_hi = (xx == (joint_x + 1)) & fill_mask & (rel_y > 0)
        fiber = (rel_y == (plank_h // 2)) & (((xx + plank_idx * 5) % 5) < 3) & fill_mask
        peg = (
            ((xx == (joint_x - sc(2))) | (xx == (joint_x + sc(2))))
            & (rel_y == (plank_h // 2))
            & fill_mask
        )
        _paint_rgb(canvas, fiber, fill_ramp["dark"])
        _paint_rgb(canvas, seam_dark | vert_joint, fill_ramp["shadow"])
        _paint_rgb(canvas, seam_hi | vert_joint_hi, fill_ramp["light"])
        _paint_rgb(canvas, peg, fill_ramp["outline"])

    elif spec.material == "stone":
        # Carved ashlar masonry blocks with subtle mortar bevels and mineral speckles
        brick_h = max(5, sc(11))
        brick_w = max(8, sc(18))
        row_idx = (yy - y0) // brick_h
        rel_y = (yy - y0) % brick_h
        rel_x = (xx - x0 + (row_idx % 2) * (brick_w // 2)) % brick_w
        mortar = ((rel_y == 0) | (rel_x == 0)) & fill_mask
        mortar_hi = ((rel_y == 1) | (rel_x == 1)) & fill_mask & (~mortar)
        speck_d = (((xx * 11 + yy * 17) % 23) == 0) & fill_mask & (~mortar)
        speck_l = (((xx * 13 + yy * 7) % 29) == 0) & fill_mask & (~mortar)
        _paint_rgb(canvas, speck_d, fill_ramp["dark"])
        _paint_rgb(canvas, speck_l, fill_ramp["mid_light"])
        _paint_rgb(canvas, mortar_hi, fill_ramp["light"])
        _paint_rgb(canvas, mortar, fill_ramp["shadow"])

    elif spec.material in ("gold", "iron"):
        # Brushed diagonal metallic specular bands + etched inner inlay frame
        diag = (xx + yy) - (x0 + y0)
        period = max(10, sc(22))
        sheen_wide = ((diag % period) < sc(4)) & fill_mask
        sheen_core = (((diag - sc(1)) % period) < max(1, sc(1))) & fill_mask
        etched_rule = (depth == (bw + sc(3))) & fill_mask
        _paint_rgb(canvas, sheen_wide, fill_ramp["mid_light"])
        _paint_rgb(canvas, sheen_core, fill_ramp["light"])
        _paint_rgb(canvas, etched_rule, fill_ramp["dark"])

    elif spec.material == "crystal":
        # Faceted crystalline shards with bright specular glints
        diag1 = (xx + yy) - (x0 + y0)
        diag2 = (xx - yy + size)
        facet_l = ((diag1 % max(8, sc(16))) < sc(4)) & fill_mask
        facet_s = (((diag1 - sc(1)) % max(8, sc(16))) < max(1, sc(2))) & fill_mask
        facet_d = ((diag2 % max(10, sc(20))) < sc(3)) & fill_mask & (~facet_s)
        _paint_rgb(canvas, facet_d, fill_ramp["dark"])
        _paint_rgb(canvas, facet_l, fill_ramp["light"])
        _paint_rgb(canvas, facet_s, fill_ramp["spec"])

    elif spec.material == "parchment":
        # Warm fiber grain + clean inner frame border vignette + delicate inner ink rule
        vignette_inner = fill_mask & (depth <= (bw + sc(2)))
        vignette_fade = fill_mask & (depth == (bw + sc(3))) & (bayer < 5)
        fiber = fill_mask & ((((xx * 5 + yy * 19) % 41) == 0) | (((xx * 17 + yy * 3) % 47) == 0))
        inner_ink = (depth == (bw + sc(4))) & fill_mask & (np.abs(xx - cx) < half_w - bw - sc(4)) | (
            (depth == (bw + sc(4))) & fill_mask & (np.abs(yy - cy) < half_h - bw - sc(4))
        )
        _paint_rgb(canvas, vignette_inner | vignette_fade, fill_ramp["dark"])
        _paint_rgb(canvas, fiber, fill_ramp["mid_light"])
        _paint_rgb(canvas, inner_ink, border_ramp["dark"])

    elif spec.material == "obsidian":
        # Box-aligned dark volcanic depth vignette + sharp diagonal arcane glints
        edge_v1 = fill_mask & (depth <= (bw + sc(3)))
        edge_v2 = fill_mask & (depth > (bw + sc(3))) & (depth <= (bw + sc(6))) & (bayer < 6)
        glint = (((xx - yy) % max(10, sc(20))) == 0) & fill_mask
        arcane_rule = (depth == (bw + sc(3))) & fill_mask
        _paint_rgb(canvas, edge_v1 | edge_v2, fill_ramp["shadow"])
        _paint_rgb(canvas, glint, fill_ramp["mid_light"])
        _paint_rgb(canvas, arcane_rule, border_ramp["dark"])

    elif spec.material == "cyberpunk":
        # Dark tech micro-scanlines + corner circuit traces
        scan = ((yy % max(2, sc(3))) == 0) & fill_mask
        grid_dots = ((xx % max(4, sc(8))) == 0) & ((yy % max(4, sc(8))) == 0) & fill_mask
        circuit_rule = (depth == (bw + sc(3))) & fill_mask & ((np.abs(xx - cx) > half_w * 0.45) | (np.abs(yy - cy) > half_h * 0.45))
        _paint_rgb(canvas, scan, fill_ramp["shadow"])
        _paint_rgb(canvas, grid_dots, fill_ramp["mid_light"])
        _paint_rgb(canvas, circuit_rule, border_ramp["light"])

    elif spec.material == "pastel":
        # Cute gelato/candy glossy top curve + subtle inner frosting scallop highlight
        candy_band = fill_mask & (v_norm < 0.28)
        candy_dither = fill_mask & (v_norm >= 0.28) & (v_norm < 0.36) & (bayer < 7)
        _paint_rgb(canvas, candy_band | candy_dither, fill_ramp["light"])
        # Small top-left sparkle glint
        sx, sy = x0 + bw + sc(4), y0 + bw + sc(4)
        for dx_s, dy_s in ((0, 0), (1, 0), (0, 1)):
            px, py = sx + dx_s, sy + dy_s
            if 0 <= py < size and 0 <= px < size and fill_mask[py, px]:
                canvas[py, px, :3] = fill_ramp["spec"]

    # 3. Optional panel title header strip / decorative divider
    if spec.category == "panel" and spec.has_header and (y1 - y0) >= sc(28):
        header_y = y0 + bw + sc(12)
        header_area = fill_mask & (yy < header_y)
        divider_top = fill_mask & (yy == header_y)
        divider_mid = fill_mask & (yy == header_y + 1)
        divider_hi = fill_mask & (yy == header_y + 2)
        _paint_rgb(canvas, header_area, fill_ramp["dark"])
        _paint_rgb(canvas, divider_top, border_ramp["outline"])
        _paint_rgb(canvas, divider_mid, border_ramp["base"])
        _paint_rgb(canvas, divider_hi, fill_ramp["light"])
        # Center ornamental stud on header divider
        cx_i = int(round(cx))
        for ox in range(-sc(2), sc(2) + 1):
            px = cx_i + ox
            if 0 <= px < size and fill_mask[header_y, px]:
                canvas[header_y, px, :3] = border_ramp["spec"] if ox == 0 else border_ramp["light"]

    # 4. Widget-specific interior shading & craftsmanship
    if spec.category == "slot":
        # Deeply recessed inventory socket: darken interior smoothly while preserving material hints,
        # stepped cast shadow top/left, bright bounce rim bottom/right, and crisp etched center diamond
        slot_tint = fill_mask & (depth > (bw + sc(2)))
        if spec.material not in ("wood", "stone", "cyberpunk"):
            _paint_rgb(canvas, fill_mask, fill_ramp["dark"])
            inner_floor = fill_mask & (depth >= (bw + sc(5))) & (bayer < 4)
            _paint_rgb(canvas, inner_floor, fill_ramp["base"])
        else:
            # Darken material-textured interior slightly so it reads as a recessed socket
            arr_f = canvas[slot_tint, :3].astype(np.float32) * 0.80
            canvas[slot_tint, :3] = np.clip(np.rint(arr_f), 0, 255).astype(np.uint8)

        sunken_mid = (depth >= (bw + 1)) & (depth <= (bw + sc(4))) & (light_dir >= -0.02)
        sunken_deep = (depth >= (bw + 1)) & (depth <= (bw + sc(2))) & (light_dir >= 0.08)
        sunken_rim = (depth == (bw + 1)) & (light_dir < -0.10)
        _paint_rgb(canvas, sunken_mid, fill_ramp["shadow"])
        _paint_rgb(canvas, sunken_deep, fill_ramp["outline"])
        _paint_rgb(canvas, sunken_rim, fill_ramp["light"])

        # Crisp etched center diamond reticle watermark
        c_dist = np.abs(xx - round(cx)) + np.abs(yy - round(cy))
        etch_rad = max(4, sc(9))
        etch_outer = fill_mask & (c_dist == etch_rad)
        etch_inner = fill_mask & (c_dist == (etch_rad - 1)) & (light_dir > 0.0)
        _paint_rgb(canvas, etch_outer, fill_ramp["shadow"])
        _paint_rgb(canvas, etch_inner, fill_ramp["mid_light"])

    elif spec.category == "bar":
        # Full-canvas sculpted gauge/meter texture: deep dark trough + vibrant glossy progress fill
        trough_dark = _shade_hue_shifted(fill_ramp["outline"], 0.85, lift=6.0, cool_b_boost=6.0)
        trough_mid = _shade_hue_shifted(fill_ramp["shadow"], 0.72, lift=6.0, cool_b_boost=4.0)
        _paint_rgb(canvas, fill_mask, trough_dark)
        trough_bot = fill_mask & (v_norm > 0.65)
        _paint_rgb(canvas, trough_bot, trough_mid)

        inner_x0 = x0 + bw + 1
        inner_x1 = x1 - bw - 1
        fill_end = inner_x0 + max(4, int(round((inner_x1 - inner_x0) * spec.fill_ratio)))
        meter_mask = fill_mask & (xx <= fill_end)
        meter_top = meter_mask & (v_norm < 0.36)
        meter_spec = meter_mask & (v_norm >= 0.08) & (v_norm < 0.22)
        meter_bot = meter_mask & (v_norm > 0.72)
        meter_cap = meter_mask & (xx >= (fill_end - max(1, sc(1))))
        meter_tick = (
            meter_mask
            & (((xx - inner_x0) % max(4, sc(10))) == 0)
            & (xx > inner_x0)
            & (xx < fill_end - 1)
        )
        _paint_rgb(canvas, meter_mask, fill_ramp["base"])
        _paint_rgb(canvas, meter_top, fill_ramp["light"])
        _paint_rgb(canvas, meter_spec, fill_ramp["spec"])
        _paint_rgb(canvas, meter_bot, fill_ramp["dark"])
        _paint_rgb(canvas, meter_tick, fill_ramp["shadow"])
        _paint_rgb(canvas, meter_cap, fill_ramp["spec"])

        # Top inner shadow cast by frame over the gauge trough
        top_cast = fill_mask & (depth <= (bw + sc(2))) & (yy < cy)
        _paint_rgb(canvas, top_cast & (~meter_mask), fill_ramp["outline"])

    elif spec.category == "badge":
        # Multi-layered ornate emblem: stepped inner bevel + faceted luminous core jewel
        inner_cast = fill_mask & (depth <= (bw + sc(2))) & (light_dir > 0.08)
        _paint_rgb(canvas, inner_cast, fill_ramp["shadow"])

        core_d = depth >= (bw + max(3, sc(8)))
        core_rim = depth == (bw + max(3, sc(8)))
        core_hi = core_d & (light_dir > 0.14)
        core_shd = core_d & (light_dir < -0.18)
        core_glint = core_d & (light_dir > 0.48)
        _paint_rgb(canvas, core_rim, border_ramp["dark"])
        _paint_rgb(canvas, core_d, fill_ramp["mid_light"])
        _paint_rgb(canvas, core_hi, fill_ramp["light"])
        _paint_rgb(canvas, core_shd, fill_ramp["dark"])
        _paint_rgb(canvas, core_glint, fill_ramp["spec"])

    else:
        # Panel & Button shading finishes + crisp inner frame drop-shadow
        if spec.shading == "glossy":
            top_gloss = fill_mask & (v_norm < 0.42)
            gloss_edge = fill_mask & (v_norm >= 0.42) & (v_norm < 0.48) & (bayer < 6)
            spec_bar = (depth == (bw + 1)) & (yy <= y0 + bw + sc(3))
            bot_shade = (depth <= (bw + sc(2))) & (yy >= y1 - bw - sc(3))
            _paint_rgb(canvas, top_gloss | gloss_edge, fill_ramp["light"])
            _paint_rgb(canvas, spec_bar, fill_ramp["spec"])
            _paint_rgb(canvas, bot_shade, fill_ramp["dark"])
        elif spec.shading == "beveled":
            inner_lit = inner_lip_mask & (light_dir > 0.06)
            inner_shd = (depth >= (bw + 1)) & (depth <= (bw + sc(2))) & (light_dir < -0.06)
            _paint_rgb(canvas, inner_lit, fill_ramp["light"])
            _paint_rgb(canvas, inner_shd, fill_ramp["shadow"])
        elif spec.shading == "glowing" or spec.material == "cyberpunk":
            glow_ring1 = depth == (bw + 1)
            glow_ring2 = depth == (bw + 2)
            glow_ring3 = (depth == (bw + 3)) & (((xx + yy) % 2) == 0)
            glow_c1 = border_ramp["spec"] if spec.material == "cyberpunk" else fill_ramp["spec"]
            glow_c2 = border_ramp["light"] if spec.material == "cyberpunk" else fill_ramp["light"]
            _paint_rgb(canvas, glow_ring3 | glow_ring2, glow_c2)
            _paint_rgb(canvas, glow_ring1, glow_c1)
        else:  # matte
            subtle_top = inner_lip_mask & (yy <= y0 + bw + 2)
            subtle_bot = inner_lip_mask & (yy >= y1 - bw - 2)
            _paint_rgb(canvas, subtle_top, fill_ramp["mid_light"])
            _paint_rgb(canvas, subtle_bot, fill_ramp["dark"])

        # Panels always get a subtle 1-2px inner cast shadow under the top/left frame
        if spec.category == "panel" and spec.shading != "glowing":
            panel_cast = (depth == (bw + 1)) & (light_dir > 0.15)
            _paint_rgb(canvas, panel_cast, fill_ramp["shadow"])

    # 5. Sculpted multi-step border ring
    _paint_rgb(canvas, border_mask, border_ramp["base"])

    if spec.border_weight == "double" and bw >= 4:
        mid_groove = depth == ((bw + 1) // 2)
        mid_groove_hi = depth == ((bw + 1) // 2 + 1)
        outer_rail = depth <= ((bw + 1) // 2 - 1)
        inner_rail = depth >= ((bw + 1) // 2 + 1)
        _paint_rgb(canvas, outer_rail & border_mask, border_ramp["mid_light"])
        _paint_rgb(canvas, inner_rail & border_mask, border_ramp["base"])
        _paint_rgb(canvas, mid_groove, border_ramp["outline"])
        _paint_rgb(canvas, mid_groove_hi & (light_dir > -0.1), border_ramp["light"])

    # Outer & inner bevel lighting on the border frame
    b_top_hi = border_mask & (depth == 1) & (light_dir > 0.04)
    b_top_spec = border_mask & (depth == 1) & (light_dir > 0.44)
    b_mid_lit = border_mask & (depth == 2) & (light_dir > 0.28)
    b_outer_shd = border_mask & (depth == 1) & (light_dir < -0.18)
    b_inner_dark = border_mask & (depth == bw)
    b_inner_hi = border_mask & (depth == bw) & (light_dir < -0.25)

    _paint_rgb(canvas, b_mid_lit, border_ramp["mid_light"])
    _paint_rgb(canvas, b_top_hi, border_ramp["light"])
    _paint_rgb(canvas, b_top_spec, border_ramp["spec"])
    _paint_rgb(canvas, b_outer_shd, border_ramp["shadow"])
    _paint_rgb(canvas, b_inner_dark, border_ramp["dark"])
    _paint_rgb(canvas, b_inner_hi, border_ramp["mid_light"])

    # Subtle mid-border decorative accents (edge notches on stone/wood, neon rail on cyberpunk)
    if spec.material == "cyberpunk":
        neon_rail = depth == 1
        neon_inner = depth == bw
        _paint_rgb(canvas, neon_rail, border_ramp["spec"])
        _paint_rgb(canvas, neon_inner, border_ramp["light"])
    elif spec.material in ("stone", "wood", "iron") and bw >= 4:
        mid_d = depth == (bw // 2 + 1)
        notches = mid_d & (((xx % max(6, sc(12))) == 0) | ((yy % max(6, sc(12))) == 0))
        _paint_rgb(canvas, notches, border_ramp["shadow"])

    # 6. Crisp 1px outer silhouette outline
    _paint_rgb(canvas, outline_mask, outline_rgb)

    # 7. Tactile 3D bottom press-ledge for buttons (extending cleanly to y = size - 2)
    if spec.category == "button" and ledge_h > 0:
        for dy_step in range(1, ledge_h + 1):
            shifted_y = np.clip(yy - dy_step, 0, size - 1)
            below = (canvas[:, :, 3] == 0) & (depth[shifted_y, xx] >= 0)
            is_bottom_outline = below & (
                (dy_step == ledge_h) | (depth[shifted_y, xx] == 0)
            )
            is_upper_ledge = below & (~is_bottom_outline) & (dy_step == 1)
            ledge_fill = below & (~is_bottom_outline) & (~is_upper_ledge)
            _paint_rgb(canvas, is_upper_ledge, border_ramp["dark"])
            _paint_rgb(canvas, ledge_fill, border_ramp["shadow"])
            _paint_rgb(canvas, is_bottom_outline, outline_rgb)
            canvas[below, 3] = 255

    # 8. High-craft sculpted corner ornaments (ornate brackets + corner gems, or 3x3 shaded rivets)
    if spec.corner_style in ("ornate", "riveted") and spec.subshape not in ("medallion", "diamond", "pill"):
        inset = max(1, bw // 2)
        corners = [
            (x0 + inset, y0 + inset, 1, 1),
            (x1 - inset, y0 + inset, -1, 1),
            (x0 + inset, y1 - inset, 1, -1),
            (x1 - inset, y1 - inset, -1, -1),
        ]
        for cx_pt, cy_pt, sx, sy in corners:
            if spec.corner_style == "riveted":
                if scale == 2:
                    if 0 <= cy_pt < size and 0 <= cx_pt < size and canvas[cy_pt, cx_pt, 3] == 255:
                        canvas[cy_pt, cx_pt, :3] = border_ramp["spec"]
                else:
                    # 3x3 sculpted bolt stud with dark rim and bright top-left highlight
                    stud = [
                        (0, 0, border_ramp["spec"]),
                        (1, 0, border_ramp["light"]),
                        (2, 0, border_ramp["dark"]),
                        (0, 1, border_ramp["light"]),
                        (1, 1, border_ramp["base"]),
                        (2, 1, border_ramp["shadow"]),
                        (0, 2, border_ramp["dark"]),
                        (1, 2, border_ramp["shadow"]),
                        (2, 2, border_ramp["outline"]),
                    ]
                    ox_base = cx_pt if sx > 0 else cx_pt - 2
                    oy_base = cy_pt if sy > 0 else cy_pt - 2
                    for dx_p, dy_p, col in stud:
                        px, py = ox_base + dx_p, oy_base + dy_p
                        if 0 <= py < size and 0 <= px < size and canvas[py, px, 3] == 255:
                            canvas[py, px, :3] = col
            else:
                # Sculpted corner L-bracket with dark backing shadow + bright filigree + inlaid gem
                arm = max(3, sc(8))
                for step in range(arm):
                    for px, py, bpx, bpy in (
                        (cx_pt + sx * step, cy_pt, cx_pt + sx * step, cy_pt + sy),
                        (cx_pt, cy_pt + sy * step, cx_pt + sx, cy_pt + sy * step),
                    ):
                        if 0 <= bpy < size and 0 <= bpx < size and canvas[bpy, bpx, 3] == 255:
                            canvas[bpy, bpx, :3] = border_ramp["shadow"]
                        if 0 <= py < size and 0 <= px < size and canvas[py, px, 3] == 255:
                            canvas[py, px, :3] = (
                                border_ramp["spec"] if step <= 1 else border_ramp["light"]
                            )
                # 2x2 faceted corner gem inlaid next to corner apex
                gx, gy = cx_pt + sx, cy_pt + sy
                for dgx, dgy, gcol in (
                    (0, 0, fill_ramp["spec"]),
                    (sx, 0, fill_ramp["light"]),
                    (0, sy, fill_ramp["base"]),
                    (sx, sy, border_ramp["outline"]),
                ):
                    px, py = gx + dgx, gy + dgy
                    if 0 <= py < size and 0 <= px < size and canvas[py, px, 3] == 255:
                        canvas[py, px, :3] = gcol

    # Upsample 2x chunky grid cleanly via exact nearest-neighbor block repeat
    if scale == 2:
        canvas = np.repeat(np.repeat(canvas, 2, axis=0), 2, axis=1)

    # Guarantee clean zeroed RGB on transparent pixels and strict 64x64 shape
    transparent = canvas[:, :, 3] == 0
    canvas[transparent] = 0
    assert canvas.shape == (64, 64, 4), f"Expected (64, 64, 4), got {canvas.shape}"
    return Image.fromarray(canvas, mode="RGBA")


# Canonical material-implied interior hues when a user prompt omits an explicit fill color
NATURAL_MATERIAL_FILLS: Dict[str, Tuple[str, ...]] = {
    "wood": ("brown", "amber"),
    "stone": ("slate", "charcoal"),
    "iron": ("charcoal", "slate"),
    "cyberpunk": ("charcoal", "navy"),
    "obsidian": ("charcoal", "navy"),
    "parchment": ("cream",),
}


def build_prompt_variants(spec: UIAssetSpec) -> List[str]:
    """Build varied natural-language stylistic prompts (explicit 2-color + natural material-implied)."""
    _, _, theme = MATERIAL_PALETTES[spec.material]
    alt_themes = SECONDARY_THEMES.get(spec.material, ())
    density_word = "chunky pixel" if spec.pixel_scale == 2 else "crisp"

    shape_prefix = ""
    if spec.subshape not in ("rect", spec.category):
        shape_prefix = f"{spec.subshape} "

    extra_parts: List[str] = []
    if spec.category == "panel" and spec.has_header:
        extra_parts.append("header divider")
    if spec.category == "slot":
        extra_parts.append("recessed")
    if spec.pixel_scale == 2:
        extra_parts.append("chunky pixel")

    extra_tail = (", " + ", ".join(extra_parts)) if extra_parts else ""

    # Phrasing 1: Comma-separated rich tag style
    if spec.fill_color == spec.border_color:
        p1 = (
            f"{spec.material} {theme} {shape_prefix}{spec.category}, "
            f"{spec.fill_color}, {spec.border_weight} {spec.shading} border, "
            f"{spec.corner_style} corners{extra_tail}"
        )
    else:
        p1 = (
            f"{spec.material} {theme} {shape_prefix}{spec.category}, "
            f"{spec.fill_color} fill, {spec.border_color} trim, "
            f"{spec.border_weight} {spec.shading} border, {spec.corner_style} corners{extra_tail}"
        )

    # Phrasing 2: Natural descriptive English phrase
    p2 = (
        f"{spec.shading} {spec.fill_color} {spec.material} {shape_prefix}{spec.category} "
        f"with {spec.border_weight} {spec.border_color} border and {spec.corner_style} corners"
    )
    if spec.pixel_scale == 2:
        p2 = f"chunky {p2}"

    # Phrasing 3: Concise casual user prompt (3-6 words)
    p3 = f"{spec.fill_color} {spec.material} {shape_prefix}{spec.category}, {spec.border_color} {spec.corner_style} border"
    if density_word == "chunky pixel":
        p3 = f"{p3}, chunky"

    variants: List[str] = [p1, p2, p3]

    # Phrasing 4+: Natural material-implied fill prompts (e.g. "wooden fantasy panel, gold trim...")
    implied_fills = NATURAL_MATERIAL_FILLS.get(spec.material, ())
    if spec.fill_color in implied_fills and spec.border_color != spec.fill_color:
        variants.append(
            f"{spec.material} {theme} {shape_prefix}{spec.category}, "
            f"{spec.border_color} trim, {spec.border_weight} {spec.shading} border, "
            f"{spec.corner_style} corners{extra_tail}"
        )
        if spec.material in ("cyberpunk", "obsidian"):
            variants.append(
                f"dark {spec.material} {shape_prefix}{spec.category}, "
                f"{theme} {spec.border_color} border, {spec.shading} {spec.corner_style} corners{extra_tail}"
            )
        else:
            variants.append(
                f"{spec.material} {shape_prefix}{spec.category}, "
                f"{spec.border_color} border, {spec.border_weight} {spec.shading}, "
                f"{spec.corner_style} corners"
            )

    # Natural gold-material frame prompts (supports both "gold royal" and cross-theme "gold fantasy")
    if spec.material == "gold" and spec.border_color == "gold" and spec.fill_color != "gold":
        variants.append(
            f"gold {theme} {shape_prefix}{spec.category}, "
            f"{spec.fill_color} fill, {spec.border_weight} {spec.shading} border, "
            f"{spec.corner_style} corners{extra_tail}"
        )
        for alt_t in alt_themes:
            variants.append(
                f"{spec.corner_style} gold {alt_t} {shape_prefix}{spec.category}, "
                f"{spec.fill_color} fill, {spec.border_weight} {spec.shading} border{extra_tail}"
            )
        variants.append(
            f"gold {shape_prefix}{spec.category}, {spec.fill_color} fill, "
            f"{spec.border_weight} {spec.corner_style} border"
        )
    elif alt_themes and spec.fill_color != spec.border_color:
        variants.append(
            f"{spec.material} {alt_themes[0]} {shape_prefix}{spec.category}, "
            f"{spec.fill_color} fill, {spec.border_color} trim, "
            f"{spec.border_weight} {spec.shading} border, {spec.corner_style} corners"
        )

    return [" ".join(v.split()) for v in variants]


def sample_random_spec(rng: np.random.Generator, index: int = 0) -> UIAssetSpec:
    """Sample a balanced, diverse UIAssetSpec covering all categories, materials, and hues."""
    category = CATEGORIES[index % len(CATEGORIES)]
    material = MATERIALS[(index // len(CATEGORIES)) % len(MATERIALS)]

    fav_fills, fav_borders, _ = MATERIAL_PALETTES[material]
    all_colors = tuple(NAMED_COLORS.keys())

    # 72% material-harmonious color, 28% any arbitrary named hue for broad prompt generalization
    if rng.random() < 0.72:
        fill_color = str(rng.choice(fav_fills))
    else:
        fill_color = str(rng.choice(all_colors))

    if rng.random() < 0.75:
        raw_border = str(rng.choice(fav_borders))
        border_color = (
            "slate"
            if raw_border == "iron"
            else ("amber" if raw_border == "bronze" else raw_border)
        )
    else:
        border_color = str(rng.choice(all_colors))

    corner_style = str(rng.choice(CORNER_STYLES))
    border_weight = str(rng.choice(BORDER_WEIGHTS))
    shading = str(rng.choice(SHADING_STYLES))
    pixel_scale = 2 if rng.random() < 0.20 else 1

    if category == "badge":
        subshape = str(rng.choice(("shield", "octagon", "diamond", "medallion")))
    elif category == "button":
        subshape = str(rng.choice(("rect", "pill", "square")))
        if subshape == "pill":
            corner_style = "rounded"
    else:
        subshape = "rect"

    has_header = bool(category == "panel" and rng.random() < 0.35)
    fill_ratio = float(rng.uniform(0.55, 1.0)) if category == "bar" else 1.0

    return UIAssetSpec(
        category=category,
        material=material,
        fill_color=fill_color,
        border_color=border_color,
        corner_style=corner_style,
        border_weight=border_weight,
        shading=shading,
        pixel_scale=pixel_scale,
        subshape=subshape,
        has_header=has_header,
        fill_ratio=fill_ratio,
    )


def build_bootstrap_dataset(
    out_dir: Union[str, Path],
    num_samples: int = 5000,
    seed: int = 42,
) -> Path:
    """Generate `num_samples` strictly 64x64 RGBA full-canvas UI PNGs + metadata.jsonl."""
    if num_samples <= 0:
        raise ValueError(f"num_samples ({num_samples}) must be >= 1")

    out_path = Path(out_dir)
    images_dir = out_path / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    custom_dir = out_path / "custom"
    custom_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    meta_path = out_path / "metadata.jsonl"

    with meta_path.open("w", encoding="utf-8") as meta_file:
        for idx in range(num_samples):
            spec = sample_random_spec(rng, index=idx)
            img = render_ui_spec(spec, rng)
            rel_file = f"images/ui_{idx:05d}.png"
            img.save(out_path / rel_file, format="PNG", compress_level=1)

            prompts = build_prompt_variants(spec)
            record = {
                "file": rel_file,
                "prompt": prompts[0],
                "prompts": prompts,
                "category": spec.category,
                "material": spec.material,
                "fill_color": spec.fill_color,
                "border_color": spec.border_color,
                "corner_style": spec.corner_style,
                "border_weight": spec.border_weight,
                "shading": spec.shading,
                "pixel_scale": spec.pixel_scale,
            }
            meta_file.write(json.dumps(record) + "\n")

    return meta_path
