"""Procedural 64x64 RGBA pixel-art UI dataset bootstrapper."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

# 20 named pixel-art base RGB hues (tuned for clean pixel-art ramps)
NAMED_COLORS: Dict[str, Tuple[int, int, int]] = {
    "pink": (242, 133, 174),
    "cream": (246, 233, 205),
    "gold": (235, 184, 52),
    "crimson": (196, 48, 68),
    "emerald": (50, 178, 106),
    "cyan": (56, 214, 232),
    "violet": (148, 92, 224),
    "brown": (138, 86, 50),
    "slate": (104, 118, 138),
    "blue": (62, 124, 220),
    "navy": (38, 56, 108),
    "mint": (136, 228, 184),
    "amber": (232, 146, 44),
    "orange": (236, 112, 52),
    "lavender": (188, 158, 236),
    "teal": (44, 156, 162),
    "coral": (240, 118, 108),
    "white": (236, 240, 246),
    "charcoal": (52, 56, 66),
    "magenta": (222, 68, 168),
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

# Natural default color affinities per material (overridden/varied stochastically for diversity)
MATERIAL_PALETTES: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...], str]] = {
    # material -> (typical_fills, typical_borders, theme_tag)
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


@dataclass(frozen=True)
class UIAssetSpec:
    category: str
    material: str
    fill_color: str
    border_color: str
    corner_style: str
    border_weight: str
    shading: str
    pixel_scale: int  # 1 = crisp 1x, 2 = chunky 2x
    subshape: str
    has_header: bool
    fill_ratio: float


def _clamp_rgb(rgb: Tuple[float, float, float]) -> Tuple[int, int, int]:
    return (
        int(max(0, min(255, round(rgb[0])))),
        int(max(0, min(255, round(rgb[1])))),
        int(max(0, min(255, round(rgb[2])))),
    )


def _shade(
    rgb: Tuple[int, int, int],
    factor: float,
    lift: float = 0.0,
    warm_shift: float = 0.0,
) -> Tuple[int, int, int]:
    """Pixel-art hue-shifted shading ramp helper."""
    r = rgb[0] * factor + lift + warm_shift
    g = rgb[1] * factor + lift
    b = rgb[2] * factor + lift - warm_shift * 0.8
    return _clamp_rgb((r, g, b))


def _make_ramp(
    color_name: str,
    pastel_mode: bool = False,
) -> Dict[str, Tuple[int, int, int]]:
    base = NAMED_COLORS.get(color_name, (140, 140, 150))
    if pastel_mode:
        outline = _shade(base, 0.42, lift=10.0, warm_shift=6.0)
        shadow = _shade(base, 0.78, lift=4.0)
        dark = _shade(base, 0.88, lift=2.0)
        light = _shade(base, 1.06, lift=22.0, warm_shift=6.0)
        spec = _shade(base, 1.08, lift=46.0, warm_shift=8.0)
    else:
        outline = _shade(base, 0.24, lift=4.0, warm_shift=-4.0)
        shadow = _shade(base, 0.62, lift=0.0, warm_shift=-6.0)
        dark = _shade(base, 0.80, lift=0.0, warm_shift=-3.0)
        light = _shade(base, 1.15, lift=18.0, warm_shift=6.0)
        spec = _shade(base, 1.25, lift=44.0, warm_shift=10.0)
    return {
        "outline": outline,
        "shadow": shadow,
        "dark": dark,
        "base": base,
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
        rad = int(round(min(rx, ry)))
        dist = np.abs(xx - round(cx)) + np.abs(yy - round(cy))
        return (rad - dist).astype(np.int32)

    if subshape == "medallion":
        rad = min(rx, ry)
        dist = np.floor(np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) + 0.25)
        return np.floor(rad - dist).astype(np.int32)

    if subshape == "octagon":
        dx = np.minimum(xx - x0, x1 - xx)
        dy = np.minimum(yy - y0, y1 - yy)
        cut = max(2, int(round(min(rx, ry) * 0.58)))
        c1 = (xx - x0) + (yy - y0) - cut
        c2 = (x1 - xx) + (yy - y0) - cut
        c3 = (xx - x0) + (y1 - yy) - cut
        c4 = (x1 - xx) + (y1 - yy) - cut
        return np.minimum.reduce([dx, dy, c1, c2, c3, c4]).astype(np.int32)

    if subshape == "shield":
        # Classic RPG crest shield: flat/chamfered top, straight upper sides, tapered pointed bottom
        top_d = yy - y0
        mid_y = y0 + 0.42 * (y1 - y0)
        # Width narrows smoothly toward bottom point (cx, y1)
        t = np.clip((yy - mid_y) / max(1.0, (y1 - mid_y)), 0.0, 1.0)
        half_w = rx * (1.0 - 0.88 * (t ** 1.35))
        side_d = np.floor(half_w - np.abs(xx - cx))
        bot_d = y1 - yy
        cut = max(1, int(round(rx * 0.22)))
        top_c1 = (xx - x0) + (yy - y0) - cut
        top_c2 = (x1 - xx) + (yy - y0) - cut
        return np.minimum.reduce([top_d, bot_d, side_d, top_c1, top_c2]).astype(np.int32)

    # Standard rectangular / pill / rounded / chamfered box
    dx = np.minimum(xx - x0, x1 - xx)
    dy = np.minimum(yy - y0, y1 - yy)
    rect_d = np.minimum(dx, dy)

    if subshape == "pill":
        r = max(2, int(round(min(rx, ry))))
    elif corner_style == "rounded":
        r = max(2, int(round(min(rx, ry) * 0.34)))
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
        cut = max(2, int(round(min(rx, ry) * 0.36)))
        c1 = (xx - x0) + (yy - y0) - cut
        c2 = (x1 - xx) + (yy - y0) - cut
        c3 = (xx - x0) + (y1 - yy) - cut
        c4 = (x1 - xx) + (y1 - yy) - cut
        return np.minimum.reduce([rect_d, c1, c2, c3, c4]).astype(np.int32)

    return rect_d.astype(np.int32)


def render_ui_spec(spec: UIAssetSpec, rng: np.random.Generator) -> Image.Image:
    """Render a strictly 64x64 RGBA crisp pixel-art UI widget matching `spec`."""
    scale = spec.pixel_scale
    size = 64 // scale  # 64 for 1x crisp, 32 for 2x chunky
    canvas = np.zeros((size, size, 4), dtype=np.uint8)

    pastel_mode = spec.material == "pastel"
    fill_ramp = _make_ramp(spec.fill_color, pastel_mode=pastel_mode)
    border_color_key = "slate" if spec.border_color in ("iron", "steel") else (
        "amber" if spec.border_color == "bronze" else spec.border_color
    )
    border_ramp = _make_ramp(border_color_key, pastel_mode=pastel_mode)

    # Geometry bounding box in grid coordinates
    def sc(v: int) -> int:
        return max(1, int(round(v / scale)))

    if spec.category == "panel":
        mx = int(rng.integers(sc(4), sc(8) + 1))
        my = int(rng.integers(sc(4), sc(9) + 1))
        x0, x1 = mx, size - 1 - mx
        y0, y1 = my, size - 1 - my
    elif spec.category == "button":
        if spec.subshape == "square":
            m = int(rng.integers(sc(10), sc(14) + 1))
            x0, x1 = m, size - 1 - m
            y0, y1 = m, size - 1 - m - sc(2)
        else:
            mx = int(rng.integers(sc(5), sc(9) + 1))
            my = int(rng.integers(sc(15), sc(20) + 1))
            x0, x1 = mx, size - 1 - mx
            y0, y1 = my, size - 1 - my - sc(2)
    elif spec.category == "slot":
        m = int(rng.integers(sc(7), sc(11) + 1))
        x0, x1 = m, size - 1 - m
        y0, y1 = m, size - 1 - m
    elif spec.category == "badge":
        m = int(rng.integers(sc(6), sc(10) + 1))
        x0, x1 = m, size - 1 - m
        y0, y1 = m, size - 1 - m
    else:  # bar
        mx = int(rng.integers(sc(3), sc(6) + 1))
        my = int(rng.integers(sc(21), sc(25) + 1))
        x0, x1 = mx, size - 1 - mx
        y0, y1 = my, size - 1 - my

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
        bw = 1 if scale == 2 else 2
    elif spec.border_weight == "thick":
        bw = 2 if scale == 2 else 4
    else:  # double
        bw = 3 if scale == 2 else 5

    yy, xx = np.mgrid[0:size, 0:size]
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    # Directional top-left light metric (>0 on top/left lit faces, <0 on bottom/right shaded faces)
    light_dir = ((cx - xx) / max(1.0, (x1 - x0))) * 0.65 + ((cy - yy) / max(1.0, (y1 - y0))) * 1.15

    inside = depth >= 0
    outline_mask = depth == 0
    border_mask = (depth >= 1) & (depth <= bw)
    inner_groove_mask = depth == (bw + 1)
    fill_mask = depth >= (bw + 1)

    # Base outer outline
    outline_rgb = border_ramp["outline"]
    if spec.material == "cyberpunk":
        outline_rgb = border_ramp["dark"]

    # Paint interior fill first
    for ch in range(3):
        canvas[inside, ch] = fill_ramp["base"][ch]
    canvas[inside, 3] = 255

    # Material-specific interior textures
    if spec.material == "wood":
        plank_period = max(3, sc(7))
        grain = ((yy - y0) % plank_period == 0) & fill_mask
        grain_hi = ((yy - y0) % plank_period == 1) & fill_mask
        knot = (((xx * 7 + yy * 13) % 29) == 0) & fill_mask
        for ch in range(3):
            canvas[grain, ch] = fill_ramp["shadow"][ch]
            canvas[grain_hi, ch] = fill_ramp["light"][ch]
            canvas[knot, ch] = fill_ramp["dark"][ch]
    elif spec.material == "stone":
        speck_dark = (((xx * 11 + yy * 17) % 19) == 0) & fill_mask
        speck_light = (((xx * 13 + yy * 7) % 23) == 0) & fill_mask
        for ch in range(3):
            canvas[speck_dark, ch] = fill_ramp["dark"][ch]
            canvas[speck_light, ch] = fill_ramp["light"][ch]
    elif spec.material == "crystal":
        diag = (xx + yy) - (x0 + y0)
        band1 = ((diag % sc(14)) < sc(3)) & fill_mask
        band2 = (((diag - sc(4)) % sc(14)) < max(1, sc(1))) & fill_mask
        for ch in range(3):
            canvas[band1, ch] = fill_ramp["light"][ch]
            canvas[band2, ch] = fill_ramp["spec"][ch]
    elif spec.material == "parchment":
        edge_wear = (depth == (bw + 2)) & (((xx + yy) % 3) == 0)
        for ch in range(3):
            canvas[edge_wear, ch] = fill_ramp["dark"][ch]
    elif spec.material == "obsidian":
        sheen = ((xx - yy) % sc(16) == 0) & fill_mask
        for ch in range(3):
            canvas[sheen, ch] = fill_ramp["light"][ch]

    # Optional panel header strip / divider
    if spec.category == "panel" and spec.has_header and (y1 - y0) >= sc(24):
        header_y = y0 + bw + sc(9)
        header_area = fill_mask & (yy < header_y)
        divider_line = fill_mask & (yy == header_y)
        divider_hi = fill_mask & (yy == header_y + 1)
        for ch in range(3):
            canvas[header_area, ch] = fill_ramp["dark"][ch]
            canvas[divider_line, ch] = border_ramp["dark"][ch]
            canvas[divider_hi, ch] = fill_ramp["light"][ch]

    # Shading finish on interior
    if spec.category == "slot":
        # Recessed socket lighting: dark cast shadow on top & left inner edges, bounce light on bottom/right
        sunken_shadow = (depth >= (bw + 1)) & (depth <= (bw + sc(3))) & (light_dir >= -0.05)
        sunken_deep = (depth == (bw + 1)) & (light_dir >= 0.05)
        sunken_rim = (depth == (bw + 1)) & (light_dir < -0.1)
        for ch in range(3):
            canvas[fill_mask, ch] = fill_ramp["dark"][ch]
            canvas[sunken_shadow, ch] = fill_ramp["shadow"][ch]
            canvas[sunken_deep, ch] = fill_ramp["outline"][ch]
            canvas[sunken_rim, ch] = fill_ramp["light"][ch]
    elif spec.category == "bar":
        # Dark recessed trough + colored progress/meter fill bar
        trough_rgb = _shade(fill_ramp["outline"], 0.85, lift=8.0)
        for ch in range(3):
            canvas[fill_mask, ch] = trough_rgb[ch]
        inner_x0 = x0 + bw + 1
        inner_x1 = x1 - bw - 1
        fill_end = inner_x0 + max(2, int(round((inner_x1 - inner_x0) * spec.fill_ratio)))
        meter_mask = (depth >= (bw + 1)) & (xx <= fill_end)
        meter_top = meter_mask & (yy <= cy - 0.5)
        meter_spec = (depth == (bw + 1)) & (xx <= fill_end) & (yy <= cy)
        meter_tick = meter_mask & (((xx - inner_x0) % max(3, sc(8))) == 0) & (xx > inner_x0)
        for ch in range(3):
            canvas[meter_mask, ch] = fill_ramp["base"][ch]
            canvas[meter_top, ch] = fill_ramp["light"][ch]
            canvas[meter_spec, ch] = fill_ramp["spec"][ch]
            if spec.material in ("cyberpunk", "iron", "gold"):
                canvas[meter_tick, ch] = fill_ramp["dark"][ch]
    else:
        if spec.shading == "glossy":
            top_gloss = fill_mask & (yy < (y0 + 0.46 * (y1 - y0)))
            spec_line = (depth == (bw + 1)) & (yy <= y0 + bw + sc(3))
            bot_shade = (depth == (bw + 1)) & (yy >= y1 - bw - sc(2))
            for ch in range(3):
                canvas[top_gloss, ch] = fill_ramp["light"][ch]
                canvas[spec_line, ch] = fill_ramp["spec"][ch]
                canvas[bot_shade, ch] = fill_ramp["dark"][ch]
        elif spec.shading == "beveled":
            inner_lit = inner_groove_mask & (light_dir > 0.08)
            inner_shd = inner_groove_mask & (light_dir < -0.08)
            for ch in range(3):
                canvas[inner_lit, ch] = fill_ramp["light"][ch]
                canvas[inner_shd, ch] = fill_ramp["shadow"][ch]
        elif spec.shading == "glowing" or spec.material == "cyberpunk":
            glow_ring1 = depth == (bw + 1)
            glow_ring2 = depth == (bw + 2)
            glow_rgb1 = border_ramp["spec"] if spec.material == "cyberpunk" else fill_ramp["spec"]
            glow_rgb2 = border_ramp["light"] if spec.material == "cyberpunk" else fill_ramp["light"]
            for ch in range(3):
                canvas[glow_ring2, ch] = glow_rgb2[ch]
                canvas[glow_ring1, ch] = glow_rgb1[ch]
        else:  # matte
            subtle_top = (depth == (bw + 1)) & (yy == y0 + bw + 1)
            for ch in range(3):
                canvas[subtle_top, ch] = fill_ramp["light"][ch]

    # Badge center jewel/facet motif
    if spec.category == "badge":
        core_d = depth >= (bw + max(2, sc(6)))
        core_hi = core_d & (light_dir > 0.12)
        core_rim = depth == (bw + max(2, sc(6)))
        for ch in range(3):
            canvas[core_rim, ch] = border_ramp["dark"][ch]
            canvas[core_d, ch] = fill_ramp["light"][ch]
            canvas[core_hi, ch] = fill_ramp["spec"][ch]

    # Paint border ring
    for ch in range(3):
        canvas[border_mask, ch] = border_ramp["base"][ch]

    if spec.border_weight == "double" and bw >= 3:
        mid_groove = depth == ((bw + 1) // 2)
        inner_trim = depth == bw
        outer_trim = depth == 1
        for ch in range(3):
            canvas[outer_trim, ch] = border_ramp["light"][ch]
            canvas[mid_groove, ch] = border_ramp["outline"][ch]
            canvas[inner_trim, ch] = border_ramp["base"][ch]

    if spec.shading in ("beveled", "glossy") or spec.material in ("gold", "iron", "stone", "wood"):
        b_lit = border_mask & (depth == 1) & (light_dir > 0.05)
        b_spec = border_mask & (depth == 1) & (light_dir > 0.42)
        b_shd = border_mask & (depth == bw) & (light_dir < -0.05)
        b_outer_shd = border_mask & (depth == 1) & (light_dir < -0.25)
        for ch in range(3):
            canvas[b_lit, ch] = border_ramp["light"][ch]
            canvas[b_spec, ch] = border_ramp["spec"][ch]
            canvas[b_shd, ch] = border_ramp["dark"][ch]
            canvas[b_outer_shd, ch] = border_ramp["shadow"][ch]

    if spec.material == "cyberpunk":
        neon_edge = depth == 1
        for ch in range(3):
            canvas[neon_edge, ch] = border_ramp["spec"][ch]

    # Paint crisp outer 1px outline
    for ch in range(3):
        canvas[outline_mask, ch] = outline_rgb[ch]

    # Button 3D bottom tactile press-ledge
    if spec.category == "button":
        ledge_h = max(1, sc(3))
        for dy_step in range(1, ledge_h + 1):
            shifted_y = np.clip(yy - dy_step, 0, size - 1)
            below = (canvas[:, :, 3] == 0) & (depth[shifted_y, xx] >= 0)
            is_bottom_outline = (canvas[:, :, 3] == 0) & (
                (dy_step == ledge_h) | (depth[shifted_y, xx] == 0)
            )
            ledge_fill = below & (~is_bottom_outline)
            for ch in range(3):
                canvas[ledge_fill, ch] = border_ramp["shadow"][ch]
                canvas[is_bottom_outline & below, ch] = outline_rgb[ch]
            canvas[below, 3] = 255

    # Corner embellishments: ornate brackets/gems or metallic rivets
    if spec.corner_style in ("ornate", "riveted") and spec.subshape not in ("medallion", "diamond", "pill"):
        inset = max(1, bw // 2 + 1)
        corners = [
            (x0 + inset, y0 + inset, 1, 1),
            (x1 - inset, y0 + inset, -1, 1),
            (x0 + inset, y1 - inset, 1, -1),
            (x1 - inset, y1 - inset, -1, -1),
        ]
        for cx_pt, cy_pt, sx, sy in corners:
            if spec.corner_style == "riveted":
                # 2x2 shaded bolt stud (1x1 in 2x chunky mode -> 2x2 after upscale)
                if scale == 2:
                    if 0 <= cy_pt < size and 0 <= cx_pt < size and canvas[cy_pt, cx_pt, 3] == 255:
                        canvas[cy_pt, cx_pt, :3] = border_ramp["spec"]
                else:
                    pts = [
                        (cx_pt, cy_pt, border_ramp["spec"]),
                        (cx_pt + 1, cy_pt, border_ramp["light"]),
                        (cx_pt, cy_pt + 1, border_ramp["dark"]),
                        (cx_pt + 1, cy_pt + 1, border_ramp["outline"]),
                    ]
                    for px, py, col in pts:
                        if 0 <= py < size and 0 <= px < size and canvas[py, px, 3] == 255:
                            canvas[py, px, :3] = col
            else:
                # Ornate corner filigree L-bracket + accent gem pixel
                arm = max(2, sc(6))
                for step in range(arm):
                    for px, py in ((cx_pt + sx * step, cy_pt), (cx_pt, cy_pt + sy * step)):
                        if 0 <= py < size and 0 <= px < size and canvas[py, px, 3] == 255:
                            canvas[py, px, :3] = border_ramp["spec"] if step == 0 else border_ramp["light"]
                gx, gy = cx_pt + sx, cy_pt + sy
                if 0 <= gy < size and 0 <= gx < size and canvas[gy, gx, 3] == 255:
                    canvas[gy, gx, :3] = fill_ramp["spec"]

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

    # Phrasing 4+: Natural material-implied fill prompts (e.g. "wooden fantasy panel, gold trim..."
    # or "dark cyberpunk slot, neon cyan border...") when fill uses the material's natural hue.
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

    # Natural gold-material frame prompt omitting redundant "gold trim" (e.g. "gold royal shield badge, crimson fill...")
    if spec.material == "gold" and spec.border_color == "gold" and spec.fill_color != "gold":
        variants.append(
            f"gold {theme} {shape_prefix}{spec.category}, "
            f"{spec.fill_color} fill, {spec.border_weight} {spec.shading} border, "
            f"{spec.corner_style} corners{extra_tail}"
        )
        variants.append(
            f"gold {shape_prefix}{spec.category}, {spec.fill_color} fill, "
            f"{spec.border_weight} {spec.corner_style} border"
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
    pixel_scale = 2 if rng.random() < 0.22 else 1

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
    num_samples: int = 4000,
    seed: int = 42,
) -> Path:
    """Generate `num_samples` strictly 64x64 RGBA UI PNGs + metadata.jsonl."""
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
