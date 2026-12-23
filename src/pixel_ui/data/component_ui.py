"""Procedural multi-state & multi-part 64x64 RGBA pixel-art UI component dataset generator.

Implements every core UI component specified in `ui_description.md`:
  1. Buttons: coherent paired `button_unpressed` + `button_pressed`
  2. Frames: hollow `frame_empty` + masked `frame_fill` + composite `frame_full` (dual-prompt)
  3. Bars: aligned composable `bar_frame` + `bar_fill`
  4. Sliders: aligned composable `slider_track` + `slider_fill` + `slider_handle`
  5. Slots: coherent paired `slot_default` + `slot_selected`
  6. Checkboxes & Toggle Switches: paired `checkbox_off` + `checkbox_on`, `toggle_off` + `toggle_on`
  7. Tabs: coherent paired `tab_inactive` + `tab_active`
  8. Badges & Emblems: shaped `badge_empty` + `badge_fill` + `badge_full` (`shield`, `medallion`, `octagon`, `diamond`)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from pixel_ui.components import BADGE_SHAPES
from pixel_ui.data.synthetic_ui import (
    BORDER_WEIGHTS,
    CORNER_STYLES,
    MATERIAL_PALETTES,
    MATERIALS,
    NAMED_COLORS,
    SECONDARY_THEMES,
    SHADING_STYLES,
    _BAYER4,
    _compute_shape_depth,
    _make_ramp,
    _paint_rgb,
    _shade_hue_shifted,
)

COMPONENT_FAMILIES: Tuple[str, ...] = (
    "button",
    "frame",
    "bar",
    "slider",
    "slot",
    "checkbox",
    "toggle",
    "tab",
    "badge",
)

BAR_FILL_FINISHES: Tuple[str, ...] = ("glossy", "glowing", "segmented", "crystal", "matte")
SLIDER_HANDLE_SHAPES: Tuple[str, ...] = ("square", "medallion", "octagon", "peg")


@dataclass(frozen=True)
class ComponentSpec:
    component: str
    material: str
    fill_material: str
    fill_color: str
    border_color: str
    accent_color: str
    corner_style: str
    border_weight: str
    shading: str
    fill_shading: str
    pixel_scale: int  # 1 = crisp 1x, 2 = chunky 2x
    subshape: str     # badge shape, button subshape, or slider handle shape
    bar_fill_finish: str = "glossy"
    bar_height: int = 34
    slider_height: int = 16
    has_header: bool = False


def _border_color_key(border_color: str) -> str:
    if border_color in ("iron", "steel"):
        return "slate"
    if border_color == "bronze":
        return "amber"
    return border_color


def _border_width(border_weight: str, scale: int, compact: bool = False) -> int:
    if compact:
        if border_weight == "thin":
            return 1 if scale == 2 else 2
        if border_weight == "thick":
            return 2 if scale == 2 else 4
        return 2 if scale == 2 else 5
    if border_weight == "thin":
        return 2 if scale == 2 else 3
    if border_weight == "thick":
        return 3 if scale == 2 else 5
    return 4 if scale == 2 else 7


def _finalize_canvas(canvas: np.ndarray, scale: int) -> Image.Image:
    if scale == 2:
        canvas = np.repeat(np.repeat(canvas, 2, axis=0), 2, axis=1)
    transparent = canvas[:, :, 3] == 0
    canvas[transparent] = 0
    canvas[~transparent, 3] = 255
    assert canvas.shape == (64, 64, 4), f"Expected (64, 64, 4), got {canvas.shape}"
    return Image.fromarray(canvas, mode="RGBA")


def _paint_material_interior(
    canvas: np.ndarray,
    fill_mask: np.ndarray,
    depth: np.ndarray,
    bw: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    material: str,
    fill_ramp: Dict[str, Tuple[int, int, int]],
    border_ramp: Dict[str, Tuple[int, int, int]],
    shading: str,
    scale: int,
    rng: np.random.Generator,
    darken_steps: int = 0,
) -> None:
    """Paint rich material-specific interior fill texture and shading finish inside `fill_mask`."""
    size = canvas.shape[0]
    yy, xx = np.mgrid[0:size, 0:size]
    bayer = _BAYER4[yy % 4, xx % 4]
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    half_w = max(1.0, 0.5 * (x1 - x0))
    half_h = max(1.0, 0.5 * (y1 - y0))
    light_dir = ((cx - xx) / (2.0 * half_w)) * 0.60 + ((cy - yy) / (2.0 * half_h)) * 1.15
    v_norm = np.clip((yy - (y0 + bw)) / max(1.0, float((y1 - bw) - (y0 + bw))), 0.0, 1.0)

    def sc(v: int) -> int:
        return max(1, int(round(v / scale)))

    base_col = fill_ramp["dark"] if darken_steps > 0 else fill_ramp["base"]
    mid_light_col = fill_ramp["base"] if darken_steps > 0 else fill_ramp["mid_light"]
    light_col = fill_ramp["mid_light"] if darken_steps > 0 else fill_ramp["light"]
    dark_col = fill_ramp["shadow"] if darken_steps > 0 else fill_ramp["dark"]
    shadow_col = fill_ramp["outline"] if darken_steps > 0 else fill_ramp["shadow"]
    spec_col = fill_ramp["light"] if darken_steps > 0 else fill_ramp["spec"]

    _paint_rgb(canvas, fill_mask, base_col)
    canvas[fill_mask, 3] = 255

    # Gentle Bayer vertical gradient
    top_band = fill_mask & (v_norm < 0.34) & ((v_norm * 42.0) < (15 - bayer))
    bot_band = fill_mask & (v_norm > 0.66) & (((1.0 - v_norm) * 42.0) < bayer)
    _paint_rgb(canvas, top_band, mid_light_col)
    _paint_rgb(canvas, bot_band, dark_col)

    if material == "wood":
        plank_h = max(4, sc(9))
        plank_idx = (yy - y0) // plank_h
        rel_y = (yy - y0) % plank_h
        seam_dark = (rel_y == 0) & fill_mask
        seam_hi = (rel_y == 1) & fill_mask
        joint_seed = int(rng.integers(5, 19))
        joint_x = ((plank_idx * 17 + joint_seed) % max(8, sc(26))) + x0 + bw + sc(4)
        vert_joint = (xx == joint_x) & fill_mask & (rel_y > 0)
        vert_joint_hi = (xx == (joint_x + 1)) & fill_mask & (rel_y > 0)
        fiber = (rel_y == (plank_h // 2)) & (((xx + plank_idx * 5) % 5) < 3) & fill_mask
        _paint_rgb(canvas, fiber, dark_col)
        _paint_rgb(canvas, seam_dark | vert_joint, shadow_col)
        _paint_rgb(canvas, seam_hi | vert_joint_hi, light_col)

    elif material == "stone":
        brick_h = max(5, sc(11))
        brick_w = max(8, sc(18))
        row_idx = (yy - y0) // brick_h
        rel_y = (yy - y0) % brick_h
        rel_x = (xx - x0 + (row_idx % 2) * (brick_w // 2)) % brick_w
        mortar = ((rel_y == 0) | (rel_x == 0)) & fill_mask
        mortar_hi = ((rel_y == 1) | (rel_x == 1)) & fill_mask & (~mortar)
        speck_d = (((xx * 11 + yy * 17) % 23) == 0) & fill_mask & (~mortar)
        speck_l = (((xx * 13 + yy * 7) % 29) == 0) & fill_mask & (~mortar)
        _paint_rgb(canvas, speck_d, dark_col)
        _paint_rgb(canvas, speck_l, mid_light_col)
        _paint_rgb(canvas, mortar_hi, light_col)
        _paint_rgb(canvas, mortar, shadow_col)

    elif material in ("gold", "iron"):
        diag = (xx + yy) - (x0 + y0)
        period = max(10, sc(22))
        sheen_wide = ((diag % period) < sc(4)) & fill_mask
        sheen_core = (((diag - sc(1)) % period) < max(1, sc(1))) & fill_mask
        _paint_rgb(canvas, sheen_wide, mid_light_col)
        _paint_rgb(canvas, sheen_core, light_col)

    elif material == "crystal":
        diag1 = (xx + yy) - (x0 + y0)
        diag2 = (xx - yy + size)
        facet_l = ((diag1 % max(8, sc(16))) < sc(4)) & fill_mask
        facet_s = (((diag1 - sc(1)) % max(8, sc(16))) < max(1, sc(2))) & fill_mask
        facet_d = ((diag2 % max(10, sc(20))) < sc(3)) & fill_mask & (~facet_s)
        _paint_rgb(canvas, facet_d, dark_col)
        _paint_rgb(canvas, facet_l, light_col)
        _paint_rgb(canvas, facet_s, spec_col)

    elif material == "parchment":
        vignette_inner = fill_mask & (depth <= (bw + sc(2)))
        vignette_fade = fill_mask & (depth == (bw + sc(3))) & (bayer < 5)
        fiber = fill_mask & ((((xx * 5 + yy * 19) % 41) == 0) | (((xx * 17 + yy * 3) % 47) == 0))
        _paint_rgb(canvas, vignette_inner | vignette_fade, dark_col)
        _paint_rgb(canvas, fiber, mid_light_col)

    elif material == "obsidian":
        edge_v1 = fill_mask & (depth <= (bw + sc(3)))
        edge_v2 = fill_mask & (depth > (bw + sc(3))) & (depth <= (bw + sc(6))) & (bayer < 6)
        glint = (((xx - yy) % max(10, sc(20))) == 0) & fill_mask
        _paint_rgb(canvas, edge_v1 | edge_v2, shadow_col)
        _paint_rgb(canvas, glint, mid_light_col)

    elif material == "cyberpunk":
        scan = ((yy % max(2, sc(3))) == 0) & fill_mask
        grid_dots = ((xx % max(4, sc(8))) == 0) & ((yy % max(4, sc(8))) == 0) & fill_mask
        _paint_rgb(canvas, scan, shadow_col)
        _paint_rgb(canvas, grid_dots, mid_light_col)

    elif material == "pastel":
        candy_band = fill_mask & (v_norm < 0.28)
        candy_dither = fill_mask & (v_norm >= 0.28) & (v_norm < 0.36) & (bayer < 7)
        _paint_rgb(canvas, candy_band | candy_dither, light_col)

    # Apply surface shading finish
    inner_lip = fill_mask & (depth == (bw + 1))
    if shading == "glossy":
        top_gloss = fill_mask & (v_norm < 0.40)
        gloss_edge = fill_mask & (v_norm >= 0.40) & (v_norm < 0.46) & (bayer < 6)
        spec_bar = inner_lip & (yy <= y0 + bw + sc(3))
        bot_shade = fill_mask & (depth <= (bw + sc(2))) & (yy >= y1 - bw - sc(3))
        _paint_rgb(canvas, top_gloss | gloss_edge, light_col)
        _paint_rgb(canvas, spec_bar, spec_col)
        _paint_rgb(canvas, bot_shade, dark_col)
    elif shading == "beveled":
        inner_lit = inner_lip & (light_dir > 0.06)
        inner_shd = fill_mask & (depth <= (bw + sc(2))) & (light_dir < -0.06)
        _paint_rgb(canvas, inner_lit, light_col)
        _paint_rgb(canvas, inner_shd, shadow_col)
    elif shading == "glowing":
        glow_ring1 = fill_mask & (depth == (bw + 1))
        glow_ring2 = fill_mask & (depth == (bw + 2))
        glow_ring3 = fill_mask & (depth == (bw + 3)) & (((xx + yy) % 2) == 0)
        _paint_rgb(canvas, glow_ring3 | glow_ring2, light_col)
        _paint_rgb(canvas, glow_ring1, spec_col)
    else:
        subtle_top = inner_lip & (yy <= y0 + bw + 2)
        subtle_bot = inner_lip & (yy >= y1 - bw - 2)
        _paint_rgb(canvas, subtle_top, mid_light_col)
        _paint_rgb(canvas, subtle_bot, dark_col)


def _paint_sculpted_border(
    canvas: np.ndarray,
    depth: np.ndarray,
    bw: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    material: str,
    border_ramp: Dict[str, Tuple[int, int, int]],
    fill_ramp: Dict[str, Tuple[int, int, int]],
    corner_style: str,
    border_weight: str,
    subshape: str,
    scale: int,
    invert_bevel: bool = False,
    paint_corners: bool = True,
    corner_subset: Optional[Tuple[int, ...]] = None,
) -> None:
    """Paint crisp 1px outer silhouette + multi-step beveled/double border + corner ornaments."""
    size = canvas.shape[0]
    yy, xx = np.mgrid[0:size, 0:size]
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    half_w = max(1.0, 0.5 * (x1 - x0))
    half_h = max(1.0, 0.5 * (y1 - y0))
    light_dir = ((cx - xx) / (2.0 * half_w)) * 0.60 + ((cy - yy) / (2.0 * half_h)) * 1.15
    if invert_bevel:
        light_dir = -light_dir

    def sc(v: int) -> int:
        return max(1, int(round(v / scale)))

    outline_mask = depth == 0
    border_mask = (depth >= 1) & (depth <= bw)

    outline_rgb = border_ramp["outline"]
    if material == "cyberpunk":
        outline_rgb = _shade_hue_shifted(border_ramp["dark"], 0.55, cool_b_boost=8.0)

    _paint_rgb(canvas, border_mask, border_ramp["base"])
    canvas[border_mask | outline_mask, 3] = 255

    if border_weight == "double" and bw >= 4:
        mid_groove = depth == ((bw + 1) // 2)
        mid_groove_hi = depth == ((bw + 1) // 2 + 1)
        outer_rail = depth <= ((bw + 1) // 2 - 1)
        inner_rail = depth >= ((bw + 1) // 2 + 1)
        _paint_rgb(canvas, outer_rail & border_mask, border_ramp["mid_light"])
        _paint_rgb(canvas, inner_rail & border_mask, border_ramp["base"])
        _paint_rgb(canvas, mid_groove, border_ramp["outline"])
        _paint_rgb(canvas, mid_groove_hi & (light_dir > -0.1), border_ramp["light"])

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

    if material == "cyberpunk":
        _paint_rgb(canvas, depth == 1, border_ramp["spec"] if not invert_bevel else border_ramp["base"])
        _paint_rgb(canvas, depth == bw, border_ramp["light"] if not invert_bevel else border_ramp["dark"])
    elif material in ("stone", "wood", "iron") and bw >= 4:
        mid_d = depth == (bw // 2 + 1)
        notches = mid_d & (((xx % max(6, sc(12))) == 0) | ((yy % max(6, sc(12))) == 0))
        _paint_rgb(canvas, notches, border_ramp["shadow"])

    _paint_rgb(canvas, outline_mask, outline_rgb)

    if paint_corners and corner_style in ("ornate", "riveted") and subshape not in ("medallion", "diamond", "pill"):
        inset = max(1, bw // 2)
        all_corners = [
            (x0 + inset, y0 + inset, 1, 1),
            (x1 - inset, y0 + inset, -1, 1),
            (x0 + inset, y1 - inset, 1, -1),
            (x1 - inset, y1 - inset, -1, -1),
        ]
        selected = [all_corners[i] for i in corner_subset] if corner_subset is not None else all_corners
        for cx_pt, cy_pt, sx, sy in selected:
            if corner_style == "riveted":
                if scale == 2:
                    if 0 <= cy_pt < size and 0 <= cx_pt < size and canvas[cy_pt, cx_pt, 3] == 255:
                        canvas[cy_pt, cx_pt, :3] = border_ramp["spec"]
                else:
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
                arm = max(3, min(sc(7), max(3, (min(x1 - x0, y1 - y0) // 4))))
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


def _compute_tab_depth(
    size: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    corner_style: str,
    open_bottom: bool,
) -> np.ndarray:
    """Compute inward depth for a Tab (rounded/chamfered TOP corners only; square bottom)."""
    yy, xx = np.mgrid[0:size, 0:size]
    dx = np.minimum(xx - x0, x1 - xx)
    top_d = yy - y0
    bot_d = y1 - yy
    if open_bottom:
        # Bottom edge is open/blended: treat pixels at y1 as interior, while y > y1 is outside
        inside_box = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
        base_d = np.where(inside_box, np.minimum(dx, top_d), -1)
    else:
        base_d = np.minimum.reduce([dx, top_d, bot_d])

    rx = 0.5 * (x1 - x0)
    ry = 0.5 * (y1 - y0)
    if corner_style == "rounded":
        r = max(3, int(round(min(rx, ry) * 0.28)))
        in_top_corner = ((xx < x0 + r) | (xx > x1 - r)) & (yy < y0 + r)
        ix = np.clip(xx, x0 + r, x1 - r)
        iy = y0 + r
        cdist = np.floor(np.sqrt((xx - ix) ** 2 + (yy - iy) ** 2) + 0.25).astype(np.int32)
        round_d = r - cdist
        return np.where(in_top_corner, np.minimum(base_d, round_d), base_d).astype(np.int32)

    if corner_style == "chamfered":
        cut = max(3, int(round(min(rx, ry) * 0.24)))
        c1 = (xx - x0) + (yy - y0) - cut
        c2 = (x1 - xx) + (yy - y0) - cut
        return np.minimum.reduce([base_d, c1, c2]).astype(np.int32)

    return base_d.astype(np.int32)


def _render_button_pair(spec: ComponentSpec, rng: np.random.Generator) -> Dict[str, Image.Image]:
    """Render coherent `button_unpressed` + `button_pressed` sharing exact width, palette, and corners."""
    scale = spec.pixel_scale
    size = 64 // scale
    pastel = spec.material == "pastel"
    fill_ramp = _make_ramp(spec.fill_color, pastel_mode=pastel)
    border_ramp = _make_ramp(_border_color_key(spec.border_color), pastel_mode=pastel)
    bw = _border_width(spec.border_weight, scale)

    def sc(v: int) -> int:
        return max(1, int(round(v / scale)))

    margin = 1
    ledge_h = sc(4)
    shift_down = sc(3)
    x0, x1 = margin, size - 1 - margin
    y0_up = margin
    y1_up = size - 1 - margin - ledge_h

    # Fixed texture seed so wood/stone details match between unpressed & pressed states
    tex_seed = int(rng.integers(0, 1_000_000))

    # 1. Unpressed state
    c_up = np.zeros((size, size, 4), dtype=np.uint8)
    depth_up = _compute_shape_depth(size, x0, y0_up, x1, y1_up, spec.corner_style, spec.subshape)
    fill_mask_up = depth_up >= (bw + 1)
    _paint_material_interior(
        c_up, fill_mask_up, depth_up, bw, x0, y0_up, x1, y1_up,
        spec.material, fill_ramp, border_ramp, spec.shading, scale, np.random.default_rng(tex_seed),
        darken_steps=0,
    )
    _paint_sculpted_border(
        c_up, depth_up, bw, x0, y0_up, x1, y1_up,
        spec.material, border_ramp, fill_ramp, spec.corner_style, spec.border_weight, spec.subshape,
        scale, invert_bevel=False,
    )
    # 3D bottom press-ledge extending cleanly down to y = size - 2
    yy, xx = np.mgrid[0:size, 0:size]
    outline_rgb = (
        _shade_hue_shifted(border_ramp["dark"], 0.55, cool_b_boost=8.0)
        if spec.material == "cyberpunk"
        else border_ramp["outline"]
    )
    for dy_step in range(1, ledge_h + 1):
        shifted_y = np.clip(yy - dy_step, 0, size - 1)
        below = (c_up[:, :, 3] == 0) & (depth_up[shifted_y, xx] >= 0)
        is_bot_outline = below & ((dy_step == ledge_h) | (depth_up[shifted_y, xx] == 0))
        is_upper = below & (~is_bot_outline) & (dy_step == 1)
        ledge_fill = below & (~is_bot_outline) & (~is_upper)
        _paint_rgb(c_up, is_upper, border_ramp["dark"])
        _paint_rgb(c_up, ledge_fill, border_ramp["shadow"])
        _paint_rgb(c_up, is_bot_outline, outline_rgb)
        c_up[below, 3] = 255

    # 2. Pressed state: collapsed ledge, cap shifted down by 2-3px, darkened interior, inverted bevel
    c_dn = np.zeros((size, size, 4), dtype=np.uint8)
    y0_dn = y0_up + shift_down
    y1_dn = min(size - 1 - margin, y1_up + shift_down)
    depth_dn = _compute_shape_depth(size, x0, y0_dn, x1, y1_dn, spec.corner_style, spec.subshape)
    fill_mask_dn = depth_dn >= (bw + 1)
    _paint_material_interior(
        c_dn, fill_mask_dn, depth_dn, bw, x0, y0_dn, x1, y1_dn,
        spec.material, fill_ramp, border_ramp, spec.shading, scale, np.random.default_rng(tex_seed),
        darken_steps=1,
    )
    # Strong inset cast shadow along top/left inner rim so depression feels unmistakably tactile
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0_dn + y1_dn)
    light_dn = ((cx - xx) / max(1.0, float(x1 - x0))) * 0.6 + ((cy - yy) / max(1.0, float(y1_dn - y0_dn))) * 1.15
    inset_shd = fill_mask_dn & (depth_dn <= (bw + sc(3))) & (light_dn > 0.05)
    inset_catch = fill_mask_dn & (depth_dn == (bw + 1)) & (light_dn < -0.15)
    _paint_rgb(c_dn, inset_shd, fill_ramp["shadow"])
    _paint_rgb(c_dn, inset_catch, fill_ramp["mid_light"])
    _paint_sculpted_border(
        c_dn, depth_dn, bw, x0, y0_dn, x1, y1_dn,
        spec.material, border_ramp, fill_ramp, spec.corner_style, spec.border_weight, spec.subshape,
        scale, invert_bevel=True,
    )
    # Optional 1px compressed residual ledge at bottom
    if y1_dn < size - 1 - margin:
        shifted_y = np.clip(yy - 1, 0, size - 1)
        below = (c_dn[:, :, 3] == 0) & (depth_dn[shifted_y, xx] >= 0)
        _paint_rgb(c_dn, below, outline_rgb)
        c_dn[below, 3] = 255

    return {
        "button_unpressed": _finalize_canvas(c_up, scale),
        "button_pressed": _finalize_canvas(c_dn, scale),
    }


def _render_frame_set(spec: ComponentSpec, rng: np.random.Generator) -> Dict[str, Image.Image]:
    """Render hollow `frame_empty` + independent secondary `frame_fill` + composite `frame_full`."""
    scale = spec.pixel_scale
    size = 64 // scale
    border_pastel = spec.material == "pastel"
    fill_pastel = spec.fill_material == "pastel"
    border_ramp = _make_ramp(_border_color_key(spec.border_color), pastel_mode=border_pastel)
    fill_ramp = _make_ramp(spec.fill_color, pastel_mode=fill_pastel)
    bw = _border_width(spec.border_weight, scale)

    margin = 1
    x0, y0, x1, y1 = margin, margin, size - 1 - margin, size - 1 - margin
    depth = _compute_shape_depth(size, x0, y0, x1, y1, spec.corner_style, "rect")

    # 1. Hollow frame (strictly transparent interior alpha == 0 for depth > bw)
    c_empty = np.zeros((size, size, 4), dtype=np.uint8)
    _paint_sculpted_border(
        c_empty, depth, bw, x0, y0, x1, y1,
        spec.material, border_ramp, fill_ramp, spec.corner_style, spec.border_weight, "rect",
        scale, invert_bevel=False,
    )
    # Enforce strict inner rim outline for crisp hollow cutout separation
    inner_outline = depth == bw
    _paint_rgb(c_empty, inner_outline, border_ramp["outline"])
    # Strictly clear any corner ornament pixels that strayed into the interior cavity
    cavity_mask = depth > bw
    c_empty[cavity_mask] = 0

    # 2. Independent interior fill strictly masked to `cavity_mask`
    c_fill = np.zeros((size, size, 4), dtype=np.uint8)
    _paint_material_interior(
        c_fill, cavity_mask, depth, bw, x0, y0, x1, y1,
        spec.fill_material, fill_ramp, border_ramp, spec.fill_shading, scale, rng,
    )
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    light_dir = ((cx - xx) / max(1.0, float(x1 - x0))) * 0.6 + ((cy - yy) / max(1.0, float(y1 - y0))) * 1.15
    cast_shd = cavity_mask & (depth == (bw + 1)) & (light_dir > 0.12)
    if spec.fill_shading != "glowing":
        _paint_rgb(c_fill, cast_shd, fill_ramp["shadow"])

    # 3. Full composite: frame_empty over frame_fill
    c_full = c_fill.copy()
    border_opaque = c_empty[:, :, 3] > 0
    c_full[border_opaque] = c_empty[border_opaque]

    if spec.has_header and (y1 - y0) >= (28 // scale):
        sc12 = max(4, 12 // scale)
        header_y = y0 + bw + sc12
        header_area = cavity_mask & (yy < header_y)
        _paint_rgb(c_full, header_area, fill_ramp["dark"])
        _paint_rgb(c_full, cavity_mask & (yy == header_y), border_ramp["outline"])
        _paint_rgb(c_full, cavity_mask & (yy == header_y + 1), border_ramp["base"])
        _paint_rgb(c_full, cavity_mask & (yy == header_y + 2), fill_ramp["light"])

    return {
        "frame_empty": _finalize_canvas(c_empty, scale),
        "frame_fill": _finalize_canvas(c_fill, scale),
        "frame_full": _finalize_canvas(c_full, scale),
    }


def _render_bar_pair(spec: ComponentSpec, rng: np.random.Generator) -> Dict[str, Image.Image]:
    """Render aligned composable `bar_frame` (casing + empty trough) and `bar_fill` (masked to trough)."""
    scale = spec.pixel_scale
    size = 64 // scale
    border_pastel = spec.material == "pastel"
    fill_pastel = spec.fill_material == "pastel"
    border_ramp = _make_ramp(_border_color_key(spec.border_color), pastel_mode=border_pastel)
    fill_ramp = _make_ramp(spec.fill_color, pastel_mode=fill_pastel)
    bw = _border_width(spec.border_weight, scale, compact=True)

    def sc(v: int) -> int:
        return max(1, int(round(v / scale)))

    margin = 1
    bar_h = max(12 // scale, min(size - 2 * margin, spec.bar_height // scale))
    if (size - bar_h) % 2 == 1:
        bar_h -= 1
    x0, x1 = margin, size - 1 - margin
    y0 = (size - bar_h) // 2
    y1 = y0 + bar_h - 1

    depth = _compute_shape_depth(size, x0, y0, x1, y1, spec.corner_style, "rect")
    trough_mask = depth > bw

    yy, xx = np.mgrid[0:size, 0:size]
    v_norm = np.clip((yy - (y0 + bw + 1)) / max(1.0, float((y1 - bw - 1) - (y0 + bw + 1))), 0.0, 1.0)

    # 1. Bar Frame: casing + dark recessed empty trough
    c_frame = np.zeros((size, size, 4), dtype=np.uint8)
    trough_dark = _shade_hue_shifted(border_ramp["outline"], 0.80, lift=6.0, cool_b_boost=8.0)
    trough_mid = _shade_hue_shifted(border_ramp["shadow"], 0.65, lift=5.0, cool_b_boost=5.0)
    trough_top_shd = _shade_hue_shifted(trough_dark, 0.65)

    _paint_rgb(c_frame, trough_mask, trough_dark)
    c_frame[trough_mask, 3] = 255
    _paint_rgb(c_frame, trough_mask & (v_norm > 0.65), trough_mid)
    _paint_rgb(c_frame, trough_mask & (depth <= (bw + sc(2))) & (yy < 0.5 * (y0 + y1)), trough_top_shd)
    # Subtle empty trough segment ticks
    tick_period = max(4, sc(10))
    ticks = trough_mask & (((xx - (x0 + bw + 1)) % tick_period) == 0) & (xx > x0 + bw + 2) & (xx < x1 - bw - 2)
    _paint_rgb(c_frame, ticks, trough_top_shd)

    _paint_sculpted_border(
        c_frame, depth, bw, x0, y0, x1, y1,
        spec.material, border_ramp, fill_ramp, spec.corner_style, spec.border_weight, "rect",
        scale, invert_bevel=False, paint_corners=(spec.corner_style == "riveted"),
    )

    # 2. Bar Filling: 100% interior trough width, strictly masked to `trough_mask` (zero border overlap!)
    c_fill = np.zeros((size, size, 4), dtype=np.uint8)
    _paint_rgb(c_fill, trough_mask, fill_ramp["base"])
    c_fill[trough_mask, 3] = 255

    finish = spec.bar_fill_finish
    if finish == "glossy":
        _paint_rgb(c_fill, trough_mask & (v_norm < 0.38), fill_ramp["light"])
        _paint_rgb(c_fill, trough_mask & (v_norm >= 0.08) & (v_norm < 0.24), fill_ramp["spec"])
        _paint_rgb(c_fill, trough_mask & (v_norm > 0.72), fill_ramp["dark"])
        _paint_rgb(c_fill, trough_mask & (v_norm > 0.88), fill_ramp["shadow"])
    elif finish == "glowing":
        center_band = trough_mask & (np.abs(v_norm - 0.45) < 0.22)
        core_band = trough_mask & (np.abs(v_norm - 0.45) < 0.10)
        _paint_rgb(c_fill, trough_mask, fill_ramp["dark"])
        _paint_rgb(c_fill, trough_mask & (np.abs(v_norm - 0.45) < 0.34), fill_ramp["base"])
        _paint_rgb(c_fill, center_band, fill_ramp["light"])
        _paint_rgb(c_fill, core_band, fill_ramp["spec"])
    elif finish == "segmented":
        _paint_rgb(c_fill, trough_mask & (v_norm < 0.35), fill_ramp["light"])
        _paint_rgb(c_fill, trough_mask & (v_norm < 0.16), fill_ramp["spec"])
        _paint_rgb(c_fill, trough_mask & (v_norm > 0.74), fill_ramp["dark"])
        seg_step = max(4, sc(9))
        seg_rel = (xx - (x0 + bw + 1)) % seg_step
        seg_gap = trough_mask & (seg_rel == 0) & (xx > x0 + bw + 1)
        seg_hi = trough_mask & (seg_rel == 1) & (v_norm < 0.65)
        _paint_rgb(c_fill, seg_gap, fill_ramp["outline"])
        _paint_rgb(c_fill, seg_hi, fill_ramp["spec"])
    elif finish == "crystal":
        diag = (xx + yy) % max(6, sc(12))
        _paint_rgb(c_fill, trough_mask & (v_norm < 0.40), fill_ramp["mid_light"])
        _paint_rgb(c_fill, trough_mask & (diag < sc(3)), fill_ramp["light"])
        _paint_rgb(c_fill, trough_mask & (diag < max(1, sc(1))), fill_ramp["spec"])
        _paint_rgb(c_fill, trough_mask & (v_norm > 0.75), fill_ramp["dark"])
    else:  # matte
        _paint_rgb(c_fill, trough_mask & (v_norm < 0.25), fill_ramp["mid_light"])
        _paint_rgb(c_fill, trough_mask & (v_norm > 0.75), fill_ramp["dark"])

    # Subtle 1px inner edge polish on the filling so edges look crisp when clipped
    _paint_rgb(c_fill, trough_mask & (depth == (bw + 1)) & (yy > 0.5 * (y0 + y1)), fill_ramp["shadow"])

    return {
        "bar_frame": _finalize_canvas(c_frame, scale),
        "bar_fill": _finalize_canvas(c_fill, scale),
    }


def _render_slider_set(spec: ComponentSpec, rng: np.random.Generator) -> Dict[str, Image.Image]:
    """Render aligned composable `slider_track`, `slider_fill`, and `slider_handle`."""
    scale = spec.pixel_scale
    size = 64 // scale
    pastel = spec.material == "pastel"
    border_ramp = _make_ramp(_border_color_key(spec.border_color), pastel_mode=pastel)
    accent_ramp = _make_ramp(spec.accent_color, pastel_mode=pastel)
    fill_ramp = _make_ramp(spec.fill_color, pastel_mode=pastel)

    def sc(v: int) -> int:
        return max(1, int(round(v / scale)))

    margin = 1
    track_h = max(8 // scale, min(22 // scale, spec.slider_height // scale))
    if (size - track_h) % 2 == 1:
        track_h -= 1
    x0, x1 = margin, size - 1 - margin
    y0 = (size - track_h) // 2
    y1 = y0 + track_h - 1
    rail_bw = 1 if scale == 2 else 2

    track_corner = "rounded" if spec.corner_style in ("rounded", "ornate") else spec.corner_style
    depth_track = _compute_shape_depth(size, x0, y0, x1, y1, track_corner, "rect")
    groove_mask = depth_track > rail_bw

    yy, xx = np.mgrid[0:size, 0:size]
    v_norm = np.clip((yy - (y0 + rail_bw + 1)) / max(1.0, float((y1 - rail_bw - 1) - (y0 + rail_bw + 1))), 0.0, 1.0)

    # 1. Slider Track (recessed horizontal rail)
    c_track = np.zeros((size, size, 4), dtype=np.uint8)
    groove_dark = _shade_hue_shifted(border_ramp["outline"], 0.85, lift=6.0, cool_b_boost=6.0)
    groove_bot = _shade_hue_shifted(border_ramp["shadow"], 0.72, lift=6.0)
    _paint_rgb(c_track, groove_mask, groove_dark)
    c_track[groove_mask, 3] = 255
    _paint_rgb(c_track, groove_mask & (v_norm > 0.65), groove_bot)
    _paint_sculpted_border(
        c_track, depth_track, rail_bw, x0, y0, x1, y1,
        spec.material, border_ramp, accent_ramp, track_corner, "thin", "rect",
        scale, invert_bevel=True, paint_corners=False,
    )

    # 2. Slider Fill (active rail texture strictly aligned inside `groove_mask`)
    c_fill = np.zeros((size, size, 4), dtype=np.uint8)
    _paint_rgb(c_fill, groove_mask, accent_ramp["base"])
    c_fill[groove_mask, 3] = 255
    _paint_rgb(c_fill, groove_mask & (v_norm < 0.35), accent_ramp["light"])
    _paint_rgb(c_fill, groove_mask & (v_norm < 0.18), accent_ramp["spec"])
    _paint_rgb(c_fill, groove_mask & (v_norm > 0.75), accent_ramp["dark"])

    # 3. Slider Handle / Knob (centered draggable emblem proportioned cleanly over the track)
    c_handle = np.zeros((size, size, 4), dtype=np.uint8)
    h_shape = spec.subshape if spec.subshape in SLIDER_HANDLE_SHAPES else "square"
    if h_shape == "peg":
        hw, hh = sc(18), sc(34)
        sub = "rect"
        hc = "rounded" if spec.corner_style == "rounded" else "chamfered"
    elif h_shape == "medallion":
        hw = hh = sc(28)
        sub = "medallion"
        hc = "rounded"
    elif h_shape == "octagon":
        hw = hh = sc(28)
        sub = "octagon"
        hc = "chamfered"
    else:
        hw = hh = sc(26)
        sub = "rect"
        hc = spec.corner_style if spec.corner_style in ("sharp", "rounded", "chamfered") else "chamfered"

    hx0 = (size - hw) // 2
    hx1 = hx0 + hw - 1
    hy0 = (size - hh) // 2
    hy1 = hy0 + hh - 1
    h_bw = 2 if scale == 2 else 3

    depth_h = _compute_shape_depth(size, hx0, hy0, hx1, hy1, hc, sub)
    h_fill = depth_h >= (h_bw + 1)
    _paint_material_interior(
        c_handle, h_fill, depth_h, h_bw, hx0, hy0, hx1, hy1,
        spec.material, fill_ramp, border_ramp, spec.shading, scale, rng,
    )
    # Accent core gem or crisp grip lines on handle face
    cx_i = size // 2
    cy_i = size // 2
    if h_shape == "peg":
        grip = h_fill & (np.abs(yy - cy_i) <= sc(6)) & ((xx == (cx_i - sc(2))) | (xx == (cx_i + sc(2))))
        grip_hi = h_fill & (np.abs(yy - cy_i) <= sc(6)) & (xx == cx_i)
        _paint_rgb(c_handle, grip, border_ramp["shadow"])
        _paint_rgb(c_handle, grip_hi, accent_ramp["spec"])
    else:
        gem_mask = depth_h >= (h_bw + sc(4))
        gem_hi = gem_mask & ((xx - cx_i) + (yy - cy_i) < 0)
        gem_spec = gem_mask & ((xx - cx_i) + (yy - cy_i) < -sc(2))
        _paint_rgb(c_handle, gem_mask, accent_ramp["base"])
        _paint_rgb(c_handle, gem_hi, accent_ramp["light"])
        _paint_rgb(c_handle, gem_spec, accent_ramp["spec"])

    _paint_sculpted_border(
        c_handle, depth_h, h_bw, hx0, hy0, hx1, hy1,
        spec.material, border_ramp, accent_ramp, hc, "thin", sub,
        scale, invert_bevel=False, paint_corners=False,
    )

    return {
        "slider_track": _finalize_canvas(c_track, scale),
        "slider_fill": _finalize_canvas(c_fill, scale),
        "slider_handle": _finalize_canvas(c_handle, scale),
    }


def _render_slot_pair(spec: ComponentSpec, rng: np.random.Generator) -> Dict[str, Image.Image]:
    """Render coherent `slot_default` + energized `slot_selected`."""
    scale = spec.pixel_scale
    size = 64 // scale
    pastel = spec.material == "pastel"
    fill_ramp = _make_ramp(spec.fill_color, pastel_mode=pastel)
    border_ramp = _make_ramp(_border_color_key(spec.border_color), pastel_mode=pastel)
    accent_ramp = _make_ramp(spec.accent_color, pastel_mode=False)
    bw = _border_width(spec.border_weight, scale)

    def sc(v: int) -> int:
        return max(1, int(round(v / scale)))

    margin = 1
    x0, y0, x1, y1 = margin, margin, size - 1 - margin, size - 1 - margin
    depth = _compute_shape_depth(size, x0, y0, x1, y1, spec.corner_style, "rect")
    fill_mask = depth >= (bw + 1)

    yy, xx = np.mgrid[0:size, 0:size]
    bayer = _BAYER4[yy % 4, xx % 4]
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    light_dir = ((cx - xx) / max(1.0, float(x1 - x0))) * 0.6 + ((cy - yy) / max(1.0, float(y1 - y0))) * 1.15

    # 1. Default recessed socket
    c_def = np.zeros((size, size, 4), dtype=np.uint8)
    _paint_material_interior(
        c_def, fill_mask, depth, bw, x0, y0, x1, y1,
        spec.material, fill_ramp, border_ramp, "matte", scale, rng, darken_steps=1,
    )
    if spec.material not in ("wood", "stone", "cyberpunk"):
        _paint_rgb(c_def, fill_mask, fill_ramp["dark"])
        inner_floor = fill_mask & (depth >= (bw + sc(5))) & (bayer < 4)
        _paint_rgb(c_def, inner_floor, fill_ramp["base"])

    sunken_mid = (depth >= (bw + 1)) & (depth <= (bw + sc(4))) & (light_dir >= -0.02)
    sunken_deep = (depth >= (bw + 1)) & (depth <= (bw + sc(2))) & (light_dir >= 0.08)
    sunken_rim = (depth == (bw + 1)) & (light_dir < -0.10)
    _paint_rgb(c_def, sunken_mid, fill_ramp["shadow"])
    _paint_rgb(c_def, sunken_deep, fill_ramp["outline"])
    _paint_rgb(c_def, sunken_rim, fill_ramp["light"])

    # Low-contrast etched center reticle watermark
    c_dist = np.abs(xx - round(cx)) + np.abs(yy - round(cy))
    etch_rad = max(4, sc(9))
    _paint_rgb(c_def, fill_mask & (c_dist == etch_rad), fill_ramp["shadow"])
    _paint_rgb(c_def, fill_mask & (c_dist == (etch_rad - 1)) & (light_dir > 0.0), fill_ramp["mid_light"])

    _paint_sculpted_border(
        c_def, depth, bw, x0, y0, x1, y1,
        spec.material, border_ramp, fill_ramp, spec.corner_style, spec.border_weight, "rect",
        scale, invert_bevel=False,
    )

    # 2. Selected state: exact same socket + energized glowing inner rim, brightened border & corner brackets
    c_sel = c_def.copy()
    # Energized glowing inner rim
    glow1 = fill_mask & (depth == (bw + 1))
    glow2 = fill_mask & (depth == (bw + 2))
    glow3 = fill_mask & (depth == (bw + 3)) & (((xx + yy) % 2) == 0)
    _paint_rgb(c_sel, glow3, accent_ramp["base"])
    _paint_rgb(c_sel, glow2, accent_ramp["light"])
    _paint_rgb(c_sel, glow1, accent_ramp["spec"])

    # Energize outer border highlight rim with accent hue
    outer_lit = (depth == 1)
    _paint_rgb(c_sel, outer_lit, accent_ramp["light"])
    _paint_rgb(c_sel, outer_lit & (light_dir > 0.15), accent_ramp["spec"])

    # Crisp highlighted corner selection brackets inside the border corners
    arm = max(4, sc(10))
    thick = max(1, sc(2))
    in_x0, in_x1 = x0 + bw + 1, x1 - bw - 1
    in_y0, in_y1 = y0 + bw + 1, y1 - bw - 1
    for bx, by, sx, sy in (
        (in_x0, in_y0, 1, 1),
        (in_x1, in_y0, -1, 1),
        (in_x0, in_y1, 1, -1),
        (in_x1, in_y1, -1, -1),
    ):
        for step in range(arm):
            for t in range(thick):
                for px, py in ((bx + sx * step, by + sy * t), (bx + sx * t, by + sy * step)):
                    if 0 <= py < size and 0 <= px < size and fill_mask[py, px]:
                        c_sel[py, px, :3] = accent_ramp["spec"] if t == 0 else accent_ramp["light"]

    return {
        "slot_default": _finalize_canvas(c_def, scale),
        "slot_selected": _finalize_canvas(c_sel, scale),
    }


def _render_checkbox_pair(spec: ComponentSpec, rng: np.random.Generator) -> Dict[str, Image.Image]:
    """Render coherent `checkbox_off` (empty recessed box) + `checkbox_on` (crisp checkmark inside)."""
    scale = spec.pixel_scale
    size = 64 // scale
    pastel = spec.material == "pastel"
    fill_ramp = _make_ramp(spec.fill_color, pastel_mode=pastel)
    border_ramp = _make_ramp(_border_color_key(spec.border_color), pastel_mode=pastel)
    accent_ramp = _make_ramp(spec.accent_color, pastel_mode=False)
    bw = _border_width(spec.border_weight, scale)

    def sc(v: int) -> int:
        return max(1, int(round(v / scale)))

    margin = 1
    x0, y0, x1, y1 = margin, margin, size - 1 - margin, size - 1 - margin
    depth = _compute_shape_depth(size, x0, y0, x1, y1, spec.corner_style, "rect")
    fill_mask = depth >= (bw + 1)

    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    light_dir = ((cx - xx) / max(1.0, float(x1 - x0))) * 0.6 + ((cy - yy) / max(1.0, float(y1 - y0))) * 1.15

    # 1. Unchecked box (recessed empty box)
    c_off = np.zeros((size, size, 4), dtype=np.uint8)
    _paint_material_interior(
        c_off, fill_mask, depth, bw, x0, y0, x1, y1,
        spec.material, fill_ramp, border_ramp, "matte", scale, rng, darken_steps=1,
    )
    _paint_rgb(c_off, fill_mask & (depth <= (bw + sc(3))) & (light_dir > 0.02), fill_ramp["shadow"])
    _paint_rgb(c_off, fill_mask & (depth <= (bw + sc(1))) & (light_dir > 0.08), fill_ramp["outline"])
    _paint_rgb(c_off, fill_mask & (depth == (bw + 1)) & (light_dir < -0.10), fill_ramp["mid_light"])
    _paint_sculpted_border(
        c_off, depth, bw, x0, y0, x1, y1,
        spec.material, border_ramp, fill_ramp, spec.corner_style, spec.border_weight, "rect",
        scale, invert_bevel=False,
    )

    # 2. Checked box: exact same frame + bold crisp pixel-art checkmark inside
    c_on = c_off.copy()
    # Subtle inner accent glow around the box rim
    _paint_rgb(c_on, fill_mask & (depth == (bw + 1)), accent_ramp["dark"])

    # Compute crisp geometric checkmark polyline in local normalized coords
    # Left start -> bottom vertex -> upper-right tip
    in_size = max(8, (x1 - bw) - (x0 + bw))
    p1 = (cx - 0.30 * in_size, cy + 0.02 * in_size)
    p2 = (cx - 0.06 * in_size, cy + 0.28 * in_size)
    p3 = (cx + 0.34 * in_size, cy - 0.24 * in_size)

    def _seg_dist(ax: float, ay: float, bx: float, by: float) -> np.ndarray:
        vx, vy = bx - ax, by - ay
        denom = max(1e-6, vx * vx + vy * vy)
        t = np.clip(((xx - ax) * vx + (yy - ay) * vy) / denom, 0.0, 1.0)
        px = ax + t * vx
        py = ay + t * vy
        return np.sqrt((xx - px) ** 2 + (yy - py) ** 2)

    d_check = np.minimum(_seg_dist(*p1, *p2), _seg_dist(*p2, *p3))
    stroke_r = max(1.3, sc(4) * 0.95)
    check_outline = fill_mask & (d_check <= (stroke_r + max(1.0, sc(1) * 1.1)))
    check_body = fill_mask & (d_check <= stroke_r)
    check_hi = fill_mask & (d_check <= (stroke_r * 0.55)) & (yy < (cy + 0.12 * in_size))

    # Drop shadow shifted down-right by 1-2px
    sh_y = np.clip(yy - max(1, sc(2)), 0, size - 1)
    sh_x = np.clip(xx - max(1, sc(1)), 0, size - 1)
    check_shadow = fill_mask & check_body[sh_y, sh_x] & (~check_outline)

    _paint_rgb(c_on, check_shadow, fill_ramp["outline"])
    _paint_rgb(c_on, check_outline, accent_ramp["outline"])
    _paint_rgb(c_on, check_body, accent_ramp["base"])
    _paint_rgb(c_on, check_body & (d_check <= (stroke_r * 0.75)), accent_ramp["light"])
    _paint_rgb(c_on, check_hi, accent_ramp["spec"])

    return {
        "checkbox_off": _finalize_canvas(c_off, scale),
        "checkbox_on": _finalize_canvas(c_on, scale),
    }


def _render_toggle_pair(spec: ComponentSpec, rng: np.random.Generator) -> Dict[str, Image.Image]:
    """Render coherent `toggle_off` (thumb on left, muted track) + `toggle_on` (thumb on right, active accent fill)."""
    scale = spec.pixel_scale
    size = 64 // scale
    pastel = spec.material == "pastel"
    fill_ramp = _make_ramp(spec.fill_color, pastel_mode=pastel)
    border_ramp = _make_ramp(_border_color_key(spec.border_color), pastel_mode=pastel)
    accent_ramp = _make_ramp(spec.accent_color, pastel_mode=pastel)
    bw = _border_width(spec.border_weight, scale, compact=True)

    def sc(v: int) -> int:
        return max(1, int(round(v / scale)))

    margin = 1
    toggle_h = sc(34)
    if (size - toggle_h) % 2 == 1:
        toggle_h -= 1
    x0, x1 = margin, size - 1 - margin
    y0 = (size - toggle_h) // 2
    y1 = y0 + toggle_h - 1

    # Pill / rounded track silhouette
    subshape = "pill" if spec.corner_style in ("rounded", "ornate", "riveted") else "rect"
    track_corner = "rounded" if subshape == "pill" else spec.corner_style
    depth = _compute_shape_depth(size, x0, y0, x1, y1, track_corner, subshape)
    track_fill = depth >= (bw + 1)

    yy, xx = np.mgrid[0:size, 0:size]
    v_norm = np.clip((yy - (y0 + bw + 1)) / max(1.0, float((y1 - bw - 1) - (y0 + bw + 1))), 0.0, 1.0)

    # Thumb dimensions: sits cleanly inside the track height
    thumb_pad = bw + max(1, sc(2))
    thumb_h = max(6, (y1 - y0 + 1) - 2 * thumb_pad)
    thumb_w = thumb_h
    ty0 = y0 + thumb_pad
    ty1 = ty0 + thumb_h - 1
    tx0_left = x0 + thumb_pad
    tx1_left = tx0_left + thumb_w - 1
    tx1_right = x1 - thumb_pad
    tx0_right = tx1_right - thumb_w + 1
    thumb_sub = "medallion" if subshape == "pill" else "rect"
    thumb_bw = 1 if scale == 2 else 2

    def _paint_thumb(canvas: np.ndarray, tx0: int, tx1: int, lit: bool) -> None:
        t_depth = _compute_shape_depth(size, tx0, ty0, tx1, ty1, track_corner, thumb_sub)
        t_inside = t_depth >= 0
        t_fill = t_depth >= (thumb_bw + 1)
        # Drop shadow under thumb
        sh_y = np.clip(yy - 1, 0, size - 1)
        sh_x = np.clip(xx - 1, 0, size - 1)
        sh_mask = track_fill & t_inside[sh_y, sh_x] & (~t_inside)
        _paint_rgb(canvas, sh_mask, border_ramp["outline"])

        t_ramp = border_ramp if not lit else _make_ramp(
            "white" if spec.material in ("minimal", "cyberpunk", "pastel") else _border_color_key(spec.border_color),
            pastel_mode=pastel,
        )
        _paint_rgb(canvas, t_fill, t_ramp["mid_light"] if lit else t_ramp["base"])
        canvas[t_inside, 3] = 255
        tcx = 0.5 * (tx0 + tx1)
        tcy = 0.5 * (ty0 + ty1)
        t_light = ((tcx - xx) + (tcy - yy)) / max(1.0, float(thumb_w))
        _paint_rgb(canvas, t_fill & (t_light > 0.15), t_ramp["light"])
        _paint_rgb(canvas, t_fill & (t_light > 0.42), t_ramp["spec"])
        _paint_rgb(canvas, t_fill & (t_light < -0.22), t_ramp["dark"])
        _paint_sculpted_border(
            canvas, t_depth, thumb_bw, tx0, ty0, tx1, ty1,
            spec.material, border_ramp, t_ramp, track_corner, "thin", thumb_sub,
            scale, invert_bevel=False, paint_corners=False,
        )

    # 1. Toggle OFF (muted recessed track + thumb on LEFT)
    c_off = np.zeros((size, size, 4), dtype=np.uint8)
    muted_dark = _shade_hue_shifted(fill_ramp["shadow"], 0.72, lift=5.0, cool_b_boost=5.0)
    muted_mid = _shade_hue_shifted(fill_ramp["dark"], 0.80, lift=4.0)
    _paint_rgb(c_off, track_fill, muted_dark)
    c_off[track_fill, 3] = 255
    _paint_rgb(c_off, track_fill & (v_norm > 0.62), muted_mid)
    _paint_rgb(c_off, track_fill & (depth <= (bw + sc(2))) & (yy < 0.5 * (y0 + y1)), fill_ramp["outline"])
    _paint_sculpted_border(
        c_off, depth, bw, x0, y0, x1, y1,
        spec.material, border_ramp, fill_ramp, track_corner, spec.border_weight, subshape,
        scale, invert_bevel=True, paint_corners=False,
    )
    _paint_thumb(c_off, tx0_left, tx1_left, lit=False)

    # 2. Toggle ON (exact same outer frame + vibrant active accent fill + thumb on RIGHT)
    c_on = np.zeros((size, size, 4), dtype=np.uint8)
    _paint_rgb(c_on, track_fill, accent_ramp["base"])
    c_on[track_fill, 3] = 255
    _paint_rgb(c_on, track_fill & (v_norm < 0.36), accent_ramp["light"])
    _paint_rgb(c_on, track_fill & (v_norm >= 0.08) & (v_norm < 0.22), accent_ramp["spec"])
    _paint_rgb(c_on, track_fill & (v_norm > 0.74), accent_ramp["dark"])
    _paint_sculpted_border(
        c_on, depth, bw, x0, y0, x1, y1,
        spec.material, border_ramp, accent_ramp, track_corner, spec.border_weight, subshape,
        scale, invert_bevel=True, paint_corners=False,
    )
    _paint_thumb(c_on, tx0_right, tx1_right, lit=True)

    return {
        "toggle_off": _finalize_canvas(c_off, scale),
        "toggle_on": _finalize_canvas(c_on, scale),
    }


def _render_tab_pair(spec: ComponentSpec, rng: np.random.Generator) -> Dict[str, Image.Image]:
    """Render coherent `tab_inactive` (shorter, darker, closed bottom) + `tab_active` (raised, brighter, open bottom)."""
    scale = spec.pixel_scale
    size = 64 // scale
    pastel = spec.material == "pastel"
    fill_ramp = _make_ramp(spec.fill_color, pastel_mode=pastel)
    border_ramp = _make_ramp(_border_color_key(spec.border_color), pastel_mode=pastel)
    bw = _border_width(spec.border_weight, scale)

    def sc(v: int) -> int:
        return max(1, int(round(v / scale)))

    margin = 1
    x0, x1 = margin, size - 1 - margin
    y1 = size - 1 - margin
    y0_active = margin
    y0_inactive = margin + sc(5)
    tex_seed = int(rng.integers(0, 1_000_000))

    # 1. Tab Inactive: recessed darker tone, shorter at top, CLOSED bottom border
    c_in = np.zeros((size, size, 4), dtype=np.uint8)
    depth_in = _compute_tab_depth(size, x0, y0_inactive, x1, y1, spec.corner_style, open_bottom=False)
    fill_in = depth_in >= (bw + 1)
    _paint_material_interior(
        c_in, fill_in, depth_in, bw, x0, y0_inactive, x1, y1,
        spec.material, fill_ramp, border_ramp, "matte", scale, np.random.default_rng(tex_seed),
        darken_steps=1,
    )
    _paint_sculpted_border(
        c_in, depth_in, bw, x0, y0_inactive, x1, y1,
        spec.material, border_ramp, fill_ramp, spec.corner_style, spec.border_weight, "rect",
        scale, invert_bevel=False, paint_corners=True, corner_subset=(0, 1),
    )

    # 2. Tab Active: raised 4-5px taller at top, brighter fill, OPEN bottom edge merging into Frame
    c_act = np.zeros((size, size, 4), dtype=np.uint8)
    depth_act = _compute_tab_depth(size, x0, y0_active, x1, y1, spec.corner_style, open_bottom=True)
    fill_act = depth_act >= (bw + 1)
    _paint_material_interior(
        c_act, fill_act, depth_act, bw, x0, y0_active, x1, y1,
        spec.material, fill_ramp, border_ramp, spec.shading, scale, np.random.default_rng(tex_seed),
        darken_steps=0,
    )
    _paint_sculpted_border(
        c_act, depth_act, bw, x0, y0_active, x1, y1,
        spec.material, border_ramp, fill_ramp, spec.corner_style, spec.border_weight, "rect",
        scale, invert_bevel=False, paint_corners=True, corner_subset=(0, 1),
    )
    # Bright top edge accent bar on active tab to clearly signal selection
    yy, _ = np.mgrid[0:size, 0:size]
    top_hi = (depth_act == 1) & (yy <= y0_active + bw)
    _paint_rgb(c_act, top_hi, border_ramp["spec"])

    return {
        "tab_inactive": _finalize_canvas(c_in, scale),
        "tab_active": _finalize_canvas(c_act, scale),
    }


def _render_badge_set(spec: ComponentSpec, rng: np.random.Generator) -> Dict[str, Image.Image]:
    """Render shaped `badge_empty` (hollow bezel), masked `badge_fill`, and composite `badge_full`."""
    scale = spec.pixel_scale
    size = 64 // scale
    border_pastel = spec.material == "pastel"
    fill_pastel = spec.fill_material == "pastel"
    border_ramp = _make_ramp(_border_color_key(spec.border_color), pastel_mode=border_pastel)
    fill_ramp = _make_ramp(spec.fill_color, pastel_mode=fill_pastel)
    bw = _border_width(spec.border_weight, scale)

    def sc(v: int) -> int:
        return max(1, int(round(v / scale)))

    shape = spec.subshape if spec.subshape in BADGE_SHAPES else "shield"
    margin = 1
    x0, y0, x1, y1 = margin, margin, size - 1 - margin, size - 1 - margin
    depth = _compute_shape_depth(size, x0, y0, x1, y1, spec.corner_style, shape)
    cavity_mask = depth > bw

    # 1. Empty Bezel Only (strictly transparent center alpha == 0)
    c_empty = np.zeros((size, size, 4), dtype=np.uint8)
    _paint_sculpted_border(
        c_empty, depth, bw, x0, y0, x1, y1,
        spec.material, border_ramp, fill_ramp, spec.corner_style, spec.border_weight, shape,
        scale, invert_bevel=False, paint_corners=False,
    )
    _paint_rgb(c_empty, depth == bw, border_ramp["outline"])
    c_empty[cavity_mask] = 0

    # 2. Interior Fill strictly masked to `cavity_mask` (faceted gem / brushed crest / material fill)
    c_fill = np.zeros((size, size, 4), dtype=np.uint8)
    _paint_material_interior(
        c_fill, cavity_mask, depth, bw, x0, y0, x1, y1,
        spec.fill_material, fill_ramp, border_ramp, spec.fill_shading, scale, rng,
    )
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    light_dir = ((cx - xx) / max(1.0, float(x1 - x0))) * 0.6 + ((cy - yy) / max(1.0, float(y1 - y0))) * 1.15
    inner_cast = cavity_mask & (depth <= (bw + sc(2))) & (light_dir > 0.08)
    _paint_rgb(c_fill, inner_cast, fill_ramp["shadow"])

    # Faceted luminous inner emblem core for jewel/crest look
    core_d = depth >= (bw + max(3, sc(8)))
    core_rim = depth == (bw + max(3, sc(8)))
    _paint_rgb(c_fill, core_rim, border_ramp["dark"])
    _paint_rgb(c_fill, core_d, fill_ramp["mid_light"])
    _paint_rgb(c_fill, core_d & (light_dir > 0.14), fill_ramp["light"])
    _paint_rgb(c_fill, core_d & (light_dir < -0.18), fill_ramp["dark"])
    _paint_rgb(c_fill, core_d & (light_dir > 0.48), fill_ramp["spec"])

    # 3. Full composite: bezel over fill
    c_full = c_fill.copy()
    bezel_opaque = c_empty[:, :, 3] > 0
    c_full[bezel_opaque] = c_empty[bezel_opaque]

    return {
        "badge_empty": _finalize_canvas(c_empty, scale),
        "badge_fill": _finalize_canvas(c_fill, scale),
        "badge_full": _finalize_canvas(c_full, scale),
    }


def render_component_set(spec: ComponentSpec, rng: np.random.Generator) -> Dict[str, Image.Image]:
    """Render all coherent 64x64 RGBA parts/states for `spec`."""
    if spec.component == "button":
        return _render_button_pair(spec, rng)
    if spec.component == "frame":
        return _render_frame_set(spec, rng)
    if spec.component == "bar":
        return _render_bar_pair(spec, rng)
    if spec.component == "slider":
        return _render_slider_set(spec, rng)
    if spec.component == "slot":
        return _render_slot_pair(spec, rng)
    if spec.component == "checkbox":
        return _render_checkbox_pair(spec, rng)
    if spec.component == "toggle":
        return _render_toggle_pair(spec, rng)
    if spec.component == "tab":
        return _render_tab_pair(spec, rng)
    if spec.component == "badge":
        return _render_badge_set(spec, rng)
    raise ValueError(f"Unsupported component family: {spec.component!r}")


def _build_part_prompts(spec: ComponentSpec, part_type: str) -> Tuple[List[str], str, str]:
    """Return `(prompt_variants, primary_prompt, secondary_prompt)` for a component part."""
    _, _, theme = MATERIAL_PALETTES[spec.material]
    _, _, fill_theme = MATERIAL_PALETTES[spec.fill_material]
    alt_themes = SECONDARY_THEMES.get(spec.material, ())
    chunky_tail = ", chunky pixel" if spec.pixel_scale == 2 else ""

    primary = (
        f"{spec.material} {theme}, {spec.border_color} trim, "
        f"{spec.border_weight} {spec.shading} border, {spec.corner_style} corners{chunky_tail}"
    )
    secondary = f"{spec.fill_shading} {spec.fill_color} {spec.fill_material} {fill_theme}"

    if part_type in ("button_unpressed", "button_pressed"):
        state_word = "unpressed" if part_type == "button_unpressed" else "pressed"
        shape_str = f"{spec.subshape} " if spec.subshape not in ("rect", "button") else ""
        p1 = (
            f"{spec.material} {theme} {shape_str}button {state_word}, "
            f"{spec.fill_color} fill, {spec.border_color} trim, "
            f"{spec.border_weight} {spec.shading} border, {spec.corner_style} corners{chunky_tail}"
        )
        p2 = (
            f"{spec.shading} {spec.fill_color} {spec.material} {shape_str}button {state_word} "
            f"with {spec.border_color} {spec.corner_style} border"
        )
        p3 = f"{spec.fill_color} {spec.material} {shape_str}button, {spec.border_color} border, {state_word}"
        return ([p1, p2, p3], primary, "")

    if part_type == "frame_empty":
        p1 = (
            f"{spec.material} {theme} frame empty hollow, {spec.border_color} trim, "
            f"{spec.border_weight} {spec.shading} border, {spec.corner_style} corners{chunky_tail}"
        )
        p2 = f"hollow {spec.material} frame, {spec.border_weight} {spec.border_color} border, {spec.corner_style} corners"
        p3 = f"{spec.border_color} {spec.material} empty frame, {spec.corner_style} corners"
        variants = [p1, p2, p3]
        if alt_themes:
            variants.append(
                f"{spec.material} {alt_themes[0]} frame empty hollow, {spec.border_color} trim, {spec.corner_style} corners"
            )
        return (variants, primary, "")

    if part_type == "frame_fill":
        p1 = f"{spec.fill_material} {fill_theme} frame fill, {spec.fill_color}, {spec.fill_shading}{chunky_tail}"
        p2 = f"{spec.fill_shading} {spec.fill_color} {spec.fill_material} interior fill"
        p3 = f"{spec.fill_color} {spec.fill_material} frame fill"
        return ([p1, p2, p3], primary, secondary)

    if part_type == "frame_full":
        hdr = ", header divider" if spec.has_header else ""
        p1 = (
            f"{spec.material} {theme} frame full, {spec.fill_color} {spec.fill_material} fill, "
            f"{spec.border_color} trim, {spec.border_weight} {spec.shading} border, "
            f"{spec.corner_style} corners{hdr}{chunky_tail}"
        )
        p2 = (
            f"{spec.border_color} {spec.material} frame with {spec.fill_shading} {spec.fill_color} "
            f"{spec.fill_material} fill, {spec.corner_style} corners{hdr}"
        )
        p3 = f"{spec.material} panel, {spec.fill_color} fill, {spec.border_color} {spec.corner_style} border"
        return ([p1, p2, p3], primary, secondary)

    if part_type == "bar_frame":
        p1 = (
            f"{spec.material} {theme} bar frame empty trough, {spec.border_color} trim, "
            f"{spec.border_weight} {spec.shading} border, {spec.corner_style} corners{chunky_tail}"
        )
        p2 = f"empty {spec.material} bar casing trough, {spec.border_color} {spec.corner_style} border"
        p3 = f"{spec.border_color} {spec.material} bar frame, empty trough"
        return ([p1, p2, p3], primary, "")

    if part_type == "bar_fill":
        sec_bar = f"{spec.bar_fill_finish} {spec.fill_color} liquid energy"
        p1 = f"{spec.bar_fill_finish} {spec.fill_color} bar filling{chunky_tail}"
        p2 = f"{spec.fill_color} {spec.bar_fill_finish} liquid bar filling"
        p3 = f"{spec.bar_fill_finish} {spec.fill_color} energy bar filling"
        return ([p1, p2, p3], primary, sec_bar)

    if part_type == "slider_track":
        p1 = (
            f"{spec.material} {theme} slider track, {spec.border_color} trim, "
            f"{spec.shading} border, {spec.corner_style} corners{chunky_tail}"
        )
        p2 = f"{spec.border_color} {spec.material} slider rail track, recessed groove"
        p3 = f"{spec.material} slider track, {spec.border_color} border"
        return ([p1, p2, p3], primary, "")

    if part_type == "slider_fill":
        sec_s = f"glowing {spec.accent_color}"
        p1 = f"glowing {spec.accent_color} slider fill active groove{chunky_tail}"
        p2 = f"{spec.accent_color} glossy slider fill rail"
        p3 = f"{spec.accent_color} slider fill"
        return ([p1, p2, p3], primary, sec_s)

    if part_type == "slider_handle":
        sec_s = f"{spec.accent_color} accent"
        shape_tag = spec.subshape if spec.subshape in SLIDER_HANDLE_SHAPES else "square"
        p1 = (
            f"{spec.material} {theme} {shape_tag} slider handle, {spec.fill_color} fill, "
            f"{spec.border_color} trim, {spec.accent_color} gem{chunky_tail}"
        )
        p2 = f"{spec.material} {shape_tag} slider knob thumb, {spec.border_color} border, {spec.accent_color}"
        p3 = f"{spec.border_color} {spec.material} slider handle, {spec.accent_color}"
        return ([p1, p2, p3], primary, sec_s)

    if part_type in ("slot_default", "slot_selected"):
        if part_type == "slot_default":
            p1 = (
                f"{spec.material} {theme} slot default recessed, {spec.fill_color} fill, "
                f"{spec.border_color} trim, {spec.border_weight} border, {spec.corner_style} corners{chunky_tail}"
            )
            p2 = f"recessed {spec.material} inventory slot default, {spec.border_color} {spec.corner_style} border"
            p3 = f"{spec.material} slot default, {spec.border_color} trim"
            return ([p1, p2, p3], primary, "")
        sec_acc = f"glowing {spec.accent_color}"
        p1 = (
            f"{spec.material} {theme} slot selected glowing, {spec.accent_color} trim, "
            f"{spec.border_color} border, {spec.corner_style} corners{chunky_tail}"
        )
        p2 = f"selected {spec.material} inventory slot with glowing {spec.accent_color} highlight"
        p3 = f"{spec.material} slot selected, {spec.accent_color} glowing"
        return ([p1, p2, p3], primary, sec_acc)

    if part_type in ("checkbox_off", "checkbox_on"):
        if part_type == "checkbox_off":
            p1 = (
                f"{spec.material} {theme} checkbox off unchecked, {spec.fill_color} fill, "
                f"{spec.border_color} trim, {spec.border_weight} border, {spec.corner_style} corners{chunky_tail}"
            )
            p2 = f"unchecked {spec.material} checkbox off, {spec.border_color} {spec.corner_style} border"
            p3 = f"{spec.material} checkbox off, {spec.border_color} border"
            return ([p1, p2, p3], primary, "")
        sec_acc = f"bright {spec.accent_color}"
        p1 = (
            f"{spec.material} {theme} checkbox on checked checkmark, {spec.accent_color} checkmark, "
            f"{spec.border_color} trim, {spec.corner_style} corners{chunky_tail}"
        )
        p2 = f"checked {spec.material} checkbox on with {spec.accent_color} checkmark"
        p3 = f"{spec.material} checkbox on, {spec.accent_color} checkmark"
        return ([p1, p2, p3], primary, sec_acc)

    if part_type in ("toggle_off", "toggle_on"):
        if part_type == "toggle_off":
            p1 = (
                f"{spec.material} {theme} toggle off, {spec.fill_color} fill, "
                f"{spec.border_color} trim, {spec.corner_style} corners{chunky_tail}"
            )
            p2 = f"{spec.material} toggle switch off, {spec.border_color} border"
            p3 = f"{spec.border_color} {spec.material} toggle off"
            return ([p1, p2, p3], primary, "")
        sec_acc = f"glowing {spec.accent_color}"
        p1 = (
            f"{spec.material} {theme} toggle on active, {spec.accent_color} fill, "
            f"{spec.border_color} trim, {spec.corner_style} corners{chunky_tail}"
        )
        p2 = f"{spec.material} toggle switch on with {spec.accent_color} active fill"
        p3 = f"{spec.material} toggle on, {spec.accent_color} fill"
        return ([p1, p2, p3], primary, sec_acc)

    if part_type in ("tab_inactive", "tab_active"):
        state = "inactive" if part_type == "tab_inactive" else "active"
        p1 = (
            f"{spec.material} {theme} tab {state}, {spec.fill_color} fill, "
            f"{spec.border_color} trim, {spec.border_weight} {spec.shading} border, "
            f"{spec.corner_style} corners{chunky_tail}"
        )
        p2 = f"{state} {spec.material} tab, {spec.fill_color} fill, {spec.border_color} {spec.corner_style} border"
        p3 = f"{spec.fill_color} {spec.material} tab {state}, {spec.border_color} trim"
        return ([p1, p2, p3], primary, "")

    if part_type == "badge_empty":
        p1 = (
            f"{spec.material} {theme} {spec.subshape} badge empty bezel hollow, {spec.border_color} trim, "
            f"{spec.border_weight} {spec.shading} border{chunky_tail}"
        )
        p2 = f"hollow {spec.border_color} {spec.material} {spec.subshape} badge bezel empty"
        p3 = f"{spec.material} {spec.subshape} badge empty, {spec.border_color} trim"
        return ([p1, p2, p3], primary, "")

    if part_type == "badge_fill":
        p1 = (
            f"{spec.fill_material} {fill_theme} {spec.subshape} badge fill, "
            f"{spec.fill_color}, {spec.fill_shading}{chunky_tail}"
        )
        p2 = f"{spec.fill_shading} {spec.fill_color} {spec.fill_material} {spec.subshape} badge interior fill"
        p3 = f"{spec.fill_color} {spec.fill_material} {spec.subshape} badge fill"
        return ([p1, p2, p3], primary, secondary)

    # badge_full
    p1 = (
        f"{spec.material} {theme} {spec.subshape} badge full, {spec.fill_color} {spec.fill_material} fill, "
        f"{spec.border_color} trim, {spec.border_weight} {spec.shading} border{chunky_tail}"
    )
    p2 = (
        f"{spec.border_color} {spec.material} {spec.subshape} badge with "
        f"{spec.fill_shading} {spec.fill_color} {spec.fill_material} fill"
    )
    p3 = f"{spec.material} {spec.subshape} badge, {spec.fill_color} fill, {spec.border_color} trim"
    return ([p1, p2, p3], primary, secondary)


def sample_random_component_spec(rng: np.random.Generator, index: int = 0) -> ComponentSpec:
    """Sample a balanced, diverse `ComponentSpec` across all 9 UI component families."""
    component = COMPONENT_FAMILIES[index % len(COMPONENT_FAMILIES)]
    material = MATERIALS[(index // len(COMPONENT_FAMILIES)) % len(MATERIALS)]

    fav_fills, fav_borders, _ = MATERIAL_PALETTES[material]
    all_colors = tuple(NAMED_COLORS.keys())

    # Primary border & base colors
    if rng.random() < 0.76:
        raw_border = str(rng.choice(fav_borders))
        border_color = _border_color_key(raw_border)
    else:
        border_color = str(rng.choice(all_colors))

    # Independent secondary fill material for dual-prompt components (frame, badge)
    if component in ("frame", "badge") and rng.random() < 0.65:
        fill_material = str(rng.choice(MATERIALS))
        sec_fav_fills, _, _ = MATERIAL_PALETTES[fill_material]
        fill_color = str(rng.choice(sec_fav_fills if rng.random() < 0.78 else all_colors))
    else:
        fill_material = material
        if component == "bar":
            bar_hues = ("crimson", "emerald", "cyan", "blue", "gold", "amber", "violet", "magenta", "orange", "mint", "pink")
            fill_color = str(rng.choice(bar_hues if rng.random() < 0.85 else all_colors))
        else:
            fill_color = str(rng.choice(fav_fills if rng.random() < 0.74 else all_colors))

    # Vibrant active/selection accent hue
    accent_hues = ("gold", "cyan", "emerald", "crimson", "magenta", "amber", "mint", "violet", "pink", "white", "blue")
    accent_color = str(rng.choice(accent_hues if rng.random() < 0.85 else all_colors))

    corner_style = str(rng.choice(CORNER_STYLES))
    border_weight = str(rng.choice(BORDER_WEIGHTS))
    shading = str(rng.choice(SHADING_STYLES))
    fill_shading = str(rng.choice(SHADING_STYLES))
    pixel_scale = 2 if rng.random() < 0.18 else 1

    if component == "badge":
        subshape = str(rng.choice(BADGE_SHAPES))
    elif component == "button":
        subshape = str(rng.choice(("rect", "pill", "square")))
        if subshape == "pill":
            corner_style = "rounded"
    elif component == "slider":
        subshape = str(rng.choice(SLIDER_HANDLE_SHAPES))
    else:
        subshape = "rect"

    bar_fill_finish = str(rng.choice(BAR_FILL_FINISHES))
    bar_height = int(rng.choice((28, 32, 36, 40)))
    slider_height = int(rng.choice((16, 18, 20)))
    has_header = bool(component == "frame" and rng.random() < 0.20)

    return ComponentSpec(
        component=component,
        material=material,
        fill_material=fill_material,
        fill_color=fill_color,
        border_color=border_color,
        accent_color=accent_color,
        corner_style=corner_style,
        border_weight=border_weight,
        shading=shading,
        fill_shading=fill_shading,
        pixel_scale=pixel_scale,
        subshape=subshape,
        bar_fill_finish=bar_fill_finish,
        bar_height=bar_height,
        slider_height=slider_height,
        has_header=has_header,
    )


# Reference relationships: derived_part -> anchor_part within the same generated component set
PART_REF_PARENT: Dict[str, Optional[str]] = {
    "button_unpressed": None,
    "button_pressed": "button_unpressed",
    "frame_empty": None,
    "frame_fill": "frame_empty",
    "frame_full": "frame_empty",
    "bar_frame": None,
    "bar_fill": "bar_frame",
    "slider_track": None,
    "slider_fill": "slider_track",
    "slider_handle": "slider_track",
    "slot_default": None,
    "slot_selected": "slot_default",
    "checkbox_off": None,
    "checkbox_on": "checkbox_off",
    "toggle_off": None,
    "toggle_on": "toggle_off",
    "tab_inactive": None,
    "tab_active": "tab_inactive",
    "badge_empty": None,
    "badge_fill": "badge_empty",
    "badge_full": "badge_empty",
}


def build_component_dataset(
    out_dir: Union[str, Path],
    num_samples: int = 6000,
    seed: int = 42,
) -> Path:
    """Generate `num_samples` paired multi-component 64x64 RGBA UI PNGs + metadata.jsonl."""
    if num_samples <= 0:
        raise ValueError(f"num_samples ({num_samples}) must be >= 1")

    out_path = Path(out_dir)
    images_dir = out_path / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    custom_dir = out_path / "custom"
    custom_dir.mkdir(parents=True, exist_ok=True)

    # Clear stale generated images from previous dataset runs in `images/`
    for old_png in images_dir.glob("*.png"):
        if old_png.is_file():
            old_png.unlink()

    rng = np.random.default_rng(seed)
    meta_path = out_path / "metadata.jsonl"

    written = 0
    set_idx = 0
    with meta_path.open("w", encoding="utf-8") as meta_file:
        while written < num_samples:
            spec = sample_random_component_spec(rng, index=set_idx)
            parts = render_component_set(spec, rng)

            # Save all parts in deterministic anchor-first order so `ref_file` always exists
            part_files: Dict[str, str] = {}
            ordered_parts = sorted(
                parts.keys(),
                key=lambda k: (0 if PART_REF_PARENT.get(k) is None else 1, k),
            )
            for part_type in ordered_parts:
                if written >= num_samples:
                    break
                rel_file = f"images/comp_{set_idx:05d}_{part_type}.png"
                parts[part_type].save(out_path / rel_file, format="PNG", compress_level=1)
                part_files[part_type] = rel_file

                parent_key = PART_REF_PARENT.get(part_type)
                ref_file = part_files.get(parent_key) if parent_key is not None else None
                # Also emit 30% of full frames/badges without ref_file so direct single-shot generation works too
                if part_type in ("frame_full", "badge_full") and rng.random() < 0.30:
                    ref_file = None

                prompts, primary_prompt, secondary_prompt = _build_part_prompts(spec, part_type)
                record = {
                    "file": rel_file,
                    "ref_file": ref_file,
                    "pair_id": f"comp_{set_idx:05d}",
                    "component": spec.component,
                    "part_type": part_type,
                    "prompt": prompts[0],
                    "prompts": prompts,
                    "primary_prompt": primary_prompt,
                    "secondary_prompt": secondary_prompt,
                    "category": spec.component,
                    "material": spec.material,
                    "fill_material": spec.fill_material,
                    "fill_color": spec.fill_color,
                    "border_color": spec.border_color,
                    "accent_color": spec.accent_color,
                    "corner_style": spec.corner_style,
                    "border_weight": spec.border_weight,
                    "shading": spec.shading,
                    "pixel_scale": spec.pixel_scale,
                    "subshape": spec.subshape,
                }
                meta_file.write(json.dumps(record) + "\n")
                written += 1

            set_idx += 1

    return meta_path
