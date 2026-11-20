"""Module 1 — UI Forge: Procedural Pixel-Art UI Generator, 9-Slice Calculator, and UI Kit Recolorizer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union
import numpy as np
from PIL import Image

from ..core.color_space import hex_to_rgb, lab_to_srgb, srgb_to_lab, tint_color
from ..core.palette import Palette
from ..core.quantizer import quantize_to_palette


WIDGET_KINDS: Tuple[str, ...] = (
    "button_single",
    "button_2state_sheet",
    "panel_9slice",
    "inventory_slot",
    "hp_bar_frame",
)

STYLE_PRESETS: Dict[str, str] = {
    "gelato_drip": "Gelato Drip",
    "waffle_crust": "Waffle Crust",
    "glossy_candy": "Glossy Candy",
    "clean_flat_bevel": "Clean Flat Bevel",
    "metal_plate": "Metal Plate",
}


def _normalize_style(style: str) -> str:
    s = style.strip().lower().replace(" ", "_").replace("-", "_")
    if s in STYLE_PRESETS:
        return s
    for k, label in STYLE_PRESETS.items():
        if label.lower().replace(" ", "_") == s:
            return k
    return "gelato_drip"


def _ensure_rgb(color: Union[str, Sequence[int]]) -> Tuple[int, int, int]:
    if isinstance(color, str):
        return hex_to_rgb(color)
    return (
        int(np.clip(color[0], 0, 255)),
        int(np.clip(color[1], 0, 255)),
        int(np.clip(color[2], 0, 255)),
    )


@dataclass
class UIWidgetSpec:
    """Configuration specification for procedural pixel-art UI generation."""

    kind: Literal[
        "button_single",
        "button_2state_sheet",
        "panel_9slice",
        "inventory_slot",
        "hp_bar_frame",
    ] = "button_2state_sheet"
    width: int = 110
    height: int = 40
    grid_scale: int = 2
    border_px: int = 1
    corner_cut: int = 2
    bevel_depth: int = 2
    style_preset: str = "gelato_drip"
    base_color: Union[str, Tuple[int, int, int]] = (255, 153, 194)
    accent_color: Union[str, Tuple[int, int, int]] = (255, 245, 228)
    border_color: Union[str, Tuple[int, int, int]] = (30, 21, 42)
    snap_to_palette: bool = False

    def __post_init__(self) -> None:
        self.width = max(12, int(self.width))
        self.height = max(10, int(self.height))
        self.grid_scale = int(np.clip(self.grid_scale, 1, 8))
        self.border_px = int(np.clip(self.border_px, 1, 3))
        self.corner_cut = int(np.clip(self.corner_cut, 0, 4))
        self.bevel_depth = int(np.clip(self.bevel_depth, 0, 4))
        self.style_preset = _normalize_style(self.style_preset)
        self.base_color = _ensure_rgb(self.base_color)
        self.accent_color = _ensure_rgb(self.accent_color)
        self.border_color = _ensure_rgb(self.border_color)


def compute_slice9_insets(spec: UIWidgetSpec) -> Tuple[int, int, int, int]:
    """
    Compute optimal 9-slice insets `(left, top, right, bottom)` in output pixels
    for a single frame of `spec`.
    """
    scale = max(1, int(spec.grid_scale))
    lw = max(6, spec.width // scale)
    lh = max(6, spec.height // scale)

    base_margin = spec.border_px + spec.corner_cut + max(1, spec.bevel_depth) + 1
    top_extra = 3 if spec.style_preset == "gelato_drip" and spec.kind != "hp_bar_frame" else 0
    bottom_extra = 2 if spec.kind in {"button_single", "button_2state_sheet"} else 0

    left_l = min(lw // 3, base_margin)
    right_l = min(lw // 3, base_margin)
    top_l = min(lh // 3, base_margin + top_extra)
    bottom_l = min(lh // 3, base_margin + bottom_extra)

    left = max(scale, left_l * scale)
    right = max(scale, right_l * scale)
    top = max(scale, top_l * scale)
    bottom = max(scale, bottom_l * scale)

    # Guarantee valid interior stretch zone
    frame_w = lw * scale
    frame_h = lh * scale
    if left + right >= frame_w:
        left = max(1, frame_w // 4)
        right = max(1, frame_w // 4)
    if top + bottom >= frame_h:
        top = max(1, frame_h // 4)
        bottom = max(1, frame_h // 4)

    return (int(left), int(top), int(right), int(bottom))


def _rounded_rect_distance(h: int, w: int, corner_cut: int) -> np.ndarray:
    """
    Compute Manhattan corner-chamfer distance map for a box of size `(h, w)`.
    Returns integer depth >= 0 for pixels inside the chamfered shape, and -1 outside.
    """
    yy, xx = np.indices((h, w))
    dy = np.minimum(yy, h - 1 - yy)
    dx = np.minimum(xx, w - 1 - xx)

    # Corner chamfer condition: dx + dy >= corner_cut
    if corner_cut > 0:
        corner_depth = dx + dy - corner_cut
        depth = np.minimum(np.minimum(dx, dy), corner_depth)
    else:
        depth = np.minimum(dx, dy)

    return np.where(depth >= 0, depth, -1).astype(np.int32)


def _draw_styled_box(
    lw: int,
    lh: int,
    spec: UIWidgetSpec,
    pressed: bool = False,
    recessed: bool = False,
) -> np.ndarray:
    """
    Draw a single logical box of `(lh, lw)` in RGBA uint8 according to `spec`.
    """
    canvas = np.zeros((lh, lw, 4), dtype=np.uint8)
    depth = _rounded_rect_distance(lh, lw, spec.corner_cut)
    inside = depth >= 0
    if not np.any(inside):
        return canvas

    base_rgb = _ensure_rgb(spec.base_color)
    accent_rgb = _ensure_rgb(spec.accent_color)
    border_rgb = _ensure_rgb(spec.border_color)

    hi_color = tint_color(base_rgb, lightness_delta=18.0, chroma_scale=0.92)
    sh_color = tint_color(base_rgb, lightness_delta=-18.0, chroma_scale=1.05)
    deep_sh_color = tint_color(base_rgb, lightness_delta=-30.0, chroma_scale=1.05)
    body_color = tint_color(base_rgb, lightness_delta=-6.0 if pressed else 0.0)

    if recessed:
        body_color = tint_color(base_rgb, lightness_delta=-24.0, chroma_scale=0.85)
        hi_color, sh_color = sh_color, hi_color
    elif pressed:
        hi_color, sh_color = sh_color, tint_color(base_rgb, lightness_delta=8.0)

    b_px = spec.border_px
    bev_px = spec.bevel_depth

    # Fill body
    canvas[inside, :3] = body_color
    canvas[inside, 3] = 255

    yy, xx = np.indices((lh, lw))

    # Bevel ring: b_px <= depth < b_px + bev_px
    if bev_px > 0:
        bevel_mask = (depth >= b_px) & (depth < b_px + bev_px)
        top_Or_left = (yy < b_px + bev_px) | (xx < b_px + bev_px)
        bot_or_right = (yy >= lh - (b_px + bev_px)) | (xx >= lw - (b_px + bev_px))

        canvas[bevel_mask & top_Or_left, :3] = hi_color
        canvas[bevel_mask & bot_or_right, :3] = sh_color

    # Style-specific surface decoration on interior (depth >= b_px + bev_px)
    interior = depth >= (b_px + bev_px)
    style = spec.style_preset

    if style == "gelato_drip" and np.any(interior):
        # Creamy frosting waves along the top of the interior
        top_y = b_px
        for x in range(b_px, lw - b_px):
            wave = int(1 + ((x * 3 + (x // 2)) % 3))
            drip_h = top_y + bev_px + wave
            col_mask = (depth[:, x] >= b_px) & (np.arange(lh) < drip_h)
            canvas[col_mask, x, :3] = accent_rgb
            # Crisp 1px drop shadow under frosting
            if drip_h < lh and depth[drip_h, x] >= b_px:
                canvas[drip_h, x, :3] = sh_color
            # Specular sugar dot on frosting peaks
            if wave == 3 and top_y + 1 < lh and depth[top_y + 1, x] >= b_px:
                canvas[top_y + 1, x, :3] = (255, 255, 255)

    elif style == "waffle_crust" and np.any(interior):
        # Cross-hatch waffle lattice pattern inside
        grid_mask = interior & (((xx % 4) == 0) | ((yy % 4) == 0))
        pit_mask = interior & (((xx % 4) == 2) & ((yy % 4) == 2))
        ridge_mask = interior & (((xx % 4) == 1) & ((yy % 4) == 1))
        canvas[grid_mask, :3] = tint_color(body_color, lightness_delta=8.0)
        canvas[pit_mask, :3] = sh_color
        canvas[ridge_mask, :3] = accent_rgb

    elif style == "glossy_candy" and np.any(interior):
        # Diagonal glossy reflection band and bright top specular line
        spec_line = interior & (yy == b_px + bev_px)
        diag_band = interior & (((xx + yy) % 11 == 2) | ((xx + yy) % 11 == 3))
        lower_half = interior & (yy > lh // 2)
        canvas[lower_half, :3] = tint_color(body_color, lightness_delta=-7.0)
        canvas[diag_band, :3] = tint_color(accent_rgb, lightness_delta=10.0)
        canvas[spec_line, :3] = (255, 255, 255)

    elif style == "metal_plate" and np.any(interior):
        # Brushed horizontal scanlines and 4 corner rivets
        scan_mask = interior & ((yy % 3) == 0)
        canvas[scan_mask, :3] = tint_color(body_color, lightness_delta=6.0)
        rivet_offset = b_px + max(1, bev_px) + 1
        rivets = [
            (rivet_offset, rivet_offset),
            (rivet_offset, lw - 1 - rivet_offset),
            (lh - 1 - rivet_offset, rivet_offset),
            (lh - 1 - rivet_offset, lw - 1 - rivet_offset),
        ]
        for ry, rx in rivets:
            if 0 <= ry < lh and 0 <= rx < lw and interior[ry, rx]:
                canvas[ry, rx, :3] = deep_sh_color
                if ry > 0 and interior[ry - 1, rx]:
                    canvas[ry - 1, rx, :3] = accent_rgb

    # Outer border (0 <= depth < b_px) always drawn cleanly on top
    border_mask = (depth >= 0) & (depth < b_px)
    canvas[border_mask, :3] = border_rgb
    canvas[border_mask, 3] = 255
    return canvas


def _render_button_frame(
    lw: int,
    lh: int,
    spec: UIWidgetSpec,
    pressed: bool,
) -> np.ndarray:
    """
    Render a single logical button frame (`normal` or `pressed`) inside `(lh, lw)`.
    Reserves `press_shift` rows at the bottom in normal state for the 3D base ledge,
    and shifts the button cap down by `press_shift` rows in pressed state.
    """
    frame = np.zeros((lh, lw, 4), dtype=np.uint8)
    press_shift = 1 if lh < 16 else 2
    cap_h = max(6, lh - press_shift)

    border_rgb = _ensure_rgb(spec.border_color)
    ledge_rgb = tint_color(_ensure_rgb(spec.base_color), lightness_delta=-34.0)

    if not pressed:
        # Draw bottom 3D shadow ledge at y_offset = press_shift
        ledge_depth = _rounded_rect_distance(cap_h, lw, spec.corner_cut)
        ledge_inside = ledge_depth >= 0
        ledge_border = (ledge_depth >= 0) & (ledge_depth < spec.border_px)

        sub = frame[press_shift : press_shift + cap_h, :]
        sub[ledge_inside, :3] = ledge_rgb
        sub[ledge_inside, 3] = 255
        sub[ledge_border, :3] = border_rgb

        # Draw raised button cap at y_offset = 0
        cap = _draw_styled_box(lw, cap_h, spec, pressed=False)
        cap_opaque = cap[..., 3] > 0
        frame[:cap_h, :][cap_opaque] = cap[cap_opaque]
    else:
        # Draw depressed button cap shifted down by press_shift
        cap = _draw_styled_box(lw, cap_h, spec, pressed=True)
        frame[press_shift : press_shift + cap_h, :] = cap

    return frame


def generate_ui_widget(
    spec: UIWidgetSpec,
    palette: Optional[Palette] = None,
) -> Image.Image:
    """
    Procedurally generate a pixel-perfect UI widget according to `spec`:
      - "button_single": single button frame `(width, height)`
      - "button_2state_sheet": 2-frame horizontal spritesheet `(width * 2, height)` [normal | pressed]
      - "panel_9slice": 9-slice ready decorative panel `(width, height)`
      - "inventory_slot": recessed inventory item slot `(width, height)`
      - "hp_bar_frame": resource/HP bar frame with endcaps and recessed track `(width, height)`
    """
    scale = max(1, int(spec.grid_scale))
    lw = max(8, spec.width // scale)
    lh = max(8, spec.height // scale)

    if spec.kind == "button_single":
        logical = _render_button_frame(lw, lh, spec, pressed=False)

    elif spec.kind == "button_2state_sheet":
        normal_frame = _render_button_frame(lw, lh, spec, pressed=False)
        pressed_frame = _render_button_frame(lw, lh, spec, pressed=True)
        logical = np.concatenate([normal_frame, pressed_frame], axis=1)

    elif spec.kind == "panel_9slice":
        logical = _draw_styled_box(lw, lh, spec, pressed=False, recessed=False)
        # Add subtle inner frame ring for 9-slice panels when large enough
        pad = spec.border_px + spec.bevel_depth + 2
        if lw > 2 * pad + 6 and lh > 2 * pad + 6:
            inner_sh = tint_color(_ensure_rgb(spec.base_color), lightness_delta=-14.0)
            inner_hi = tint_color(_ensure_rgb(spec.base_color), lightness_delta=12.0)
            logical[pad, pad : lw - pad, :3] = inner_sh
            logical[lh - 1 - pad, pad : lw - pad, :3] = inner_hi
            logical[pad : lh - pad, pad, :3] = inner_sh
            logical[pad : lh - pad, lw - 1 - pad, :3] = inner_hi

    elif spec.kind == "inventory_slot":
        # Outer raised frame + inner recessed well
        logical = _draw_styled_box(lw, lh, spec, pressed=False, recessed=False)
        well_pad = spec.border_px + max(1, spec.bevel_depth) + 1
        if lw > 2 * well_pad + 4 and lh > 2 * well_pad + 4:
            well_w = lw - 2 * well_pad
            well_h = lh - 2 * well_pad
            well_spec = UIWidgetSpec(
                kind="panel_9slice",
                width=well_w,
                height=well_h,
                grid_scale=1,
                border_px=1,
                corner_cut=max(0, spec.corner_cut - 1),
                bevel_depth=1,
                style_preset="clean_flat_bevel",
                base_color=tint_color(_ensure_rgb(spec.base_color), lightness_delta=-22.0),
                accent_color=spec.accent_color,
                border_color=tint_color(_ensure_rgb(spec.border_color), lightness_delta=12.0),
            )
            well = _draw_styled_box(well_w, well_h, well_spec, pressed=True, recessed=True)
            well_mask = well[..., 3] > 0
            sub = logical[well_pad : well_pad + well_h, well_pad : well_pad + well_w]
            sub[well_mask] = well[well_mask]

    elif spec.kind == "hp_bar_frame":
        logical = _draw_styled_box(lw, lh, spec, pressed=False, recessed=False)
        track_pad_x = spec.border_px + max(1, spec.bevel_depth) + 2
        track_pad_y = spec.border_px + max(1, spec.bevel_depth)
        if lw > 2 * track_pad_x + 4 and lh > 2 * track_pad_y + 2:
            y0, y1 = track_pad_y, lh - track_pad_y
            x0, x1 = track_pad_x, lw - track_pad_x
            track_bg = tint_color(_ensure_rgb(spec.border_color), lightness_delta=8.0)
            track_hi = tint_color(_ensure_rgb(spec.accent_color), lightness_delta=0.0)
            logical[y0:y1, x0:x1, :3] = track_bg
            if y1 - y0 >= 3:
                logical[y0, x0:x1, :3] = _ensure_rgb(spec.border_color)
                logical[y1 - 1, x0:x1, :3] = track_hi

    else:
        raise ValueError(f"Unsupported UIWidgetSpec kind: {spec.kind!r}")

    # Scale up from logical pixel grid by `grid_scale` via exact Kronecker repetition
    if scale > 1:
        scaled = np.repeat(np.repeat(logical, scale, axis=0), scale, axis=1)
    else:
        scaled = logical

    # Ensure exact requested width/height (or 2*width for 2-state sheet)
    out_w = spec.width * 2 if spec.kind == "button_2state_sheet" else spec.width
    out_h = spec.height
    img = Image.fromarray(scaled, mode="RGBA")
    if img.size != (out_w, out_h):
        resample_nearest = getattr(Image, "Resampling", Image).NEAREST
        img = img.resize((out_w, out_h), resample=resample_nearest)

    if spec.snap_to_palette and palette is not None:
        img = quantize_to_palette(img, palette, dither_mode="nearest")

    return img


def render_9slice_preview(
    img: Image.Image,
    slice9: Tuple[int, int, int, int],
    target_w: int,
    target_h: int,
    frame_count: int = 1,
) -> Image.Image:
    """
    Render a 9-slice stretched preview of `img` (using frame 0 if `frame_count > 1`)
    at `(target_w, target_h)` with nearest-neighbor scaling.
    """
    rgba = img.convert("RGBA")
    total_w, total_h = rgba.size
    fw = max(1, total_w // max(1, frame_count))
    fh = max(1, total_h)
    frame = rgba.crop((0, 0, fw, fh))
    resample_nearest = getattr(Image, "Resampling", Image).NEAREST

    if fw < 3 or fh < 3:
        return frame.resize((max(1, int(target_w)), max(1, int(target_h))), resample=resample_nearest)

    left, top, right, bottom = slice9
    max_x_in = max(1, (fw - 1) // 2)
    max_y_in = max(1, (fh - 1) // 2)
    left = int(np.clip(left, 1, max_x_in))
    right = int(np.clip(right, 1, max_x_in))
    top = int(np.clip(top, 1, max_y_in))
    bottom = int(np.clip(bottom, 1, max_y_in))

    target_w = max(left + right + 2, int(target_w))
    target_h = max(top + bottom + 2, int(target_h))

    out = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))

    src_cx = fw - left - right
    src_cy = fh - top - bottom
    dst_cx = target_w - left - right
    dst_cy = target_h - top - bottom

    # 4 Corners
    out.paste(frame.crop((0, 0, left, top)), (0, 0))
    out.paste(frame.crop((fw - right, 0, fw, top)), (target_w - right, 0))
    out.paste(frame.crop((0, fh - bottom, left, fh)), (0, target_h - bottom))
    out.paste(frame.crop((fw - right, fh - bottom, fw, fh)), (target_w - right, target_h - bottom))

    # Top and bottom edges
    if src_cx > 0 and dst_cx > 0:
        top_edge = frame.crop((left, 0, fw - right, top)).resize((dst_cx, top), resample=resample_nearest)
        bot_edge = frame.crop((left, fh - bottom, fw - right, fh)).resize((dst_cx, bottom), resample=resample_nearest)
        out.paste(top_edge, (left, 0))
        out.paste(bot_edge, (left, target_h - bottom))

    # Left and right edges
    if src_cy > 0 and dst_cy > 0:
        left_edge = frame.crop((0, top, left, fh - bottom)).resize((left, dst_cy), resample=resample_nearest)
        right_edge = frame.crop((fw - right, top, fw, fh - bottom)).resize((right, dst_cy), resample=resample_nearest)
        out.paste(left_edge, (0, top))
        out.paste(right_edge, (target_w - right, top))

    # Center patch
    if src_cx > 0 and src_cy > 0 and dst_cx > 0 and dst_cy > 0:
        center = frame.crop((left, top, fw - right, fh - bottom)).resize(
            (dst_cx, dst_cy), resample=resample_nearest
        )
        out.paste(center, (left, top))

    return out


def recolor_ui_kit(
    img: Image.Image,
    primary_color: Union[str, Sequence[int]],
    accent_color: Union[str, Sequence[int]],
    border_color: Union[str, Sequence[int]],
    palette: Optional[Palette] = None,
    alpha_cutoff: int = 128,
) -> Image.Image:
    """
    Recolorize an existing UI spritesheet or widget PNG by analyzing the perceptual
    CIELAB lightness ramp of opaque pixels and mapping:
      - Dark outline zone -> `border_color`
      - Midtone body ramp -> `primary_color` (preserving relative shading contrast)
      - Highlight / top bevel zone -> `accent_color`
    Optionally quantizes the result onto `palette`.
    """
    p_rgb = _ensure_rgb(primary_color)
    a_rgb = _ensure_rgb(accent_color)
    b_rgb = _ensure_rgb(border_color)

    rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8).copy()
    opaque = rgba[..., 3] >= alpha_cutoff
    rgba[~opaque] = 0
    rgba[opaque, 3] = 255

    if not np.any(opaque):
        return Image.fromarray(rgba, mode="RGBA")

    pix_rgb = rgba[opaque, :3]
    pix_lab = srgb_to_lab(pix_rgb)
    L = pix_lab[:, 0]

    l_min = float(np.percentile(L, 2))
    l_max = float(np.percentile(L, 98))
    span = max(1.0, l_max - l_min)
    t = np.clip((L - l_min) / span, 0.0, 1.0)

    target_labs = srgb_to_lab(np.array([b_rgb, p_rgb, a_rgb], dtype=np.uint8))
    b_lab, p_lab, a_lab = target_labs[0], target_labs[1], target_labs[2]

    out_lab = np.zeros_like(pix_lab)

    # Piecewise perceptual ramp:
    # t in [0.0, 0.22]: outline / deep shadow around border_color
    # t in (0.22, 0.78]: shaded primary body around primary_color
    # t in (0.78, 1.0]: specular / highlight toward accent_color
    dark_mask = t <= 0.22
    mid_mask = (t > 0.22) & (t <= 0.78)
    hi_mask = t > 0.78

    if np.any(dark_mask):
        u = (t[dark_mask] / 0.22)[:, None]
        sh_target = p_lab.copy()
        sh_target[0] = max(b_lab[0] + 5.0, p_lab[0] - 22.0)
        out_lab[dark_mask] = b_lab * (1.0 - u * 0.5) + sh_target * (u * 0.5)

    if np.any(mid_mask):
        u = ((t[mid_mask] - 0.22) / 0.56)[:, None]  # [0..1] across body
        out_lab[mid_mask, 0] = np.clip(p_lab[0] + (u[:, 0] - 0.5) * 32.0, 5.0, 96.0)
        out_lab[mid_mask, 1] = p_lab[1]
        out_lab[mid_mask, 2] = p_lab[2]

    if np.any(hi_mask):
        u = ((t[hi_mask] - 0.78) / 0.22)[:, None]
        p_bright = p_lab.copy()
        p_bright[0] = min(95.0, p_lab[0] + 16.0)
        out_lab[hi_mask] = p_bright * (1.0 - u) + a_lab * u

    rgba[opaque, :3] = lab_to_srgb(out_lab)
    result = Image.fromarray(rgba, mode="RGBA")

    if palette is not None:
        result = quantize_to_palette(result, palette, dither_mode="nearest", alpha_cutoff=alpha_cutoff)

    return result
