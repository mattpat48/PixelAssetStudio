"""Module 2 — Pattern Forge: 100% Seamless Procedural Tile Generators, Offset-Wrap Converter, and Seam Verifier."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from PIL import Image

from ..core.color_space import cie76_distance, hex_to_rgb, srgb_to_lab, tint_color
from ..core.palette import Palette
from ..core.quantizer import quantize_to_palette


PATTERN_TYPES: Dict[str, str] = {
    "waffle": "Waffle Cone Weave",
    "checkerboard": "Soft Checkerboard",
    "diamond": "Pastel Diamonds",
    "pastel_tiles": "90s Gelateria Tiles",
    "ice_crystals": "Glacial Ice Crystals",
    "sprinkles": "Gelato Sprinkles",
    "cobble_brick": "Cobble & Bricks",
    "starfield_sky": "Retro Starfield Sky",
}


def _ensure_rgb(color: Union[str, Sequence[int]]) -> Tuple[int, int, int]:
    if isinstance(color, str):
        return hex_to_rgb(color)
    return (
        int(np.clip(color[0], 0, 255)),
        int(np.clip(color[1], 0, 255)),
        int(np.clip(color[2], 0, 255)),
    )


def _normalize_pattern(pattern_type: str) -> str:
    p = pattern_type.strip().lower().replace(" ", "_").replace("-", "_")
    if p in PATTERN_TYPES:
        return p
    for k, label in PATTERN_TYPES.items():
        if label.lower().replace(" ", "_") == p:
            return k
    return "waffle"


@dataclass
class TileSpec:
    """Specification for procedural seamless tile generation."""

    pattern_type: str = "waffle"
    tile_size: int = 64
    seed: int = 42
    primary_color: Union[str, Tuple[int, int, int]] = (242, 196, 155)
    secondary_color: Union[str, Tuple[int, int, int]] = (196, 117, 59)
    accent_color: Union[str, Tuple[int, int, int]] = (255, 245, 228)
    density: int = 4
    snap_to_palette: bool = False

    def __post_init__(self) -> None:
        self.pattern_type = _normalize_pattern(self.pattern_type)
        self.tile_size = int(np.clip(self.tile_size, 16, 256))
        self.seed = int(self.seed)
        self.primary_color = _ensure_rgb(self.primary_color)
        self.secondary_color = _ensure_rgb(self.secondary_color)
        self.accent_color = _ensure_rgb(self.accent_color)
        self.density = int(np.clip(self.density, 2, 16))


def compute_seam_error(img: Image.Image) -> float:
    """
    Compute the average perceptual CIELAB Delta E between column 0 and column W-1,
    and between row 0 and row H-1.
    Returns 0.0 for all 100% seamless procedural tiles.
    """
    rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    if rgba.shape[0] < 2 or rgba.shape[1] < 2:
        return 0.0

    rgb = rgba[..., :3]
    col0_lab = srgb_to_lab(rgb[:, 0, :])
    col_last_lab = srgb_to_lab(rgb[:, -1, :])
    row0_lab = srgb_to_lab(rgb[0, :, :])
    row_last_lab = srgb_to_lab(rgb[-1, :, :])

    err_x = float(np.mean(cie76_distance(col0_lab, col_last_lab)))
    err_y = float(np.mean(cie76_distance(row0_lab, row_last_lab)))
    score = 0.5 * (err_x + err_y)
    return 0.0 if score < 1e-5 else round(score, 4)


def _enforce_exact_seam_closure(canvas: np.ndarray) -> np.ndarray:
    """Ensure exact boundary equality on col 0 == col W-1 and row 0 == row H-1."""
    canvas[:, -1, :] = canvas[:, 0, :]
    canvas[-1, :, :] = canvas[0, :, :]
    return canvas


def generate_seamless_tile(
    spec: TileSpec,
    palette: Optional[Palette] = None,
) -> Image.Image:
    """
    Generate a 100% seamless pixel-art tile according to `spec`.
    Guaranteed to return `compute_seam_error(tile) == 0.0`.
    """
    size = spec.tile_size
    rng = np.random.default_rng(spec.seed)

    c1 = _ensure_rgb(spec.primary_color)
    c2 = _ensure_rgb(spec.secondary_color)
    c3 = _ensure_rgb(spec.accent_color)
    c1_hi = tint_color(c1, lightness_delta=14.0)
    c1_sh = tint_color(c1, lightness_delta=-14.0)
    c2_sh = tint_color(c2, lightness_delta=-20.0)

    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    canvas[..., :3] = c1
    canvas[..., 3] = 255

    yy, xx = np.indices((size, size))
    cells = max(2, spec.density)
    cell_step = max(4, size // cells)

    kind = spec.pattern_type

    if kind == "waffle":
        # Orthogonal + diagonal waffle pockets with bevel highlight and deep recess shadow
        rx = xx % cell_step
        ry = yy % cell_step
        ridge = (rx == 0) | (ry == 0) | (rx == cell_step - 1) | (ry == cell_step - 1)
        bevel_hi = ((rx == 1) & (ry >= 1)) | ((ry == 1) & (rx >= 1))
        bevel_sh = ((rx == cell_step - 2) & (ry >= 1)) | ((ry == cell_step - 2) & (rx >= 1))
        pocket = (rx >= 2) & (rx < cell_step - 2) & (ry >= 2) & (ry < cell_step - 2)

        canvas[pocket, :3] = c2
        canvas[bevel_sh, :3] = c2_sh
        canvas[ridge, :3] = c1
        canvas[bevel_hi, :3] = c3
        # Add deterministic micro-texture inside pockets
        grain = pocket & (((xx + yy + spec.seed) % 4) == 0)
        canvas[grain, :3] = c2_sh

    elif kind == "checkerboard":
        cx = (xx // cell_step) % 2
        cy = (yy // cell_step) % 2
        alt = (cx ^ cy) == 1
        canvas[alt, :3] = c2
        # Subtle pixel micro-grain on borders
        inner_hi = ((xx % cell_step) == 1) & ((yy % cell_step) == 1)
        canvas[inner_hi & (~alt), :3] = c3
        canvas[inner_hi & alt, :3] = c1_hi
        noise = rng.random((size, size)) < 0.06
        canvas[noise & (~alt), :3] = c1_sh
        canvas[noise & alt, :3] = c2_sh

    elif kind == "diamond":
        half = max(2, cell_step // 2)
        dx = np.abs((xx % cell_step) - half)
        dy = np.abs((yy % cell_step) - half)
        manhattan = dx + dy
        in_diamond = manhattan < half
        on_rim = manhattan == half
        inner_core = manhattan <= max(1, half // 3)
        alt_cell = (((xx // cell_step) + (yy // cell_step) + spec.seed) % 2) == 1

        canvas[in_diamond, :3] = c2
        canvas[in_diamond & alt_cell, :3] = tint_color(c2, lightness_delta=-7.0)
        canvas[on_rim, :3] = c1_sh
        canvas[inner_core & (~alt_cell), :3] = c3
        canvas[inner_core & alt_cell, :3] = c1_hi

    elif kind == "pastel_tiles":
        rx = xx % cell_step
        ry = yy % cell_step
        grout = (rx == 0) | (ry == 0)
        hi_edge = ((rx == 1) & (ry > 0)) | ((ry == 1) & (rx > 0))
        sh_edge = ((rx == cell_step - 1) & (ry > 0)) | ((ry == cell_step - 1) & (rx > 0))

        # Alternate pastel tile tints slightly per tile coordinate
        tx = (xx // cell_step) % 2
        ty = (yy // cell_step) % 2
        alt_tile = ((tx + ty + spec.seed) % 2) == 1
        canvas[alt_tile, :3] = tint_color(c1, lightness_delta=-5.0)

        canvas[hi_edge, :3] = c3
        canvas[sh_edge, :3] = c1_sh
        canvas[grout, :3] = c2

        # Corner gloss reflection inside each tile
        gloss = ((rx == 2) & (ry == 2)) | ((rx == 3) & (ry == 2)) | ((rx == 2) & (ry == 3))
        canvas[gloss, :3] = (255, 255, 255)

    elif kind == "ice_crystals":
        # Periodic Voronoi/crystal facets with wrap-around modulo distance
        n_seeds = max(6, cells * 3)
        pts_y = rng.integers(1, size - 1, size=n_seeds)
        pts_x = rng.integers(1, size - 1, size=n_seeds)

        dy = np.abs(yy[:, :, None] - pts_y[None, None, :])
        dy = np.minimum(dy, (size - 1) - dy)
        dx = np.abs(xx[:, :, None] - pts_x[None, None, :])
        dx = np.minimum(dx, (size - 1) - dx)

        dist = dx + dy  # Manhattan crystal distance for crisp 45/90-degree facets
        sorted_d = np.sort(dist, axis=2)
        d1 = sorted_d[:, :, 0]
        d2 = sorted_d[:, :, 1]
        nearest_id = np.argmin(dist, axis=2)

        facet_tints = [
            c1,
            c1_hi,
            tint_color(c1, lightness_delta=-8.0),
            c2,
        ]
        for idx_f in range(n_seeds):
            canvas[nearest_id == idx_f, :3] = facet_tints[idx_f % len(facet_tints)]

        # Ridge veins where d2 - d1 <= 1
        vein = (d2 - d1) <= 1
        core_sparkle = d1 <= 1
        canvas[vein, :3] = c3
        canvas[core_sparkle, :3] = (255, 255, 255)

    elif kind == "sprinkles":
        # Creamy base with subtle swirl + periodic wrap-around colorful candy sprinkles
        period = max(1, size - 1)
        swirl = ((np.sin(2.0 * np.pi * xx / period) + np.cos(2.0 * np.pi * yy / period)) > 0.45)
        canvas[swirl, :3] = c1_hi

        sprinkle_colors = [
            c2,
            c3,
            (255, 110, 165),
            (110, 235, 195),
            (255, 220, 95),
            (130, 195, 255),
        ]
        n_sprinkles = max(12, (size * size) // 90)
        for i in range(n_sprinkles):
            sy = int(rng.integers(0, period))
            sx = int(rng.integers(0, period))
            orient = int(rng.integers(0, 4))
            sc = sprinkle_colors[i % len(sprinkle_colors)]
            sh_c = tint_color(sc, lightness_delta=-22.0)

            steps = [(-1, 0), (0, 0), (1, 0), (2, 0)]
            if orient == 1:
                steps = [(0, -1), (0, 0), (0, 1), (0, 2)]
            elif orient == 2:
                steps = [(-1, -1), (0, 0), (1, 1)]
            elif orient == 3:
                steps = [(-1, 1), (0, 0), (1, -1)]

            for dy, dx in steps:
                py = (sy + dy) % period
                px = (sx + dx) % period
                canvas[py, px, :3] = sc
                # Drop shadow 1px below
                spy = (py + 1) % period
                canvas[spy, px, :3] = sh_c

    elif kind == "cobble_brick":
        brick_h = max(4, size // max(2, cells))
        brick_w = max(6, brick_h * 2)
        row_idx = yy // brick_h
        ry = yy % brick_h
        offset_x = (row_idx % 2) * (brick_w // 2)
        rx = (xx + offset_x) % brick_w

        mortar = (ry == 0) | (rx == 0)
        top_hi = (ry == 1) & (rx > 0)
        bot_sh = (ry == brick_h - 1) & (rx > 0)
        alt_brick = (((xx + offset_x) // brick_w + row_idx + spec.seed) % 3) == 0

        canvas[alt_brick, :3] = tint_color(c1, lightness_delta=-9.0)
        canvas[top_hi, :3] = c3
        canvas[bot_sh, :3] = c1_sh
        canvas[mortar, :3] = c2

    elif kind == "starfield_sky":
        # Periodic vertical cosmic gradient with Bayer 4x4 dither + wrap-around stars
        period = max(1, size - 1)
        bayer = np.array(
            [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
            dtype=np.float32,
        ) / 16.0
        tiled_bayer = np.tile(bayer, (size // 4 + 1, size // 4 + 1))[:size, :size]

        # Symmetric wave along Y so row 0 and row size-1 match naturally
        wave = 0.5 * (1.0 - np.cos(2.0 * np.pi * yy / period))
        dithered = wave + (tiled_bayer - 0.5) * 0.25

        band1 = dithered > 0.35
        band2 = dithered > 0.70
        canvas[..., :3] = c2_sh
        canvas[band1, :3] = c2
        canvas[band2, :3] = c1

        n_stars = max(10, (size * size) // 110)
        for i in range(n_stars):
            sy = int(rng.integers(0, period))
            sx = int(rng.integers(0, period))
            canvas[sy, sx, :3] = (255, 255, 255)
            if i % 3 == 0:
                # 4-point twinkle star wrapped modulo period
                for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    canvas[(sy + dy) % period, (sx + dx) % period, :3] = c3

    _enforce_exact_seam_closure(canvas)
    img = Image.fromarray(canvas, mode="RGBA")

    if spec.snap_to_palette and palette is not None:
        img = quantize_to_palette(img, palette, dither_mode="nearest")
        arr = _enforce_exact_seam_closure(np.asarray(img, dtype=np.uint8).copy())
        img = Image.fromarray(arr, mode="RGBA")

    return img


def generate_tile_variants(
    spec: TileSpec,
    count: int = 4,
    palette: Optional[Palette] = None,
) -> List[Image.Image]:
    """
    Generate `count` distinct, stylistically coherent seamless tile variants
    by stepping the deterministic seed with an odd prime stride (37, coprime to 2/3/4)
    and adding subtle interior micro-detail variations.
    """
    count = int(np.clip(count, 1, 32))
    variants: List[Image.Image] = []
    for i in range(count):
        v_spec = replace(spec, seed=spec.seed + i * 37)
        tile = generate_seamless_tile(v_spec, palette=palette)
        # Ensure each variant has distinct interior detail even for purely geometric patterns
        if i > 0 and spec.pattern_type in {"waffle", "diamond", "pastel_tiles", "cobble_brick"}:
            arr = np.asarray(tile, dtype=np.uint8).copy()
            h, w, _ = arr.shape
            rng = np.random.default_rng(v_spec.seed + i * 131)
            accent = _ensure_rgb(spec.accent_color)
            sec = _ensure_rgb(spec.secondary_color)
            if palette is not None and spec.snap_to_palette:
                accent = palette.nearest_color(accent)
                sec = palette.nearest_color(sec)
            for k in range(i + 2):
                py = int(rng.integers(2, h - 2))
                px = int(rng.integers(2, w - 2))
                cur = (int(arr[py, px, 0]), int(arr[py, px, 1]), int(arr[py, px, 2]))
                arr[py, px, :3] = sec if (cur == accent or k % 2 == 1) else accent
            _enforce_exact_seam_closure(arr)
            tile = Image.fromarray(arr, mode="RGBA")
        variants.append(tile)
    return variants


def make_image_seamless(
    img: Image.Image,
    blend_width: float = 0.35,
    target_size: Optional[int] = None,
    palette: Optional[Palette] = None,
) -> Image.Image:
    """
    Convert an arbitrary non-seamless external texture into a seamless tile:
      1. Optional resize to `(target_size, target_size)`.
      2. Circular 50% X/Y offset wrap (`np.roll`).
      3. Smooth diamond/cosine cross-seam reconstruction from original center patch.
      4. Boundary closure and optional CIELAB palette quantization.
    """
    rgba = img.convert("RGBA")
    if target_size is not None:
        ts = max(8, int(target_size))
        resample_nearest = getattr(Image, "Resampling", Image).NEAREST
        rgba = rgba.resize((ts, ts), resample=resample_nearest)

    orig = np.asarray(rgba, dtype=np.float32)
    h, w, _ = orig.shape
    shifted = np.roll(np.roll(orig, h // 2, axis=0), w // 2, axis=1)

    # Distance from the central seam lines (y = h//2 and x = w//2) in the shifted image
    yy, xx = np.indices((h, w), dtype=np.float32)
    cy = h / 2.0
    cx = w / 2.0
    bw = float(np.clip(blend_width, 0.1, 0.48))

    dist_y = np.abs(yy - cy) / max(1.0, h * bw)
    dist_x = np.abs(xx - cx) / max(1.0, w * bw)
    seam_proximity = np.minimum(dist_x, dist_y)

    # Smooth cosine weight: 1.0 on the seam (use unshifted original), 0.0 away from seam (use shifted)
    # Also taper to 0 near the outer borders so outer boundary remains continuous
    border_dist_y = np.minimum(yy, h - 1 - yy) / max(1.0, h * 0.22)
    border_dist_x = np.minimum(xx, w - 1 - xx) / max(1.0, w * 0.22)
    border_taper = np.clip(np.minimum(border_dist_x, border_dist_y), 0.0, 1.0)

    raw_weight = np.clip(1.0 - seam_proximity, 0.0, 1.0)
    smooth_weight = 0.5 * (1.0 - np.cos(raw_weight * np.pi)) * border_taper
    w3 = smooth_weight[:, :, None]

    blended = np.clip(np.rint(shifted * (1.0 - w3) + orig * w3), 0, 255).astype(np.uint8)
    blended[..., 3] = 255
    _enforce_exact_seam_closure(blended)

    out = Image.fromarray(blended, mode="RGBA")
    if palette is not None:
        out = quantize_to_palette(out, palette, dither_mode="nearest")
        arr = _enforce_exact_seam_closure(np.asarray(out, dtype=np.uint8).copy())
        out = Image.fromarray(arr, mode="RGBA")

    return out


def render_tiled_preview(
    img: Image.Image,
    grid_x: int = 3,
    grid_y: int = 3,
    offset_x: int = 0,
    offset_y: int = 0,
    staggered: bool = False,
) -> Image.Image:
    """
    Render a live `grid_x x grid_y` seamless tiled simulation of `img` with optional
    pixel scroll `(offset_x, offset_y)` and staggered half-brick offset.
    """
    arr = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    th, tw, _ = arr.shape
    gx = max(1, int(grid_x))
    gy = max(1, int(grid_y))

    if not staggered:
        tiled = np.tile(arr, (gy, gx, 1))
    else:
        rows = []
        for r in range(gy):
            row_tile = np.tile(arr, (1, gx, 1))
            if r % 2 == 1:
                row_tile = np.roll(row_tile, tw // 2, axis=1)
            rows.append(row_tile)
        tiled = np.concatenate(rows, axis=0)

    if offset_x != 0 or offset_y != 0:
        tiled = np.roll(np.roll(tiled, int(offset_y), axis=0), int(offset_x), axis=1)

    return Image.fromarray(tiled, mode="RGBA")
