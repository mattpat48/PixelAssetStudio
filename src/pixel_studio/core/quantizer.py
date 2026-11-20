"""CIELAB palette quantization with Nearest, Ordered Bayer 4x4, Floyd-Steinberg, and alpha hardening."""

from __future__ import annotations

from typing import Union
import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist

from .color_space import srgb_to_lab
from .palette import Palette


# Standard 4x4 Bayer threshold matrix normalized to [-0.5, +0.5]
_BAYER_4X4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    / 16.0
    - 0.46875
)


def harden_alpha(
    img_or_arr: Union[Image.Image, np.ndarray],
    cutoff: int = 128,
) -> Union[Image.Image, np.ndarray]:
    """
    Binarize the alpha channel to strictly {0, 255} using `cutoff`.
    Transparent pixels (alpha == 0) have their RGB channels zeroed out.
    """
    is_pil = isinstance(img_or_arr, Image.Image)
    if is_pil:
        arr = np.asarray(img_or_arr.convert("RGBA"), dtype=np.uint8).copy()
    else:
        arr = np.asarray(img_or_arr, dtype=np.uint8).copy()

    if arr.ndim != 3 or arr.shape[2] < 4:
        raise ValueError("harden_alpha expects an RGBA image or (H, W, 4) uint8 array.")

    opaque = arr[..., 3] >= int(cutoff)
    arr[..., 3] = np.where(opaque, 255, 0).astype(np.uint8)
    arr[~opaque, :3] = 0

    if is_pil:
        return Image.fromarray(arr, mode="RGBA")
    return arr


def _normalize_dither_mode(mode: str) -> str:
    m = mode.strip().lower().replace("-", "_").replace(" ", "_")
    if m in {"none", "none_(keep_rgba)", "keep_rgba", "off"}:
        return "none"
    if m in {"nearest", "nearest_cielab", "cielab"}:
        return "nearest"
    if m in {"bayer", "bayer_4x4", "ordered_bayer_4x4", "ordered"}:
        return "bayer_4x4"
    if m in {"floyd_steinberg", "fs", "error_diffusion"}:
        return "floyd_steinberg"
    return "nearest"


def _build_cielab_3d_lut(palette: Palette, bits: int = 5) -> np.ndarray:
    """
    Build a fast 3D RGB lookup table (e.g. 32x32x32 for bits=5) mapping quantized RGB buckets
    to their nearest CIELAB palette index.
    """
    steps = 1 << bits
    shift = 8 - bits
    vals = np.arange(steps, dtype=np.uint8) * (1 << shift) + (1 << (shift - 1))
    r, g, b = np.meshgrid(vals, vals, vals, indexing="ij")
    grid_rgb = np.stack([r, g, b], axis=-1).reshape(-1, 3)
    grid_lab = srgb_to_lab(grid_rgb)
    dists = cdist(grid_lab, palette.lab_array, metric="sqeuclidean")
    indices = np.argmin(dists, axis=1).astype(np.int32)
    return indices.reshape(steps, steps, steps)


def quantize_to_palette(
    img: Image.Image,
    palette: Palette,
    dither_mode: str = "nearest",
    alpha_cutoff: int = 128,
    dither_strength: float = 1.0,
) -> Image.Image:
    """
    Map all opaque pixels of `img` onto `palette` in perceptual CIELAB space,
    while binarizing alpha at `alpha_cutoff` ({0, 255}).

    Supported `dither_mode` values:
      - "none" / "None (keep RGBA)"
      - "nearest" / "Nearest CIELAB"
      - "bayer_4x4" / "Ordered Bayer 4x4"
      - "floyd_steinberg" / "Floyd-Steinberg"
    """
    rgba = harden_alpha(np.asarray(img.convert("RGBA"), dtype=np.uint8), cutoff=alpha_cutoff)
    assert isinstance(rgba, np.ndarray)

    mode = _normalize_dither_mode(dither_mode)
    if mode == "none" or len(palette) == 0:
        return Image.fromarray(rgba, mode="RGBA")

    h, w, _ = rgba.shape
    opaque_mask = rgba[..., 3] == 255
    if not np.any(opaque_mask):
        return Image.fromarray(rgba, mode="RGBA")

    pal_rgb = palette.rgb_array
    pal_lab = palette.lab_array

    if mode == "nearest":
        opaque_rgb = rgba[opaque_mask][:, :3]
        opaque_lab = srgb_to_lab(opaque_rgb)
        dists = cdist(opaque_lab, pal_lab, metric="sqeuclidean")
        nearest_idx = np.argmin(dists, axis=1)
        rgba[opaque_mask, :3] = pal_rgb[nearest_idx]
        return Image.fromarray(rgba, mode="RGBA")

    if mode == "bayer_4x4":
        # Tile the 4x4 Bayer matrix across the image dimensions
        tiled_bayer = np.tile(_BAYER_4X4, (h // 4 + 1, w // 4 + 1))[:h, :w]
        # Scale dither spread proportionally to palette lightness granularity
        spread_l = float(np.clip(120.0 / max(len(palette), 4), 4.0, 22.0)) * float(dither_strength)
        spread_ab = spread_l * 0.45

        opaque_ys, opaque_xs = np.where(opaque_mask)
        opaque_rgb = rgba[opaque_ys, opaque_xs, :3]
        opaque_lab = srgb_to_lab(opaque_rgb)
        offsets = tiled_bayer[opaque_ys, opaque_xs]

        opaque_lab[:, 0] = np.clip(opaque_lab[:, 0] + offsets * spread_l, 0.0, 100.0)
        opaque_lab[:, 1] = opaque_lab[:, 1] + offsets * spread_ab
        opaque_lab[:, 2] = opaque_lab[:, 2] + offsets * spread_ab

        dists = cdist(opaque_lab, pal_lab, metric="sqeuclidean")
        nearest_idx = np.argmin(dists, axis=1)
        rgba[opaque_ys, opaque_xs, :3] = pal_rgb[nearest_idx]
        return Image.fromarray(rgba, mode="RGBA")

    if mode == "floyd_steinberg":
        # Fast perceptual Floyd-Steinberg using a 32x32x32 CIELAB LUT
        lut = _build_cielab_3d_lut(palette, bits=5)
        work = rgba[..., :3].astype(np.float32)
        pal_float = pal_rgb.astype(np.float32)
        strength = float(np.clip(dither_strength, 0.0, 1.0)) * 0.85

        for y in range(h):
            row_mask = opaque_mask[y]
            if not np.any(row_mask):
                continue
            for x in range(w):
                if not row_mask[x]:
                    continue
                old_r = float(work[y, x, 0])
                if old_r < 0.0:
                    old_r = 0.0
                elif old_r > 255.0:
                    old_r = 255.0

                old_g = float(work[y, x, 1])
                if old_g < 0.0:
                    old_g = 0.0
                elif old_g > 255.0:
                    old_g = 255.0

                old_b = float(work[y, x, 2])
                if old_b < 0.0:
                    old_b = 0.0
                elif old_b > 255.0:
                    old_b = 255.0

                idx = lut[int(old_r) >> 3, int(old_g) >> 3, int(old_b) >> 3]
                new_c = pal_float[idx]
                rgba[y, x, 0] = pal_rgb[idx, 0]
                rgba[y, x, 1] = pal_rgb[idx, 1]
                rgba[y, x, 2] = pal_rgb[idx, 2]

                err_r = (old_r - new_c[0]) * strength
                err_g = (old_g - new_c[1]) * strength
                err_b = (old_b - new_c[2]) * strength

                if x + 1 < w and row_mask[x + 1]:
                    work[y, x + 1, 0] += err_r * (7.0 / 16.0)
                    work[y, x + 1, 1] += err_g * (7.0 / 16.0)
                    work[y, x + 1, 2] += err_b * (7.0 / 16.0)
                if y + 1 < h:
                    next_mask = opaque_mask[y + 1]
                    if x > 0 and next_mask[x - 1]:
                        work[y + 1, x - 1, 0] += err_r * (3.0 / 16.0)
                        work[y + 1, x - 1, 1] += err_g * (3.0 / 16.0)
                        work[y + 1, x - 1, 2] += err_b * (3.0 / 16.0)
                    if next_mask[x]:
                        work[y + 1, x, 0] += err_r * (5.0 / 16.0)
                        work[y + 1, x, 1] += err_g * (5.0 / 16.0)
                        work[y + 1, x, 2] += err_b * (5.0 / 16.0)
                    if x + 1 < w and next_mask[x + 1]:
                        work[y + 1, x + 1, 0] += err_r * (1.0 / 16.0)
                        work[y + 1, x + 1, 1] += err_g * (1.0 / 16.0)
                        work[y + 1, x + 1, 2] += err_b * (1.0 / 16.0)

        return Image.fromarray(rgba, mode="RGBA")

    return Image.fromarray(rgba, mode="RGBA")
