"""Shared nearest-neighbor Cairo helpers for crisp 64x64 pixel-art previews."""

from __future__ import annotations

import sys

import cairo
import numpy as np
from PIL import Image


def pil_rgba_to_cairo_surface(image: Image.Image) -> cairo.ImageSurface:
    """Convert a PIL Image into an owned Cairo ARGB32 surface (premultiplied native endian)."""
    rgba_img = image.convert("RGBA")
    rgba = np.frombuffer(rgba_img.tobytes(), dtype=np.uint8).reshape(
        (rgba_img.height, rgba_img.width, 4)
    )
    height, width = rgba.shape[:2]

    alpha = rgba[:, :, 3:4].astype(np.uint16)
    r = ((rgba[:, :, 0:1].astype(np.uint16) * alpha + 127) // 255).astype(np.uint8)
    g = ((rgba[:, :, 1:2].astype(np.uint16) * alpha + 127) // 255).astype(np.uint8)
    b = ((rgba[:, :, 2:3].astype(np.uint16) * alpha + 127) // 255).astype(np.uint8)
    a = rgba[:, :, 3:4]

    if sys.byteorder == "little":
        native_bytes = np.concatenate([b, g, r, a], axis=2)
    else:
        native_bytes = np.concatenate([a, r, g, b], axis=2)

    buf = bytearray(np.ascontiguousarray(native_bytes).tobytes())
    stride = cairo.ImageSurface.format_stride_for_width(cairo.FORMAT_ARGB32, width)
    temp_surface = cairo.ImageSurface.create_for_data(
        buf, cairo.FORMAT_ARGB32, width, height, stride
    )

    owned = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
    ctx = cairo.Context(owned)
    ctx.set_operator(cairo.OPERATOR_SOURCE)
    ctx.set_source_surface(temp_surface, 0, 0)
    ctx.paint()
    return owned


def build_checkerboard_pattern(tile_px: int = 8) -> cairo.SurfacePattern:
    """Build a tiny 2x2 dark checkerboard pattern tiled in hardware via EXTEND_REPEAT."""
    size = tile_px * 2
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, size, size)
    ctx = cairo.Context(surf)

    ctx.set_source_rgb(0.11, 0.13, 0.17)
    ctx.rectangle(0, 0, size, size)
    ctx.fill()

    ctx.set_source_rgb(0.16, 0.18, 0.24)
    ctx.rectangle(tile_px, 0, tile_px, tile_px)
    ctx.rectangle(0, tile_px, tile_px, tile_px)
    ctx.fill()

    pattern = cairo.SurfacePattern(surf)
    pattern.set_extend(cairo.EXTEND_REPEAT)
    pattern.set_filter(cairo.FILTER_NEAREST)
    return pattern
