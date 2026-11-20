"""Vectorized sRGB <-> Linear <-> CIELAB color space conversions and perceptual color utilities."""

from __future__ import annotations

from typing import Sequence, Tuple
import numpy as np


# D65 standard illuminant reference white
_D65_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)

# sRGB (D65) to XYZ transformation matrix
_RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float32,
)

# XYZ to sRGB (D65) transformation matrix
_XYZ_TO_RGB = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ],
    dtype=np.float32,
)


def hex_to_rgb(hex_str: str) -> Tuple[int, int, int]:
    """Convert '#RRGGBB' or '#RGB' string to an (R, G, B) uint8 tuple."""
    s = hex_str.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) < 6:
        raise ValueError(f"Invalid hex color string: {hex_str!r}")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def hex_to_rgba(hex_str: str, alpha: int = 255) -> Tuple[int, int, int, int]:
    """Convert '#RRGGBB' or '#RRGGBBAA' string to an (R, G, B, A) uint8 tuple."""
    s = hex_str.strip().lstrip("#")
    if len(s) == 8:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), int(s[6:8], 16))
    r, g, b = hex_to_rgb(hex_str)
    return (r, g, b, int(np.clip(alpha, 0, 255)))


def rgb_to_hex(rgb: Sequence[int]) -> str:
    """Convert (R, G, B) sequence to uppercase '#RRGGBB' string."""
    r = int(np.clip(rgb[0], 0, 255))
    g = int(np.clip(rgb[1], 0, 255))
    b = int(np.clip(rgb[2], 0, 255))
    return f"#{r:02X}{g:02X}{b:02X}"


# Precomputed 256-entry LUT mapping uint8 sRGB [0..255] -> linear RGB float32 [0..1]
_U8_NORM = np.arange(256, dtype=np.float32) / 255.0
_SRGB_U8_TO_LINEAR = np.where(
    _U8_NORM <= 0.04045,
    _U8_NORM / 12.92,
    np.power((_U8_NORM + 0.055) / 1.055, 2.4),
).astype(np.float32)


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Convert uint8 [0..255] or float [0..1] sRGB array to linear RGB float32 [0..1]."""
    raw = np.asarray(srgb)
    if raw.dtype == np.uint8:
        return _SRGB_U8_TO_LINEAR[raw]
    arr = raw.astype(np.float32)
    if arr.max(initial=0.0) > 1.001 or np.issubdtype(raw.dtype, np.integer):
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    return np.where(arr <= 0.04045, arr / 12.92, np.power((arr + 0.055) / 1.055, 2.4)).astype(np.float32)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Convert linear float32 [0..1] RGB array to uint8 [0..255] sRGB."""
    arr = np.clip(np.asarray(linear, dtype=np.float32), 0.0, 1.0)
    srgb = np.where(arr <= 0.0031308, arr * 12.92, 1.055 * np.power(arr, 1.0 / 2.4) - 0.055)
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """
    Vectorized conversion of sRGB array (shape (..., 3), uint8 [0..255] or float [0..1])
    to CIELAB float32 array (shape (..., 3)) with L in [0..100], a and b in ~[-128..127].
    """
    arr = np.asarray(rgb)
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.float32)

    if arr.dtype == np.uint8:
        lin = _SRGB_U8_TO_LINEAR[arr]
    else:
        if np.issubdtype(arr.dtype, np.integer):
            norm = arr.astype(np.float32) / 255.0
        else:
            norm = arr.astype(np.float32)
            if norm.max(initial=0.0) > 1.001:
                norm = norm / 255.0
        norm = np.clip(norm, 0.0, 1.0)
        lin = np.where(norm <= 0.04045, norm / 12.92, np.power((norm + 0.055) / 1.055, 2.4)).astype(np.float32)

    xyz = np.matmul(lin, _RGB_TO_XYZ.T) / _D65_WHITE

    eps = 216.0 / 24389.0  # (6/29)^3
    kappa = 24389.0 / 27.0  # (29/3)^3

    f = np.where(xyz > eps, np.cbrt(np.maximum(xyz, 0.0)), (kappa * xyz + 16.0) / 116.0)
    fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.stack([L, a, b], axis=-1).astype(np.float32)


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """
    Vectorized conversion of CIELAB float32 array (shape (..., 3)) to uint8 [0..255] sRGB.
    """
    arr = np.asarray(lab, dtype=np.float32)
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.uint8)

    L, a, b = arr[..., 0], arr[..., 1], arr[..., 2]
    fy = (L + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - b / 200.0

    f = np.stack([fx, fy, fz], axis=-1)
    delta = 6.0 / 29.0
    xyz = np.where(f > delta, f * f * f, 3.0 * (delta * delta) * (f - 4.0 / 29.0))
    xyz = np.maximum(xyz, 0.0) * _D65_WHITE

    lin = np.matmul(xyz, _XYZ_TO_RGB.T)
    return linear_to_srgb(lin)


def cie76_distance_sq(lab_a: np.ndarray, lab_b: np.ndarray) -> np.ndarray:
    """Compute squared CIE76 perceptual distance (Delta E^2) between two CIELAB arrays."""
    diff = np.asarray(lab_a, dtype=np.float32) - np.asarray(lab_b, dtype=np.float32)
    return np.sum(diff * diff, axis=-1)


def cie76_distance(lab_a: np.ndarray, lab_b: np.ndarray) -> np.ndarray:
    """Compute CIE76 perceptual distance (Delta E) between two CIELAB arrays."""
    return np.sqrt(cie76_distance_sq(lab_a, lab_b))


def relative_luminance(rgb: np.ndarray) -> np.ndarray:
    """Compute perceptual relative luminance in [0..1] from uint8 [0..255] RGB array."""
    arr = np.asarray(rgb, dtype=np.float32)
    if np.issubdtype(np.asarray(rgb).dtype, np.integer) or arr.max(initial=0.0) > 1.001:
        arr = arr / 255.0
    return (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]).astype(np.float32)


def tint_color(
    rgb: Sequence[int],
    lightness_delta: float = 0.0,
    chroma_scale: float = 1.0,
) -> Tuple[int, int, int]:
    """
    Adjust a color's lightness (L* delta in [-100..100]) and chroma scale in CIELAB space,
    returning a crisp (R, G, B) uint8 tuple for pixel-art highlights/shadows.
    """
    arr = np.array([[rgb[0], rgb[1], rgb[2]]], dtype=np.uint8)
    lab = srgb_to_lab(arr)
    lab[0, 0] = np.clip(lab[0, 0] + lightness_delta, 0.0, 100.0)
    lab[0, 1] *= chroma_scale
    lab[0, 2] *= chroma_scale
    out = lab_to_srgb(lab)[0]
    return (int(out[0]), int(out[1]), int(out[2]))
