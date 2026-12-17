"""Fast crisp pixel-art post-processor (hard binary alpha + palette snap)."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from PIL import Image

NEAREST_RESAMPLE = getattr(Image, "Resampling", Image).NEAREST


def _quantize_opaque_rgb(
    opaque_rgb: np.ndarray,
    max_colors: int,
    kmeans_iters: int = 4,
) -> np.ndarray:
    """Deterministic median-cut + weighted K-means quantization on `[N, 3]` uint8 RGB."""
    if opaque_rgb.shape[0] == 0:
        return opaque_rgb

    # Fast check: if unique colors already fit within max_colors, return untouched
    packed = (
        (opaque_rgb[:, 0].astype(np.uint32) << 16)
        | (opaque_rgb[:, 1].astype(np.uint32) << 8)
        | opaque_rgb[:, 2].astype(np.uint32)
    )
    uniq_packed, inverse, counts = np.unique(
        packed, return_inverse=True, return_counts=True
    )
    n_uniq = uniq_packed.shape[0]
    if n_uniq <= max_colors:
        return opaque_rgb

    uniq_rgb = np.empty((n_uniq, 3), dtype=np.float32)
    uniq_rgb[:, 0] = (uniq_packed >> 16) & 0xFF
    uniq_rgb[:, 1] = (uniq_packed >> 8) & 0xFF
    uniq_rgb[:, 2] = uniq_packed & 0xFF
    weights = counts.astype(np.float32)

    def _score_bucket(idxs: np.ndarray) -> Tuple[float, int, np.ndarray]:
        if idxs.shape[0] <= 1:
            return (-1.0, 0, idxs)
        pts = uniq_rgb[idxs]
        spans = pts.max(axis=0) - pts.min(axis=0)
        ch = int(spans.argmax())
        span_val = float(spans[ch])
        if span_val <= 0.0:
            return (-1.0, ch, idxs)
        # Weight slightly by log population so tiny 1px noise doesn't starve major ramps,
        # while distinct bright accent gems (large RGB span) still split cleanly.
        pop_factor = 1.0 + 0.15 * float(np.log1p(weights[idxs].sum()))
        return (span_val * pop_factor, ch, idxs)

    # 1. Heckbert Median-Cut on unique colors with cached per-bucket split scores
    buckets: List[Tuple[float, int, np.ndarray]] = [
        _score_bucket(np.arange(n_uniq, dtype=np.int32))
    ]
    while len(buckets) < max_colors:
        best_idx = -1
        best_score = 0.0
        for b_idx, (score, _, _) in enumerate(buckets):
            if score > best_score:
                best_score = score
                best_idx = b_idx

        if best_idx < 0:
            break

        _, best_ch, target = buckets.pop(best_idx)
        order = np.argsort(uniq_rgb[target, best_ch], kind="mergesort")
        sorted_idxs = target[order]
        cum_w = np.cumsum(weights[sorted_idxs])
        half_w = 0.5 * float(cum_w[-1])
        split_pos = int(np.searchsorted(cum_w, half_w, side="left"))
        split_pos = max(1, min(sorted_idxs.shape[0] - 1, split_pos))
        buckets.append(_score_bucket(sorted_idxs[:split_pos]))
        buckets.append(_score_bucket(sorted_idxs[split_pos:]))

    k_num = len(buckets)
    weighted_rgb = uniq_rgb * weights[:, None]
    centroids = np.empty((k_num, 3), dtype=np.float32)
    for idx, (_, _, b) in enumerate(buckets):
        centroids[idx] = weighted_rgb[b].sum(axis=0) / max(1.0, float(weights[b].sum()))

    # 2. Vectorized weighted K-means refinement via BLAS dot-product + bincount
    for _ in range(kmeans_iters):
        cent_sq = (centroids * centroids).sum(axis=1)
        # argmin_k ||u - c_k||^2 == argmin_k (||c_k||^2 - 2 u . c_k)
        dists = cent_sq[None, :] - 2.0 * (uniq_rgb @ centroids.T)
        assign = np.argmin(dists, axis=1)
        w_sum = np.bincount(assign, weights=weights, minlength=k_num)
        valid = w_sum > 0
        for ch in range(3):
            ch_sum = np.bincount(assign, weights=weighted_rgb[:, ch], minlength=k_num)
            centroids[valid, ch] = ch_sum[valid] / w_sum[valid]

    cent_sq = (centroids * centroids).sum(axis=1)
    final_assign = np.argmin(cent_sq[None, :] - 2.0 * (uniq_rgb @ centroids.T), axis=1)
    palette_u8 = np.clip(np.rint(centroids), 0, 255).astype(np.uint8)
    snapped_uniq = palette_u8[final_assign]
    return snapped_uniq[inverse]


def _remove_isolated_single_specks(opaque_mask: np.ndarray) -> np.ndarray:
    """Remove isolated 1px opaque noise specks that have 0 cardinal opaque neighbors."""
    total_opaque = int(opaque_mask.sum())
    if total_opaque <= 4:
        return opaque_mask
    padded = np.pad(opaque_mask, 1, mode="constant", constant_values=False)
    cardinal_neighbors = (
        padded[:-2, 1:-1].astype(np.int32)
        + padded[2:, 1:-1].astype(np.int32)
        + padded[1:-1, :-2].astype(np.int32)
        + padded[1:-1, 2:].astype(np.int32)
    )
    return opaque_mask & (cardinal_neighbors > 0)


def polish_pixel_ui(
    image: Image.Image,
    alpha_threshold: int = 128,
    snap_palette: bool = True,
    max_colors: int = 20,
    clean_isolated_specks: bool = True,
) -> Image.Image:
    """Enforce crisp 64x64 RGBA pixel-art properties (binary alpha + optional palette snap)."""
    if not (1 <= alpha_threshold <= 255):
        raise ValueError(f"alpha_threshold ({alpha_threshold}) must be in [1, 255]")
    if snap_palette and max_colors < 1:
        raise ValueError(f"max_colors ({max_colors}) must be >= 1")

    rgba_img = image.convert("RGBA")
    if rgba_img.size != (64, 64):
        rgba_img = rgba_img.resize((64, 64), resample=NEAREST_RESAMPLE)

    arr = (
        np.frombuffer(rgba_img.tobytes(), dtype=np.uint8)
        .reshape((rgba_img.height, rgba_img.width, 4))
        .copy()
    )
    opaque = arr[:, :, 3] >= alpha_threshold
    if clean_isolated_specks:
        opaque = _remove_isolated_single_specks(opaque)

    # Zero transparent background completely; force opaque pixels to full alpha 255
    arr[~opaque] = 0
    arr[opaque, 3] = 255

    if snap_palette and np.any(opaque):
        arr[opaque, :3] = _quantize_opaque_rgb(arr[opaque, :3], max_colors=max_colors)

    out = Image.fromarray(arr, mode="RGBA")
    assert out.size == (64, 64) and out.mode == "RGBA"
    return out
