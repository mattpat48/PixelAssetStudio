"""Grid Snapper (No-Mixell Sampler) and automatic pixel block size estimator."""

from __future__ import annotations

from typing import Literal
import numpy as np
from PIL import Image

from .color_space import srgb_to_lab


def estimate_pixel_block_size(img: Image.Image, max_block: int = 32) -> int:
    """
    Estimate the intrinsic pixel block size of an upscaled or AI-generated pixel-art image
    by analyzing periodic step gradients along X and Y axes.
    Returns an integer block size in [1..max_block].
    """
    rgba = np.asarray(img.convert("RGBA"), dtype=np.float32)
    h, w, _ = rgba.shape
    limit = min(max_block, min(h, w) // 2)
    if limit < 2:
        return 1

    # Compute column-to-column and row-to-row absolute differences across RGBA
    gx = np.mean(np.abs(rgba[:, 1:, :] - rgba[:, :-1, :]), axis=(0, 2))  # len w-1
    gy = np.mean(np.abs(rgba[1:, :, :] - rgba[:-1, :, :]), axis=(1, 2))  # len h-1

    # Suppress baseline smooth gradient floor so step transitions stand out
    gx = np.maximum(0.0, gx - float(np.median(gx)))
    gy = np.maximum(0.0, gy - float(np.median(gy)))

    sum_gx = float(np.sum(gx)) + 1e-5
    sum_gy = float(np.sum(gy)) + 1e-5

    best_period = 1
    best_score = 1.35

    for p in range(2, limit + 1):
        # Fraction of total transition energy captured by the dominant phase of period p
        ex = max(float(np.sum(gx[phase::p])) for phase in range(p)) / sum_gx
        ey = max(float(np.sum(gy[phase::p])) for phase in range(p)) / sum_gy
        energy_frac = 0.5 * (ex + ey)
        # Score = p * (energy_frac ^ 3): peaks uniquely at the fundamental block size B
        score = float(p) * (energy_frac ** 3)
        if score > best_score:
            best_score = score
            best_period = p

    return int(best_period)


def _cell_core_slice(y0: int, y1: int, x0: int, x1: int) -> tuple[slice, slice]:
    """
    Return the interior sub-block slice of a grid cell to avoid cross-cell anti-aliasing bleed.
    For cells >= 3x3, trims the outer border pixels that mix with adjacent cells.
    """
    bh = y1 - y0
    bw = x1 - x0
    my = max(1, bh // 4) if bh >= 3 else 0
    mx = max(1, bw // 4) if bw >= 3 else 0
    return slice(y0 + my, y1 - my), slice(x0 + mx, x1 - mx)


def snap_to_pixel_grid(
    img: Image.Image,
    target_w: int,
    target_h: int,
    mode: Literal["mode", "center", "medoid"] = "mode",
    alpha_cutoff: int = 128,
) -> Image.Image:
    """
    Eliminate mixells and anti-aliased edge blur by snapping `img` onto a clean
    `(target_w, target_h)` logical pixel grid using cell-level sampling.

    Modes:
      - "mode" (default): selects the dominant/modal color in each cell's uncorrupted core.
      - "center": samples the exact center pixel of each cell.
      - "medoid": picks the actual pixel closest to the cell's perceptual CIELAB median.
    """
    target_w = max(1, int(target_w))
    target_h = max(1, int(target_h))
    rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    h, w, _ = rgba.shape

    y_edges = np.linspace(0, h, target_h + 1, dtype=np.int32)
    x_edges = np.linspace(0, w, target_w + 1, dtype=np.int32)

    cy = np.clip((y_edges[:-1] + np.maximum(y_edges[:-1] + 1, y_edges[1:]) - 1) // 2, 0, h - 1)
    cx = np.clip((x_edges[:-1] + np.maximum(x_edges[:-1] + 1, x_edges[1:]) - 1) // 2, 0, w - 1)
    out = rgba[cy[:, None], cx[None, :]].copy()
    center_opaque = out[..., 3] >= alpha_cutoff
    out[..., 3] = np.where(center_opaque, 255, 0).astype(np.uint8)
    out[~center_opaque, :3] = 0

    if mode == "center":
        return Image.fromarray(out, mode="RGBA")

    # Precompute 4-neighbor spatial gradient magnitude to identify flat uncorrupted plateaus
    f_rgba = rgba.astype(np.float32)
    grad = np.zeros((h, w), dtype=np.float32)
    alpha_grad = np.zeros((h, w), dtype=np.float32)
    if w > 1:
        dx_diff = np.sum(np.abs(f_rgba[:, 1:, :3] - f_rgba[:, :-1, :3]), axis=2)
        grad[:, 1:] += dx_diff
        grad[:, :-1] += dx_diff
        da_x = np.abs(f_rgba[:, 1:, 3] - f_rgba[:, :-1, 3])
        alpha_grad[:, 1:] += da_x
        alpha_grad[:, :-1] += da_x
    if h > 1:
        dy_diff = np.sum(np.abs(f_rgba[1:, :, :3] - f_rgba[:-1, :, :3]), axis=2)
        grad[1:, :] += dy_diff
        grad[:-1, :] += dy_diff
        da_y = np.abs(f_rgba[1:, :, 3] - f_rgba[:-1, :, 3])
        alpha_grad[1:, :] += da_y
        alpha_grad[:-1, :] += da_y

    # Precompute vectorized opacity mask and quantized 18-bit RGB bucket keys
    opaque_full = rgba[..., 3] >= alpha_cutoff
    if not np.any(opaque_full):
        out[...] = 0
        return Image.fromarray(out, mode="RGBA")

    packed_keys = (
        ((rgba[..., 0].astype(np.int32) >> 2) << 12)
        | ((rgba[..., 1].astype(np.int32) >> 2) << 6)
        | (rgba[..., 2].astype(np.int32) >> 2)
    )

    # Identify cells with any internal color or alpha variation; strictly flat cells
    # are already exact from the vectorized center sample above.
    total_variation = grad + alpha_grad
    if h >= target_h and w >= target_w and np.all(np.diff(y_edges) > 0) and np.all(np.diff(x_edges) > 0):
        row_sums = np.add.reduceat(total_variation, y_edges[:-1], axis=0)
        cell_variation = np.add.reduceat(row_sums, x_edges[:-1], axis=1)
        active_tys, active_txs = np.where(cell_variation > 0.0)
    else:
        grid_ty, grid_tx = np.indices((target_h, target_w))
        active_tys = grid_ty.ravel()
        active_txs = grid_tx.ravel()

    for ty_val, tx_val in zip(active_tys, active_txs):
        ty = int(ty_val)
        tx = int(tx_val)
        y0 = int(y_edges[ty])
        y1 = max(y0 + 1, int(y_edges[ty + 1]))
        x0 = int(x_edges[tx])
        x1 = max(x0 + 1, int(x_edges[tx + 1]))

        ys_core, xs_core = _cell_core_slice(y0, y1, x0, x1)
        core_block = rgba[ys_core, xs_core]
        core_grad = grad[ys_core, xs_core]
        core_opaque = opaque_full[ys_core, xs_core]
        core_keys = packed_keys[ys_core, xs_core]

        # Decide opacity from the core block first (or full cell if core is empty)
        if core_block.size == 0:
            core_block = rgba[y0:y1, x0:x1]
            core_grad = grad[y0:y1, x0:x1]
            core_opaque = opaque_full[y0:y1, x0:x1]
            core_keys = packed_keys[y0:y1, x0:x1]

        if np.count_nonzero(core_opaque) * 2 < core_block.shape[0] * core_block.shape[1]:
            full_block = rgba[y0:y1, x0:x1]
            full_opaque = opaque_full[y0:y1, x0:x1]
            if np.count_nonzero(full_opaque) * 2 <= full_block.shape[0] * full_block.shape[1]:
                out[ty, tx] = 0
                continue
            pixels = full_block[full_opaque][:, :3]
            p_grad = grad[y0:y1, x0:x1][full_opaque]
            keys = packed_keys[y0:y1, x0:x1][full_opaque]
        else:
            pixels = core_block[core_opaque][:, :3]
            p_grad = core_grad[core_opaque]
            keys = core_keys[core_opaque]

        if pixels.shape[0] == 0:
            out[ty, tx] = 0
            continue

        if pixels.shape[0] == 1:
            out[ty, tx, :3] = pixels[0]
            out[ty, tx, 3] = 255
            continue

        if mode == "medoid":
            labs = srgb_to_lab(pixels)
            median_lab = np.median(labs, axis=0)
            dists = np.sum((labs - median_lab) ** 2, axis=1)
            best_idx = int(np.argmin(dists))
            out[ty, tx, :3] = pixels[best_idx]
            out[ty, tx, 3] = 255
        else:
            # "mode": quantize slightly (>> 2) to group slight compression/blur noise,
            # find the dominant bucket, then pick the flattest plateau pixel inside it.
            k0 = keys[0]
            if np.all(keys == k0):
                chosen = pixels[int(np.argmin(p_grad))]
            else:
                _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
                best_bucket = int(np.argmax(counts))
                in_bucket = inv == best_bucket
                bucket_pixels = pixels[in_bucket]
                bucket_grad = p_grad[in_bucket]
                chosen = bucket_pixels[int(np.argmin(bucket_grad))]
            out[ty, tx, :3] = chosen
            out[ty, tx, 3] = 255

    if mode == "mode":
        # Consolidate 1-2 uint8 unit blur-tail ghosts into canonical plateau colors
        opaque_cells = out[..., 3] == 255
        if np.any(opaque_cells):
            cell_rgb = out[opaque_cells, :3]
            uniq_c, u_inv, u_counts = np.unique(
                cell_rgb, axis=0, return_inverse=True, return_counts=True
            )
            order = np.argsort(-u_counts)
            canonical = uniq_c.copy()
            for idx_minor in order:
                c_minor = canonical[idx_minor].astype(np.int32)
                for idx_major in order:
                    if u_counts[idx_major] <= u_counts[idx_minor]:
                        break
                    c_major = canonical[idx_major].astype(np.int32)
                    if int(np.max(np.abs(c_minor - c_major))) <= 2:
                        canonical[idx_minor] = canonical[idx_major]
                        break
            out[opaque_cells, :3] = canonical[u_inv]

    return Image.fromarray(out, mode="RGBA")
