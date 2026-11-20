"""Background keying (Corner Floodfill in CIELAB, Chroma Key), edge defringing, and AutoCrop/Pad."""

from __future__ import annotations

from typing import Sequence
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt, label
from scipy.spatial.distance import cdist

from .color_space import srgb_to_lab
from .quantizer import harden_alpha


def remove_bg_floodfill(
    img: Image.Image,
    tolerance: float = 28.0,
    contiguous: bool = True,
) -> Image.Image:
    """
    Remove background by flood-filling from the 4 corners in perceptual CIELAB space.
    When `contiguous=True`, only background regions connected to the corners are removed,
    preserving interior pixels of the same color (e.g. white highlights inside a sprite).
    """
    rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8).copy()
    h, w, _ = rgba.shape
    if h == 0 or w == 0:
        return Image.fromarray(rgba, mode="RGBA")

    # Collect corner seed patches (up to 2x2 at each corner to support checkerboard backgrounds)
    patch_h = min(2, h)
    patch_w = min(2, w)
    corner_slices = [
        (slice(0, patch_h), slice(0, patch_w)),
        (slice(0, patch_h), slice(w - patch_w, w)),
        (slice(h - patch_h, h), slice(0, patch_w)),
        (slice(h - patch_h, h), slice(w - patch_w, w)),
    ]

    seed_colors = []
    corner_coords = []
    for ys, xs in corner_slices:
        patch = rgba[ys, xs]
        for dy in range(patch.shape[0]):
            for dx in range(patch.shape[1]):
                y = (ys.start or 0) + dy
                x = (xs.start or 0) + dx
                if patch[dy, dx, 3] > 0:
                    seed_colors.append(patch[dy, dx, :3])
                    corner_coords.append((y, x))

    if not seed_colors:
        return Image.fromarray(rgba, mode="RGBA")

    unique_seeds = np.unique(np.array(seed_colors, dtype=np.uint8), axis=0)
    seed_lab = srgb_to_lab(unique_seeds)
    img_lab = srgb_to_lab(rgba[..., :3]).reshape(-1, 3)

    # Minimum Delta E from any corner seed color
    dists_sq = cdist(img_lab, seed_lab, metric="sqeuclidean")
    min_dist_sq = np.min(dists_sq, axis=1).reshape(h, w)
    tol_sq = float(tolerance) * float(tolerance)

    candidate_bg = (min_dist_sq <= tol_sq) & (rgba[..., 3] > 0)

    if not contiguous:
        rgba[candidate_bg] = 0
        return Image.fromarray(rgba, mode="RGBA")

    # 4-connected floodfill using compiled scipy.ndimage.label
    labeled, num_features = label(candidate_bg)
    if num_features == 0:
        return Image.fromarray(rgba, mode="RGBA")

    corner_labels = {
        int(labeled[y, x])
        for (y, x) in corner_coords
        if labeled[y, x] > 0
    }
    if not corner_labels:
        return Image.fromarray(rgba, mode="RGBA")

    bg_mask = np.isin(labeled, list(corner_labels))
    rgba[bg_mask] = 0
    return Image.fromarray(rgba, mode="RGBA")


def remove_bg_chroma(
    img: Image.Image,
    key_color: Sequence[int],
    tolerance: float = 30.0,
    contiguous: bool = False,
) -> Image.Image:
    """
    Remove pixels matching `key_color` (R, G, B) within CIELAB `tolerance`.
    If `contiguous=True`, only removes regions connected to the outer border of the image.
    """
    rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8).copy()
    h, w, _ = rgba.shape
    if h == 0 or w == 0:
        return Image.fromarray(rgba, mode="RGBA")

    key_rgb = np.array([[key_color[0], key_color[1], key_color[2]]], dtype=np.uint8)
    key_lab = srgb_to_lab(key_rgb)
    img_lab = srgb_to_lab(rgba[..., :3]).reshape(-1, 3)

    dist_sq = cdist(img_lab, key_lab, metric="sqeuclidean").reshape(h, w)
    tol_sq = float(tolerance) * float(tolerance)
    match_mask = (dist_sq <= tol_sq) & (rgba[..., 3] > 0)

    if not contiguous:
        rgba[match_mask] = 0
        return Image.fromarray(rgba, mode="RGBA")

    labeled, num_features = label(match_mask)
    if num_features == 0:
        return Image.fromarray(rgba, mode="RGBA")

    border_labels = set(np.unique(labeled[0, :]))
    border_labels.update(np.unique(labeled[h - 1, :]))
    border_labels.update(np.unique(labeled[:, 0]))
    border_labels.update(np.unique(labeled[:, w - 1]))
    border_labels.discard(0)

    if border_labels:
        bg_mask = np.isin(labeled, list(border_labels))
        rgba[bg_mask] = 0
    return Image.fromarray(rgba, mode="RGBA")


def defringe_alpha_edges(
    img: Image.Image,
    strength: int = 1,
    alpha_cutoff: int = 128,
) -> Image.Image:
    """
    Remove semi-transparent fringe halos and background color contamination along sprite edges.
    Hardens alpha to {0, 255} and pulls contaminated boundary pixels toward clean interior colors.
    """
    rgba = harden_alpha(np.asarray(img.convert("RGBA"), dtype=np.uint8), cutoff=alpha_cutoff)
    assert isinstance(rgba, np.ndarray)

    strength = int(np.clip(strength, 0, 4))
    if strength == 0:
        return Image.fromarray(rgba, mode="RGBA")

    opaque = rgba[..., 3] == 255
    if not np.any(opaque):
        return Image.fromarray(rgba, mode="RGBA")

    interior = binary_erosion(opaque, iterations=1)
    if not np.any(interior):
        # Sprite is 1-2px thin; preserve shape and just return alpha-hardened image
        return Image.fromarray(rgba, mode="RGBA")

    boundary = opaque & (~interior)
    # Find nearest clean interior pixel for every boundary pixel
    _, indices = distance_transform_edt(~interior, return_indices=True)
    nearest_y = indices[0][boundary]
    nearest_x = indices[1][boundary]

    interior_rgb = rgba[nearest_y, nearest_x, :3].astype(np.float32)
    boundary_rgb = rgba[boundary, :3].astype(np.float32)

    # Blend or snap boundary color toward interior color based on strength
    blend = min(1.0, 0.55 * strength)
    cleaned_rgb = np.clip(
        np.rint(boundary_rgb * (1.0 - blend) + interior_rgb * blend),
        0,
        255,
    ).astype(np.uint8)
    rgba[boundary, :3] = cleaned_rgb

    return Image.fromarray(rgba, mode="RGBA")


def autocrop_and_pad(
    img: Image.Image,
    out_w: int,
    out_h: int,
    padding: int = 2,
    anchor: str = "center",
) -> Image.Image:
    """
    Tightly crop transparent margins from `img`, scale with nearest-neighbor to fit inside
    `(out_w - 2*padding, out_h - 2*padding)` preserving aspect ratio, and center on an
    `(out_w, out_h)` transparent canvas.
    """
    out_w = max(1, int(out_w))
    out_h = max(1, int(out_h))
    padding = max(0, min(int(padding), min(out_w, out_h) // 2 - 1 if min(out_w, out_h) > 2 else 0))

    rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    opaque_ys, opaque_xs = np.where(rgba[..., 3] > 0)

    canvas = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
    if opaque_ys.size == 0:
        return canvas

    y0, y1 = int(opaque_ys.min()), int(opaque_ys.max()) + 1
    x0, x1 = int(opaque_xs.min()), int(opaque_xs.max()) + 1
    cropped = Image.fromarray(rgba[y0:y1, x0:x1], mode="RGBA")

    cw, ch = cropped.size
    avail_w = max(1, out_w - 2 * padding)
    avail_h = max(1, out_h - 2 * padding)

    scale = min(avail_w / float(cw), avail_h / float(ch))
    new_w = max(1, min(avail_w, int(round(cw * scale))))
    new_h = max(1, min(avail_h, int(round(ch * scale))))

    if (new_w, new_h) != (cw, ch):
        resample_nearest = getattr(Image, "Resampling", Image).NEAREST
        cropped = cropped.resize((new_w, new_h), resample=resample_nearest)

    paste_x = (out_w - new_w) // 2
    if anchor == "bottom":
        paste_y = out_h - padding - new_h
    elif anchor == "top":
        paste_y = padding
    else:
        paste_y = (out_h - new_h) // 2

    canvas.paste(cropped, (paste_x, paste_y))
    return canvas
