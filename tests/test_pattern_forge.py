"""Unit tests for Module 2 — Pattern Forge (100% seamless procedural tiles, seam error metric, offset-wrap converter, and variants)."""

from __future__ import annotations

import unittest
import numpy as np
from PIL import Image

from pixel_studio.core import load_all_palettes
from pixel_studio.modules.pattern_forge import (
    PATTERN_TYPES,
    TileSpec,
    compute_seam_error,
    generate_seamless_tile,
    generate_tile_variants,
    make_image_seamless,
    render_tiled_preview,
)


class TestPatternForge(unittest.TestCase):
    def setUp(self) -> None:
        self.palette = load_all_palettes()["icb_gelato_32"]

    def test_all_procedural_generators_have_zero_seam_error(self) -> None:
        for pat_key in PATTERN_TYPES:
            for snap in (False, True):
                spec = TileSpec(
                    pattern_type=pat_key,
                    tile_size=64,
                    seed=101,
                    snap_to_palette=snap,
                )
                tile = generate_seamless_tile(spec, palette=self.palette)
                self.assertEqual(tile.size, (64, 64))
                err = compute_seam_error(tile)
                self.assertEqual(
                    err,
                    0.0,
                    f"Pattern {pat_key!r} (snap={snap}) returned non-zero seam error: {err}",
                )

    def test_make_image_seamless_drastically_reduces_seam_error(self) -> None:
        # Construct a strongly non-seamless gradient + step texture
        yy, xx = np.indices((64, 64), dtype=np.uint8)
        arr = np.zeros((64, 64, 4), dtype=np.uint8)
        arr[..., 0] = xx * 4
        arr[..., 1] = yy * 4
        arr[..., 2] = 180
        arr[..., 3] = 255
        non_seamless = Image.fromarray(arr, mode="RGBA")

        initial_err = compute_seam_error(non_seamless)
        self.assertGreater(initial_err, 25.0)

        seamless = make_image_seamless(non_seamless, blend_width=0.35, palette=self.palette)
        final_err = compute_seam_error(seamless)
        self.assertLess(final_err, initial_err * 0.1)
        self.assertEqual(final_err, 0.0)

    def test_generate_tile_variants_distinct_and_seamless(self) -> None:
        for pat_key in PATTERN_TYPES:
            spec = TileSpec(pattern_type=pat_key, tile_size=48, seed=7)
            variants = generate_tile_variants(spec, count=4, palette=self.palette)
            self.assertEqual(len(variants), 4)

            arrays = [np.asarray(v, dtype=np.uint8) for v in variants]
            for idx, v_img in enumerate(variants):
                self.assertEqual(v_img.size, (48, 48))
                self.assertEqual(compute_seam_error(v_img), 0.0)
                for j in range(idx):
                    self.assertFalse(
                        np.array_equal(arrays[j], arrays[idx]),
                        f"Pattern {pat_key!r}: variant {idx} is identical to variant {j}",
                    )

    def test_make_image_seamless_non_square_prime_dimensions(self) -> None:
        rng = np.random.default_rng(77)
        arr = rng.integers(0, 256, size=(251, 137, 4), dtype=np.uint8)
        arr[..., 3] = 255
        prime_img = Image.fromarray(arr, mode="RGBA")
        seamless_orig = make_image_seamless(prime_img, blend_width=0.35, target_size=None)
        self.assertEqual(seamless_orig.size, (137, 251))
        self.assertEqual(compute_seam_error(seamless_orig), 0.0)

        seamless_64 = make_image_seamless(prime_img, blend_width=0.35, target_size=64, palette=self.palette)
        self.assertEqual(seamless_64.size, (64, 64))
        self.assertEqual(compute_seam_error(seamless_64), 0.0)

    def test_render_tiled_preview_3x3(self) -> None:
        spec = TileSpec(pattern_type="waffle", tile_size=32)
        tile = generate_seamless_tile(spec)
        preview = render_tiled_preview(tile, grid_x=3, grid_y=3, offset_x=5, offset_y=7, staggered=True)
        self.assertEqual(preview.size, (96, 96))


if __name__ == "__main__":
    unittest.main()
