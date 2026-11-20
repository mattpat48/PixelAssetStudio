"""Unit tests for core color space, palette extraction, CIELAB quantization, anti-mixell grid snapper, and background removal."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from pixel_studio.core import (
    Palette,
    autocrop_and_pad,
    defringe_alpha_edges,
    estimate_pixel_block_size,
    extract_palette_from_image,
    harden_alpha,
    lab_to_srgb,
    load_all_palettes,
    quantize_to_palette,
    remove_bg_chroma,
    remove_bg_floodfill,
    snap_to_pixel_grid,
    srgb_to_lab,
)


class TestQuantizerAndSnapper(unittest.TestCase):
    def setUp(self) -> None:
        self.palettes = load_all_palettes()
        self.gelato_pal = self.palettes["icb_gelato_32"]

    def test_cielab_roundtrip_accuracy(self) -> None:
        colors = np.array(
            [[0, 0, 0], [255, 255, 255], [255, 153, 194], [148, 242, 215], [30, 21, 42]],
            dtype=np.uint8,
        )
        lab = srgb_to_lab(colors)
        rec = lab_to_srgb(lab)
        np.testing.assert_allclose(colors, rec, atol=1)

    def test_palette_file_roundtrips_json_gpl_hex(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            for ext in (".json", ".gpl", ".hex"):
                p = self.gelato_pal.save_file(tdir / f"test_pal{ext}")
                loaded = Palette.load_file(p)
                self.assertEqual(loaded.colors, self.gelato_pal.colors)

    def test_extract_palette_from_image(self) -> None:
        arr = np.zeros((32, 32, 4), dtype=np.uint8)
        arr[:16, :16] = (255, 100, 150, 255)
        arr[:16, 16:] = (100, 230, 210, 255)
        arr[16:, :16] = (250, 220, 90, 255)
        arr[16:, 16:] = (0, 0, 0, 0)  # transparent quadrant
        img = Image.fromarray(arr, mode="RGBA")

        extracted = extract_palette_from_image(img, num_colors=8)
        self.assertEqual(len(extracted), 3)
        self.assertIn((255, 100, 150), extracted.rgb_set)
        self.assertIn((100, 230, 210), extracted.rgb_set)
        self.assertIn((250, 220, 90), extracted.rgb_set)

    def test_quantize_to_palette_all_modes_strict_palette_and_binary_alpha(self) -> None:
        rng = np.random.default_rng(123)
        arr = rng.integers(0, 256, size=(24, 24, 4), dtype=np.uint8)
        img = Image.fromarray(arr, mode="RGBA")
        allowed = self.gelato_pal.rgb_set

        for mode in ("nearest", "bayer_4x4", "floyd_steinberg"):
            q_img = quantize_to_palette(img, self.gelato_pal, dither_mode=mode, alpha_cutoff=128)
            q_arr = np.asarray(q_img, dtype=np.uint8)

            # Alpha must be strictly binary {0, 255}
            unique_alpha = set(np.unique(q_arr[..., 3]).tolist())
            self.assertTrue(unique_alpha.issubset({0, 255}))

            # All opaque pixels must belong strictly to the palette
            opaque_pixels = q_arr[q_arr[..., 3] == 255][:, :3]
            for r, g, b in np.unique(opaque_pixels, axis=0):
                self.assertIn((int(r), int(g), int(b)), allowed)

    def test_snap_to_pixel_grid_restores_blurred_mixells(self) -> None:
        # Build a crisp 12x12 synthetic pixel-art icon with 4 exact colors
        c_bg = (0, 0, 0, 0)
        c_outline = (30, 21, 42, 255)
        c_pink = (255, 153, 194, 255)
        c_mint = (148, 242, 215, 255)

        orig = np.zeros((12, 12, 4), dtype=np.uint8)
        orig[:, :] = c_bg
        orig[2:10, 2:10] = c_outline
        orig[3:9, 3:9] = c_pink
        orig[4:7, 4:7] = c_mint

        # Upscale 6x to 72x72 and corrupt with Gaussian blur (simulating AI mixells at boundaries)
        hi_arr = np.repeat(np.repeat(orig, 6, axis=0), 6, axis=1)
        hi_img = Image.fromarray(hi_arr, mode="RGBA")
        blurred = hi_img.filter(ImageFilter.GaussianBlur(radius=1.0))

        # Estimate block size
        est_block = estimate_pixel_block_size(hi_img)
        self.assertEqual(est_block, 6)

        # Modal grid snapping must recover the exact 12x12 pixel grid and exact colors!
        snapped = snap_to_pixel_grid(blurred, target_w=12, target_h=12, mode="mode", alpha_cutoff=128)
        snapped_arr = np.asarray(snapped, dtype=np.uint8)
        self.assertEqual(snapped.size, (12, 12))
        np.testing.assert_array_equal(snapped_arr, orig)

        # Also test center and medoid modes
        for m in ("center", "medoid"):
            s_m = snap_to_pixel_grid(blurred, target_w=12, target_h=12, mode=m, alpha_cutoff=128)
            self.assertEqual(s_m.size, (12, 12))

    def test_remove_bg_floodfill_preserves_interior_same_color_and_autocrops(self) -> None:
        # 32x32 image with white background (250, 250, 250), dark outline box,
        # and an internal white highlight of the exact same color (250, 250, 250)
        arr = np.full((32, 32, 4), (250, 250, 250, 255), dtype=np.uint8)
        arr[8:24, 8:24] = (30, 21, 42, 255)  # closed dark border
        arr[10:22, 10:22] = (245, 98, 155, 255)  # pink body
        arr[13:18, 13:18] = (250, 250, 250, 255)  # interior white eye/highlight

        img = Image.fromarray(arr, mode="RGBA")
        cleaned = remove_bg_floodfill(img, tolerance=25.0, contiguous=True)
        c_arr = np.asarray(cleaned, dtype=np.uint8)

        # Outer background corners must be transparent (alpha == 0)
        self.assertEqual(c_arr[0, 0, 3], 0)
        self.assertEqual(c_arr[31, 31, 3], 0)
        self.assertEqual(c_arr[5, 5, 3], 0)

        # Interior white highlight (15, 15) must NOT be punched out!
        self.assertEqual(c_arr[15, 15, 3], 255)
        self.assertEqual(tuple(c_arr[15, 15, :3]), (250, 250, 250))

        # Test defringe and autocrop_and_pad
        defringed = defringe_alpha_edges(cleaned, strength=1)
        padded = autocrop_and_pad(defringed, out_w=24, out_h=24, padding=4)
        self.assertEqual(padded.size, (24, 24))
        p_arr = np.asarray(padded, dtype=np.uint8)
        # Outer 4px padding border must be completely transparent
        self.assertEqual(int(np.max(p_arr[:4, :, 3])), 0)
        self.assertEqual(int(np.max(p_arr[-4:, :, 3])), 0)
        self.assertEqual(int(np.max(p_arr[:, :4, 3])), 0)
        self.assertEqual(int(np.max(p_arr[:, -4:, 3])), 0)
        # Center must be opaque
        self.assertEqual(p_arr[12, 12, 3], 255)

    def test_remove_bg_chroma_and_empty_image_edge_cases(self) -> None:
        empty = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
        self.assertEqual(autocrop_and_pad(empty, 32, 32).size, (32, 32))
        self.assertEqual(harden_alpha(empty).size, (16, 16))  # type: ignore[union-attr]

        green_bg = Image.new("RGBA", (16, 16), (0, 255, 0, 255))
        keyed = remove_bg_chroma(green_bg, key_color=(0, 255, 0), tolerance=15.0)
        self.assertEqual(int(np.max(np.asarray(keyed)[..., 3])), 0)

    def test_boundary_and_mode_edge_cases(self) -> None:
        # 1x1 image, grayscale 'L' mode image, and indexed 'P' mode image
        tiny = Image.new("L", (1, 1), 200)
        q_tiny = quantize_to_palette(tiny, self.gelato_pal, dither_mode="nearest")
        self.assertEqual(q_tiny.size, (1, 1))
        self.assertEqual(q_tiny.mode, "RGBA")

        snapped_tiny = snap_to_pixel_grid(tiny, target_w=4, target_h=4, mode="mode")
        self.assertEqual(snapped_tiny.size, (4, 4))

        # All-transparent palette extraction fallback
        empty_rgba = Image.new("RGBA", (12, 12), (0, 0, 0, 0))
        fallback_pal = extract_palette_from_image(empty_rgba, num_colors=8)
        self.assertGreaterEqual(len(fallback_pal), 2)

        # Verify load_all_palettes orders icb_gelato_32 first as documented
        self.assertEqual(list(self.palettes.keys())[0], "icb_gelato_32")

        # Non-square prime dimensions (137x251) snapped to 64x64 across all sampler modes
        rng = np.random.default_rng(99)
        prime_arr = rng.integers(0, 256, size=(251, 137, 4), dtype=np.uint8)
        prime_arr[..., 3] = 255
        prime_img = Image.fromarray(prime_arr, mode="RGBA")
        for m in ("mode", "center", "medoid"):
            snapped_prime = snap_to_pixel_grid(prime_img, target_w=64, target_h=64, mode=m)
            self.assertEqual(snapped_prime.size, (64, 64))


if __name__ == "__main__":
    unittest.main()
