"""Unit tests for Module 3 — AI & Image Cleaner (end-to-end CleanerRecipe pipeline and batch folder processing)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from pixel_studio.core import load_all_palettes
from pixel_studio.modules.ai_cleaner import CleanerRecipe, clean_ai_image, process_folder


class TestAICleaner(unittest.TestCase):
    def setUp(self) -> None:
        self.palette = load_all_palettes()["icb_gelato_32"]

    def _make_synthetic_highres_ai_image(self) -> Image.Image:
        arr = np.full((64, 64, 4), (248, 248, 252, 255), dtype=np.uint8)
        arr[12:52, 14:50] = (255, 153, 194, 255)
        arr[18:46, 20:44] = (148, 242, 215, 255)
        arr[26:38, 26:38] = (255, 224, 102, 255)
        base = Image.fromarray(arr, mode="RGBA")
        resample_bilinear = getattr(Image, "Resampling", Image).BILINEAR
        hi = base.resize((384, 384), resample=resample_bilinear)
        return hi.filter(ImageFilter.GaussianBlur(radius=1.2))

    def test_end_to_end_cleaner_recipe_invariants(self) -> None:
        src = self._make_synthetic_highres_ai_image()
        recipe = CleanerRecipe(
            target_w=160,
            target_h=160,
            resize_mode="autocrop_fit",
            bg_mode="corner_floodfill",
            bg_tolerance=28.0,
            defringe_px=1,
            snap_enabled=True,
            sampler_mode="mode",
            palette_id="icb_gelato_32",
            quantize_enabled=True,
            dither_mode="nearest",
            outline_thickness=1,
            outline_color_mode="auto_dark",
            drop_shadow=True,
            final_export_scale=1,
        )

        cleaned = clean_ai_image(src, recipe=recipe, palette=self.palette)
        self.assertEqual(cleaned.size, (160, 160))

        arr = np.asarray(cleaned, dtype=np.uint8)
        # 1. Zero semi-transparent pixels: alpha strictly in {0, 255}
        unique_alphas = set(np.unique(arr[..., 3]).tolist())
        self.assertEqual(unique_alphas, {0, 255})

        # 2. Corner background removed
        self.assertEqual(arr[0, 0, 3], 0)
        self.assertEqual(arr[159, 159, 3], 0)

        # 3. Every opaque pixel color strictly belongs to the chosen palette
        opaque_rgb = arr[arr[..., 3] == 255][:, :3]
        self.assertGreater(opaque_rgb.shape[0], 100)
        allowed = self.palette.rgb_set
        for r, g, b in np.unique(opaque_rgb, axis=0):
            self.assertIn((int(r), int(g), int(b)), allowed)

    def test_recipe_json_serialization_and_process_folder(self) -> None:
        recipe = CleanerRecipe(target_w=64, target_h=64, outline_thickness=1)
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            rec_file = recipe.save_file(tdir / "recipe.json")
            loaded = CleanerRecipe.load_file(rec_file)
            self.assertEqual(loaded.target_w, 64)
            self.assertEqual(loaded.target_h, 64)

            in_dir = tdir / "raw"
            out_dir = tdir / "cleaned"
            in_dir.mkdir()

            img1 = self._make_synthetic_highres_ai_image()
            img1.save(in_dir / "shop_01.png")
            img1.convert("RGB").save(in_dir / "shop_02.jpg")

            outputs = process_folder(in_dir, out_dir, recipe=loaded, palette=self.palette)
            self.assertEqual(len(outputs), 2)
            for out_png in outputs:
                self.assertTrue(out_png.is_file())
                meta_file = out_png.with_name(f"{out_png.stem}_meta.json")
                self.assertTrue(meta_file.is_file())
                with Image.open(out_png) as res_img:
                    self.assertEqual(res_img.size, (64, 64))

    def test_small_target_with_large_padding_and_none_keep_rgba_dither(self) -> None:
        # Small 16x16 target with padding=4, outline_thickness=2, drop_shadow=True must not overflow
        src = self._make_synthetic_highres_ai_image()
        small_rec = CleanerRecipe(
            target_w=16,
            target_h=16,
            padding=4,
            outline_thickness=2,
            drop_shadow=True,
            dither_mode="None (keep RGBA)",
        )
        small_out = clean_ai_image(src, recipe=small_rec, palette=self.palette)
        self.assertEqual(small_out.size, (16, 16))
        s_arr = np.asarray(small_out, dtype=np.uint8)
        self.assertGreater(int(np.count_nonzero(s_arr[..., 3] == 255)), 16)

        # Verify dither_mode="None (keep RGBA)" preserves off-palette RGB values
        off_pal_color = (12, 234, 56, 255)
        self.assertNotIn(off_pal_color[:3], self.palette.rgb_set)
        custom_arr = np.zeros((32, 32, 4), dtype=np.uint8)
        custom_arr[8:24, 8:24] = off_pal_color
        custom_img = Image.fromarray(custom_arr, mode="RGBA")
        keep_rec = CleanerRecipe(
            target_w=32,
            target_h=32,
            resize_mode="contain_pad",
            bg_mode="none",
            snap_enabled=False,
            quantize_enabled=True,
            dither_mode="None (keep RGBA)",
            outline_thickness=0,
            drop_shadow=False,
        )
        kept = clean_ai_image(custom_img, recipe=keep_rec, palette=self.palette)
        k_arr = np.asarray(kept, dtype=np.uint8)
        self.assertEqual(tuple(k_arr[16, 16, :3]), off_pal_color[:3])


if __name__ == "__main__":
    unittest.main()
