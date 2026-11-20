"""Unit tests for Module 4 — Gear & Variant Forge (built-in archetypes, semantic region segmentation, overlays, and batch export)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pixel_studio.core import load_all_palettes
from pixel_studio.modules.gear_forge import (
    BUILTIN_ARCHETYPES,
    VariantPreset,
    export_variant_matrix,
    generate_builtin_archetype,
    generate_variant,
    get_default_variant_presets,
    render_variant_matrix_preview,
    segment_color_regions,
)


class TestGearForge(unittest.TestCase):
    def setUp(self) -> None:
        self.palette = load_all_palettes()["icb_gelato_32"]

    def test_all_builtin_archetypes_and_region_segmentation(self) -> None:
        for arch_id in BUILTIN_ARCHETYPES:
            img = generate_builtin_archetype(arch_id, size=64)
            self.assertEqual(img.size, (64, 64))

            regions, outline_mask = segment_color_regions(img, num_regions=3)
            self.assertEqual(len(regions), 3)
            self.assertTrue(np.any(outline_mask))

            # Disjoint region masks covering interior opaque pixels
            combined = outline_mask.copy()
            for r in regions:
                self.assertGreater(r.pixel_count, 0)
                self.assertFalse(np.any(combined & r.mask))
                combined |= r.mask

            opaque = np.asarray(img)[..., 3] >= 128
            np.testing.assert_array_equal(combined, opaque)

    def test_variant_presets_and_overlays(self) -> None:
        img = generate_builtin_archetype("cone_blade", size=64)
        regions, outline_mask = segment_color_regions(img, num_regions=3)

        for overlay in ("none", "frost", "drip", "glow", "metallic"):
            preset = VariantPreset(
                id=f"test_{overlay}",
                name=f"Test {overlay}",
                region_colors=[(102, 217, 255), (140, 74, 50), (255, 237, 117)],
                overlay=overlay,
                overlay_intensity=0.8,
            )
            var_img = generate_variant(
                img,
                regions=regions,
                outline_mask=outline_mask,
                preset=preset,
                palette=self.palette,
            )
            self.assertEqual(var_img.size, (64, 64))
            arr = np.asarray(var_img, dtype=np.uint8)
            self.assertTrue(set(np.unique(arr[..., 3]).tolist()).issubset({0, 255}))

    def test_export_variant_matrix_and_manifest(self) -> None:
        img = generate_builtin_archetype("scoop_spoon", size=64)
        presets = get_default_variant_presets()

        strip = render_variant_matrix_preview(img, presets=presets, num_regions=3)
        self.assertGreater(strip.width, 64 * len(presets))

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            pngs, manifest_path = export_variant_matrix(
                img,
                archetype_name="scoop_spoon",
                output_dir=out_dir,
                presets=presets,
                num_regions=3,
                palette=self.palette,
            )
            self.assertEqual(len(pngs), len(presets))
            self.assertTrue(manifest_path.is_file())

            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(data["archetype"], "scoop_spoon")
            self.assertEqual(data["num_regions"], 3)
            self.assertEqual(len(data["variants"]), len(presets))
            for p in pngs:
                self.assertTrue(p.is_file())

    def test_all_dark_and_monochrome_custom_archetype_segmentation(self) -> None:
        from PIL import Image

        # 1. All-dark sprite (all L* < 24.0) with dark outline (8, 6, 10) and dark body (48, 44, 56)
        dark_arr = np.zeros((32, 32, 4), dtype=np.uint8)
        dark_arr[6:26, 6:26] = (8, 6, 10, 255)  # very dark outline
        dark_arr[8:24, 8:24] = (48, 44, 56, 255)  # dark steel body (L* ~ 18.5 < 24.0)
        dark_arr[12:18, 12:18] = (54, 32, 38, 255)  # dark ruby detail (L* ~ 16.0 < 24.0)
        dark_img = Image.fromarray(dark_arr, mode="RGBA")

        regions, outline_mask = segment_color_regions(dark_img, num_regions=3, outline_l_threshold=24.0)
        self.assertGreaterEqual(len(regions), 2)
        # Adaptive dark fallback must still separate the darkest outline pixels!
        self.assertTrue(np.any(outline_mask))
        self.assertTrue(outline_mask[6, 6])
        self.assertFalse(outline_mask[10, 10])

        # 2. Monochrome 1-color sprite with K=5 requested clusters
        mono_arr = np.zeros((16, 16, 4), dtype=np.uint8)
        mono_arr[4:12, 4:12] = (180, 180, 190, 255)
        mono_img = Image.fromarray(mono_arr, mode="RGBA")
        mono_regions, _ = segment_color_regions(mono_img, num_regions=5)
        self.assertEqual(len(mono_regions), 1)
        preset = get_default_variant_presets()[0]
        var = generate_variant(mono_img, mono_regions, np.zeros((16, 16), dtype=bool), preset)
        self.assertEqual(var.size, (16, 16))


if __name__ == "__main__":
    unittest.main()
