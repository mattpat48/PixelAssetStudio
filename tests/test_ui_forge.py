"""Unit tests for Module 1 — UI Forge (procedural widgets, 2-state button sheets, 9-slice insets, and UI Kit Recolorizer)."""

from __future__ import annotations

import unittest
import numpy as np
from PIL import Image

from pixel_studio.core import load_all_palettes
from pixel_studio.modules.ui_forge import (
    STYLE_PRESETS,
    WIDGET_KINDS,
    UIWidgetSpec,
    compute_slice9_insets,
    generate_ui_widget,
    recolor_ui_kit,
    render_9slice_preview,
)


class TestUIForge(unittest.TestCase):
    def setUp(self) -> None:
        self.palette = load_all_palettes()["icb_gelato_32"]

    def test_all_widget_kinds_and_style_presets_generation(self) -> None:
        for kind in WIDGET_KINDS:
            for style_key in STYLE_PRESETS:
                spec = UIWidgetSpec(
                    kind=kind,  # type: ignore[arg-type]
                    width=110,
                    height=40,
                    grid_scale=2,
                    border_px=1,
                    corner_cut=2,
                    bevel_depth=2,
                    style_preset=style_key,
                    snap_to_palette=True,
                )
                img = generate_ui_widget(spec, palette=self.palette)
                expected_w = 220 if kind == "button_2state_sheet" else 110
                self.assertEqual(img.size, (expected_w, 40))

                arr = np.asarray(img, dtype=np.uint8)
                # Alpha must be binary {0, 255}
                self.assertTrue(set(np.unique(arr[..., 3]).tolist()).issubset({0, 255}))
                # Chamfered outer corners (0, 0) must be transparent
                self.assertEqual(arr[0, 0, 3], 0)
                # Interior must be opaque
                self.assertEqual(arr[20, 55, 3], 255)

                # Validate 9-slice insets
                left, top, right, bottom = compute_slice9_insets(spec)
                self.assertGreater(left, 0)
                self.assertGreater(top, 0)
                self.assertGreater(right, 0)
                self.assertGreater(bottom, 0)
                self.assertLess(left + right, 110)
                self.assertLess(top + bottom, 40)

    def test_button_2state_sheet_normal_vs_pressed_alignment(self) -> None:
        spec = UIWidgetSpec(
            kind="button_2state_sheet",
            width=96,
            height=36,
            grid_scale=2,
            corner_cut=2,
            style_preset="gelato_drip",
        )
        sheet = generate_ui_widget(spec)
        self.assertEqual(sheet.size, (192, 36))

        arr = np.asarray(sheet, dtype=np.uint8)
        normal = arr[:, :96, :]
        pressed = arr[:, 96:, :]

        # Normal state starts at row 0; pressed state is shifted down by press_shift * grid_scale (4px)
        normal_top_y = int(np.where(normal[..., 3] > 0)[0].min())
        pressed_top_y = int(np.where(pressed[..., 3] > 0)[0].min())
        self.assertEqual(normal_top_y, 0)
        self.assertGreater(pressed_top_y, normal_top_y)

        # Bottom bounds of both frames must align at the base
        normal_bot_y = int(np.where(normal[..., 3] > 0)[0].max())
        pressed_bot_y = int(np.where(pressed[..., 3] > 0)[0].max())
        self.assertEqual(normal_bot_y, pressed_bot_y)

    def test_9slice_preview_stretching(self) -> None:
        spec = UIWidgetSpec(kind="panel_9slice", width=64, height=64, grid_scale=2)
        panel = generate_ui_widget(spec)
        insets = compute_slice9_insets(spec)

        stretched = render_9slice_preview(panel, slice9=insets, target_w=160, target_h=120)
        self.assertEqual(stretched.size, (160, 120))
        # Top-left corner of stretched panel must match original top-left corner pixel-for-pixel
        l_in, t_in, _, _ = insets
        np.testing.assert_array_equal(
            np.asarray(panel)[:t_in, :l_in],
            np.asarray(stretched)[:t_in, :l_in],
        )

        # Tiny 2x2 and 3x3 frames must stretch cleanly without clipping errors
        for tiny_dim in (2, 3):
            tiny_img = Image.new("RGBA", (tiny_dim, tiny_dim), (255, 100, 150, 255))
            tiny_stretched = render_9slice_preview(tiny_img, slice9=(1, 1, 1, 1), target_w=24, target_h=16)
            self.assertEqual(tiny_stretched.size, (24, 16))

    def test_recolor_ui_kit_preserves_alpha_and_maps_to_palette(self) -> None:
        spec = UIWidgetSpec(kind="button_single", width=80, height=32, style_preset="glossy_candy")
        orig = generate_ui_widget(spec)
        orig_arr = np.asarray(orig, dtype=np.uint8)

        recolored = recolor_ui_kit(
            orig,
            primary_color="#52BEFF",
            accent_color="#FFF7B8",
            border_color="#1E152A",
            palette=self.palette,
        )
        rec_arr = np.asarray(recolored, dtype=np.uint8)

        # Transparency mask must be 100% preserved
        np.testing.assert_array_equal(orig_arr[..., 3], rec_arr[..., 3])

        # Opaque colors must be remapped and belong to the target palette
        opaque_rgb = rec_arr[rec_arr[..., 3] == 255][:, :3]
        for r, g, b in np.unique(opaque_rgb, axis=0):
            self.assertIn((int(r), int(g), int(b)), self.palette.rgb_set)


if __name__ == "__main__":
    unittest.main()
