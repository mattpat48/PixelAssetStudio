"""Smoke tests for GTK 3 & PyCairo views (`PixelCanvas`, `PaletteBar`, `PixelStudioWindow`)."""

from __future__ import annotations

import unittest
import cairo
import gi
gi.require_version("Gdk", "3.0")
gi.require_version("Gtk", "3.0")
from gi.repository import GLib, Gtk
from PIL import Image

from pixel_studio.modules.ai_cleaner import CleanerRecipe
from pixel_studio.ui import PaletteBar, PixelCanvas, PixelStudioWindow
from pixel_studio.ui.pixel_canvas import pil_to_cairo_surface


class TestGtkSmoke(unittest.TestCase):
    def test_pil_to_cairo_surface_conversion(self) -> None:
        img = Image.new("RGBA", (32, 24), (255, 128, 64, 255))
        surface = pil_to_cairo_surface(img)
        self.assertEqual(surface.get_width(), 32)
        self.assertEqual(surface.get_height(), 24)

    def test_pixel_canvas_and_palette_bar_instantiation(self) -> None:
        ok, _ = Gtk.init_check([])
        if not ok:
            self.skipTest("No GTK display available for widget instantiation")

        canvas = PixelCanvas()
        img = Image.new("RGBA", (48, 48), (148, 242, 215, 255))
        canvas.set_image(img, slice9=(8, 8, 8, 8), frame_count=1)

        # Render canvas onto an offscreen Cairo surface to verify `_on_draw` across modes
        offscreen = cairo.ImageSurface(cairo.FORMAT_ARGB32, 480, 400)
        cr = cairo.Context(offscreen)
        for mode in ("single", "tile_3x3", "split_wipe", "slice9_test"):
            canvas.set_preview_mode(mode)
            canvas._on_draw(canvas.drawing_area, cr)

        # Dragging 9-slice slider in "single" mode must auto-switch to "slice9_test"
        canvas.set_preview_mode("single")
        canvas.scale_s9_w.set_value(200)
        self.assertEqual(canvas.preview_mode, "slice9_test")
        self.assertEqual(canvas._display_image.width, 200)

        pbar = PaletteBar()
        pbar._on_draw_swatches(pbar.swatch_area, cr)
        self.assertEqual(len(pbar.selected_color), 3)

    def test_pixel_studio_window_instantiation_and_tabs(self) -> None:
        ok, _ = Gtk.init_check([])
        if not ok:
            self.skipTest("No GTK display available for window instantiation")

        win = PixelStudioWindow()
        for tab_name in ("ui_forge", "pattern_forge", "ai_cleaner", "gear_forge"):
            win.stack.set_visible_child_name(tab_name)
            win._on_tab_switched(win.stack, None)

        # Exercise profile switching, palette switching, and eyedropper callbacks
        win.combo_profile.set_active_id("generic_pixel")
        win.combo_palette.set_active_id("pico8_16")
        win.stack.set_visible_child_name("ai_cleaner")
        win._on_canvas_color_picked((240, 240, 248), "#F0F0F8")
        win._on_palette_swatch_selected((255, 0, 77), "#FF004D")

        # Verify AICleanerView brightness slider & lossless recipe roundtrip
        custom_rec = CleanerRecipe(
            target_w=96,
            target_h=96,
            brightness=1.35,
            padding=8,
            alpha_cutoff=150,
            snap_grid_w=48,
            snap_grid_h=48,
            dither_strength=0.65,
        )
        win.ai_cleaner_view.set_recipe(custom_rec)
        roundtrip_rec = win.ai_cleaner_view.get_recipe()
        self.assertAlmostEqual(roundtrip_rec.brightness, 1.35, places=2)
        self.assertEqual(roundtrip_rec.padding, 8)
        self.assertEqual(roundtrip_rec.alpha_cutoff, 150)
        self.assertEqual(roundtrip_rec.snap_grid_w, 48)
        self.assertAlmostEqual(roundtrip_rec.dither_strength, 0.65, places=2)

        # Verify GearForgeView custom archetype resize preservation & 5-region eyedropper
        win.stack.set_visible_child_name("gear_forge")
        win._on_tab_switched(win.stack, None)
        custom_arch = Image.new("RGBA", (48, 48), (120, 200, 240, 255))
        win.gear_forge_view.set_custom_archetype(custom_arch, name="my_custom_blade")
        win.gear_forge_view.spin_size.set_value(96)
        self.assertEqual(win.gear_forge_view.archetype_id, "my_custom_blade")
        self.assertEqual(win.gear_forge_view.archetype_img.size, (96, 96))
        win.gear_forge_view.spin_k.set_value(5)
        win.gear_forge_view.combo_target_reg.set_active_id("3")  # Region 4 (0-indexed 3)
        win._on_canvas_color_picked((250, 100, 50), "#FA6432")
        p_active = win.gear_forge_view.presets[win.gear_forge_view.active_preset_idx]
        self.assertEqual(p_active.region_colors[3], (250, 100, 50))

        # Regression test: switching palette while on ui_forge must NOT allow background
        # debounced timers (e.g. ai_cleaner_view at 60ms) to overwrite the canvas!
        win.stack.set_visible_child_name("ui_forge")
        win._on_tab_switched(win.stack, None)
        win.combo_palette.set_active_id("sweetie_16")
        ctx = GLib.MainContext.default()
        for view in (
            win.ui_forge_view,
            win.pattern_forge_view,
            win.ai_cleaner_view,
            win.gear_forge_view,
        ):
            view._run_debounced_refresh()
        while ctx.pending():
            ctx.iteration(False)
        self.assertEqual(win.canvas._image.size, win.ui_forge_view.current_image.size)
        self.assertIsNotNone(win.canvas.slice9)

        win.destroy()


if __name__ == "__main__":
    unittest.main()
