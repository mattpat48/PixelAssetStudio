"""Smoke tests for GTK 3 & PyCairo views (`PixelCanvas`, `PaletteBar`, `PixelStudioWindow`)."""

from __future__ import annotations

import unittest
import cairo
import gi
gi.require_version("Gdk", "3.0")
gi.require_version("Gtk", "3.0")
from gi.repository import Gtk
from PIL import Image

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
        win.destroy()


if __name__ == "__main__":
    unittest.main()
