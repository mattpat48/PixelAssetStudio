"""Smoke tests for the minimal GTK 3 PixelUIWindow (idle lightness, Cairo preview, callbacks)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cairo
import gi
import numpy as np
from PIL import Image

gi.require_version("Gtk", "3.0")
from gi.repository import Gtk  # noqa: E402

from pixel_ui.data.dataset import pil_to_rgba_uint8
from pixel_ui.ui.app import PixelUIWindow, pil_rgba_to_cairo_surface  # noqa: E402


class TestGuiSmoke(unittest.TestCase):
    def test_cairo_surface_color_channel_accuracy(self) -> None:
        # Pure bright red (R=240, G=30, B=15, A=255) must not swap R and B channels
        arr = np.zeros((64, 64, 4), dtype=np.uint8)
        arr[:, :] = [240, 30, 15, 255]
        surf = pil_rgba_to_cairo_surface(Image.fromarray(arr, mode="RGBA"))
        self.assertEqual(surf.get_width(), 64)
        self.assertEqual(surf.get_height(), 64)

        raw = np.frombuffer(surf.get_data(), dtype=np.uint8).reshape((64, 64, 4))
        if sys.byteorder == "little":
            # Cairo FORMAT_ARGB32 native uint32 on little-endian stores [B, G, R, A]
            self.assertEqual(tuple(int(v) for v in raw[0, 0]), (15, 30, 240, 255))

    def test_gtk_window_instantiation_zero_timers_and_callbacks(self) -> None:
        ok, _ = Gtk.init_check([])
        if not ok:
            self.skipTest("No X11/Wayland display available for GTK 3 smoke test")

        with tempfile.TemporaryDirectory() as tmp:
            missing_ckpt = Path(tmp) / "nonexistent.pt"
            win = PixelUIWindow(checkpoint_path=missing_ckpt)
            try:
                # Zero continuous background timers running at idle
                self.assertEqual(win.active_timer_ids, [])
                self.assertIsNone(win.bundle)
                self.assertFalse(win.generate_button.get_sensitive())
                self.assertFalse(win.save_button.get_sensitive())

                # Preset selection populates prompt entry cleanly
                win.preset_combo.set_active(2)
                self.assertIn("pastel", win.prompt_entry.get_text())

                # Simulate generation completion callback and test variant switch + polish toggle + draw + save
                c1 = Image.fromarray(np.full((64, 64, 4), [220, 100, 140, 255], dtype=np.uint8), mode="RGBA")
                c2 = Image.fromarray(np.full((64, 64, 4), [40, 180, 220, 255], dtype=np.uint8), mode="RGBA")
                keep_running = win._on_generation_complete([c1, c2], 0.19, None)
                # Idle callback MUST return False so GLib never loops it!
                self.assertFalse(keep_running)

                self.assertTrue(win.save_button.get_sensitive())
                self.assertEqual(win.get_active_image().size, (64, 64))

                # Variant selector switches active image
                win._on_variant_selected(win.variant_buttons[1], 1)
                self.assertEqual(win.active_index, 1)
                self.assertEqual(tuple(pil_to_rgba_uint8(win.get_active_image())[0, 0]), (40, 180, 220, 255))

                # Static Cairo draw executes cleanly onto an offscreen target surface
                target = cairo.ImageSurface(cairo.FORMAT_ARGB32, 256, 256)
                cr = cairo.Context(target)
                win._draw_surface_nearest(cr, 256, 256, win._checker_4x, 4.0)

                # Save active PNG writes strict 64x64 RGBA file
                out_file = Path(tmp) / "saved_ui"
                saved_path = win.save_active_png(out_file)
                self.assertEqual(saved_path.suffix, ".png")
                with Image.open(saved_path) as reloaded:
                    self.assertEqual(reloaded.size, (64, 64))
                    self.assertEqual(reloaded.mode, "RGBA")

                # Training busy state switches button into live Cancel Training control cleanly
                win._set_busy(True, "Training...", training=True)
                self.assertEqual(win.train_button.get_label(), "Cancel Training")
                self.assertTrue(win.train_button.get_sensitive())
                win._on_quick_train_clicked(win.train_button)
                self.assertTrue(win._stop_event.is_set())
                self.assertFalse(win._on_train_complete(None, aborted=True))
                self.assertEqual(win.train_button.get_label(), "Quick Bootstrap & Train")
                self.assertIn("cancelled", win.info_label.get_text().lower())
            finally:
                win.destroy()

    def test_default_pretrained_checkpoint_loads_ready_when_present(self) -> None:
        ok, _ = Gtk.init_check([])
        if not ok:
            self.skipTest("No X11/Wayland display available for GTK 3 smoke test")

        default_ckpt = Path(__file__).resolve().parents[1] / "checkpoints" / "ui64_flow.pt"
        if not default_ckpt.is_file():
            self.skipTest("Pretrained checkpoint checkpoints/ui64_flow.pt not present")

        win = PixelUIWindow(checkpoint_path=default_ckpt)
        try:
            self.assertIsNotNone(win.bundle)
            self.assertTrue(win.generate_button.get_sensitive())
            self.assertIn("Loaded:", win.model_status_label.get_text())
            self.assertEqual(win.active_timer_ids, [])
        finally:
            win.destroy()


if __name__ == "__main__":
    unittest.main()
