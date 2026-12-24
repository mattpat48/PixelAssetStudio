"""Tests for 64x64 UI Atlas Builder core (`AtlasDocument`) and GTK 3 drag-and-drop `AtlasBuilderView`."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cairo
import numpy as np
from PIL import Image

from pixel_ui.data.dataset import pil_to_rgba_uint8
from pixel_ui.model.component_sampler import ComponentResult
from pixel_ui.postprocess.atlas import AtlasDocument


def _solid_tile(rgb: tuple[int, int, int], size: int = 64) -> Image.Image:
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[2 : size - 2, 2 : size - 2, :3] = rgb
    arr[2 : size - 2, 2 : size - 2, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


class TestAtlasBuilder(unittest.TestCase):
    def test_atlas_document_add_move_swap_pack_padding_and_export(self) -> None:
        doc = AtlasDocument(cols=2, rows=2, tile_size=64, padding=4)
        a = doc.add_item("button", _solid_tile((240, 60, 80)))
        b = doc.add_item("button", _solid_tile((60, 210, 110)))
        c = doc.add_item("frame", _solid_tile((70, 120, 240)), col=1, row=1)

        # Deduplicated naming & expected placement
        self.assertEqual(a.name, "button")
        self.assertEqual(b.name, "button_2")
        self.assertEqual((a.col, a.row), (0, 0))
        self.assertEqual((b.col, b.row), (1, 0))
        self.assertEqual((c.col, c.row), (1, 1))

        # Move to empty cell (0, 1)
        self.assertTrue(doc.move_or_swap(c.uid, 0, 1))
        self.assertEqual((c.col, c.row), (0, 1))

        # Swap occupied cells: swap `a` (0, 0) with `b` (1, 0)
        self.assertTrue(doc.move_or_swap(a.uid, 1, 0))
        self.assertEqual((a.col, a.row), (1, 0))
        self.assertEqual((b.col, b.row), (0, 0))

        # Nudge down moves `b` from (0, 0) -> (0, 1), swapping with `c`
        self.assertTrue(doc.nudge_item(b.uid, 0, 1))
        self.assertEqual((b.col, b.row), (0, 1))
        self.assertEqual((c.col, c.row), (0, 0))

        # Check rendered atlas dimensions with padding=4: 2*64 + 4 = 132
        self.assertEqual(doc.pixel_size(), (132, 132))
        merged = doc.render_atlas()
        self.assertEqual(merged.size, (132, 132))
        self.assertEqual(merged.mode, "RGBA")
        arr = pil_to_rgba_uint8(merged)
        # Cell (0, 0) holds `c` (blue), Cell (1, 0) at x=68 holds `a` (red), Cell (0, 1) at y=68 holds `b` (green)
        self.assertEqual(tuple(int(v) for v in arr[10, 10]), (70, 120, 240, 255))
        self.assertEqual(tuple(int(v) for v in arr[10, 78]), (240, 60, 80, 255))
        self.assertEqual(tuple(int(v) for v in arr[78, 10]), (60, 210, 110, 255))
        # Padding gutter at x=65 must stay transparent
        self.assertEqual(int(arr[10, 65, 3]), 0)
        # Empty cell (1, 1) at (78, 78) stays transparent
        self.assertEqual(int(arr[78, 78, 3]), 0)

        # Auto-expand row when adding 4th & 5th items into a 2x2 grid
        d = doc.add_item("slot", _solid_tile((240, 200, 60)))
        e = doc.add_item("badge", _solid_tile((180, 80, 220)))
        self.assertEqual((d.col, d.row), (1, 1))
        self.assertEqual((e.col, e.row), (0, 2))
        self.assertEqual(doc.rows, 3)

        # Remove 3 items and auto-pack -> trims back to 1 row
        self.assertTrue(doc.remove_item(a.uid))
        self.assertTrue(doc.remove_item(d.uid))
        self.assertTrue(doc.remove_item(e.uid))
        doc.auto_pack(trim_rows=True)
        self.assertEqual(doc.rows, 1)
        self.assertEqual(len(doc.items), 2)

        # Export PNG + JSON manifest and verify coordinates
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # Also verify add_png_files normalizes non-64x64 PNGs
            small_png = t / "small_icon.png"
            _solid_tile((10, 200, 240), size=32).save(small_png)
            imported = doc.add_png_files([small_png])
            self.assertEqual(len(imported), 1)
            self.assertEqual(imported[0].image.size, (64, 64))

            png_p, json_p = doc.export_atlas(t / "my_ui_sheet", write_json=True)
            self.assertTrue(png_p.is_file())
            self.assertIsNotNone(json_p)
            assert json_p is not None
            self.assertTrue(json_p.is_file())

            manifest = json.loads(json_p.read_text(encoding="utf-8"))
            self.assertEqual(manifest["image"], "my_ui_sheet.png")
            self.assertEqual(manifest["count"], 3)
            self.assertEqual(manifest["tile_size"], 64)
            with Image.open(png_p) as exported_im:
                self.assertEqual(exported_im.size, (manifest["atlas_width"], manifest["atlas_height"]))

    def test_gui_atlas_integration_drag_and_drop_and_export(self) -> None:
        import gi

        gi.require_version("Gtk", "3.0")
        from gi.repository import Gtk

        ok, _ = Gtk.init_check([])
        if not ok:
            self.skipTest("No display available for GTK 3 test")

        from pixel_ui.ui.app import PixelUIWindow

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            win = PixelUIWindow(checkpoint_path=t / "missing.pt")
            try:
                self.assertEqual(win.active_timer_ids, [])

                # Simulate generating a 2-state button and sending all parts straight to Atlas Builder
                im_up = _solid_tile((240, 120, 170))
                im_dn = _solid_tile((190, 80, 130))
                btn_res = ComponentResult(
                    component="button",
                    parts={"button_unpressed": im_up, "button_pressed": im_dn},
                    raw_parts={"button_unpressed": im_up, "button_pressed": im_dn},
                )
                self.assertFalse(win._on_generation_complete([btn_res], 0.25, None))
                self.assertTrue(win.send_part_atlas_button.get_sensitive())
                self.assertTrue(win.send_all_atlas_button.get_sensitive())

                sent = win.send_active_set_to_atlas()
                self.assertEqual(sent, 2)
                self.assertIn("(2)", win.tab_atlas_button.get_label())

                # Switch to Atlas Builder tab and simulate mouse drag of tile (0,0) -> (2,1)
                win.switch_tab("atlas")
                self.assertEqual(win.main_stack.get_visible_child_name(), "atlas")

                av = win.atlas_view
                av.zoom = 2
                tile_a = av.doc.item_at(0, 0)
                tile_b = av.doc.item_at(1, 0)
                self.assertIsNotNone(tile_a)
                self.assertIsNotNone(tile_b)
                assert tile_a is not None and tile_b is not None

                # Begin drag at center of cell (0,0) -> drag to cell (2,1) -> draw active drag -> drop
                self.assertTrue(av.begin_drag_at(64.0, 64.0))
                self.assertEqual(av._dragging_uid, tile_a.uid)
                self.assertTrue(av.update_drag_to(2 * 128 + 64.0, 1 * 128 + 64.0))
                self.assertEqual(av._drag_hover_cell, (2, 1))

                # Offscreen Cairo render during active drag must execute cleanly
                surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, 512, 512)
                cr = cairo.Context(surf)
                av._draw_atlas(cr, 512, 512)

                self.assertTrue(av.finish_drag())
                self.assertEqual((tile_a.col, tile_a.row), (2, 1))
                self.assertIsNone(av._dragging_uid)

                # Drag `tile_a` from (2,1) onto `tile_b` at (1,0) -> clean swap
                self.assertTrue(av.begin_drag_at(2 * 128 + 64.0, 1 * 128 + 64.0))
                self.assertTrue(av.update_drag_to(1 * 128 + 64.0, 64.0))
                self.assertTrue(av.finish_drag())
                self.assertEqual((tile_a.col, tile_a.row), (1, 0))
                self.assertEqual((tile_b.col, tile_b.row), (2, 1))

                # Export merged atlas PNG + JSON from AtlasBuilderView
                out_png, out_json = av.export_to_path(t / "merged_ui.png")
                self.assertTrue(out_png.is_file())
                self.assertIsNotNone(out_json)
                assert out_json is not None and out_json.is_file()
            finally:
                win.destroy()


if __name__ == "__main__":
    unittest.main()
