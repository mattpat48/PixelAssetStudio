"""Nearest-Neighbor Cairo Pixel Canvas widget with Checkerboard, Grid, Eyedropper, Split-Wipe, 3x3 Animated Tiling, and 9-Slice Test."""

from __future__ import annotations

from typing import Callable, Optional, Tuple
import cairo
import gi
gi.require_version("Gdk", "3.0")
gi.require_version("Gtk", "3.0")
from gi.repository import Gdk, GLib, Gtk
import numpy as np
from PIL import Image

from ..core.color_space import rgb_to_hex
from ..modules.pattern_forge import compute_seam_error, render_tiled_preview
from ..modules.ui_forge import render_9slice_preview


def pil_to_cairo_surface(img: Image.Image) -> cairo.ImageSurface:
    """
    Convert a PIL RGBA Image to a `cairo.ImageSurface(cairo.FORMAT_ARGB32)`
    with premultiplied BGRA byte layout on little-endian Linux.
    """
    rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    h, w, _ = rgba.shape
    bgra = np.zeros((h, w, 4), dtype=np.uint8)

    alpha = rgba[..., 3:4].astype(np.uint16)
    # Premultiply R, G, B by A and store in B, G, R, A order
    bgra[..., 0] = ((rgba[..., 2:3].astype(np.uint16) * alpha + 127) // 255)[..., 0].astype(np.uint8)
    bgra[..., 1] = ((rgba[..., 1:2].astype(np.uint16) * alpha + 127) // 255)[..., 0].astype(np.uint8)
    bgra[..., 2] = ((rgba[..., 0:1].astype(np.uint16) * alpha + 127) // 255)[..., 0].astype(np.uint8)
    bgra[..., 3] = rgba[..., 3]

    bgra_contig = np.ascontiguousarray(bgra)
    surface = cairo.ImageSurface.create_for_data(
        memoryview(bgra_contig),
        cairo.FORMAT_ARGB32,
        w,
        h,
        w * 4,
    )
    # Keep reference to backing numpy buffer on a wrapper or copy onto an owned Cairo surface
    owned = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    cr = cairo.Context(owned)
    cr.set_source_surface(surface, 0, 0)
    cr.paint()
    return owned


class PixelCanvas(Gtk.Box):
    """
    Reusable pixel-perfect preview widget featuring:
      - Surgical `cairo.FILTER_NEAREST` zoom (1x..16x) and mouse drag panning
      - Checkerboard transparency background & optional Pixel Grid overlay
      - Eyedropper color picking on left-click
      - Preview modes:
          * "single": Single asset + optional 9-slice guide lines
          * "tile_3x3": 3x3 Seamless Tiling + Auto-Scroll animation & Staggered mode
          * "split_wipe": Before / After interactive split-wipe comparison
          * "slice9_test": Interactive 9-slice live stretching with Width/Height sliders
    """

    def __init__(
        self,
        on_color_picked: Optional[Callable[[Tuple[int, int, int], str], None]] = None,
    ) -> None:
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=6)

        self.on_color_picked = on_color_picked
        self._image: Image.Image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        self._before_image: Optional[Image.Image] = None
        self._display_image: Image.Image = self._image
        self._surface: Optional[cairo.ImageSurface] = None
        self._before_surface: Optional[cairo.ImageSurface] = None

        self.zoom: float = 4.0
        self.pan_x: float = 0.0
        self.pan_y: float = 0.0
        self.show_checker: bool = True
        self.show_grid: bool = True
        self.show_slice9_guides: bool = False
        self.preview_mode: str = "single"  # "single", "tile_3x3", "split_wipe", "slice9_test"

        # Special mode state
        self.split_ratio: float = 0.5
        self._dragging_split: bool = False
        self._dragging_pan: bool = False
        self._drag_start_x: float = 0.0
        self._drag_start_y: float = 0.0
        self._pan_start_x: float = 0.0
        self._pan_start_y: float = 0.0

        self.slice9: Optional[Tuple[int, int, int, int]] = None
        self.frame_count: int = 1
        self.slice9_test_w: int = 180
        self.slice9_test_h: int = 90

        self.tile_staggered: bool = False
        self.tile_autoscroll: bool = False
        self._scroll_ox: int = 0
        self._scroll_oy: int = 0
        self._anim_timer_id: Optional[int] = None

        self._palette_limit: int = 32
        self._eyedrop_color: Optional[Tuple[int, int, int]] = None

        self._build_ui()
        self.set_image(self._image)

    def _build_ui(self) -> None:
        # Top toolbar
        toolbar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        toolbar.set_margin_start(4)
        toolbar.set_margin_end(4)

        lbl_zoom = Gtk.Label(label="Zoom:")
        toolbar.pack_start(lbl_zoom, False, False, 0)

        self.zoom_combo = Gtk.ComboBoxText()
        for z_str in ("1x", "2x", "3x", "4x", "6x", "8x", "12x", "16x"):
            self.zoom_combo.append_text(z_str)
        self.zoom_combo.set_active(3)  # 4x
        self.zoom_combo.connect("changed", self._on_zoom_combo_changed)
        toolbar.pack_start(self.zoom_combo, False, False, 0)

        btn_reset = Gtk.Button(label="Center")
        btn_reset.connect("clicked", self._on_reset_view)
        toolbar.pack_start(btn_reset, False, False, 0)

        self.chk_grid = Gtk.CheckButton(label="Grid")
        self.chk_grid.set_active(True)
        self.chk_grid.connect("toggled", self._on_toggle_grid)
        toolbar.pack_start(self.chk_grid, False, False, 0)

        self.chk_checker = Gtk.CheckButton(label="Checker")
        self.chk_checker.set_active(True)
        self.chk_checker.connect("toggled", self._on_toggle_checker)
        toolbar.pack_start(self.chk_checker, False, False, 0)

        lbl_mode = Gtk.Label(label="Mode:")
        toolbar.pack_start(lbl_mode, False, False, 4)

        self.mode_combo = Gtk.ComboBoxText()
        self.mode_combo.append("single", "Single")
        self.mode_combo.append("tile_3x3", "3x3 Seamless")
        self.mode_combo.append("split_wipe", "Before / After Split")
        self.mode_combo.append("slice9_test", "9-Slice Test")
        self.mode_combo.set_active_id("single")
        self.mode_combo.connect("changed", self._on_mode_changed)
        toolbar.pack_start(self.mode_combo, False, False, 0)

        self.chk_autoscroll = Gtk.CheckButton(label="Auto-Scroll")
        self.chk_autoscroll.connect("toggled", self._on_toggle_autoscroll)
        toolbar.pack_start(self.chk_autoscroll, False, False, 0)

        self.chk_stagger = Gtk.CheckButton(label="Staggered")
        self.chk_stagger.connect("toggled", self._on_toggle_stagger)
        toolbar.pack_start(self.chk_stagger, False, False, 0)

        self.pack_start(toolbar, False, False, 0)

        # Interactive 9-slice test bar (shown in slice9_test mode)
        self.slice9_bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.slice9_bar.set_margin_start(6)
        self.slice9_bar.set_margin_end(6)

        self.slice9_bar.pack_start(Gtk.Label(label="9-Slice Stretch W:"), False, False, 0)
        self.scale_s9_w = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 48, 420, 4)
        self.scale_s9_w.set_value(self.slice9_test_w)
        self.scale_s9_w.set_hexpand(True)
        self.scale_s9_w.connect("value-changed", self._on_slice9_slider_changed)
        self.slice9_bar.pack_start(self.scale_s9_w, True, True, 0)

        self.slice9_bar.pack_start(Gtk.Label(label="Stretch H:"), False, False, 0)
        self.scale_s9_h = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 32, 320, 4)
        self.scale_s9_h.set_value(self.slice9_test_h)
        self.scale_s9_h.set_hexpand(True)
        self.scale_s9_h.connect("value-changed", self._on_slice9_slider_changed)
        self.slice9_bar.pack_start(self.scale_s9_h, True, True, 0)

        self.pack_start(self.slice9_bar, False, False, 0)

        # DrawingArea
        self.drawing_area = Gtk.DrawingArea()
        self.drawing_area.set_size_request(420, 380)
        self.drawing_area.set_hexpand(True)
        self.drawing_area.set_vexpand(True)
        self.drawing_area.add_events(
            Gdk.EventMask.BUTTON_PRESS_MASK
            | Gdk.EventMask.BUTTON_RELEASE_MASK
            | Gdk.EventMask.POINTER_MOTION_MASK
            | Gdk.EventMask.SCROLL_MASK
        )
        self.drawing_area.connect("draw", self._on_draw)
        self.drawing_area.connect("button-press-event", self._on_button_press)
        self.drawing_area.connect("button-release-event", self._on_button_release)
        self.drawing_area.connect("motion-notify-event", self._on_motion_notify)
        self.drawing_area.connect("scroll-event", self._on_scroll)
        self.pack_start(self.drawing_area, True, True, 0)

        # Footer info bar
        footer = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        footer.set_margin_start(6)
        footer.set_margin_end(6)

        self.info_label = Gtk.Label(label="Info: 64x64 | Colors: 0")
        self.info_label.set_xalign(0.0)
        footer.pack_start(self.info_label, True, True, 0)

        self.seam_badge = Gtk.Label(label="SEAMLESS 100% (0.0)")
        self.seam_badge.get_style_context().add_class("seamless-badge-ok")
        footer.pack_end(self.seam_badge, False, False, 0)

        self.pack_start(footer, False, False, 0)

    def set_preview_mode(self, mode: str) -> None:
        if mode in {"single", "tile_3x3", "split_wipe", "slice9_test"}:
            self.preview_mode = mode
            self.mode_combo.set_active_id(mode)
            self._rebuild_surfaces()
            self.drawing_area.queue_draw()

    def set_image(
        self,
        img: Image.Image,
        before_img: Optional[Image.Image] = None,
        slice9: Optional[Tuple[int, int, int, int]] = None,
        frame_count: int = 1,
        palette_limit: int = 32,
    ) -> None:
        """Update the displayed pixel-art image and optional metadata overlays."""
        self._image = img.convert("RGBA")
        self._before_image = before_img.convert("RGBA") if before_img is not None else None
        self.slice9 = slice9
        self.frame_count = max(1, int(frame_count))
        self._palette_limit = max(1, int(palette_limit))

        self._rebuild_surfaces()
        self._update_info_bar()
        self.drawing_area.queue_draw()

    def _rebuild_surfaces(self) -> None:
        if self.preview_mode == "tile_3x3":
            self._display_image = render_tiled_preview(
                self._image,
                grid_x=3,
                grid_y=3,
                offset_x=self._scroll_ox,
                offset_y=self._scroll_oy,
                staggered=self.tile_staggered,
            )
            self._before_surface = None
        elif self.preview_mode == "slice9_test":
            fw = max(1, self._image.width // max(1, self.frame_count))
            fh = max(1, self._image.height)
            eff_slice9 = self.slice9 or (
                max(1, fw // 4),
                max(1, fh // 4),
                max(1, fw // 4),
                max(1, fh // 4),
            )
            self._display_image = render_9slice_preview(
                self._image,
                slice9=eff_slice9,
                target_w=self.slice9_test_w,
                target_h=self.slice9_test_h,
                frame_count=self.frame_count,
            )
            self._before_surface = None
        else:
            self._display_image = self._image
            if self.preview_mode == "split_wipe" and self._before_image is not None:
                resample_nearest = getattr(Image, "Resampling", Image).NEAREST
                bef_resized = self._before_image.resize(self._image.size, resample=resample_nearest)
                self._before_surface = pil_to_cairo_surface(bef_resized)
            else:
                self._before_surface = None

        self._surface = pil_to_cairo_surface(self._display_image)

    def _update_info_bar(self) -> None:
        w, h = self._image.size
        rgba = np.asarray(self._image, dtype=np.uint8)
        opaque = rgba[..., 3] > 0
        num_colors = int(np.unique(rgba[opaque][:, :3], axis=0).shape[0]) if np.any(opaque) else 0

        picked_str = ""
        if self._eyedrop_color is not None:
            picked_str = f" | Picked: {rgb_to_hex(self._eyedrop_color)} {self._eyedrop_color}"

        s9_str = ""
        if self.slice9 is not None:
            s9_str = f" | 9-Slice: {list(self.slice9)}"

        self.info_label.set_text(
            f"Size: {w}×{h}px | Colors: {num_colors}/{self._palette_limit}{s9_str}{picked_str}"
        )

        seam_err = compute_seam_error(self._image)
        ctx = self.seam_badge.get_style_context()
        if seam_err == 0.0:
            self.seam_badge.set_text("SEAMLESS 100% (0.0)")
            ctx.remove_class("seamless-badge-warn")
            ctx.add_class("seamless-badge-ok")
        else:
            self.seam_badge.set_text(f"Seam ΔE: {seam_err:.2f}")
            ctx.remove_class("seamless-badge-ok")
            ctx.add_class("seamless-badge-warn")

    def _get_image_origin(self) -> Tuple[float, float, float, float]:
        alloc = self.drawing_area.get_allocation()
        cw = float(max(1, alloc.width))
        ch = float(max(1, alloc.height))
        iw, ih = self._display_image.size
        dw = iw * self.zoom
        dh = ih * self.zoom
        ox = (cw - dw) * 0.5 + self.pan_x
        oy = (ch - dh) * 0.5 + self.pan_y
        return (ox, oy, dw, dh)

    def _on_draw(self, widget: Gtk.DrawingArea, cr: cairo.Context) -> bool:
        alloc = widget.get_allocation()
        cw, ch = alloc.width, alloc.height

        # Dark background fill
        cr.set_source_rgb(0.09, 0.08, 0.12)
        cr.paint()

        if self._surface is None:
            return False

        ox, oy, dw, dh = self._get_image_origin()
        iw, ih = self._display_image.size

        # 1. Checkerboard background inside image rect
        if self.show_checker:
            cr.save()
            cr.rectangle(ox, oy, dw, dh)
            cr.clip()
            cell = 12
            cols = int(dw // cell) + 2
            rows = int(dh // cell) + 2
            for r in range(rows):
                for c in range(cols):
                    if (r + c) % 2 == 0:
                        cr.set_source_rgb(0.22, 0.20, 0.27)
                    else:
                        cr.set_source_rgb(0.16, 0.14, 0.20)
                    cr.rectangle(ox + c * cell, oy + r * cell, cell, cell)
                    cr.fill()
            cr.restore()

        # 2. Render image surface with surgical FILTER_NEAREST
        cr.save()
        cr.translate(ox, oy)
        cr.scale(self.zoom, self.zoom)
        cr.set_source_surface(self._surface, 0, 0)
        cr.get_source().set_filter(cairo.FILTER_NEAREST)
        cr.paint()
        cr.restore()

        # 3. Before / After Split Wipe overlay
        if self.preview_mode == "split_wipe" and self._before_surface is not None:
            split_x = ox + dw * self.split_ratio
            cr.save()
            cr.rectangle(ox, oy, dw * self.split_ratio, dh)
            cr.clip()
            cr.translate(ox, oy)
            cr.scale(self.zoom, self.zoom)
            cr.set_source_surface(self._before_surface, 0, 0)
            cr.get_source().set_filter(cairo.FILTER_NEAREST)
            cr.paint()
            cr.restore()

            # Divider line & handle
            cr.set_source_rgb(1.0, 0.6, 0.76)
            cr.set_line_width(2.0)
            cr.move_to(split_x, oy)
            cr.line_to(split_x, oy + dh)
            cr.stroke()

            cr.arc(split_x, oy + dh * 0.5, 7.0, 0, 2 * np.pi)
            cr.fill()

        # 4. Pixel Grid overlay at zoom >= 4x
        if self.show_grid and self.zoom >= 4.0:
            cr.save()
            cr.set_source_rgba(1.0, 1.0, 1.0, 0.12)
            cr.set_line_width(1.0)
            for x in range(iw + 1):
                px = round(ox + x * self.zoom) + 0.5
                cr.move_to(px, oy)
                cr.line_to(px, oy + dh)
            for y in range(ih + 1):
                py = round(oy + y * self.zoom) + 0.5
                cr.move_to(ox, py)
                cr.line_to(ox + dw, py)
            cr.stroke()
            cr.restore()

        # 5. 9-Slice inset guides overlay
        if self.show_slice9_guides and self.slice9 is not None and self.preview_mode == "single":
            left, top, right, bottom = self.slice9
            fw = iw // max(1, self.frame_count)
            fh = ih
            cr.save()
            cr.set_source_rgba(0.32, 0.88, 1.0, 0.85)
            cr.set_dash([4.0, 4.0])
            cr.set_line_width(1.5)
            for gx in (left, fw - right):
                px = ox + gx * self.zoom
                cr.move_to(px, oy)
                cr.line_to(px, oy + dh)
            for gy in (top, fh - bottom):
                py = oy + gy * self.zoom
                cr.move_to(ox, py)
                cr.line_to(ox + fw * self.zoom, py)
            cr.stroke()
            cr.restore()

        # Outer canvas frame border
        cr.set_source_rgba(0.55, 0.45, 0.70, 0.6)
        cr.set_line_width(1.0)
        cr.rectangle(ox, oy, dw, dh)
        cr.stroke()
        return False

    def _on_button_press(self, widget: Gtk.DrawingArea, event: Gdk.EventButton) -> bool:
        ox, oy, dw, dh = self._get_image_origin()

        if event.button == 1:
            if self.preview_mode == "split_wipe" and self._before_surface is not None:
                split_x = ox + dw * self.split_ratio
                if abs(event.x - split_x) <= 14.0:
                    self._dragging_split = True
                    return True

            # Eyedropper sample if clicking inside image bounds
            ix = int((event.x - ox) // self.zoom)
            iy = int((event.y - oy) // self.zoom)
            iw, ih = self._display_image.size
            if 0 <= ix < iw and 0 <= iy < ih:
                r, g, b, a = self._display_image.getpixel((ix, iy))
                if a > 0:
                    self._eyedrop_color = (int(r), int(g), int(b))
                    self._update_info_bar()
                    if self.on_color_picked is not None:
                        self.on_color_picked(self._eyedrop_color, rgb_to_hex(self._eyedrop_color))
                    return True

        # Pan with middle click, right click, or left click outside opaque pixels / split handle
        if event.button in (1, 2, 3):
            self._dragging_pan = True
            self._drag_start_x = event.x
            self._drag_start_y = event.y
            self._pan_start_x = self.pan_x
            self._pan_start_y = self.pan_y
            return True

        return False

    def _on_button_release(self, widget: Gtk.DrawingArea, event: Gdk.EventButton) -> bool:
        self._dragging_split = False
        self._dragging_pan = False
        return False

    def _on_motion_notify(self, widget: Gtk.DrawingArea, event: Gdk.EventMotion) -> bool:
        if self._dragging_split:
            ox, _, dw, _ = self._get_image_origin()
            if dw > 1:
                self.split_ratio = float(np.clip((event.x - ox) / dw, 0.02, 0.98))
                self.drawing_area.queue_draw()
            return True

        if self._dragging_pan:
            self.pan_x = self._pan_start_x + (event.x - self._drag_start_x)
            self.pan_y = self._pan_start_y + (event.y - self._drag_start_y)
            self.drawing_area.queue_draw()
            return True

        return False

    def _on_scroll(self, widget: Gtk.DrawingArea, event: Gdk.EventScroll) -> bool:
        zoom_steps = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0]
        cur_idx = int(np.argmin([abs(z - self.zoom) for z in zoom_steps]))

        if event.direction == Gdk.ScrollDirection.UP:
            new_idx = min(len(zoom_steps) - 1, cur_idx + 1)
        elif event.direction == Gdk.ScrollDirection.DOWN:
            new_idx = max(0, cur_idx - 1)
        else:
            return False

        self.zoom = zoom_steps[new_idx]
        self.zoom_combo.set_active(new_idx)
        self.drawing_area.queue_draw()
        return True

    def _on_zoom_combo_changed(self, combo: Gtk.ComboBoxText) -> None:
        txt = combo.get_active_text()
        if txt and txt.endswith("x"):
            try:
                self.zoom = float(int(txt[:-1]))
                self.drawing_area.queue_draw()
            except ValueError:
                pass

    def _on_reset_view(self, _btn: Gtk.Button) -> None:
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.drawing_area.queue_draw()

    def _on_toggle_grid(self, chk: Gtk.CheckButton) -> None:
        self.show_grid = chk.get_active()
        self.drawing_area.queue_draw()

    def _on_toggle_checker(self, chk: Gtk.CheckButton) -> None:
        self.show_checker = chk.get_active()
        self.drawing_area.queue_draw()

    def _on_mode_changed(self, combo: Gtk.ComboBoxText) -> None:
        mode = combo.get_active_id() or "single"
        self.preview_mode = mode
        self._rebuild_surfaces()
        self.drawing_area.queue_draw()

    def _on_slice9_slider_changed(self, _scale: Gtk.Range) -> None:
        self.slice9_test_w = int(self.scale_s9_w.get_value())
        self.slice9_test_h = int(self.scale_s9_h.get_value())
        if self.preview_mode != "slice9_test":
            self.set_preview_mode("slice9_test")
        else:
            self._rebuild_surfaces()
            self.drawing_area.queue_draw()

    def _on_toggle_stagger(self, chk: Gtk.CheckButton) -> None:
        self.tile_staggered = chk.get_active()
        if self.preview_mode == "tile_3x3":
            self._rebuild_surfaces()
            self.drawing_area.queue_draw()

    def _on_toggle_autoscroll(self, chk: Gtk.CheckButton) -> None:
        self.tile_autoscroll = chk.get_active()
        if self.tile_autoscroll:
            if self.preview_mode != "tile_3x3":
                self.set_preview_mode("tile_3x3")
            if self._anim_timer_id is None:
                self._anim_timer_id = GLib.timeout_add(60, self._tick_autoscroll)
        else:
            if self._anim_timer_id is not None:
                GLib.source_remove(self._anim_timer_id)
                self._anim_timer_id = None
            self._scroll_ox = 0
            self._scroll_oy = 0
            self._rebuild_surfaces()
            self.drawing_area.queue_draw()

    def _tick_autoscroll(self) -> bool:
        if not self.tile_autoscroll:
            self._anim_timer_id = None
            return False
        w, h = self._image.size
        self._scroll_ox = (self._scroll_ox + 1) % max(1, w)
        self._scroll_oy = (self._scroll_oy + 1) % max(1, h)
        if self.preview_mode == "tile_3x3":
            self._rebuild_surfaces()
            self.drawing_area.queue_draw()
        return True
