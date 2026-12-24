"""Interactive GTK 3 Atlas Builder view with live drag-and-drop 64x64 tile arrangement."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import cairo
import gi
from PIL import Image

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gdk, Gtk  # noqa: E402

from pixel_ui.postprocess.atlas import AtlasDocument, AtlasItem  # noqa: E402
from pixel_ui.ui.cairo_utils import (  # noqa: E402
    build_checkerboard_pattern,
    pil_rgba_to_cairo_surface,
)


class AtlasBuilderView(Gtk.Box):
    """Interactive 64x64 UI sprite-atlas composer with live drag-and-drop preview and PNG/JSON export."""

    def __init__(
        self,
        parent_window: Optional[Gtk.Window] = None,
        on_change: Optional[Callable[[int], None]] = None,
    ) -> None:
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        self._parent_window = parent_window
        self._on_change = on_change

        self.doc = AtlasDocument(cols=4, rows=4, tile_size=64, padding=0)
        self._surfaces: Dict[int, cairo.ImageSurface] = {}
        self.selected_uid: Optional[int] = None
        self.zoom: int = 2
        self.show_grid: bool = True

        # Interactive drag state (zero background timers; redraws only on mouse motion while dragging)
        self._dragging_uid: Optional[int] = None
        self._drag_pointer_xy: Tuple[float, float] = (0.0, 0.0)
        self._drag_grab_offset: Tuple[float, float] = (0.0, 0.0)
        self._drag_hover_cell: Optional[Tuple[int, int]] = None
        self._syncing_controls: bool = False

        self._checker = build_checkerboard_pattern(tile_px=8)
        self._build_ui()
        self._refresh_canvas_size()
        self._refresh_inspector()

    def _build_ui(self) -> None:
        # 1. Compact grid & zoom toolbar
        toolbar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        toolbar.get_style_context().add_class("studio-card")

        toolbar.pack_start(Gtk.Label(label="Cols:"), False, False, 0)
        self.cols_spin = Gtk.SpinButton.new_with_range(1, 16, 1)
        self.cols_spin.set_digits(0)
        self.cols_spin.set_value(self.doc.cols)
        self.cols_spin.connect("value-changed", self._on_grid_changed)
        toolbar.pack_start(self.cols_spin, False, False, 0)

        toolbar.pack_start(Gtk.Label(label="Rows:"), False, False, 0)
        self.rows_spin = Gtk.SpinButton.new_with_range(1, 16, 1)
        self.rows_spin.set_digits(0)
        self.rows_spin.set_value(self.doc.rows)
        self.rows_spin.connect("value-changed", self._on_grid_changed)
        toolbar.pack_start(self.rows_spin, False, False, 0)

        toolbar.pack_start(Gtk.Label(label="Pad (px):"), False, False, 0)
        self.pad_spin = Gtk.SpinButton.new_with_range(0, 16, 1)
        self.pad_spin.set_digits(0)
        self.pad_spin.set_value(self.doc.padding)
        self.pad_spin.connect("value-changed", self._on_padding_changed)
        toolbar.pack_start(self.pad_spin, False, False, 0)

        toolbar.pack_start(Gtk.Label(label="Zoom:"), False, False, 4)
        self.zoom_combo = Gtk.ComboBoxText()
        for z_val in ("1x", "2x", "3x", "4x"):
            self.zoom_combo.append(z_val, z_val)
        self.zoom_combo.set_active_id("2x")
        self.zoom_combo.connect("changed", self._on_zoom_changed)
        toolbar.pack_start(self.zoom_combo, False, False, 0)

        self.grid_check = Gtk.CheckButton(label="Grid")
        self.grid_check.set_active(True)
        self.grid_check.connect("toggled", self._on_grid_toggle)
        toolbar.pack_start(self.grid_check, False, False, 4)

        self.atlas_size_badge = Gtk.Label(label="Atlas: 256×256 px · 0 tiles")
        self.atlas_size_badge.get_style_context().add_class("status-pill")
        toolbar.pack_end(self.atlas_size_badge, False, False, 0)

        self.pack_start(toolbar, False, False, 0)

        # 2. Main 2-column body: Interactive Merged Preview Canvas | Inspector & Export Card
        body = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        body.set_vexpand(True)
        body.set_hexpand(True)

        # Left: Scrollable live drag-and-drop atlas canvas
        canvas_col = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        canvas_col.set_hexpand(True)
        canvas_col.set_vexpand(True)

        hint = Gtk.Label(
            label="Drag any 64×64 tile on the preview to move or swap cells. "
            "Green = empty cell, Gold = swap."
        )
        hint.set_xalign(0.0)
        hint.get_style_context().add_class("muted-label")
        canvas_col.pack_start(hint, False, False, 0)

        self.scrolled = Gtk.ScrolledWindow()
        self.scrolled.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.AUTOMATIC)
        self.scrolled.set_hexpand(True)
        self.scrolled.set_vexpand(True)

        self.canvas = Gtk.DrawingArea()
        self.canvas.set_halign(Gtk.Align.CENTER)
        self.canvas.set_valign(Gtk.Align.CENTER)
        self.canvas.add_events(
            Gdk.EventMask.BUTTON_PRESS_MASK
            | Gdk.EventMask.BUTTON_RELEASE_MASK
            | Gdk.EventMask.POINTER_MOTION_MASK
        )
        self.canvas.connect("draw", self._on_draw)
        self.canvas.connect("button-press-event", self._on_button_press)
        self.canvas.connect("motion-notify-event", self._on_motion_notify)
        self.canvas.connect("button-release-event", self._on_button_release)

        self.scrolled.add(self.canvas)
        canvas_col.pack_start(self.scrolled, True, True, 0)
        body.pack_start(canvas_col, True, True, 0)

        # Right: Compact Inspector & Import/Export sidebar
        side = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        side.set_size_request(248, -1)

        # Card A: Add Assets
        add_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        add_card.get_style_context().add_class("studio-card")
        lbl_add = Gtk.Label(label="ASSETS")
        lbl_add.set_xalign(0.0)
        lbl_add.get_style_context().add_class("card-title")
        add_card.pack_start(lbl_add, False, False, 0)

        self.add_pngs_button = Gtk.Button(label="+ Add 64x64 PNG(s)...")
        self.add_pngs_button.get_style_context().add_class("accent-action")
        self.add_pngs_button.connect("clicked", self._on_add_pngs_clicked)
        add_card.pack_start(self.add_pngs_button, False, False, 0)

        pack_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        self.auto_pack_button = Gtk.Button(label="Auto-Pack")
        self.auto_pack_button.set_tooltip_text("Compact all tiles in reading order & trim empty rows")
        self.auto_pack_button.connect("clicked", self._on_auto_pack_clicked)

        self.clear_button = Gtk.Button(label="Clear All")
        self.clear_button.get_style_context().add_class("danger-action")
        self.clear_button.connect("clicked", self._on_clear_clicked)

        pack_row.pack_start(self.auto_pack_button, True, True, 0)
        pack_row.pack_start(self.clear_button, True, True, 0)
        add_card.pack_start(pack_row, False, False, 0)
        side.pack_start(add_card, False, False, 0)

        # Card B: Selected Tile Inspector & Move Pad
        sel_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        sel_card.get_style_context().add_class("studio-card")
        lbl_sel = Gtk.Label(label="SELECTED TILE")
        lbl_sel.set_xalign(0.0)
        lbl_sel.get_style_context().add_class("card-title")
        sel_card.pack_start(lbl_sel, False, False, 0)

        self.tile_pos_label = Gtk.Label(label="No tile selected")
        self.tile_pos_label.set_xalign(0.0)
        self.tile_pos_label.get_style_context().add_class("muted-label")
        sel_card.pack_start(self.tile_pos_label, False, False, 0)

        name_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=4)
        self.tile_name_entry = Gtk.Entry()
        self.tile_name_entry.set_placeholder_text("sprite_name")
        self.tile_name_entry.set_sensitive(False)
        self.tile_name_entry.connect("activate", self._on_rename_applied)
        self.tile_name_entry.connect("focus-out-event", self._on_rename_focus_out)
        name_row.pack_start(self.tile_name_entry, True, True, 0)
        sel_card.pack_start(name_row, False, False, 0)

        # D-pad for 1-click cell nudging / swapping
        nudge_grid = Gtk.Grid()
        nudge_grid.set_row_spacing(4)
        nudge_grid.set_column_spacing(4)
        nudge_grid.set_halign(Gtk.Align.CENTER)

        self.btn_up = Gtk.Button(label="▲")
        self.btn_left = Gtk.Button(label="◀")
        self.btn_right = Gtk.Button(label="▶")
        self.btn_down = Gtk.Button(label="▼")
        for btn, (dc, dr) in (
            (self.btn_up, (0, -1)),
            (self.btn_left, (-1, 0)),
            (self.btn_right, (1, 0)),
            (self.btn_down, (0, 1)),
        ):
            btn.set_size_request(38, 28)
            btn.connect("clicked", self._on_nudge_clicked, dc, dr)
        nudge_grid.attach(self.btn_up, 1, 0, 1, 1)
        nudge_grid.attach(self.btn_left, 0, 1, 1, 1)
        nudge_grid.attach(self.btn_right, 2, 1, 1, 1)
        nudge_grid.attach(self.btn_down, 1, 2, 1, 1)
        sel_card.pack_start(nudge_grid, False, False, 2)

        tile_ops = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        self.dup_button = Gtk.Button(label="Duplicate")
        self.dup_button.connect("clicked", self._on_duplicate_clicked)
        self.remove_button = Gtk.Button(label="Remove")
        self.remove_button.get_style_context().add_class("danger-action")
        self.remove_button.connect("clicked", self._on_remove_clicked)
        tile_ops.pack_start(self.dup_button, True, True, 0)
        tile_ops.pack_start(self.remove_button, True, True, 0)
        sel_card.pack_start(tile_ops, False, False, 0)
        side.pack_start(sel_card, False, False, 0)

        # Card C: Export Merged Atlas
        exp_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        exp_card.get_style_context().add_class("studio-card")
        lbl_exp = Gtk.Label(label="EXPORT ATLAS")
        lbl_exp.set_xalign(0.0)
        lbl_exp.get_style_context().add_class("card-title")
        exp_card.pack_start(lbl_exp, False, False, 0)

        self.export_json_check = Gtk.CheckButton(label="Export JSON Coordinates")
        self.export_json_check.set_active(True)
        exp_card.pack_start(self.export_json_check, False, False, 0)

        self.export_atlas_button = Gtk.Button(label="Export Atlas PNG...")
        self.export_atlas_button.set_size_request(-1, 36)
        self.export_atlas_button.get_style_context().add_class("primary-action")
        self.export_atlas_button.connect("clicked", self._on_export_clicked)
        exp_card.pack_start(self.export_atlas_button, False, False, 0)

        self.status_label = Gtk.Label(label="Add PNGs or send assets from Generator")
        self.status_label.set_xalign(0.0)
        self.status_label.set_line_wrap(True)
        self.status_label.set_max_width_chars(28)
        self.status_label.get_style_context().add_class("muted-label")
        exp_card.pack_start(self.status_label, False, False, 0)
        side.pack_end(exp_card, False, False, 0)

        body.pack_end(side, False, False, 0)
        self.pack_start(body, True, True, 0)

    # ---- Public API used by PixelUIWindow & tests ----

    def add_tile(self, name: str, image: Image.Image) -> AtlasItem:
        """Add a 64x64 RGBA PIL Image into the next free atlas cell."""
        item = self.doc.add_item(name=name, image=image)
        self._surfaces[item.uid] = pil_rgba_to_cairo_surface(item.image)
        self.selected_uid = item.uid
        self._sync_spin_values()
        self._refresh_canvas_size()
        self._refresh_inspector()
        self._notify_changed()
        self.status_label.set_text(f"Added '{item.name}' at ({item.col}, {item.row})")
        return item

    def add_tiles(self, named_images: Sequence[Tuple[str, Image.Image]]) -> List[AtlasItem]:
        added: List[AtlasItem] = []
        for name, img in named_images:
            item = self.doc.add_item(name=name, image=img)
            self._surfaces[item.uid] = pil_rgba_to_cairo_surface(item.image)
            added.append(item)
        if added:
            self.selected_uid = added[-1].uid
            self._sync_spin_values()
            self._refresh_canvas_size()
            self._refresh_inspector()
            self._notify_changed()
            self.status_label.set_text(f"Added {len(added)} tile(s) to atlas")
        return added

    def add_png_files(self, paths: Sequence[Union[str, Path]]) -> List[AtlasItem]:
        added = self.doc.add_png_files(paths)
        for item in added:
            self._surfaces[item.uid] = pil_rgba_to_cairo_surface(item.image)
        if added:
            self.selected_uid = added[-1].uid
            self._sync_spin_values()
            self._refresh_canvas_size()
            self._refresh_inspector()
            self._notify_changed()
            self.status_label.set_text(f"Imported {len(added)} PNG(s)")
        return added

    def export_to_path(self, output_path: Union[str, Path]) -> Tuple[Path, Optional[Path]]:
        write_json = bool(self.export_json_check.get_active())
        png_p, json_p = self.doc.export_atlas(output_path, write_json=write_json)
        msg = f"Saved {png_p.name}" + (f" + {json_p.name}" if json_p else "")
        self.status_label.set_text(msg)
        return (png_p, json_p)

    # ---- Internal UI synchronization ----

    def _notify_changed(self) -> None:
        if self._on_change is not None:
            self._on_change(len(self.doc.items))

    def _sync_spin_values(self) -> None:
        self._syncing_controls = True
        try:
            self.cols_spin.set_value(self.doc.cols)
            self.rows_spin.set_value(self.doc.rows)
            self.pad_spin.set_value(self.doc.padding)
        finally:
            self._syncing_controls = False

    def _refresh_canvas_size(self) -> None:
        w, h = self.doc.pixel_size()
        disp_w = max(128, w * self.zoom)
        disp_h = max(128, h * self.zoom)
        self.canvas.set_size_request(disp_w, disp_h)
        self.atlas_size_badge.set_text(f"Atlas: {w}×{h} px · {len(self.doc.items)} tile(s)")
        self.canvas.queue_draw()

    def _refresh_inspector(self) -> None:
        item = self.doc.get_item(self.selected_uid) if self.selected_uid is not None else None
        has_sel = item is not None
        has_any = bool(self.doc.items)

        self.tile_name_entry.set_sensitive(has_sel)
        for btn in (self.btn_up, self.btn_down, self.btn_left, self.btn_right, self.dup_button, self.remove_button):
            btn.set_sensitive(has_sel)
        self.auto_pack_button.set_sensitive(has_any)
        self.clear_button.set_sensitive(has_any)
        self.export_atlas_button.set_sensitive(has_any)

        if item is not None:
            x, y, _, _ = self.doc.cell_rect(item.col, item.row)
            self.tile_pos_label.set_text(f"Cell ({item.col}, {item.row}) · Pixel ({x}, {y})")
            if self.tile_name_entry.get_text() != item.name:
                self.tile_name_entry.set_text(item.name)
        else:
            self.tile_pos_label.set_text("Click a tile to select or drag it")
            self.tile_name_entry.set_text("")

        w, h = self.doc.pixel_size()
        self.atlas_size_badge.set_text(f"Atlas: {w}×{h} px · {len(self.doc.items)} tile(s)")

    # ---- Cairo Rendering (Zero timers, strict FILTER_NEAREST) ----

    def _draw_atlas(self, cr: cairo.Context, width: int, height: int) -> bool:
        aw, ah = self.doc.pixel_size()
        z = float(self.zoom)
        disp_w = aw * z
        disp_h = ah * z

        # Dark surround
        cr.set_source_rgb(0.07, 0.08, 0.11)
        cr.rectangle(0, 0, width, height)
        cr.fill()

        # Checkerboard under exact atlas bounds
        cr.save()
        cr.rectangle(0, 0, disp_w, disp_h)
        cr.clip()
        cr.set_source(self._checker)
        cr.paint()
        cr.restore()

        # Draw all non-dragged tiles (dragged tile stays dimmed at origin, drawn floating on top)
        for item in self.doc.items:
            surf = self._surfaces.get(item.uid)
            if surf is None:
                continue
            x, y, _, _ = self.doc.cell_rect(item.col, item.row)
            cr.save()
            cr.scale(z, z)
            cr.set_source_surface(surf, x, y)
            cr.get_source().set_filter(cairo.FILTER_NEAREST)
            if item.uid == self._dragging_uid:
                cr.paint_with_alpha(0.28)
            else:
                cr.paint()
            cr.restore()

        # Grid overlay
        if self.show_grid:
            cr.save()
            cr.set_source_rgba(0.65, 0.72, 0.90, 0.25)
            cr.set_line_width(1.0)
            for r in range(self.doc.rows):
                for c in range(self.doc.cols):
                    x, y, sw, sh = self.doc.cell_rect(c, r)
                    cr.rectangle(x * z + 0.5, y * z + 0.5, sw * z - 1.0, sh * z - 1.0)
            cr.stroke()
            cr.restore()

        # Selected tile highlight border
        if self.selected_uid is not None and self._dragging_uid is None:
            sel = self.doc.get_item(self.selected_uid)
            if sel is not None:
                x, y, sw, sh = self.doc.cell_rect(sel.col, sel.row)
                cr.save()
                cr.set_source_rgba(0.45, 0.56, 1.0, 0.95)
                cr.set_line_width(2.0)
                cr.rectangle(x * z + 1.0, y * z + 1.0, sw * z - 2.0, sh * z - 2.0)
                cr.stroke()
                cr.restore()

        # Active drag destination highlight + live floating tile preview under cursor
        if self._dragging_uid is not None:
            if self._drag_hover_cell is not None:
                hc, hr = self._drag_hover_cell
                hx, hy, hsw, hsh = self.doc.cell_rect(hc, hr)
                occupant = self.doc.item_at(hc, hr)
                is_swap = occupant is not None and occupant.uid != self._dragging_uid
                cr.save()
                if is_swap:
                    cr.set_source_rgba(0.98, 0.78, 0.25, 0.22)
                else:
                    cr.set_source_rgba(0.25, 0.90, 0.62, 0.22)
                cr.rectangle(hx * z, hy * z, hsw * z, hsh * z)
                cr.fill()
                if is_swap:
                    cr.set_source_rgba(0.98, 0.80, 0.30, 0.95)
                else:
                    cr.set_source_rgba(0.28, 0.92, 0.65, 0.95)
                cr.set_line_width(2.5)
                cr.rectangle(hx * z + 1.0, hy * z + 1.0, hsw * z - 2.0, hsh * z - 2.0)
                cr.stroke()
                cr.restore()

            drag_surf = self._surfaces.get(self._dragging_uid)
            if drag_surf is not None:
                px, py = self._drag_pointer_xy
                gx, gy = self._drag_grab_offset
                fx = (px - gx) / z
                fy = (py - gy) / z
                cr.save()
                cr.scale(z, z)
                cr.set_source_surface(drag_surf, fx, fy)
                cr.get_source().set_filter(cairo.FILTER_NEAREST)
                cr.paint_with_alpha(0.88)
                cr.restore()

                cr.save()
                cr.set_source_rgba(1.0, 1.0, 1.0, 0.9)
                cr.set_line_width(1.5)
                cr.rectangle(px - gx, py - gy, self.doc.tile_size * z, self.doc.tile_size * z)
                cr.stroke()
                cr.restore()

        # Crisp outer atlas boundary
        cr.save()
        cr.set_source_rgba(0.45, 0.50, 0.68, 0.7)
        cr.set_line_width(1.0)
        cr.rectangle(0.5, 0.5, disp_w - 1.0, disp_h - 1.0)
        cr.stroke()
        cr.restore()
        return False

    def _on_draw(self, widget: Gtk.DrawingArea, cr: cairo.Context) -> bool:
        alloc = widget.get_allocation()
        return self._draw_atlas(cr, max(1, alloc.width), max(1, alloc.height))

    # ---- Interactive Mouse Drag-and-Drop Handlers ----

    def begin_drag_at(self, widget_x: float, widget_y: float) -> bool:
        """Start selecting/dragging the tile at canvas coordinates `(widget_x, widget_y)`."""
        z = float(self.zoom)
        cell = self.doc.pixel_to_cell(widget_x / z, widget_y / z)
        if cell is None:
            self.selected_uid = None
            self._dragging_uid = None
            self._refresh_inspector()
            self.canvas.queue_draw()
            return False

        item = self.doc.item_at(cell[0], cell[1])
        if item is None:
            self.selected_uid = None
            self._dragging_uid = None
            self._refresh_inspector()
            self.canvas.queue_draw()
            return False

        self.selected_uid = item.uid
        self._dragging_uid = item.uid
        ix, iy, _, _ = self.doc.cell_rect(item.col, item.row)
        self._drag_pointer_xy = (widget_x, widget_y)
        self._drag_grab_offset = (widget_x - ix * z, widget_y - iy * z)
        self._drag_hover_cell = cell
        self._refresh_inspector()
        self.canvas.queue_draw()
        return True

    def update_drag_to(self, widget_x: float, widget_y: float) -> bool:
        """Update floating tile preview & target highlight cell during active drag."""
        if self._dragging_uid is None:
            return False
        z = float(self.zoom)
        self._drag_pointer_xy = (widget_x, widget_y)
        # Center of floating tile maps cleanly to target cell
        gx, gy = self._drag_grab_offset
        center_px = (widget_x - gx) / z + 0.5 * self.doc.tile_size
        center_py = (widget_y - gy) / z + 0.5 * self.doc.tile_size
        self._drag_hover_cell = self.doc.pixel_to_cell(center_px, center_py)
        self.canvas.queue_draw()
        return True

    def finish_drag(self) -> bool:
        """Drop or swap the dragged tile onto `_drag_hover_cell`."""
        if self._dragging_uid is None:
            return False
        uid = self._dragging_uid
        target = self._drag_hover_cell
        self._dragging_uid = None
        self._drag_hover_cell = None

        moved = False
        if target is not None:
            moved = self.doc.move_or_swap(uid, target[0], target[1])
            if moved:
                it = self.doc.get_item(uid)
                if it is not None:
                    self.status_label.set_text(f"Moved '{it.name}' → ({it.col}, {it.row})")

        self._refresh_inspector()
        self.canvas.queue_draw()
        return moved

    def _on_button_press(self, _widget: Gtk.DrawingArea, event: Gdk.EventButton) -> bool:
        if event.button != 1:
            return False
        return self.begin_drag_at(float(event.x), float(event.y))

    def _on_motion_notify(self, _widget: Gtk.DrawingArea, event: Gdk.EventMotion) -> bool:
        if self._dragging_uid is None:
            return False
        return self.update_drag_to(float(event.x), float(event.y))

    def _on_button_release(self, _widget: Gtk.DrawingArea, event: Gdk.EventButton) -> bool:
        if event.button != 1 or self._dragging_uid is None:
            return False
        self.finish_drag()
        return True

    # ---- Control Callbacks ----

    def _on_grid_changed(self, _spin: Gtk.SpinButton) -> None:
        if self._syncing_controls:
            return
        self.doc.set_grid_size(int(self.cols_spin.get_value()), int(self.rows_spin.get_value()))
        self._sync_spin_values()
        self._refresh_canvas_size()
        self._refresh_inspector()

    def _on_padding_changed(self, _spin: Gtk.SpinButton) -> None:
        if self._syncing_controls:
            return
        self.doc.set_padding(int(self.pad_spin.get_value()))
        self._refresh_canvas_size()
        self._refresh_inspector()

    def _on_zoom_changed(self, combo: Gtk.ComboBoxText) -> None:
        txt = combo.get_active_id() or "2x"
        self.zoom = max(1, min(4, int(txt.rstrip("x"))))
        self._refresh_canvas_size()

    def _on_grid_toggle(self, chk: Gtk.CheckButton) -> None:
        self.show_grid = bool(chk.get_active())
        self.canvas.queue_draw()

    def _on_rename_applied(self, _entry: Gtk.Entry) -> None:
        if self.selected_uid is None:
            return
        new_name = self.doc.rename_item(self.selected_uid, self.tile_name_entry.get_text())
        if new_name is not None:
            self.tile_name_entry.set_text(new_name)
            self.status_label.set_text(f"Renamed tile → '{new_name}'")

    def _on_rename_focus_out(self, _entry: Gtk.Entry, _event: Gdk.EventFocus) -> bool:
        self._on_rename_applied(_entry)
        return False

    def _on_nudge_clicked(self, _btn: Gtk.Button, dcol: int, drow: int) -> None:
        if self.selected_uid is None:
            return
        if self.doc.nudge_item(self.selected_uid, dcol, drow):
            self._refresh_inspector()
            self.canvas.queue_draw()

    def _on_duplicate_clicked(self, _btn: Gtk.Button) -> None:
        if self.selected_uid is None:
            return
        dup = self.doc.duplicate_item(self.selected_uid)
        if dup is not None:
            self._surfaces[dup.uid] = pil_rgba_to_cairo_surface(dup.image)
            self.selected_uid = dup.uid
            self._sync_spin_values()
            self._refresh_canvas_size()
            self._refresh_inspector()
            self._notify_changed()
            self.status_label.set_text(f"Duplicated → '{dup.name}'")

    def _on_remove_clicked(self, _btn: Gtk.Button) -> None:
        if self.selected_uid is None:
            return
        uid = self.selected_uid
        if self.doc.remove_item(uid):
            self._surfaces.pop(uid, None)
            self.selected_uid = self.doc.items[-1].uid if self.doc.items else None
            self._refresh_canvas_size()
            self._refresh_inspector()
            self._notify_changed()
            self.status_label.set_text("Removed tile from atlas")

    def _on_auto_pack_clicked(self, _btn: Gtk.Button) -> None:
        self.doc.auto_pack(trim_rows=True)
        self._sync_spin_values()
        self._refresh_canvas_size()
        self._refresh_inspector()
        self.status_label.set_text("Auto-packed atlas tiles")

    def _on_clear_clicked(self, _btn: Gtk.Button) -> None:
        self.doc.clear()
        self._surfaces.clear()
        self.selected_uid = None
        self._dragging_uid = None
        self._refresh_canvas_size()
        self._refresh_inspector()
        self._notify_changed()
        self.status_label.set_text("Cleared atlas")

    def _on_add_pngs_clicked(self, _btn: Gtk.Button) -> None:
        dialog = Gtk.FileChooserDialog(
            title="Select 64x64 UI PNG Assets to Add",
            parent=self._parent_window,
            action=Gtk.FileChooserAction.OPEN,
        )
        dialog.set_select_multiple(True)
        dialog.add_buttons(
            Gtk.STOCK_CANCEL,
            Gtk.ResponseType.CANCEL,
            Gtk.STOCK_OPEN,
            Gtk.ResponseType.OK,
        )
        png_filter = Gtk.FileFilter()
        png_filter.set_name("PNG Images (*.png)")
        png_filter.add_pattern("*.png")
        dialog.add_filter(png_filter)

        response = dialog.run()
        filenames = dialog.get_filenames() if response == Gtk.ResponseType.OK else []
        dialog.destroy()

        if filenames:
            try:
                self.add_png_files(filenames)
            except Exception as exc:
                self.status_label.set_text(f"Import error: {exc}")

    def _on_export_clicked(self, _btn: Gtk.Button) -> None:
        if not self.doc.items:
            return
        dialog = Gtk.FileChooserDialog(
            title="Export Merged UI Atlas PNG",
            parent=self._parent_window,
            action=Gtk.FileChooserAction.SAVE,
        )
        dialog.add_buttons(
            Gtk.STOCK_CANCEL,
            Gtk.ResponseType.CANCEL,
            Gtk.STOCK_SAVE,
            Gtk.ResponseType.OK,
        )
        dialog.set_do_overwrite_confirmation(True)
        w, h = self.doc.pixel_size()
        dialog.set_current_name(f"ui_atlas_{w}x{h}.png")

        png_filter = Gtk.FileFilter()
        png_filter.set_name("PNG Images (*.png)")
        png_filter.add_pattern("*.png")
        dialog.add_filter(png_filter)

        response = dialog.run()
        selected_file = dialog.get_filename()
        dialog.destroy()

        if response == Gtk.ResponseType.OK and selected_file:
            try:
                self.export_to_path(selected_file)
            except OSError as exc:
                self.status_label.set_text(f"Export error: {exc}")
