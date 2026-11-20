"""GTK 3 View for Module 1 — UI Forge."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple
import gi
gi.require_version("Gdk", "3.0")
gi.require_version("Gtk", "3.0")
from gi.repository import Gdk, GLib, Gtk
from PIL import Image

from ...core.exporter import export_asset_png
from ...core.palette import Palette
from ...core.project_profile import ProjectProfile
from ...modules.ui_forge import (
    STYLE_PRESETS,
    WIDGET_KINDS,
    UIWidgetSpec,
    compute_slice9_insets,
    generate_ui_widget,
    recolor_ui_kit,
)
from ..pixel_canvas import PixelCanvas


def _rgb_to_gdk(rgb: Sequence[int]) -> Gdk.RGBA:
    return Gdk.RGBA(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0, 1.0)


def _gdk_to_rgb(c: Gdk.RGBA) -> Tuple[int, int, int]:
    return (
        int(round(c.red * 255.0)),
        int(round(c.green * 255.0)),
        int(round(c.blue * 255.0)),
    )


class UIForgeView(Gtk.Box):
    """Controls and workflow for Module 1: UI Forge (procedural pixel UI + UI Kit Recolorizer)."""

    def __init__(
        self,
        canvas: PixelCanvas,
        palette: Palette,
        profile: ProjectProfile,
        status_cb: Optional[Callable[[str], None]] = None,
    ) -> None:
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self.set_margin_top(8)
        self.set_margin_bottom(8)
        self.set_margin_start(8)
        self.set_margin_end(8)

        self.canvas = canvas
        self.palette = palette
        self.profile = profile
        self.status_cb = status_cb

        self.spec = UIWidgetSpec()
        self.current_image: Image.Image = Image.new("RGBA", (64, 64))
        self.current_slice9: Tuple[int, int, int, int] = (8, 8, 8, 8)
        self.imported_kit: Optional[Image.Image] = None
        self._debounce_id: Optional[int] = None

        self._build_ui()
        self.refresh_preview()

    def _build_ui(self) -> None:
        scroll = Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.set_hexpand(True)
        scroll.set_vexpand(True)

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        scroll.add(box)
        self.pack_start(scroll, True, True, 0)

        # Section 1: Widget Kind & Style Preset
        sec1 = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        sec1.get_style_context().add_class("panel-box")
        lbl1 = Gtk.Label(label="1. Procedural Pixel UI Generator", xalign=0.0)
        lbl1.get_style_context().add_class("section-title")
        sec1.pack_start(lbl1, False, False, 0)

        grid = Gtk.Grid(column_spacing=8, row_spacing=6)
        sec1.pack_start(grid, False, False, 0)

        grid.attach(Gtk.Label(label="Widget Kind:", xalign=0.0), 0, 0, 1, 1)
        self.combo_kind = Gtk.ComboBoxText()
        kind_labels = {
            "button_2state_sheet": "Button 2-State Sheet (Normal+Pressed)",
            "button_single": "Button (Single State)",
            "panel_9slice": "9-Slice Decorative Panel",
            "inventory_slot": "Inventory Item Slot",
            "hp_bar_frame": "HP / Resource Bar Frame",
        }
        for k in WIDGET_KINDS:
            self.combo_kind.append(k, kind_labels.get(k, k))
        self.combo_kind.set_active_id(self.spec.kind)
        self.combo_kind.connect("changed", self._on_param_changed)
        grid.attach(self.combo_kind, 1, 0, 1, 1)

        grid.attach(Gtk.Label(label="Style Preset:", xalign=0.0), 0, 1, 1, 1)
        self.combo_style = Gtk.ComboBoxText()
        for k, label in STYLE_PRESETS.items():
            self.combo_style.append(k, label)
        self.combo_style.set_active_id(self.spec.style_preset)
        self.combo_style.connect("changed", self._on_param_changed)
        grid.attach(self.combo_style, 1, 1, 1, 1)

        grid.attach(Gtk.Label(label="Frame Width (px):", xalign=0.0), 0, 2, 1, 1)
        self.spin_w = Gtk.SpinButton.new_with_range(16, 512, 2)
        self.spin_w.set_value(self.spec.width)
        self.spin_w.connect("value-changed", self._on_param_changed)
        grid.attach(self.spin_w, 1, 2, 1, 1)

        grid.attach(Gtk.Label(label="Frame Height (px):", xalign=0.0), 0, 3, 1, 1)
        self.spin_h = Gtk.SpinButton.new_with_range(12, 512, 2)
        self.spin_h.set_value(self.spec.height)
        self.spin_h.connect("value-changed", self._on_param_changed)
        grid.attach(self.spin_h, 1, 3, 1, 1)

        grid.attach(Gtk.Label(label="Logical Grid Scale:", xalign=0.0), 0, 4, 1, 1)
        self.spin_scale = Gtk.SpinButton.new_with_range(1, 4, 1)
        self.spin_scale.set_value(self.spec.grid_scale)
        self.spin_scale.connect("value-changed", self._on_param_changed)
        grid.attach(self.spin_scale, 1, 4, 1, 1)

        grid.attach(Gtk.Label(label="Border Thickness:", xalign=0.0), 0, 5, 1, 1)
        self.scale_border = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 1, 3, 1)
        self.scale_border.set_value(self.spec.border_px)
        self.scale_border.set_hexpand(True)
        self.scale_border.connect("value-changed", self._on_param_changed)
        grid.attach(self.scale_border, 1, 5, 1, 1)

        grid.attach(Gtk.Label(label="Corner Chamfer:", xalign=0.0), 0, 6, 1, 1)
        self.scale_corner = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0, 4, 1)
        self.scale_corner.set_value(self.spec.corner_cut)
        self.scale_corner.connect("value-changed", self._on_param_changed)
        grid.attach(self.scale_corner, 1, 6, 1, 1)

        grid.attach(Gtk.Label(label="Bevel Depth:", xalign=0.0), 0, 7, 1, 1)
        self.scale_bevel = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0, 4, 1)
        self.scale_bevel.set_value(self.spec.bevel_depth)
        self.scale_bevel.connect("value-changed", self._on_param_changed)
        grid.attach(self.scale_bevel, 1, 7, 1, 1)

        # Colors
        grid.attach(Gtk.Label(label="Base Color:", xalign=0.0), 0, 8, 1, 1)
        self.btn_base = Gtk.ColorButton.new_with_rgba(_rgb_to_gdk(self.spec.base_color))  # type: ignore[arg-type]
        self.btn_base.connect("color-set", self._on_param_changed)
        grid.attach(self.btn_base, 1, 8, 1, 1)

        grid.attach(Gtk.Label(label="Accent / Drip Color:", xalign=0.0), 0, 9, 1, 1)
        self.btn_accent = Gtk.ColorButton.new_with_rgba(_rgb_to_gdk(self.spec.accent_color))  # type: ignore[arg-type]
        self.btn_accent.connect("color-set", self._on_param_changed)
        grid.attach(self.btn_accent, 1, 9, 1, 1)

        grid.attach(Gtk.Label(label="Border Color:", xalign=0.0), 0, 10, 1, 1)
        self.btn_border = Gtk.ColorButton.new_with_rgba(_rgb_to_gdk(self.spec.border_color))  # type: ignore[arg-type]
        self.btn_border.connect("color-set", self._on_param_changed)
        grid.attach(self.btn_border, 1, 10, 1, 1)

        self.chk_snap_pal = Gtk.CheckButton(label="Quantize Colors to Active Palette")
        self.chk_snap_pal.set_active(False)
        self.chk_snap_pal.connect("toggled", self._on_param_changed)
        sec1.pack_start(self.chk_snap_pal, False, False, 0)

        self.chk_s9_guides = Gtk.CheckButton(label="Show 9-Slice Guides Overlay")
        self.chk_s9_guides.set_active(True)
        self.chk_s9_guides.connect("toggled", self._on_toggle_s9_guides)
        sec1.pack_start(self.chk_s9_guides, False, False, 0)

        btn_test_s9 = Gtk.Button(label="Test 9-Slice Interactive Stretch")
        btn_test_s9.connect("clicked", lambda _b: self.canvas.set_preview_mode("slice9_test"))
        sec1.pack_start(btn_test_s9, False, False, 0)

        box.pack_start(sec1, False, False, 0)

        # Section 2: UI Kit Recolorizer
        sec2 = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        sec2.get_style_context().add_class("panel-box")
        lbl2 = Gtk.Label(label="2. Existing UI Kit Recolorizer", xalign=0.0)
        lbl2.get_style_context().add_class("section-title")
        sec2.pack_start(lbl2, False, False, 0)

        btn_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        btn_load_kit = Gtk.Button(label="Import UI Kit PNG...")
        btn_load_kit.connect("clicked", self._on_import_ui_kit)
        btn_box.pack_start(btn_load_kit, True, True, 0)

        btn_clear_kit = Gtk.Button(label="Back to Procedural")
        btn_clear_kit.connect("clicked", self._on_clear_ui_kit)
        btn_box.pack_start(btn_clear_kit, False, False, 0)
        sec2.pack_start(btn_box, False, False, 0)

        box.pack_start(sec2, False, False, 0)

        # Section 3: Export
        sec3 = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        btn_export = Gtk.Button(label="Export UI PNG + 9-Slice JSON...")
        btn_export.connect("clicked", self._on_export_clicked)
        sec3.pack_start(btn_export, True, True, 0)
        box.pack_start(sec3, False, False, 0)

    def apply_profile(self, profile: ProjectProfile) -> None:
        self.profile = profile
        btn_preset = profile.presets.get("ui_button", {})
        if btn_preset:
            self.spin_w.set_value(int(btn_preset.get("logical_width", btn_preset.get("width", 110))))
            self.spin_h.set_value(int(btn_preset.get("logical_height", btn_preset.get("height", 40))))
            self.spin_scale.set_value(int(btn_preset.get("grid_scale", 2)))
        self.schedule_refresh()

    def set_palette(self, palette: Palette) -> None:
        self.palette = palette
        self.schedule_refresh()

    def _on_toggle_s9_guides(self, chk: Gtk.CheckButton) -> None:
        self.canvas.show_slice9_guides = chk.get_active()
        self.canvas.drawing_area.queue_draw()

    def _on_param_changed(self, *_args: object) -> None:
        self.schedule_refresh()

    def schedule_refresh(self) -> None:
        if self._debounce_id is not None:
            GLib.source_remove(self._debounce_id)
        self._debounce_id = GLib.timeout_add(50, self._run_debounced_refresh)

    def _run_debounced_refresh(self) -> bool:
        self._debounce_id = None
        self.refresh_preview()
        return False

    def _is_active_on_canvas(self) -> bool:
        parent = self.get_parent()
        if isinstance(parent, Gtk.Stack):
            vis = parent.get_visible_child()
            if vis is not None and vis is not self:
                return False
        return True

    def refresh_preview(self) -> None:
        base_c = _gdk_to_rgb(self.btn_base.get_rgba())
        acc_c = _gdk_to_rgb(self.btn_accent.get_rgba())
        brd_c = _gdk_to_rgb(self.btn_border.get_rgba())
        snap_pal = self.chk_snap_pal.get_active()

        if self.imported_kit is not None:
            self.current_image = recolor_ui_kit(
                self.imported_kit,
                primary_color=base_c,
                accent_color=acc_c,
                border_color=brd_c,
                palette=self.palette if snap_pal else None,
            )
            w, h = self.current_image.size
            self.current_slice9 = (max(2, w // 6), max(2, h // 6), max(2, w // 6), max(2, h // 6))
            frame_count = 1
        else:
            kind = self.combo_kind.get_active_id() or "button_2state_sheet"
            style = self.combo_style.get_active_id() or "gelato_drip"
            self.spec = UIWidgetSpec(
                kind=kind,  # type: ignore[arg-type]
                width=int(self.spin_w.get_value()),
                height=int(self.spin_h.get_value()),
                grid_scale=int(self.spin_scale.get_value()),
                border_px=int(self.scale_border.get_value()),
                corner_cut=int(self.scale_corner.get_value()),
                bevel_depth=int(self.scale_bevel.get_value()),
                style_preset=style,
                base_color=base_c,
                accent_color=acc_c,
                border_color=brd_c,
                snap_to_palette=snap_pal,
            )
            self.current_image = generate_ui_widget(self.spec, palette=self.palette)
            self.current_slice9 = compute_slice9_insets(self.spec)
            frame_count = 2 if self.spec.kind == "button_2state_sheet" else 1

        if self._is_active_on_canvas():
            self.canvas.show_slice9_guides = self.chk_s9_guides.get_active()
            self.canvas.set_image(
                self.current_image,
                before_img=self.imported_kit,
                slice9=self.current_slice9,
                frame_count=frame_count,
                palette_limit=len(self.palette),
            )

    def _on_import_ui_kit(self, _btn: Gtk.Button) -> None:
        parent = self.get_toplevel()
        win = parent if isinstance(parent, Gtk.Window) else None
        dlg = Gtk.FileChooserDialog(
            title="Import UI Kit PNG",
            parent=win,
            action=Gtk.FileChooserAction.OPEN,
        )
        dlg.add_buttons(Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL, Gtk.STOCK_OPEN, Gtk.ResponseType.OK)
        if dlg.run() == Gtk.ResponseType.OK:
            filename = dlg.get_filename()
            if filename:
                try:
                    self.imported_kit = Image.open(filename).convert("RGBA")
                    self.refresh_preview()
                    if self.status_cb:
                        self.status_cb(f"Loaded UI Kit: {filename}")
                except Exception as exc:
                    if self.status_cb:
                        self.status_cb(f"Error loading UI kit: {exc}")
        dlg.destroy()

    def _on_clear_ui_kit(self, _btn: Gtk.Button) -> None:
        self.imported_kit = None
        self.refresh_preview()

    def _on_export_clicked(self, _btn: Gtk.Button) -> None:
        parent = self.get_toplevel()
        win = parent if isinstance(parent, Gtk.Window) else None
        dlg = Gtk.FileChooserDialog(
            title="Export UI Asset PNG",
            parent=win,
            action=Gtk.FileChooserAction.SAVE,
        )
        dlg.add_buttons(Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL, Gtk.STOCK_SAVE, Gtk.ResponseType.OK)
        dlg.set_do_overwrite_confirmation(True)
        dlg.set_current_name(f"ui_{self.spec.kind}_{self.spec.style_preset}.png")

        if dlg.run() == Gtk.ResponseType.OK:
            filename = dlg.get_filename()
            if filename:
                fc = 2 if (self.imported_kit is None and self.spec.kind == "button_2state_sheet") else 1
                png_p, meta_p = export_asset_png(
                    self.current_image,
                    Path(filename),
                    write_sidecar=True,
                    slice9=self.current_slice9,
                    frame_count=fc,
                    module_name="ui_forge",
                )
                if self.status_cb:
                    self.status_cb(f"Exported {png_p.name} + {meta_p.name if meta_p else ''}")
        dlg.destroy()
