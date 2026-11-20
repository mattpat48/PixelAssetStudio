"""GTK 3 View for Module 2 — Pattern Forge."""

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
from ...modules.pattern_forge import (
    PATTERN_TYPES,
    TileSpec,
    compute_seam_error,
    generate_seamless_tile,
    generate_tile_variants,
    make_image_seamless,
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


class PatternForgeView(Gtk.Box):
    """Controls and workflow for Module 2: Pattern Forge (100% seamless tiles & offset-wrap converter)."""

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

        self.spec = TileSpec()
        self.current_image: Image.Image = Image.new("RGBA", (64, 64))
        self.external_texture: Optional[Image.Image] = None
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

        # Section 1: Procedural Seamless Generator
        sec1 = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        sec1.get_style_context().add_class("panel-box")
        lbl1 = Gtk.Label(label="1. Procedural 100% Seamless Generator", xalign=0.0)
        lbl1.get_style_context().add_class("section-title")
        sec1.pack_start(lbl1, False, False, 0)

        grid = Gtk.Grid(column_spacing=8, row_spacing=6)
        sec1.pack_start(grid, False, False, 0)

        grid.attach(Gtk.Label(label="Pattern Type:", xalign=0.0), 0, 0, 1, 1)
        self.combo_pattern = Gtk.ComboBoxText()
        for k, label in PATTERN_TYPES.items():
            self.combo_pattern.append(k, label)
        self.combo_pattern.set_active_id(self.spec.pattern_type)
        self.combo_pattern.connect("changed", self._on_param_changed)
        grid.attach(self.combo_pattern, 1, 0, 1, 1)

        grid.attach(Gtk.Label(label="Tile Size (px):", xalign=0.0), 0, 1, 1, 1)
        self.spin_size = Gtk.SpinButton.new_with_range(16, 256, 16)
        self.spin_size.set_value(self.spec.tile_size)
        self.spin_size.connect("value-changed", self._on_param_changed)
        grid.attach(self.spin_size, 1, 1, 1, 1)

        grid.attach(Gtk.Label(label="Pattern Density:", xalign=0.0), 0, 2, 1, 1)
        self.scale_density = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 2, 12, 1)
        self.scale_density.set_value(self.spec.density)
        self.scale_density.set_hexpand(True)
        self.scale_density.connect("value-changed", self._on_param_changed)
        grid.attach(self.scale_density, 1, 2, 1, 1)

        grid.attach(Gtk.Label(label="Random Seed:", xalign=0.0), 0, 3, 1, 1)
        self.spin_seed = Gtk.SpinButton.new_with_range(1, 99999, 1)
        self.spin_seed.set_value(self.spec.seed)
        self.spin_seed.connect("value-changed", self._on_param_changed)
        grid.attach(self.spin_seed, 1, 3, 1, 1)

        grid.attach(Gtk.Label(label="Primary Color:", xalign=0.0), 0, 4, 1, 1)
        self.btn_c1 = Gtk.ColorButton.new_with_rgba(_rgb_to_gdk(self.spec.primary_color))  # type: ignore[arg-type]
        self.btn_c1.connect("color-set", self._on_param_changed)
        grid.attach(self.btn_c1, 1, 4, 1, 1)

        grid.attach(Gtk.Label(label="Secondary Color:", xalign=0.0), 0, 5, 1, 1)
        self.btn_c2 = Gtk.ColorButton.new_with_rgba(_rgb_to_gdk(self.spec.secondary_color))  # type: ignore[arg-type]
        self.btn_c2.connect("color-set", self._on_param_changed)
        grid.attach(self.btn_c2, 1, 5, 1, 1)

        grid.attach(Gtk.Label(label="Accent / Highlight:", xalign=0.0), 0, 6, 1, 1)
        self.btn_c3 = Gtk.ColorButton.new_with_rgba(_rgb_to_gdk(self.spec.accent_color))  # type: ignore[arg-type]
        self.btn_c3.connect("color-set", self._on_param_changed)
        grid.attach(self.btn_c3, 1, 6, 1, 1)

        self.chk_snap_pal = Gtk.CheckButton(label="Snap Tile Colors to Active Palette")
        self.chk_snap_pal.set_active(False)
        self.chk_snap_pal.connect("toggled", self._on_param_changed)
        sec1.pack_start(self.chk_snap_pal, False, False, 0)

        btn_3x3 = Gtk.Button(label="Preview Live 3×3 Seamless Simulation")
        btn_3x3.connect("clicked", lambda _b: self.canvas.set_preview_mode("tile_3x3"))
        sec1.pack_start(btn_3x3, False, False, 0)

        box.pack_start(sec1, False, False, 0)

        # Section 2: External Texture Seamless Converter
        sec2 = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        sec2.get_style_context().add_class("panel-box")
        lbl2 = Gtk.Label(label="2. External Texture Offset-Wrap Converter", xalign=0.0)
        lbl2.get_style_context().add_class("section-title")
        sec2.pack_start(lbl2, False, False, 0)

        self.scale_blend = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0.15, 0.45, 0.05)
        self.scale_blend.set_value(0.35)
        self.scale_blend.connect("value-changed", self._on_param_changed)
        sec2.pack_start(Gtk.Label(label="Seam Blend Mask Width:", xalign=0.0), False, False, 0)
        sec2.pack_start(self.scale_blend, False, False, 0)

        hb = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        btn_import = Gtk.Button(label="Import Texture & Make Seamless...")
        btn_import.connect("clicked", self._on_import_texture)
        hb.pack_start(btn_import, True, True, 0)

        btn_proc = Gtk.Button(label="Back to Procedural")
        btn_proc.connect("clicked", self._on_clear_external)
        hb.pack_start(btn_proc, False, False, 0)
        sec2.pack_start(hb, False, False, 0)

        box.pack_start(sec2, False, False, 0)

        # Section 3: Export Single or Multi-Tile Variant Batch
        sec3 = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        sec3.get_style_context().add_class("panel-box")
        lbl3 = Gtk.Label(label="3. Export Single Tile or Variant Series", xalign=0.0)
        lbl3.get_style_context().add_class("section-title")
        sec3.pack_start(lbl3, False, False, 0)

        hb_var = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        hb_var.pack_start(Gtk.Label(label="Variant Count:"), False, False, 0)
        self.spin_variants = Gtk.SpinButton.new_with_range(2, 16, 1)
        self.spin_variants.set_value(4)
        hb_var.pack_start(self.spin_variants, False, False, 0)
        sec3.pack_start(hb_var, False, False, 0)

        hb_exp = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        btn_exp_one = Gtk.Button(label="Export Tile PNG...")
        btn_exp_one.connect("clicked", self._on_export_single)
        hb_exp.pack_start(btn_exp_one, True, True, 0)

        btn_exp_batch = Gtk.Button(label="Export N Variants...")
        btn_exp_batch.connect("clicked", self._on_export_variants)
        hb_exp.pack_start(btn_exp_batch, True, True, 0)
        sec3.pack_start(hb_exp, False, False, 0)

        box.pack_start(sec3, False, False, 0)

    def apply_profile(self, profile: ProjectProfile) -> None:
        self.profile = profile
        w, _ = profile.get_resolution("tile", (64, 64))
        self.spin_size.set_value(w)
        self.schedule_refresh()

    def set_palette(self, palette: Palette) -> None:
        self.palette = palette
        self.schedule_refresh()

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

    def _sync_spec_from_ui(self) -> None:
        self.spec = TileSpec(
            pattern_type=self.combo_pattern.get_active_id() or "waffle",
            tile_size=int(self.spin_size.get_value()),
            seed=int(self.spin_seed.get_value()),
            primary_color=_gdk_to_rgb(self.btn_c1.get_rgba()),
            secondary_color=_gdk_to_rgb(self.btn_c2.get_rgba()),
            accent_color=_gdk_to_rgb(self.btn_c3.get_rgba()),
            density=int(self.scale_density.get_value()),
            snap_to_palette=self.chk_snap_pal.get_active(),
        )

    def refresh_preview(self) -> None:
        self._sync_spec_from_ui()
        snap_pal = self.spec.snap_to_palette
        ts = self.spec.tile_size

        if self.external_texture is not None:
            self.current_image = make_image_seamless(
                self.external_texture,
                blend_width=float(self.scale_blend.get_value()),
                target_size=ts,
                palette=self.palette if snap_pal else None,
            )
        else:
            self.current_image = generate_seamless_tile(self.spec, palette=self.palette)

        if self._is_active_on_canvas():
            self.canvas.set_image(
                self.current_image,
                before_img=self.external_texture,
                palette_limit=len(self.palette),
            )

    def _on_import_texture(self, _btn: Gtk.Button) -> None:
        parent = self.get_toplevel()
        win = parent if isinstance(parent, Gtk.Window) else None
        dlg = Gtk.FileChooserDialog(
            title="Import External Texture",
            parent=win,
            action=Gtk.FileChooserAction.OPEN,
        )
        dlg.add_buttons(Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL, Gtk.STOCK_OPEN, Gtk.ResponseType.OK)
        if dlg.run() == Gtk.ResponseType.OK:
            filename = dlg.get_filename()
            if filename:
                try:
                    self.external_texture = Image.open(filename).convert("RGBA")
                    self.refresh_preview()
                    self.canvas.set_preview_mode("tile_3x3")
                    if self.status_cb:
                        self.status_cb(f"Converted texture to seamless: {filename}")
                except Exception as exc:
                    if self.status_cb:
                        self.status_cb(f"Failed to import texture: {exc}")
        dlg.destroy()

    def _on_clear_external(self, _btn: Gtk.Button) -> None:
        self.external_texture = None
        self.refresh_preview()

    def _on_export_single(self, _btn: Gtk.Button) -> None:
        parent = self.get_toplevel()
        win = parent if isinstance(parent, Gtk.Window) else None
        dlg = Gtk.FileChooserDialog(
            title="Export Seamless Tile PNG",
            parent=win,
            action=Gtk.FileChooserAction.SAVE,
        )
        dlg.add_buttons(Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL, Gtk.STOCK_SAVE, Gtk.ResponseType.OK)
        dlg.set_do_overwrite_confirmation(True)
        dlg.set_current_name(f"tile_{self.spec.pattern_type}_{self.spec.tile_size}.png")
        if dlg.run() == Gtk.ResponseType.OK:
            filename = dlg.get_filename()
            if filename:
                score = compute_seam_error(self.current_image)
                png_p, _ = export_asset_png(
                    self.current_image,
                    Path(filename),
                    write_sidecar=True,
                    seamless_score=score,
                    module_name="pattern_forge",
                )
                if self.status_cb:
                    self.status_cb(f"Exported seamless tile: {png_p}")
        dlg.destroy()

    def _on_export_variants(self, _btn: Gtk.Button) -> None:
        parent = self.get_toplevel()
        win = parent if isinstance(parent, Gtk.Window) else None
        dlg = Gtk.FileChooserDialog(
            title="Select Folder for Multi-Tile Variant Export",
            parent=win,
            action=Gtk.FileChooserAction.SELECT_FOLDER,
        )
        dlg.add_buttons(Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL, Gtk.STOCK_OPEN, Gtk.ResponseType.OK)
        if dlg.run() == Gtk.ResponseType.OK:
            folder = dlg.get_filename()
            if folder:
                self._sync_spec_from_ui()
                count = int(self.spin_variants.get_value())
                tiles = generate_tile_variants(self.spec, count=count, palette=self.palette)
                out_dir = Path(folder)
                for idx, t_img in enumerate(tiles, start=1):
                    fname = out_dir / f"tile_{self.spec.pattern_type}_{idx:02d}.png"
                    export_asset_png(
                        t_img,
                        fname,
                        write_sidecar=True,
                        seamless_score=compute_seam_error(t_img),
                        module_name="pattern_forge",
                    )
                if self.status_cb:
                    self.status_cb(f"Exported {len(tiles)} seamless tile variants to {out_dir}")
        dlg.destroy()
