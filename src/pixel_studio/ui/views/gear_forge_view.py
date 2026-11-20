"""GTK 3 View for Module 4 — Gear & Variant Forge."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple
import gi
gi.require_version("Gdk", "3.0")
gi.require_version("Gtk", "3.0")
from gi.repository import Gdk, GLib, Gtk
import numpy as np
from PIL import Image

from ...core.exporter import export_asset_png
from ...core.palette import Palette
from ...core.project_profile import ProjectProfile
from ...modules.gear_forge import (
    BUILTIN_ARCHETYPES,
    ColorRegion,
    VariantPreset,
    export_variant_matrix,
    generate_builtin_archetype,
    generate_variant,
    get_default_variant_presets,
    render_variant_matrix_preview,
    segment_color_regions,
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


class GearForgeView(Gtk.Box):
    """Controls and workflow for Module 4: Gear & Variant Forge."""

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

        self.archetype_id = "scoop_spoon"
        self.custom_archetype_source: Optional[Image.Image] = None
        self.archetype_img: Image.Image = generate_builtin_archetype(self.archetype_id, size=64)
        self.regions: List[ColorRegion] = []
        self.outline_mask: np.ndarray = np.zeros((64, 64), dtype=bool)
        self.presets: List[VariantPreset] = get_default_variant_presets(profile)
        self.active_preset_idx: int = 1  # Frozen by default
        self.active_region_idx: int = 0
        self.current_image: Image.Image = self.archetype_img
        self._debounce_id: Optional[int] = None
        self._updating_swatches: bool = False

        self._build_ui()
        self._resegment_archetype()
        self.refresh_preview()

    def _build_ui(self) -> None:
        scroll = Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.set_hexpand(True)
        scroll.set_vexpand(True)

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        scroll.add(box)
        self.pack_start(scroll, True, True, 0)

        # Section 1: Archetype Selection
        sec1 = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        sec1.get_style_context().add_class("panel-box")
        lbl1 = Gtk.Label(label="1. Equipment Archetype (Built-in or Custom PNG)", xalign=0.0)
        lbl1.get_style_context().add_class("section-title")
        sec1.pack_start(lbl1, False, False, 0)

        g1 = Gtk.Grid(column_spacing=8, row_spacing=6)
        sec1.pack_start(g1, False, False, 0)

        g1.attach(Gtk.Label(label="Built-in Archetype:", xalign=0.0), 0, 0, 1, 1)
        self.combo_arch = Gtk.ComboBoxText()
        for k, label in BUILTIN_ARCHETYPES.items():
            self.combo_arch.append(k, label)
        self.combo_arch.set_active_id(self.archetype_id)
        self.combo_arch.connect("changed", self._on_archetype_changed)
        g1.attach(self.combo_arch, 1, 0, 1, 1)

        g1.attach(Gtk.Label(label="Icon Size (px):", xalign=0.0), 0, 1, 1, 1)
        self.spin_size = Gtk.SpinButton.new_with_range(32, 128, 32)
        self.spin_size.set_value(64)
        self.spin_size.connect("value-changed", self._on_size_changed)
        g1.attach(self.spin_size, 1, 1, 1, 1)

        btn_import = Gtk.Button(label="Import Custom Archetype PNG...")
        btn_import.connect("clicked", self._on_import_archetype)
        sec1.pack_start(btn_import, False, False, 0)

        box.pack_start(sec1, False, False, 0)

        # Section 2: Semantic Region Segmentation
        sec2 = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        sec2.get_style_context().add_class("panel-box")
        lbl2 = Gtk.Label(label="2. Semantic Chromatic Region Segmentation", xalign=0.0)
        lbl2.get_style_context().add_class("section-title")
        sec2.pack_start(lbl2, False, False, 0)

        g2 = Gtk.Grid(column_spacing=8, row_spacing=6)
        sec2.pack_start(g2, False, False, 0)

        g2.attach(Gtk.Label(label="Region Count (K):", xalign=0.0), 0, 0, 1, 1)
        self.spin_k = Gtk.SpinButton.new_with_range(2, 5, 1)
        self.spin_k.set_value(3)
        self.spin_k.connect("value-changed", self._on_segmentation_changed)
        g2.attach(self.spin_k, 1, 0, 1, 1)

        g2.attach(Gtk.Label(label="Outline Tolerance (L*):", xalign=0.0), 0, 1, 1, 1)
        self.scale_outline_thresh = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 6.0, 45.0, 1.0)
        self.scale_outline_thresh.set_value(24.0)
        self.scale_outline_thresh.set_hexpand(True)
        self.scale_outline_thresh.connect("value-changed", self._on_segmentation_changed)
        g2.attach(self.scale_outline_thresh, 1, 1, 1, 1)

        self.region_info_label = Gtk.Label(label="Detected 3 regions", xalign=0.0)
        sec2.pack_start(self.region_info_label, False, False, 0)

        box.pack_start(sec2, False, False, 0)

        # Section 3: Variant Preset & Procedural Overlays
        sec3 = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        sec3.get_style_context().add_class("panel-box")
        lbl3 = Gtk.Label(label="3. Rarity / Elemental Variant & Overlays", xalign=0.0)
        lbl3.get_style_context().add_class("section-title")
        sec3.pack_start(lbl3, False, False, 0)

        g3 = Gtk.Grid(column_spacing=8, row_spacing=6)
        sec3.pack_start(g3, False, False, 0)

        g3.attach(Gtk.Label(label="Rarity Preset:", xalign=0.0), 0, 0, 1, 1)
        self.combo_rarity = Gtk.ComboBoxText()
        self._populate_rarity_combo()
        self.combo_rarity.connect("changed", self._on_rarity_selected)
        g3.attach(self.combo_rarity, 1, 0, 1, 1)

        g3.attach(Gtk.Label(label="Eyedropper Target:", xalign=0.0), 0, 1, 1, 1)
        self.combo_target_reg = Gtk.ComboBoxText()
        for idx_r in range(5):
            self.combo_target_reg.append(str(idx_r), f"Region {idx_r + 1}")
        self.combo_target_reg.set_active(0)
        self.combo_target_reg.connect("changed", self._on_target_region_changed)
        g3.attach(self.combo_target_reg, 1, 1, 1, 1)

        g3.attach(Gtk.Label(label="Region 1 Target:", xalign=0.0), 0, 2, 1, 1)
        self.btn_reg1 = Gtk.ColorButton()
        self.btn_reg1.connect("color-set", self._on_custom_variant_edited)
        g3.attach(self.btn_reg1, 1, 2, 1, 1)

        g3.attach(Gtk.Label(label="Region 2 Target:", xalign=0.0), 0, 3, 1, 1)
        self.btn_reg2 = Gtk.ColorButton()
        self.btn_reg2.connect("color-set", self._on_custom_variant_edited)
        g3.attach(self.btn_reg2, 1, 3, 1, 1)

        g3.attach(Gtk.Label(label="Region 3 Target:", xalign=0.0), 0, 4, 1, 1)
        self.btn_reg3 = Gtk.ColorButton()
        self.btn_reg3.connect("color-set", self._on_custom_variant_edited)
        g3.attach(self.btn_reg3, 1, 4, 1, 1)

        g3.attach(Gtk.Label(label="Region 4 Target:", xalign=0.0), 0, 5, 1, 1)
        self.btn_reg4 = Gtk.ColorButton()
        self.btn_reg4.connect("color-set", self._on_custom_variant_edited)
        g3.attach(self.btn_reg4, 1, 5, 1, 1)

        g3.attach(Gtk.Label(label="Region 5 Target:", xalign=0.0), 0, 6, 1, 1)
        self.btn_reg5 = Gtk.ColorButton()
        self.btn_reg5.connect("color-set", self._on_custom_variant_edited)
        g3.attach(self.btn_reg5, 1, 6, 1, 1)

        self.region_color_buttons = [
            self.btn_reg1,
            self.btn_reg2,
            self.btn_reg3,
            self.btn_reg4,
            self.btn_reg5,
        ]

        g3.attach(Gtk.Label(label="Procedural Overlay:", xalign=0.0), 0, 7, 1, 1)
        self.combo_overlay = Gtk.ComboBoxText()
        for ov, ov_label in (
            ("none", "None"),
            ("frost", "Frost (Ice Crystals & Cyan Sheen)"),
            ("drip", "Drip (Syrup / Gelato Glaze Drops)"),
            ("glow", "Glow (Outer Rare Pixel Aura)"),
            ("metallic", "Metallic (Specular Diagonal Bands)"),
        ):
            self.combo_overlay.append(ov, ov_label)
        self.combo_overlay.connect("changed", self._on_custom_variant_edited)
        g3.attach(self.combo_overlay, 1, 7, 1, 1)

        g3.attach(Gtk.Label(label="Overlay Intensity:", xalign=0.0), 0, 8, 1, 1)
        self.scale_intensity = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0.0, 1.0, 0.05)
        self.scale_intensity.set_value(0.75)
        self.scale_intensity.set_hexpand(True)
        self.scale_intensity.connect("value-changed", self._on_custom_variant_edited)
        g3.attach(self.scale_intensity, 1, 8, 1, 1)

        self.chk_matrix_mode = Gtk.CheckButton(label="Show Full Rarity Matrix Strip in Preview")
        self.chk_matrix_mode.set_active(True)
        self.chk_matrix_mode.connect("toggled", lambda _c: self.schedule_refresh())
        sec3.pack_start(self.chk_matrix_mode, False, False, 0)

        self.chk_snap_pal = Gtk.CheckButton(label="Quantize Variants to Active Palette")
        self.chk_snap_pal.set_active(False)
        self.chk_snap_pal.connect("toggled", lambda _c: self.schedule_refresh())
        sec3.pack_start(self.chk_snap_pal, False, False, 0)

        box.pack_start(sec3, False, False, 0)

        # Section 4: Export Single or Batch Matrix
        hb_exp = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        btn_exp_one = Gtk.Button(label="Export Active Variant...")
        btn_exp_one.connect("clicked", self._on_export_single)
        hb_exp.pack_start(btn_exp_one, True, True, 0)

        btn_exp_all = Gtk.Button(label="Export Batch Matrix + JSON...")
        btn_exp_all.connect("clicked", self._on_export_batch)
        hb_exp.pack_start(btn_exp_all, True, True, 0)
        box.pack_start(hb_exp, False, False, 0)

        self._sync_ui_from_preset()

    def _populate_rarity_combo(self) -> None:
        self.combo_rarity.remove_all()
        for p in self.presets:
            self.combo_rarity.append(p.id, f"{p.name} ({p.overlay})")
        if self.presets:
            idx = min(self.active_preset_idx, len(self.presets) - 1)
            self.combo_rarity.set_active(idx)

    def _sync_ui_from_preset(self) -> None:
        if not self.presets:
            return
        self._updating_swatches = True
        p = self.presets[min(self.active_preset_idx, len(self.presets) - 1)]
        while len(p.region_colors) < 5:
            p.region_colors.append(p.region_colors[len(p.region_colors) % max(1, len(p.region_colors))])
        k = int(self.spin_k.get_value()) if hasattr(self, "spin_k") else 3
        for idx_b, btn in enumerate(self.region_color_buttons):
            btn.set_rgba(_rgb_to_gdk(p.region_colors[idx_b % len(p.region_colors)]))
            btn.set_sensitive(idx_b < k)
        self.combo_overlay.set_active_id(p.overlay)
        self.scale_intensity.set_value(p.overlay_intensity)
        self._updating_swatches = False

    def _on_target_region_changed(self, combo: Gtk.ComboBoxText) -> None:
        rid = combo.get_active_id()
        if rid is not None:
            try:
                self.active_region_idx = int(np.clip(int(rid), 0, 4))
            except ValueError:
                pass

    def on_canvas_color_picked(self, rgb: Tuple[int, int, int]) -> None:
        """Assign picked color from canvas Eyedropper or PaletteBar to the active target region."""
        k = int(self.spin_k.get_value())
        idx = int(np.clip(self.active_region_idx, 0, max(0, k - 1)))
        self.region_color_buttons[idx].set_rgba(_rgb_to_gdk(rgb))
        self._on_custom_variant_edited()

    def set_custom_archetype(self, img: Image.Image, name: str = "custom_gear") -> None:
        """Set a custom archetype image and resize/segment it according to the current UI controls."""
        self.custom_archetype_source = img.convert("RGBA")
        self.archetype_id = name.strip() or "custom_gear"
        sz = int(self.spin_size.get_value())
        if self.custom_archetype_source.size != (sz, sz):
            resample_nearest = getattr(Image, "Resampling", Image).NEAREST
            self.archetype_img = self.custom_archetype_source.resize((sz, sz), resample=resample_nearest)
        else:
            self.archetype_img = self.custom_archetype_source.copy()
        self._resegment_archetype()
        self.refresh_preview()

    def apply_profile(self, profile: ProjectProfile) -> None:
        self.profile = profile
        self.presets = get_default_variant_presets(profile)
        self.active_preset_idx = min(1, max(0, len(self.presets) - 1))
        self._populate_rarity_combo()
        self._sync_ui_from_preset()
        self.schedule_refresh()

    def set_palette(self, palette: Palette) -> None:
        self.palette = palette
        self.schedule_refresh()

    def _resegment_archetype(self) -> None:
        k = int(self.spin_k.get_value())
        thresh = float(self.scale_outline_thresh.get_value()) if hasattr(self, "scale_outline_thresh") else 24.0
        self.regions, self.outline_mask = segment_color_regions(
            self.archetype_img,
            num_regions=k,
            outline_l_threshold=thresh,
        )
        if hasattr(self, "region_color_buttons"):
            for idx_b, btn in enumerate(self.region_color_buttons):
                btn.set_sensitive(idx_b < k)
        summary = " | ".join(f"R{r.index + 1}: {r.hex_color} ({r.pixel_count}px)" for r in self.regions)
        self.region_info_label.set_text(summary or "No opaque regions")

    def _on_archetype_changed(self, *_args: object) -> None:
        self.custom_archetype_source = None
        aid = self.combo_arch.get_active_id() or "scoop_spoon"
        self.archetype_id = aid
        sz = int(self.spin_size.get_value())
        self.archetype_img = generate_builtin_archetype(aid, size=sz)
        self._resegment_archetype()
        self.schedule_refresh()

    def _on_size_changed(self, *_args: object) -> None:
        sz = int(self.spin_size.get_value())
        if self.custom_archetype_source is not None:
            resample_nearest = getattr(Image, "Resampling", Image).NEAREST
            self.archetype_img = self.custom_archetype_source.resize((sz, sz), resample=resample_nearest)
        else:
            aid = self.combo_arch.get_active_id() or "scoop_spoon"
            self.archetype_id = aid
            self.archetype_img = generate_builtin_archetype(aid, size=sz)
        self._resegment_archetype()
        self.schedule_refresh()

    def _on_segmentation_changed(self, *_args: object) -> None:
        self._resegment_archetype()
        self.schedule_refresh()

    def _on_rarity_selected(self, combo: Gtk.ComboBoxText) -> None:
        idx = combo.get_active()
        if idx >= 0 and idx < len(self.presets):
            self.active_preset_idx = idx
            self._sync_ui_from_preset()
            self.schedule_refresh()

    def _on_custom_variant_edited(self, *_args: object) -> None:
        if self._updating_swatches or not self.presets:
            return
        p = self.presets[self.active_preset_idx]
        while len(p.region_colors) < 5:
            p.region_colors.append(p.region_colors[-1])
        for idx_b, btn in enumerate(self.region_color_buttons):
            p.region_colors[idx_b] = _gdk_to_rgb(btn.get_rgba())
        p.overlay = self.combo_overlay.get_active_id() or "none"
        p.overlay_intensity = float(self.scale_intensity.get_value())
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
        pal = self.palette if self.chk_snap_pal.get_active() else None
        if self.chk_matrix_mode.get_active():
            self.current_image = render_variant_matrix_preview(
                self.archetype_img,
                presets=self.presets,
                palette=pal,
                regions=self.regions,
                outline_mask=self.outline_mask,
            )
            before_ref = None
        else:
            p = self.presets[min(self.active_preset_idx, len(self.presets) - 1)]
            self.current_image = generate_variant(
                self.archetype_img,
                regions=self.regions,
                outline_mask=self.outline_mask,
                preset=p,
                palette=pal,
            )
            before_ref = self.archetype_img
        if self._is_active_on_canvas():
            self.canvas.set_image(
                self.current_image,
                before_img=before_ref,
                palette_limit=len(self.palette),
            )

    def _on_import_archetype(self, _btn: Gtk.Button) -> None:
        parent = self.get_toplevel()
        win = parent if isinstance(parent, Gtk.Window) else None
        dlg = Gtk.FileChooserDialog(
            title="Import Archetype PNG Icon",
            parent=win,
            action=Gtk.FileChooserAction.OPEN,
        )
        dlg.add_buttons(Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL, Gtk.STOCK_OPEN, Gtk.ResponseType.OK)
        if dlg.run() == Gtk.ResponseType.OK:
            filename = dlg.get_filename()
            if filename:
                try:
                    loaded_img = Image.open(filename).convert("RGBA")
                    self.set_custom_archetype(loaded_img, name=Path(filename).stem)
                    if self.status_cb:
                        self.status_cb(f"Loaded custom archetype: {filename}")
                except Exception as exc:
                    if self.status_cb:
                        self.status_cb(f"Error loading archetype: {exc}")
        dlg.destroy()

    def _on_export_single(self, _btn: Gtk.Button) -> None:
        parent = self.get_toplevel()
        win = parent if isinstance(parent, Gtk.Window) else None
        p = self.presets[min(self.active_preset_idx, len(self.presets) - 1)]
        dlg = Gtk.FileChooserDialog(
            title="Export Variant PNG",
            parent=win,
            action=Gtk.FileChooserAction.SAVE,
        )
        dlg.add_buttons(Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL, Gtk.STOCK_SAVE, Gtk.ResponseType.OK)
        dlg.set_do_overwrite_confirmation(True)
        dlg.set_current_name(f"{self.archetype_id}_{p.id}.png")
        if dlg.run() == Gtk.ResponseType.OK:
            filename = dlg.get_filename()
            if filename:
                pal = self.palette if self.chk_snap_pal.get_active() else None
                single_img = generate_variant(
                    self.archetype_img,
                    regions=self.regions,
                    outline_mask=self.outline_mask,
                    preset=p,
                    palette=pal,
                )
                png_p, _ = export_asset_png(
                    single_img,
                    Path(filename),
                    write_sidecar=True,
                    module_name="gear_forge",
                )
                if self.status_cb:
                    self.status_cb(f"Exported variant: {png_p}")
        dlg.destroy()

    def _on_export_batch(self, _btn: Gtk.Button) -> None:
        parent = self.get_toplevel()
        win = parent if isinstance(parent, Gtk.Window) else None
        dlg = Gtk.FileChooserDialog(
            title="Select Folder for Variant Matrix Batch Export",
            parent=win,
            action=Gtk.FileChooserAction.SELECT_FOLDER,
        )
        dlg.add_buttons(Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL, Gtk.STOCK_OPEN, Gtk.ResponseType.OK)
        if dlg.run() == Gtk.ResponseType.OK:
            folder = dlg.get_filename()
            if folder:
                pal = self.palette if self.chk_snap_pal.get_active() else None
                pngs, manifest = export_variant_matrix(
                    self.archetype_img,
                    archetype_name=self.archetype_id,
                    output_dir=Path(folder),
                    presets=self.presets,
                    num_regions=int(self.spin_k.get_value()),
                    palette=pal,
                    outline_l_threshold=float(self.scale_outline_thresh.get_value()),
                    regions=self.regions,
                    outline_mask=self.outline_mask,
                )
                if self.status_cb:
                    self.status_cb(f"Exported {len(pngs)} variants + {manifest.name} to {folder}")
        dlg.destroy()
