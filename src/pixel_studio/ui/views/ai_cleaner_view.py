"""GTK 3 View for Module 3 — AI & Image Cleaner."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple
import gi
gi.require_version("Gdk", "3.0")
gi.require_version("Gtk", "3.0")
from gi.repository import Gdk, GLib, Gtk
import numpy as np
from PIL import Image, ImageFilter

from ...core.color_space import hex_to_rgb, rgb_to_hex
from ...core.exporter import export_asset_png
from ...core.palette import Palette
from ...core.project_profile import ProjectProfile
from ...modules.ai_cleaner import CleanerRecipe, clean_ai_image, process_folder
from ..pixel_canvas import PixelCanvas


def _rgb_to_gdk(rgb: Sequence[int]) -> Gdk.RGBA:
    return Gdk.RGBA(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0, 1.0)


def _gdk_to_rgb(c: Gdk.RGBA) -> Tuple[int, int, int]:
    return (
        int(round(c.red * 255.0)),
        int(round(c.green * 255.0)),
        int(round(c.blue * 255.0)),
    )


def _generate_demo_ai_building() -> Image.Image:
    """
    Create a synthetic high-res (320x320) 'AI-like' illustration of a Gelato Shop building
    with a light background and anti-aliased/blurred mixell edges for instant demo preview.
    """
    lw, lh = 40, 40
    arr = np.zeros((lh, lw, 4), dtype=np.uint8)
    # Soft off-white background
    arr[:, :] = (244, 240, 248, 255)

    # Shop walls
    arr[16:35, 8:32] = (255, 226, 194, 255)
    # Shop dark foundation
    arr[33:36, 7:33] = (115, 74, 58, 255)
    # Striped awning (strawberry & cream)
    for x in range(6, 34):
        if ((x - 6) // 3) % 2 == 0:
            arr[12:17, x] = (245, 98, 155, 255)
        else:
            arr[12:17, x] = (255, 245, 228, 255)
    # Roof dome / giant ice cream scoop on roof
    yy, xx = np.indices((lh, lw))
    dome = ((xx - 20) ** 2 + (yy - 10) ** 2) <= 36
    arr[dome & (yy <= 12)] = (148, 242, 215, 255)
    cherry = ((xx - 20) ** 2 + (yy - 4) ** 2) <= 4
    arr[cherry] = (228, 59, 68, 255)
    # Door & window
    arr[23:33, 12:18] = (148, 77, 36, 255)
    arr[21:28, 21:29] = (158, 227, 255, 255)

    # Upscale 8x to 320x320 and apply slight Gaussian blur to simulate AI mixells
    base = Image.fromarray(arr, mode="RGBA")
    resample_bilinear = getattr(Image, "Resampling", Image).BILINEAR
    upscaled = base.resize((320, 320), resample=resample_bilinear)
    return upscaled.filter(ImageFilter.GaussianBlur(radius=1.1))


class AICleanerView(Gtk.Box):
    """Controls and workflow for Module 3: AI & Image Cleaner."""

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

        self.recipe = CleanerRecipe(palette_id=palette.id)
        self.source_image: Image.Image = _generate_demo_ai_building()
        self.cleaned_image: Image.Image = Image.new("RGBA", (160, 160))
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

        # Top source loader
        hb_src = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        btn_open = Gtk.Button(label="Import High-Res AI Image...")
        btn_open.connect("clicked", self._on_import_source)
        hb_src.pack_start(btn_open, True, True, 0)

        btn_split = Gtk.Button(label="Before/After Split")
        btn_split.connect("clicked", lambda _b: self.canvas.set_preview_mode("split_wipe"))
        hb_src.pack_start(btn_split, False, False, 0)
        box.pack_start(hb_src, False, False, 0)

        # Section 1: Target Resolution & Framing
        sec1 = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        sec1.get_style_context().add_class("panel-box")
        lbl1 = Gtk.Label(label="1. Target Preset & Pre-Fit", xalign=0.0)
        lbl1.get_style_context().add_class("section-title")
        sec1.pack_start(lbl1, False, False, 0)

        g1 = Gtk.Grid(column_spacing=8, row_spacing=6)
        sec1.pack_start(g1, False, False, 0)

        g1.attach(Gtk.Label(label="Preset Size:", xalign=0.0), 0, 0, 1, 1)
        self.combo_preset = Gtk.ComboBoxText()
        self.combo_preset.append("160x160", "Building / Large Sprite (160×160)")
        self.combo_preset.append("64x64", "Item / Gear Icon (64×64)")
        self.combo_preset.append("128x128", "Medium Prop (128×128)")
        self.combo_preset.append("256x256", "HD Building / Boss (256×256)")
        self.combo_preset.append("270x480", "ICB Mobile Background (270×480)")
        self.combo_preset.append("540x960", "ICB Mobile HD Background (540×960)")
        self.combo_preset.append("360x640", "Generic Mobile Background (360×640)")
        self.combo_preset.set_active_id("160x160")
        self.combo_preset.connect("changed", self._on_preset_size_changed)
        g1.attach(self.combo_preset, 1, 0, 1, 1)

        g1.attach(Gtk.Label(label="Target W / H:", xalign=0.0), 0, 1, 1, 1)
        wh_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=4)
        self.spin_w = Gtk.SpinButton.new_with_range(16, 1024, 8)
        self.spin_w.set_value(self.recipe.target_w)
        self.spin_w.connect("value-changed", self._on_param_changed)
        self.spin_h = Gtk.SpinButton.new_with_range(16, 1024, 8)
        self.spin_h.set_value(self.recipe.target_h)
        self.spin_h.connect("value-changed", self._on_param_changed)
        wh_box.pack_start(self.spin_w, True, True, 0)
        wh_box.pack_start(self.spin_h, True, True, 0)
        g1.attach(wh_box, 1, 1, 1, 1)

        g1.attach(Gtk.Label(label="Resize Mode:", xalign=0.0), 0, 2, 1, 1)
        self.combo_resize = Gtk.ComboBoxText()
        self.combo_resize.append("autocrop_fit", "AutoCrop & Center Pad")
        self.combo_resize.append("contain_pad", "Contain (Keep Margins)")
        self.combo_resize.append("cover_crop", "Cover & Center Crop (BGs)")
        self.combo_resize.set_active_id(self.recipe.resize_mode)
        self.combo_resize.connect("changed", self._on_param_changed)
        g1.attach(self.combo_resize, 1, 2, 1, 1)

        g1.attach(Gtk.Label(label="Contrast:", xalign=0.0), 0, 3, 1, 1)
        self.scale_contrast = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0.5, 2.0, 0.05)
        self.scale_contrast.set_value(1.0)
        self.scale_contrast.set_hexpand(True)
        self.scale_contrast.connect("value-changed", self._on_param_changed)
        g1.attach(self.scale_contrast, 1, 3, 1, 1)

        g1.attach(Gtk.Label(label="Saturation:", xalign=0.0), 0, 4, 1, 1)
        self.scale_sat = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0.0, 2.0, 0.05)
        self.scale_sat.set_value(1.0)
        self.scale_sat.connect("value-changed", self._on_param_changed)
        g1.attach(self.scale_sat, 1, 4, 1, 1)

        g1.attach(Gtk.Label(label="Brightness:", xalign=0.0), 0, 5, 1, 1)
        self.scale_brightness = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0.5, 2.0, 0.05)
        self.scale_brightness.set_value(1.0)
        self.scale_brightness.connect("value-changed", self._on_param_changed)
        g1.attach(self.scale_brightness, 1, 5, 1, 1)

        box.pack_start(sec1, False, False, 0)

        # Section 2: Background Removal
        sec2 = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        sec2.get_style_context().add_class("panel-box")
        lbl2 = Gtk.Label(label="2. Background Keying & Defringe", xalign=0.0)
        lbl2.get_style_context().add_class("section-title")
        sec2.pack_start(lbl2, False, False, 0)

        g2 = Gtk.Grid(column_spacing=8, row_spacing=6)
        sec2.pack_start(g2, False, False, 0)

        g2.attach(Gtk.Label(label="BG Removal Mode:", xalign=0.0), 0, 0, 1, 1)
        self.combo_bg = Gtk.ComboBoxText()
        self.combo_bg.append("corner_floodfill", "Corner Floodfill (CIELAB)")
        self.combo_bg.append("chroma_key", "Chroma Key (Click Canvas Eyedropper)")
        self.combo_bg.append("none", "None (Keep Background)")
        self.combo_bg.set_active_id(self.recipe.bg_mode)
        self.combo_bg.connect("changed", self._on_param_changed)
        g2.attach(self.combo_bg, 1, 0, 1, 1)

        g2.attach(Gtk.Label(label="Chroma Key Color:", xalign=0.0), 0, 1, 1, 1)
        self.btn_bg_color = Gtk.ColorButton.new_with_rgba(_rgb_to_gdk(self.recipe.bg_key_color))
        self.btn_bg_color.connect("color-set", self._on_param_changed)
        g2.attach(self.btn_bg_color, 1, 1, 1, 1)

        g2.attach(Gtk.Label(label="CIELAB Tolerance:", xalign=0.0), 0, 2, 1, 1)
        self.scale_tol = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 2.0, 80.0, 2.0)
        self.scale_tol.set_value(self.recipe.bg_tolerance)
        self.scale_tol.set_hexpand(True)
        self.scale_tol.connect("value-changed", self._on_param_changed)
        g2.attach(self.scale_tol, 1, 2, 1, 1)

        g2.attach(Gtk.Label(label="Edge Defringe (px):", xalign=0.0), 0, 3, 1, 1)
        self.scale_defringe = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0, 3, 1)
        self.scale_defringe.set_value(self.recipe.defringe_px)
        self.scale_defringe.connect("value-changed", self._on_param_changed)
        g2.attach(self.scale_defringe, 1, 3, 1, 1)

        self.chk_contiguous = Gtk.CheckButton(label="Contiguous Floodfill (Protect Interior Highlights)")
        self.chk_contiguous.set_active(True)
        self.chk_contiguous.connect("toggled", self._on_param_changed)
        sec2.pack_start(self.chk_contiguous, False, False, 0)

        box.pack_start(sec2, False, False, 0)

        # Section 3: Anti-Mixell Grid Snap & Palette Quantizer
        sec3 = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        sec3.get_style_context().add_class("panel-box")
        lbl3 = Gtk.Label(label="3. Anti-Mixell Grid Snap & CIELAB Quantizer", xalign=0.0)
        lbl3.get_style_context().add_class("section-title")
        sec3.pack_start(lbl3, False, False, 0)

        self.chk_snap = Gtk.CheckButton(label="Enable Anti-Mixell Grid Snapper")
        self.chk_snap.set_active(True)
        self.chk_snap.connect("toggled", self._on_param_changed)
        sec3.pack_start(self.chk_snap, False, False, 0)

        self.chk_autoblock = Gtk.CheckButton(label="Auto-Detect Intrinsic Pixel Block Size")
        self.chk_autoblock.set_active(False)
        self.chk_autoblock.connect("toggled", self._on_param_changed)
        sec3.pack_start(self.chk_autoblock, False, False, 0)

        g3 = Gtk.Grid(column_spacing=8, row_spacing=6)
        sec3.pack_start(g3, False, False, 0)

        g3.attach(Gtk.Label(label="Cell Sampler:", xalign=0.0), 0, 0, 1, 1)
        self.combo_sampler = Gtk.ComboBoxText()
        self.combo_sampler.append("mode", "Majority / Mode (Rejects Edge Blur)")
        self.combo_sampler.append("center", "Center Pixel")
        self.combo_sampler.append("medoid", "Medoid CIELAB")
        self.combo_sampler.set_active_id(self.recipe.sampler_mode)
        self.combo_sampler.connect("changed", self._on_param_changed)
        g3.attach(self.combo_sampler, 1, 0, 1, 1)

        g3.attach(Gtk.Label(label="Palette Dither:", xalign=0.0), 0, 1, 1, 1)
        self.combo_dither = Gtk.ComboBoxText()
        self.combo_dither.append("nearest", "Nearest CIELAB (Cleanest)")
        self.combo_dither.append("bayer_4x4", "Ordered Bayer 4×4")
        self.combo_dither.append("floyd_steinberg", "Floyd-Steinberg")
        self.combo_dither.append("none", "None (Keep Original RGBA)")
        self.combo_dither.set_active_id(self.recipe.dither_mode)
        self.combo_dither.connect("changed", self._on_param_changed)
        g3.attach(self.combo_dither, 1, 1, 1, 1)

        box.pack_start(sec3, False, False, 0)

        # Section 4: Pixel-Art Finishing
        sec4 = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        sec4.get_style_context().add_class("panel-box")
        lbl4 = Gtk.Label(label="4. Pixel-Art Finishing (Outline & Shadow)", xalign=0.0)
        lbl4.get_style_context().add_class("section-title")
        sec4.pack_start(lbl4, False, False, 0)

        g4 = Gtk.Grid(column_spacing=8, row_spacing=6)
        sec4.pack_start(g4, False, False, 0)

        g4.attach(Gtk.Label(label="Outline Thickness:", xalign=0.0), 0, 0, 1, 1)
        self.scale_outline = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0, 2, 1)
        self.scale_outline.set_value(self.recipe.outline_thickness)
        self.scale_outline.set_hexpand(True)
        self.scale_outline.connect("value-changed", self._on_param_changed)
        g4.attach(self.scale_outline, 1, 0, 1, 1)

        g4.attach(Gtk.Label(label="Outline Mode:", xalign=0.0), 0, 1, 1, 1)
        self.combo_outline_mode = Gtk.ComboBoxText()
        self.combo_outline_mode.append("auto_dark", "Auto Dark Tint")
        self.combo_outline_mode.append("fixed_hex", "Fixed Outline Color")
        self.combo_outline_mode.set_active_id(self.recipe.outline_color_mode)
        self.combo_outline_mode.connect("changed", self._on_param_changed)
        g4.attach(self.combo_outline_mode, 1, 1, 1, 1)

        g4.attach(Gtk.Label(label="Fixed Outline Color:", xalign=0.0), 0, 2, 1, 1)
        self.btn_outline_c = Gtk.ColorButton.new_with_rgba(_rgb_to_gdk(hex_to_rgb(self.recipe.outline_fixed_hex)))
        self.btn_outline_c.connect("color-set", self._on_param_changed)
        g4.attach(self.btn_outline_c, 1, 2, 1, 1)

        g4.attach(Gtk.Label(label="Final Export Scale:", xalign=0.0), 0, 3, 1, 1)
        self.combo_scale = Gtk.ComboBoxText()
        self.combo_scale.append("1", "1x (Exact Target Size)")
        self.combo_scale.append("2", "2x (Integer Nearest)")
        self.combo_scale.append("4", "4x (Integer Nearest)")
        self.combo_scale.set_active_id("1")
        self.combo_scale.connect("changed", self._on_param_changed)
        g4.attach(self.combo_scale, 1, 3, 1, 1)

        self.chk_shadow = Gtk.CheckButton(label="Add Ground Drop Shadow")
        self.chk_shadow.set_active(False)
        self.chk_shadow.connect("toggled", self._on_param_changed)
        sec4.pack_start(self.chk_shadow, False, False, 0)

        box.pack_start(sec4, False, False, 0)

        # Section 5: Export & Folder Batch
        hb_exp = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        btn_exp = Gtk.Button(label="Export Cleaned PNG...")
        btn_exp.connect("clicked", self._on_export_single)
        hb_exp.pack_start(btn_exp, True, True, 0)

        btn_batch = Gtk.Button(label="Batch Clean Folder...")
        btn_batch.connect("clicked", self._on_batch_folder)
        hb_exp.pack_start(btn_batch, True, True, 0)
        box.pack_start(hb_exp, False, False, 0)

    def on_canvas_color_picked(self, rgb: Tuple[int, int, int]) -> None:
        """Receive eyedropper color from PixelCanvas and set it as Chroma Key background color."""
        self.btn_bg_color.set_rgba(_rgb_to_gdk(rgb))
        self.combo_bg.set_active_id("chroma_key")
        self.schedule_refresh()

    def apply_profile(self, profile: ProjectProfile) -> None:
        self.profile = profile
        w, h = profile.get_resolution("building", (160, 160))
        self.spin_w.set_value(w)
        self.spin_h.set_value(h)
        self.schedule_refresh()

    def set_palette(self, palette: Palette) -> None:
        self.palette = palette
        self.recipe.palette_id = palette.id
        self.schedule_refresh()

    def get_recipe(self) -> CleanerRecipe:
        self._sync_recipe_from_ui()
        return self.recipe

    def set_recipe(self, recipe: CleanerRecipe) -> None:
        self.recipe = recipe
        self.spin_w.set_value(recipe.target_w)
        self.spin_h.set_value(recipe.target_h)
        self.combo_resize.set_active_id(recipe.resize_mode)
        self.scale_contrast.set_value(recipe.contrast)
        self.scale_sat.set_value(recipe.saturation)
        self.scale_brightness.set_value(recipe.brightness)
        self.combo_bg.set_active_id(recipe.bg_mode)
        self.btn_bg_color.set_rgba(_rgb_to_gdk(recipe.bg_key_color))
        self.scale_tol.set_value(recipe.bg_tolerance)
        self.scale_defringe.set_value(recipe.defringe_px)
        self.chk_contiguous.set_active(recipe.bg_contiguous)
        self.chk_snap.set_active(recipe.snap_enabled)
        self.chk_autoblock.set_active(recipe.auto_detect_block_size)
        self.combo_sampler.set_active_id(recipe.sampler_mode)
        self.combo_dither.set_active_id(recipe.dither_mode)
        self.scale_outline.set_value(recipe.outline_thickness)
        self.combo_outline_mode.set_active_id(recipe.outline_color_mode)
        self.btn_outline_c.set_rgba(_rgb_to_gdk(hex_to_rgb(recipe.outline_fixed_hex)))
        self.chk_shadow.set_active(recipe.drop_shadow)
        self.combo_scale.set_active_id(str(recipe.final_export_scale))
        self.schedule_refresh()

    def _on_preset_size_changed(self, combo: Gtk.ComboBoxText) -> None:
        cid = combo.get_active_id()
        if cid and "x" in cid:
            w_s, h_s = cid.split("x", 1)
            self.spin_w.set_value(int(w_s))
            self.spin_h.set_value(int(h_s))
            if int(h_s) >= 400:
                self.combo_resize.set_active_id("cover_crop")
                self.combo_bg.set_active_id("none")
                self.scale_outline.set_value(0)
            self.schedule_refresh()

    def _on_param_changed(self, *_args: object) -> None:
        self.schedule_refresh()

    def schedule_refresh(self) -> None:
        if self._debounce_id is not None:
            GLib.source_remove(self._debounce_id)
        self._debounce_id = GLib.timeout_add(60, self._run_debounced_refresh)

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

    def _sync_recipe_from_ui(self) -> None:
        dither = self.combo_dither.get_active_id() or "nearest"
        prev = self.recipe
        self.recipe = CleanerRecipe(
            target_w=int(self.spin_w.get_value()),
            target_h=int(self.spin_h.get_value()),
            resize_mode=(self.combo_resize.get_active_id() or "autocrop_fit"),  # type: ignore[arg-type]
            padding=prev.padding,
            contrast=float(self.scale_contrast.get_value()),
            saturation=float(self.scale_sat.get_value()),
            brightness=float(self.scale_brightness.get_value()),
            bg_mode=(self.combo_bg.get_active_id() or "corner_floodfill"),  # type: ignore[arg-type]
            bg_key_color=_gdk_to_rgb(self.btn_bg_color.get_rgba()),
            bg_tolerance=float(self.scale_tol.get_value()),
            bg_contiguous=self.chk_contiguous.get_active(),
            defringe_px=int(self.scale_defringe.get_value()),
            alpha_cutoff=prev.alpha_cutoff,
            snap_enabled=self.chk_snap.get_active(),
            snap_grid_w=prev.snap_grid_w,
            snap_grid_h=prev.snap_grid_h,
            auto_detect_block_size=self.chk_autoblock.get_active(),
            sampler_mode=(self.combo_sampler.get_active_id() or "mode"),  # type: ignore[arg-type]
            palette_id=self.palette.id,
            quantize_enabled=(dither != "none"),
            dither_mode=dither,
            dither_strength=prev.dither_strength,
            outline_thickness=int(self.scale_outline.get_value()),
            outline_color_mode=(self.combo_outline_mode.get_active_id() or "auto_dark"),  # type: ignore[arg-type]
            outline_fixed_hex=rgb_to_hex(_gdk_to_rgb(self.btn_outline_c.get_rgba())),
            drop_shadow=self.chk_shadow.get_active(),
            shadow_offset=prev.shadow_offset,
            final_export_scale=int(self.combo_scale.get_active_id() or "1"),
        )

    def refresh_preview(self) -> None:
        self._sync_recipe_from_ui()
        self.cleaned_image = clean_ai_image(
            self.source_image,
            recipe=self.recipe,
            palette=self.palette,
        )
        if self._is_active_on_canvas():
            self.canvas.set_image(
                self.cleaned_image,
                before_img=self.source_image,
                palette_limit=len(self.palette),
            )

    def _on_import_source(self, _btn: Gtk.Button) -> None:
        parent = self.get_toplevel()
        win = parent if isinstance(parent, Gtk.Window) else None
        dlg = Gtk.FileChooserDialog(
            title="Import Source Image (AI / Illustration)",
            parent=win,
            action=Gtk.FileChooserAction.OPEN,
        )
        dlg.add_buttons(Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL, Gtk.STOCK_OPEN, Gtk.ResponseType.OK)
        if dlg.run() == Gtk.ResponseType.OK:
            filename = dlg.get_filename()
            if filename:
                try:
                    self.source_image = Image.open(filename).convert("RGBA")
                    self.refresh_preview()
                    if self.status_cb:
                        self.status_cb(f"Loaded source image: {filename}")
                except Exception as exc:
                    if self.status_cb:
                        self.status_cb(f"Failed to open image: {exc}")
        dlg.destroy()

    def _on_export_single(self, _btn: Gtk.Button) -> None:
        parent = self.get_toplevel()
        win = parent if isinstance(parent, Gtk.Window) else None
        dlg = Gtk.FileChooserDialog(
            title="Export Cleaned Pixel Art PNG",
            parent=win,
            action=Gtk.FileChooserAction.SAVE,
        )
        dlg.add_buttons(Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL, Gtk.STOCK_SAVE, Gtk.ResponseType.OK)
        dlg.set_do_overwrite_confirmation(True)
        dlg.set_current_name(f"cleaned_{self.recipe.target_w}x{self.recipe.target_h}.png")
        if dlg.run() == Gtk.ResponseType.OK:
            filename = dlg.get_filename()
            if filename:
                png_p, _ = export_asset_png(
                    self.cleaned_image,
                    Path(filename),
                    write_sidecar=True,
                    module_name="ai_cleaner",
                )
                if self.status_cb:
                    self.status_cb(f"Exported cleaned asset: {png_p}")
        dlg.destroy()

    def _on_batch_folder(self, _btn: Gtk.Button) -> None:
        parent = self.get_toplevel()
        win = parent if isinstance(parent, Gtk.Window) else None
        in_dlg = Gtk.FileChooserDialog(
            title="Select Source Folder to Batch Clean",
            parent=win,
            action=Gtk.FileChooserAction.SELECT_FOLDER,
        )
        in_dlg.add_buttons(Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL, Gtk.STOCK_OPEN, Gtk.ResponseType.OK)
        in_dir = in_dlg.get_filename() if in_dlg.run() == Gtk.ResponseType.OK else None
        in_dlg.destroy()
        if not in_dir:
            return

        out_dlg = Gtk.FileChooserDialog(
            title="Select Destination Folder for Cleaned PNGs",
            parent=win,
            action=Gtk.FileChooserAction.SELECT_FOLDER,
        )
        out_dlg.add_buttons(Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL, Gtk.STOCK_OPEN, Gtk.ResponseType.OK)
        out_dir = out_dlg.get_filename() if out_dlg.run() == Gtk.ResponseType.OK else None
        out_dlg.destroy()
        if not out_dir:
            return

        self._sync_recipe_from_ui()
        exported = process_folder(
            in_dir,
            out_dir,
            recipe=self.recipe,
            palette=self.palette,
            write_sidecar=True,
        )
        if self.status_cb:
            self.status_cb(f"Batch cleaned {len(exported)} images into {out_dir}")
