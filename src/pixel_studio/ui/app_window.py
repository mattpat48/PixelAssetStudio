"""Main GTK 3 ApplicationWindow and Application entry for PixelAssetStudio."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple
import gi
gi.require_version("Gdk", "3.0")
gi.require_version("Gtk", "3.0")
from gi.repository import Gio, Gtk
from PIL import Image

from ..core.palette import Palette, extract_palette_from_image, load_all_palettes
from ..core.project_profile import ProjectProfile, load_all_profiles
from ..modules.ai_cleaner import CleanerRecipe
from .palette_bar import PaletteBar
from .pixel_canvas import PixelCanvas
from .theme import apply_dark_theme
from .views import AICleanerView, GearForgeView, PatternForgeView, UIForgeView


class PixelStudioWindow(Gtk.ApplicationWindow):
    """Main desktop window unifying UI Forge, Pattern Forge, AI Cleaner, and Gear & Variant Forge."""

    def __init__(self, application: Optional[Gtk.Application] = None) -> None:
        super().__init__(application=application, title="PixelAssetStudio")
        apply_dark_theme()
        self.set_default_size(1280, 820)
        self.set_position(Gtk.WindowPosition.CENTER)

        self.profiles: Dict[str, ProjectProfile] = load_all_profiles()
        self.palettes: Dict[str, Palette] = load_all_palettes()

        self.active_profile: ProjectProfile = next(iter(self.profiles.values()))
        default_pal_id = self.active_profile.default_palette
        self.active_palette: Palette = self.palettes.get(default_pal_id) or next(iter(self.palettes.values()))

        self._build_header_bar()
        self._build_body()

    def _build_header_bar(self) -> None:
        hb = Gtk.HeaderBar()
        hb.set_show_close_button(True)
        hb.set_title("PixelAssetStudio")
        hb.set_subtitle("Pixel Art Suite — UI • Seamless Patterns • AI Cleaner • Gear Variants")

        # Profile selector
        hb.pack_start(Gtk.Label(label="Profile:"))
        self.combo_profile = Gtk.ComboBoxText()
        for pid, prof in self.profiles.items():
            self.combo_profile.append(pid, prof.name)
        self.combo_profile.set_active_id(self.active_profile.id)
        self.combo_profile.connect("changed", self._on_profile_changed)
        hb.pack_start(self.combo_profile)

        # Palette selector
        hb.pack_start(Gtk.Label(label="  Palette:"))
        self.combo_palette = Gtk.ComboBoxText()
        for pal_id, pal in self.palettes.items():
            self.combo_palette.append(pal_id, f"{pal.name} ({len(pal)})")
        self.combo_palette.set_active_id(self.active_palette.id)
        self.combo_palette.connect("changed", self._on_palette_changed)
        hb.pack_start(self.combo_palette)

        btn_extract = Gtk.Button(label="Extract Palette from PNG...")
        btn_extract.connect("clicked", self._on_extract_palette)
        hb.pack_start(btn_extract)

        # Recipe Save/Load on right side of HeaderBar
        btn_save_rec = Gtk.Button(label="Save Recipe")
        btn_save_rec.connect("clicked", self._on_save_recipe)
        hb.pack_end(btn_save_rec)

        btn_open_rec = Gtk.Button(label="Open Recipe")
        btn_open_rec.connect("clicked", self._on_open_recipe)
        hb.pack_end(btn_open_rec)

        self.set_titlebar(hb)

    def _build_body(self) -> None:
        root_vbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        self.add(root_vbox)

        # Main 3-column horizontal layout: Sidebar | Module Controls Stack | PixelCanvas
        main_hbox = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=0)
        main_hbox.set_hexpand(True)
        main_hbox.set_vexpand(True)
        root_vbox.pack_start(main_hbox, True, True, 0)

        self.canvas = PixelCanvas(on_color_picked=self._on_canvas_color_picked)
        self.canvas.set_margin_top(8)
        self.canvas.set_margin_bottom(8)
        self.canvas.set_margin_start(8)
        self.canvas.set_margin_end(8)

        self.stack = Gtk.Stack()
        self.stack.set_transition_type(Gtk.StackTransitionType.CROSSFADE)
        self.stack.set_transition_duration(120)
        self.stack.set_size_request(380, -1)

        self.sidebar = Gtk.StackSidebar()
        self.sidebar.set_stack(self.stack)
        self.sidebar.set_size_request(175, -1)
        main_hbox.pack_start(self.sidebar, False, False, 0)

        # Build the 4 module views
        self.ui_forge_view = UIForgeView(
            canvas=self.canvas,
            palette=self.active_palette,
            profile=self.active_profile,
            status_cb=self.set_status,
        )
        self.pattern_forge_view = PatternForgeView(
            canvas=self.canvas,
            palette=self.active_palette,
            profile=self.active_profile,
            status_cb=self.set_status,
        )
        self.ai_cleaner_view = AICleanerView(
            canvas=self.canvas,
            palette=self.active_palette,
            profile=self.active_profile,
            status_cb=self.set_status,
        )
        self.gear_forge_view = GearForgeView(
            canvas=self.canvas,
            palette=self.active_palette,
            profile=self.active_profile,
            status_cb=self.set_status,
        )

        self.stack.add_titled(self.ui_forge_view, "ui_forge", "1. UI Forge")
        self.stack.add_titled(self.pattern_forge_view, "pattern_forge", "2. Pattern Forge")
        self.stack.add_titled(self.ai_cleaner_view, "ai_cleaner", "3. AI & Image Cleaner")
        self.stack.add_titled(self.gear_forge_view, "gear_forge", "4. Gear & Variants")
        self.stack.connect("notify::visible-child-name", self._on_tab_switched)

        paned = Gtk.Paned(orientation=Gtk.Orientation.HORIZONTAL)
        paned.pack1(self.stack, resize=False, shrink=False)
        paned.pack2(self.canvas, resize=True, shrink=False)
        paned.set_position(410)
        main_hbox.pack_start(paned, True, True, 0)

        # Bottom PaletteBar + Status message
        self.palette_bar = PaletteBar(
            palette=self.active_palette,
            on_color_selected=self._on_palette_swatch_selected,
        )
        root_vbox.pack_start(self.palette_bar, False, False, 0)

        status_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        status_box.get_style_context().add_class("status-bar")
        self.status_label = Gtk.Label(
            label="Ready — Profile: ICB Mobile | Click any pixel on the canvas with Eyedropper or select a module.",
            xalign=0.0,
        )
        status_box.pack_start(self.status_label, True, True, 4)
        root_vbox.pack_start(status_box, False, False, 0)

        root_vbox.show_all()
        self.stack.set_visible_child_name("ui_forge")

        # Trigger initial view render on UI Forge
        self.ui_forge_view.refresh_preview()

    def set_status(self, message: str) -> None:
        if hasattr(self, "status_label"):
            self.status_label.set_text(message)

    def _on_tab_switched(self, stack: Gtk.Stack, _param: object) -> None:
        name = stack.get_visible_child_name()
        if name == "ui_forge":
            self.canvas.set_preview_mode("single")
            self.ui_forge_view.refresh_preview()
        elif name == "pattern_forge":
            self.canvas.set_preview_mode("tile_3x3")
            self.pattern_forge_view.refresh_preview()
        elif name == "ai_cleaner":
            self.canvas.set_preview_mode("single")
            self.ai_cleaner_view.refresh_preview()
        elif name == "gear_forge":
            self.canvas.set_preview_mode("single")
            self.gear_forge_view.refresh_preview()

    def _on_profile_changed(self, combo: Gtk.ComboBoxText) -> None:
        pid = combo.get_active_id()
        if pid and pid in self.profiles:
            self.active_profile = self.profiles[pid]
            if self.active_profile.default_palette in self.palettes:
                self.combo_palette.set_active_id(self.active_profile.default_palette)
            for view in (
                self.ui_forge_view,
                self.pattern_forge_view,
                self.ai_cleaner_view,
                self.gear_forge_view,
            ):
                view.apply_profile(self.active_profile)
            self.set_status(f"Switched profile to {self.active_profile.name}")

    def _on_palette_changed(self, combo: Gtk.ComboBoxText) -> None:
        pal_id = combo.get_active_id()
        if pal_id and pal_id in self.palettes:
            self.active_palette = self.palettes[pal_id]
            self.palette_bar.set_palette(self.active_palette)
            for view in (
                self.ui_forge_view,
                self.pattern_forge_view,
                self.ai_cleaner_view,
                self.gear_forge_view,
            ):
                view.set_palette(self.active_palette)
            self.set_status(f"Active palette: {self.active_palette.name} ({len(self.active_palette)} colors)")

    def _on_canvas_color_picked(self, rgb: Tuple[int, int, int], hex_str: str) -> None:
        vis = self.stack.get_visible_child_name()
        if vis == "ai_cleaner":
            self.ai_cleaner_view.on_canvas_color_picked(rgb)
            self.set_status(f"Eyedropper picked {hex_str} -> applied as AI Cleaner Chroma Key color")
        elif vis == "gear_forge":
            self.gear_forge_view.on_canvas_color_picked(rgb)
            reg_num = self.gear_forge_view.active_region_idx + 1
            self.set_status(f"Eyedropper picked {hex_str} -> applied to Gear Forge Region {reg_num}")
        else:
            self.set_status(f"Eyedropper picked {hex_str} RGB{rgb}")

    def _on_palette_swatch_selected(self, rgb: Tuple[int, int, int], hex_str: str) -> None:
        vis = self.stack.get_visible_child_name()
        if vis == "gear_forge":
            self.gear_forge_view.on_canvas_color_picked(rgb)
            reg_num = self.gear_forge_view.active_region_idx + 1
            self.set_status(f"Selected palette swatch {hex_str} -> assigned to Region {reg_num} (copied HEX)")
        else:
            self.set_status(f"Selected palette swatch {hex_str} RGB{rgb} (copied HEX to clipboard)")

    def _on_extract_palette(self, _btn: Gtk.Button) -> None:
        dlg = Gtk.FileChooserDialog(
            title="Extract CIELAB Palette from Reference PNG",
            parent=self,
            action=Gtk.FileChooserAction.OPEN,
        )
        dlg.add_buttons(Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL, Gtk.STOCK_OPEN, Gtk.ResponseType.OK)
        if dlg.run() == Gtk.ResponseType.OK:
            filename = dlg.get_filename()
            if filename:
                try:
                    ref_img = Image.open(filename).convert("RGBA")
                    stem = Path(filename).stem
                    extracted = extract_palette_from_image(
                        ref_img,
                        num_colors=24,
                        name=f"Extracted ({stem})",
                    )
                    self.palettes[extracted.id] = extracted
                    self.combo_palette.append(extracted.id, f"{extracted.name} ({len(extracted)})")
                    self.combo_palette.set_active_id(extracted.id)
                    self.set_status(f"Extracted {len(extracted)}-color palette from {Path(filename).name}")
                except Exception as exc:
                    self.set_status(f"Palette extraction failed: {exc}")
        dlg.destroy()

    def _on_save_recipe(self, _btn: Gtk.Button) -> None:
        dlg = Gtk.FileChooserDialog(
            title="Save AI Cleaner Recipe JSON",
            parent=self,
            action=Gtk.FileChooserAction.SAVE,
        )
        dlg.add_buttons(Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL, Gtk.STOCK_SAVE, Gtk.ResponseType.OK)
        dlg.set_do_overwrite_confirmation(True)
        dlg.set_current_name("cleaner_recipe.json")
        if dlg.run() == Gtk.ResponseType.OK:
            filename = dlg.get_filename()
            if filename:
                rec = self.ai_cleaner_view.get_recipe()
                p = rec.save_file(filename)
                self.set_status(f"Saved recipe to {p}")
        dlg.destroy()

    def _on_open_recipe(self, _btn: Gtk.Button) -> None:
        dlg = Gtk.FileChooserDialog(
            title="Open AI Cleaner Recipe JSON",
            parent=self,
            action=Gtk.FileChooserAction.OPEN,
        )
        dlg.add_buttons(Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL, Gtk.STOCK_OPEN, Gtk.ResponseType.OK)
        if dlg.run() == Gtk.ResponseType.OK:
            filename = dlg.get_filename()
            if filename:
                try:
                    rec = CleanerRecipe.load_file(filename)
                    if rec.palette_id in self.palettes:
                        self.combo_palette.set_active_id(rec.palette_id)
                    self.ai_cleaner_view.set_recipe(rec)
                    self.stack.set_visible_child_name("ai_cleaner")
                    self.set_status(f"Loaded recipe from {filename}")
                except Exception as exc:
                    self.set_status(f"Failed to load recipe: {exc}")
        dlg.destroy()


class PixelStudioApp(Gtk.Application):
    """GTK 3 Application wrapper for PixelAssetStudio."""

    def __init__(self) -> None:
        super().__init__(
            application_id="org.pixelassetstudio.app",
            flags=Gio.ApplicationFlags.NON_UNIQUE,
        )
        self.window: Optional[PixelStudioWindow] = None

    def do_activate(self) -> None:
        if self.window is None:
            self.window = PixelStudioWindow(application=self)
        self.window.show_all()
        self.window.present()
