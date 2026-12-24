"""Modern featherweight GTK 3 Studio window for 64x64 multi-component UI generation & Atlas building.

Zero continuous timers, zero animation loops, zero live slider recomputations.
GPU/CPU runs strictly on explicit user clicks ('Generate 64x64' or 'Quick Bootstrap & Train').
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cairo
import gi
from PIL import Image

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
from gi.repository import GLib, Gtk  # noqa: E402

from pixel_ui.cli import default_project_path  # noqa: E402
from pixel_ui.components import (  # noqa: E402
    BADGE_SHAPES,
    COMPONENT_SAMPLE_PRESETS,
    COMPONENT_SPECS,
    COMPONENT_TYPES,
    FILL_MODES,
)
from pixel_ui.data.component_ui import build_component_dataset  # noqa: E402
from pixel_ui.model.component_sampler import (  # noqa: E402
    ComponentRequest,
    ComponentResult,
    build_composite_preview,
    generate_ui_component,
    save_component_results,
)
from pixel_ui.model.flow_sampler import (  # noqa: E402
    ModelBundle,
    load_model_bundle,
    resolve_device,
)
from pixel_ui.model.trainer import TrainConfig, train_flow_model  # noqa: E402
from pixel_ui.postprocess.pixel_polish import polish_pixel_ui  # noqa: E402
from pixel_ui.ui.atlas_view import AtlasBuilderView  # noqa: E402
from pixel_ui.ui.cairo_utils import (  # noqa: E402
    build_checkerboard_pattern,
    pil_rgba_to_cairo_surface,
)
from pixel_ui.ui.theme import apply_studio_theme  # noqa: E402

# Keep index 0 & 1 aligned with classic presets (index 1 -> combo active 2 has "pastel")
GUI_PRESETS: List[Tuple[str, str, str, str, str, str]] = [
    (
        "Frame (Full) — Wood Fantasy + Gold Trim",
        "frame",
        "full",
        "shield",
        "wood fantasy frame, gold trim, thick beveled border, ornate corners",
        "warm brown wood planks",
    ),
    (
        "Button — Pastel Pink Glossy (Unpressed / Pressed)",
        "button",
        "full",
        "shield",
        "pastel pink glossy button, cream border, rounded corners",
        "",
    ),
] + [
    p for p in COMPONENT_SAMPLE_PRESETS
    if p[4] != "pastel pink glossy button, cream border, rounded corners"
]

SAMPLE_PROMPTS: List[str] = [p[4] for p in GUI_PRESETS]

_PART_DISPLAY_NAMES: Dict[str, str] = {
    "button_unpressed": "Unpressed",
    "button_pressed": "Pressed",
    "frame_empty": "Empty (Hollow)",
    "frame_full": "Full",
    "frame_border": "Border Layer",
    "frame_fill": "Fill Layer",
    "bar_frame": "Bar Frame",
    "bar_fill": "Bar Fill",
    "slider_track": "Track",
    "slider_fill": "Active Fill",
    "slider_handle": "Handle",
    "slot_default": "Default",
    "slot_selected": "Selected",
    "checkbox_off": "Off",
    "checkbox_on": "On (Checked)",
    "toggle_off": "Off (Left)",
    "toggle_on": "On (Right)",
    "tab_inactive": "Inactive",
    "tab_active": "Active",
    "badge_empty": "Empty (Bezel)",
    "badge_full": "Full",
    "badge_border": "Bezel Layer",
    "badge_fill": "Fill Layer",
    "asset": "Asset",
    "__composite__": "Composite",
}


class PixelUIWindow(Gtk.Window):
    """Dark pixel-art Studio GTK 3 window combining 64x64 UI Component Generator & Atlas Builder."""

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        data_dir: Optional[Union[str, Path]] = None,
        custom_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        super().__init__(title="PixelUI-64 Studio")
        apply_studio_theme()
        self.get_style_context().add_class("studio-window")
        self.set_default_size(940, 680)
        self.set_border_width(0)
        self.set_resizable(True)

        self.checkpoint_path = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else default_project_path("checkpoints/ui64_flow.pt")
        )
        self.data_dir = (
            Path(data_dir)
            if data_dir is not None
            else default_project_path("data/ui64")
        )
        self.custom_dir = (
            Path(custom_dir)
            if custom_dir is not None
            else default_project_path("data/custom")
        )

        self.bundle: Optional[ModelBundle] = None
        self.raw_results: List[ComponentResult] = []
        self.results: List[ComponentResult] = []
        self.raw_candidates: List[Image.Image] = []
        self.candidates: List[Image.Image] = []
        self.candidate_surfaces: List[cairo.ImageSurface] = []
        self.active_index: int = 0
        self.active_part_key: str = ""
        self._active_part_order: List[str] = []
        self._active_part_images: Dict[str, Image.Image] = {}
        self._active_part_surfaces: Dict[str, cairo.ImageSurface] = {}
        self._busy: bool = False
        self._training: bool = False
        self._destroyed: bool = False
        self._updating_preset: bool = False
        self._stop_event = threading.Event()
        self.active_timer_ids: List[int] = []  # Kept strictly empty: zero background timers

        self._checker_4x = build_checkerboard_pattern(tile_px=16)
        self._checker_1x = build_checkerboard_pattern(tile_px=8)

        self._build_widgets()
        self.connect("destroy", self._on_destroy)

        self._sync_component_controls()
        self._try_load_checkpoint()

    def _device_summary(self) -> str:
        dev = self.bundle.device if self.bundle is not None else resolve_device(None)
        if dev.type == "cuda" and __import__("torch").cuda.is_available():
            gpu_name = __import__("torch").cuda.get_device_name(0)
            return f"CUDA: {gpu_name}"
        return "CPU"

    def _build_widgets(self) -> None:
        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        self.add(outer)

        # ---- Top Studio Header Bar ----
        header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        header.get_style_context().add_class("studio-header")

        brand_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=1)
        title_lbl = Gtk.Label(label="PixelUI-64 Studio")
        title_lbl.set_xalign(0.0)
        title_lbl.get_style_context().add_class("studio-title")
        sub_lbl = Gtk.Label(label="64×64 Multi-Component UI Generator & Atlas Builder")
        sub_lbl.set_xalign(0.0)
        sub_lbl.get_style_context().add_class("studio-subtitle")
        brand_box.pack_start(title_lbl, False, False, 0)
        brand_box.pack_start(sub_lbl, False, False, 0)
        header.pack_start(brand_box, False, False, 0)

        # Segmented workspace tab buttons (Generator | Atlas Builder)
        tab_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        tab_box.set_valign(Gtk.Align.CENTER)
        self.tab_gen_button = Gtk.Button(label="Generator")
        self.tab_gen_button.get_style_context().add_class("tab-btn")
        self.tab_gen_button.get_style_context().add_class("tab-active")
        self.tab_gen_button.connect("clicked", lambda _b: self.switch_tab("generator"))

        self.tab_atlas_button = Gtk.Button(label="Atlas Builder (0)")
        self.tab_atlas_button.get_style_context().add_class("tab-btn")
        self.tab_atlas_button.connect("clicked", lambda _b: self.switch_tab("atlas"))

        tab_box.pack_start(self.tab_gen_button, False, False, 0)
        tab_box.pack_start(self.tab_atlas_button, False, False, 0)
        header.pack_start(tab_box, False, False, 8)

        # Model status pill + Quick Bootstrap & Train
        self.model_status_label = Gtk.Label(label="Checking checkpoint...")
        self.model_status_label.set_xalign(0.0)
        self.model_status_label.set_hexpand(True)
        self.model_status_label.set_max_width_chars(38)
        self.model_status_label.set_ellipsize(3)  # PANGO_ELLIPSIZE_END
        self.model_status_label.get_style_context().add_class("status-pill")

        self.train_button = Gtk.Button(label="Quick Bootstrap & Train")
        self.train_button.set_valign(Gtk.Align.CENTER)
        self.train_button.set_tooltip_text(
            "Build 64x64 multi-component UI dataset (if missing) + train checkpoint in background"
        )
        self.train_button.connect("clicked", self._on_quick_train_clicked)

        header.pack_start(self.model_status_label, True, True, 0)
        header.pack_end(self.train_button, False, False, 0)
        outer.pack_start(header, False, False, 0)

        # Training progress bar (hidden at idle)
        self.progress_bar = Gtk.ProgressBar()
        self.progress_bar.set_show_text(True)
        self.progress_bar.set_margin_start(12)
        self.progress_bar.set_margin_end(12)
        self.progress_bar.set_margin_top(6)
        self.progress_bar.set_no_show_all(True)
        self.progress_bar.hide()
        outer.pack_start(self.progress_bar, False, False, 0)

        # ---- Main Stack: Generator Page & Atlas Builder Page ----
        self.main_stack = Gtk.Stack()
        self.main_stack.set_transition_type(Gtk.StackTransitionType.NONE)
        self.main_stack.set_homogeneous(False)
        self.main_stack.set_border_width(12)

        gen_page = self._build_generator_page()
        self.atlas_view = AtlasBuilderView(
            parent_window=self,
            on_change=self._on_atlas_count_changed,
        )

        self.main_stack.add_named(gen_page, "generator")
        self.main_stack.add_named(self.atlas_view, "atlas")
        outer.pack_start(self.main_stack, True, True, 0)
        outer.show_all()
        self.main_stack.set_visible_child_name("generator")

    def _build_generator_page(self) -> Gtk.Box:
        """Build the balanced 2-column Generator workspace (Left: Controls, Right: Preview & Export)."""
        page = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=14)
        page.set_hexpand(True)
        page.set_vexpand(True)

        # ==== LEFT COLUMN: Controls ====
        left_col = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        left_col.set_size_request(450, -1)
        left_col.set_hexpand(True)

        # Card 1: Component & Contextual Options
        comp_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        comp_card.get_style_context().add_class("studio-card")

        lbl_comp = Gtk.Label(label="COMPONENT & PRESET")
        lbl_comp.set_xalign(0.0)
        lbl_comp.get_style_context().add_class("card-title")
        comp_card.pack_start(lbl_comp, False, False, 0)

        comp_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        comp_row.pack_start(Gtk.Label(label="Component:"), False, False, 0)
        self.component_combo = Gtk.ComboBoxText()
        for c_key in COMPONENT_TYPES:
            self.component_combo.append(c_key, COMPONENT_SPECS[c_key].display_name)
        self.component_combo.set_active_id("button")
        self.component_combo.connect("changed", self._on_component_changed)
        comp_row.pack_start(self.component_combo, True, True, 0)
        comp_card.pack_start(comp_row, False, False, 0)

        preset_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        preset_row.pack_start(Gtk.Label(label="Preset:"), False, False, 0)
        self.preset_combo = Gtk.ComboBoxText()
        self.preset_combo.append_text("Sample Presets...")
        for label, *_ in GUI_PRESETS:
            self.preset_combo.append_text(label)
        self.preset_combo.set_active(0)
        self.preset_combo.connect("changed", self._on_preset_changed)
        preset_row.pack_start(self.preset_combo, True, True, 0)
        comp_card.pack_start(preset_row, False, False, 0)

        # Contextual options sub-row (never widens left_col beyond 450px)
        self.comp_opts_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        self.comp_opts_row.set_no_show_all(True)

        self.mode_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=4)
        self.mode_box.set_no_show_all(True)
        self.mode_box.pack_start(Gtk.Label(label="Mode:"), False, False, 0)
        self.mode_combo = Gtk.ComboBoxText()
        for m in FILL_MODES:
            self.mode_combo.append(m, m.capitalize())
        self.mode_combo.set_active_id("full")
        self.mode_combo.connect("changed", self._on_mode_changed)
        self.mode_box.pack_start(self.mode_combo, False, False, 0)
        self.comp_opts_row.pack_start(self.mode_box, False, False, 0)

        self.shape_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=4)
        self.shape_box.set_no_show_all(True)
        self.shape_box.pack_start(Gtk.Label(label="Shape:"), False, False, 0)
        self.shape_combo = Gtk.ComboBoxText()
        for s in BADGE_SHAPES:
            self.shape_combo.append(s, s.capitalize())
        self.shape_combo.set_active_id("shield")
        self.shape_box.pack_start(self.shape_combo, False, False, 0)
        self.comp_opts_row.pack_start(self.shape_box, False, False, 0)

        self.export_layers_check = Gtk.CheckButton(label="Separate Layers")
        self.export_layers_check.set_no_show_all(True)
        self.export_layers_check.set_active(False)
        self.comp_opts_row.pack_start(self.export_layers_check, False, False, 0)

        self.include_slider_fill_check = Gtk.CheckButton(label="Include Active Fill Layer")
        self.include_slider_fill_check.set_no_show_all(True)
        self.include_slider_fill_check.set_active(True)
        self.comp_opts_row.pack_start(self.include_slider_fill_check, False, False, 0)

        comp_card.pack_start(self.comp_opts_row, False, False, 0)
        left_col.pack_start(comp_card, False, False, 0)

        # Card 2: Prompts
        prompt_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        prompt_card.get_style_context().add_class("studio-card")

        lbl_pr = Gtk.Label(label="STYLE PROMPTS")
        lbl_pr.set_xalign(0.0)
        lbl_pr.get_style_context().add_class("card-title")
        prompt_card.pack_start(lbl_pr, False, False, 0)

        self.primary_label = Gtk.Label(label="Primary Style Prompt:")
        self.primary_label.set_xalign(0.0)
        prompt_card.pack_start(self.primary_label, False, False, 0)

        self.prompt_entry = Gtk.Entry()
        self.prompt_entry.set_placeholder_text(
            "e.g. pastel pink glossy button, cream border, rounded corners"
        )
        self.prompt_entry.set_text(COMPONENT_SPECS["button"].default_primary_prompt)
        self.prompt_entry.connect("activate", self._on_generate_clicked)
        prompt_card.pack_start(self.prompt_entry, False, False, 0)

        self.secondary_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        self.secondary_box.set_no_show_all(True)
        self.secondary_label = Gtk.Label(label="Secondary Fill / Accent Prompt:")
        self.secondary_label.set_xalign(0.0)
        self.secondary_entry = Gtk.Entry()
        self.secondary_entry.set_placeholder_text(
            "e.g. dark obsidian stone, glowing crimson liquid, bright emerald"
        )
        self.secondary_entry.connect("activate", self._on_generate_clicked)
        self.secondary_box.pack_start(self.secondary_label, False, False, 0)
        self.secondary_box.pack_start(self.secondary_entry, False, False, 0)
        prompt_card.pack_start(self.secondary_box, False, False, 0)

        left_col.pack_start(prompt_card, False, False, 0)

        # Card 3: Generation Parameters
        opts_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        opts_card.get_style_context().add_class("studio-card")

        lbl_opt = Gtk.Label(label="SAMPLING & POLISH")
        lbl_opt.set_xalign(0.0)
        lbl_opt.get_style_context().add_class("card-title")
        opts_card.pack_start(lbl_opt, False, False, 0)

        opts_grid = Gtk.Grid()
        opts_grid.set_row_spacing(6)
        opts_grid.set_column_spacing(10)

        lbl_v = Gtk.Label(label="Variants:")
        lbl_v.set_xalign(0.0)
        self.variants_combo = Gtk.ComboBoxText()
        self.variants_combo.append_text("1")
        self.variants_combo.append_text("4")
        self.variants_combo.set_active(0)

        lbl_g = Gtk.Label(label="Guidance:")
        lbl_g.set_xalign(0.0)
        self.guidance_spin = Gtk.SpinButton.new_with_range(1.0, 8.0, 0.5)
        self.guidance_spin.set_digits(1)
        self.guidance_spin.set_value(3.5)

        lbl_st = Gtk.Label(label="Steps:")
        lbl_st.set_xalign(0.0)
        self.steps_spin = Gtk.SpinButton.new_with_range(10, 50, 5)
        self.steps_spin.set_digits(0)
        self.steps_spin.set_value(25)

        lbl_sd = Gtk.Label(label="Seed:")
        lbl_sd.set_xalign(0.0)
        self.seed_spin = Gtk.SpinButton.new_with_range(-1, 9999999, 1)
        self.seed_spin.set_digits(0)
        self.seed_spin.set_value(-1)
        self.seed_spin.set_tooltip_text("-1 for random seed")

        opts_grid.attach(lbl_v, 0, 0, 1, 1)
        opts_grid.attach(self.variants_combo, 1, 0, 1, 1)
        opts_grid.attach(lbl_g, 2, 0, 1, 1)
        opts_grid.attach(self.guidance_spin, 3, 0, 1, 1)
        opts_grid.attach(lbl_st, 0, 1, 1, 1)
        opts_grid.attach(self.steps_spin, 1, 1, 1, 1)
        opts_grid.attach(lbl_sd, 2, 1, 1, 1)
        opts_grid.attach(self.seed_spin, 3, 1, 1, 1)
        opts_card.pack_start(opts_grid, False, False, 0)

        self.polish_check = Gtk.CheckButton(label="Crisp Pixel Polish (Hard Alpha + Palette Snap)")
        self.polish_check.set_active(True)
        self.polish_check.connect("toggled", self._on_polish_toggled)

        self.symmetry_check = Gtk.CheckButton(label="Horizontal Symmetry (Symmetric Parts)")
        self.symmetry_check.set_active(False)

        opts_card.pack_start(self.polish_check, False, False, 0)
        opts_card.pack_start(self.symmetry_check, False, False, 0)
        left_col.pack_start(opts_card, False, False, 0)

        # Primary Generate CTA
        self.generate_button = Gtk.Button(label="Generate 64×64")
        self.generate_button.set_size_request(-1, 44)
        self.generate_button.get_style_context().add_class("primary-action")
        self.generate_button.connect("clicked", self._on_generate_clicked)
        left_col.pack_end(self.generate_button, False, False, 0)

        page.pack_start(left_col, True, True, 0)

        # ==== RIGHT COLUMN: Preview, States & Export ====
        right_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        right_card.get_style_context().add_class("studio-card")
        right_card.set_size_request(420, -1)

        prev_hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        lbl_prev = Gtk.Label(label="PIXEL-PERFECT PREVIEW (64×64)")
        lbl_prev.set_xalign(0.0)
        lbl_prev.get_style_context().add_class("card-title")
        prev_hdr.pack_start(lbl_prev, True, True, 0)
        right_card.pack_start(prev_hdr, False, False, 0)

        # Top preview area: 4x Nearest + right mini sidebar (1x + Candidates)
        preview_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        preview_row.set_halign(Gtk.Align.CENTER)

        well_4x = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        well_4x.get_style_context().add_class("preview-well")
        self.preview_area_4x = Gtk.DrawingArea()
        self.preview_area_4x.set_size_request(256, 256)
        self.preview_area_4x.connect("draw", self._on_draw_4x)
        well_4x.pack_start(self.preview_area_4x, False, False, 0)
        preview_row.pack_start(well_4x, False, False, 0)

        mini_col = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        mini_col.set_valign(Gtk.Align.START)

        lbl_1x = Gtk.Label(label="1× ACTUAL")
        lbl_1x.set_xalign(0.5)
        lbl_1x.get_style_context().add_class("card-title")
        mini_col.pack_start(lbl_1x, False, False, 0)

        well_1x = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        well_1x.get_style_context().add_class("preview-well")
        well_1x.set_halign(Gtk.Align.CENTER)
        self.preview_area_1x = Gtk.DrawingArea()
        self.preview_area_1x.set_size_request(64, 64)
        self.preview_area_1x.connect("draw", self._on_draw_1x)
        well_1x.pack_start(self.preview_area_1x, False, False, 0)
        mini_col.pack_start(well_1x, False, False, 0)

        lbl_cand = Gtk.Label(label="CANDIDATES")
        lbl_cand.set_xalign(0.5)
        lbl_cand.get_style_context().add_class("card-title")
        mini_col.pack_start(lbl_cand, False, False, 2)

        variants_grid = Gtk.Grid()
        variants_grid.set_row_spacing(4)
        variants_grid.set_column_spacing(4)
        variants_grid.set_halign(Gtk.Align.CENTER)
        self.variant_buttons: List[Gtk.Button] = []
        for idx in range(4):
            btn = Gtk.Button(label=f"#{idx + 1}")
            btn.set_size_request(48, 32)
            btn.set_sensitive(False)
            btn.connect("clicked", self._on_variant_selected, idx)
            variants_grid.attach(btn, idx % 2, idx // 2, 1, 1)
            self.variant_buttons.append(btn)
        mini_col.pack_start(variants_grid, False, False, 0)

        preview_row.pack_start(mini_col, False, False, 0)
        right_card.pack_start(preview_row, False, False, 0)

        # Parts / States chip bar
        self.parts_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        self.parts_box.set_halign(Gtk.Align.CENTER)
        self.part_buttons: Dict[str, Gtk.Button] = {}
        right_card.pack_start(self.parts_box, False, False, 0)

        # Info status pill
        self.info_label = Gtk.Label(label="Ready (64×64 RGBA)")
        self.info_label.set_xalign(0.0)
        self.info_label.set_line_wrap(True)
        self.info_label.set_max_width_chars(44)
        self.info_label.get_style_context().add_class("status-pill")
        right_card.pack_start(self.info_label, False, False, 0)

        right_card.pack_start(Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL), False, False, 2)

        # Export & Send-to-Atlas buttons
        save_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.save_button = Gtk.Button(label="Save 64x64 PNG...")
        self.save_button.set_size_request(-1, 34)
        self.save_button.set_sensitive(False)
        self.save_button.connect("clicked", self._on_save_clicked)

        self.save_set_button = Gtk.Button(label="Save All Parts...")
        self.save_set_button.set_size_request(-1, 34)
        self.save_set_button.set_sensitive(False)
        self.save_set_button.connect("clicked", self._on_save_set_clicked)

        save_row.pack_start(self.save_button, True, True, 0)
        save_row.pack_start(self.save_set_button, True, True, 0)
        right_card.pack_start(save_row, False, False, 0)

        atlas_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.send_part_atlas_button = Gtk.Button(label="+ Add Part to Atlas")
        self.send_part_atlas_button.set_size_request(-1, 34)
        self.send_part_atlas_button.set_sensitive(False)
        self.send_part_atlas_button.get_style_context().add_class("accent-action")
        self.send_part_atlas_button.connect("clicked", self._on_send_part_to_atlas)

        self.send_all_atlas_button = Gtk.Button(label="+ Add All Parts to Atlas")
        self.send_all_atlas_button.set_size_request(-1, 34)
        self.send_all_atlas_button.set_sensitive(False)
        self.send_all_atlas_button.get_style_context().add_class("accent-action")
        self.send_all_atlas_button.connect("clicked", self._on_send_all_to_atlas)

        atlas_row.pack_start(self.send_part_atlas_button, True, True, 0)
        atlas_row.pack_start(self.send_all_atlas_button, True, True, 0)
        right_card.pack_start(atlas_row, False, False, 0)

        page.pack_end(right_card, False, False, 0)
        return page

    # ---- Tab & Atlas Integration ----

    def switch_tab(self, tab_name: str) -> None:
        if tab_name not in ("generator", "atlas"):
            return
        self.main_stack.set_visible_child_name(tab_name)
        gen_ctx = self.tab_gen_button.get_style_context()
        atl_ctx = self.tab_atlas_button.get_style_context()
        if tab_name == "generator":
            gen_ctx.add_class("tab-active")
            atl_ctx.remove_class("tab-active")
        else:
            atl_ctx.add_class("tab-active")
            gen_ctx.remove_class("tab-active")

    def _on_atlas_count_changed(self, count: int) -> None:
        self.tab_atlas_button.set_label(f"Atlas Builder ({count})")

    def send_active_part_to_atlas(self) -> bool:
        img = self.get_active_image()
        if img is None:
            return False
        name = (
            self.active_part_key
            if self.active_part_key and not self.active_part_key.startswith("__")
            else f"{self.get_selected_component()}_asset"
        )
        item = self.atlas_view.add_tile(name=name, image=img)
        self.info_label.set_text(f"Sent '{item.name}' → Atlas ({item.col}, {item.row})")
        return True

    def send_active_set_to_atlas(self) -> int:
        res = self.get_active_result()
        if res is None or not res.parts:
            return 0
        named = list(res.parts.items())
        added = self.atlas_view.add_tiles(named)
        self.info_label.set_text(
            f"Sent {len(added)} part(s) → Atlas Builder ({len(self.atlas_view.doc.items)} total)"
        )
        return len(added)

    def _on_send_part_to_atlas(self, _btn: Gtk.Button) -> None:
        self.send_active_part_to_atlas()

    def _on_send_all_to_atlas(self, _btn: Gtk.Button) -> None:
        self.send_active_set_to_atlas()

    # ---- Component Control Synchronization ----

    def get_selected_component(self) -> str:
        return self.component_combo.get_active_id() or "button"

    def _show_container(self, box: Gtk.Box) -> None:
        for child in box.get_children():
            child.show_all()
        box.show()

    def _sync_component_controls(self) -> None:
        comp_key = self.get_selected_component()
        spec = COMPONENT_SPECS[comp_key]
        mode_val = self.mode_combo.get_active_id() or "full"
        any_opt_visible = False

        if spec.supports_mode:
            self._show_container(self.mode_box)
            any_opt_visible = True
        else:
            self.mode_box.hide()

        if spec.supports_shape:
            self._show_container(self.shape_box)
            any_opt_visible = True
        else:
            self.shape_box.hide()

        if spec.supports_mode and mode_val == "full":
            self.export_layers_check.show()
            any_opt_visible = True
        else:
            self.export_layers_check.hide()

        if comp_key == "slider":
            self.include_slider_fill_check.show()
            any_opt_visible = True
        else:
            self.include_slider_fill_check.hide()

        if any_opt_visible:
            self.comp_opts_row.show()
        else:
            self.comp_opts_row.hide()

        show_secondary = spec.supports_secondary_prompt and (
            (not spec.supports_mode) or mode_val == "full"
        )
        if show_secondary:
            self.secondary_label.set_text(spec.secondary_label)
            self.secondary_entry.set_placeholder_text(spec.secondary_placeholder)
            self._show_container(self.secondary_box)
        else:
            self.secondary_box.hide()

    def _on_component_changed(self, _combo: Gtk.ComboBoxText) -> None:
        self._sync_component_controls()
        if not self._updating_preset:
            comp_key = self.get_selected_component()
            spec = COMPONENT_SPECS[comp_key]
            if spec.default_primary_prompt:
                self.prompt_entry.set_text(spec.default_primary_prompt)
            self.secondary_entry.set_text(spec.default_secondary_prompt)

    def _on_mode_changed(self, _combo: Gtk.ComboBoxText) -> None:
        self._sync_component_controls()

    def _try_load_checkpoint(self) -> None:
        if self.checkpoint_path.is_file():
            try:
                self.bundle = load_model_bundle(self.checkpoint_path)
                v_tag = "v3" if self.bundle.unet.use_ref_cond else "legacy"
                self.model_status_label.set_text(
                    f"Loaded: {self.checkpoint_path.name} [{v_tag}] ({self._device_summary()})"
                )
                self.generate_button.set_sensitive(True)
                return
            except Exception as exc:
                self.bundle = None
                self.model_status_label.set_text(f"Checkpoint load error: {exc}")
                self.generate_button.set_sensitive(False)
                return

        self.bundle = None
        self.model_status_label.set_text(
            f"No checkpoint ({self._device_summary()}) — click Quick Bootstrap & Train"
        )
        self.generate_button.set_sensitive(False)

    def _set_busy(
        self,
        busy: bool,
        status_msg: Optional[str] = None,
        training: bool = False,
    ) -> None:
        self._busy = busy
        self._training = busy and training
        self.generate_button.set_sensitive((not busy) and (self.bundle is not None))
        if self._training:
            self.train_button.set_label("Cancel Training")
            self.train_button.set_sensitive(True)
        else:
            self.train_button.set_label("Quick Bootstrap & Train")
            self.train_button.set_sensitive(not busy)

        has_output = bool(self.results) or bool(self.candidates)
        self.save_button.set_sensitive((not busy) and has_output)
        self.send_part_atlas_button.set_sensitive((not busy) and has_output)

        has_multi = bool(self.results) and len(self.results[self.active_index].parts) > 1
        self.save_set_button.set_sensitive((not busy) and has_multi)
        self.send_all_atlas_button.set_sensitive((not busy) and has_output)

        if status_msg is not None:
            self.info_label.set_text(status_msg)

    def _on_preset_changed(self, combo: Gtk.ComboBoxText) -> None:
        idx = combo.get_active()
        if idx is not None and 1 <= idx <= len(GUI_PRESETS):
            _, comp_key, mode_val, shape_val, p_prompt, s_prompt = GUI_PRESETS[idx - 1]
            self._updating_preset = True
            try:
                self.component_combo.set_active_id(comp_key)
                self.mode_combo.set_active_id(mode_val)
                self.shape_combo.set_active_id(shape_val)
                self._sync_component_controls()
                self.prompt_entry.set_text(p_prompt)
                self.secondary_entry.set_text(s_prompt)
            finally:
                self._updating_preset = False

    def _update_active_chip_styles(self) -> None:
        for p_key, btn in self.part_buttons.items():
            ctx = btn.get_style_context()
            if p_key == self.active_part_key:
                ctx.add_class("chip-active")
            else:
                ctx.remove_class("chip-active")

        for idx, btn in enumerate(self.variant_buttons):
            ctx = btn.get_style_context()
            if idx == self.active_index and idx < len(self.results):
                ctx.add_class("chip-active")
            else:
                ctx.remove_class("chip-active")

    def _rebuild_active_surfaces(self) -> None:
        """Rebuild Cairo surfaces & part switcher buttons for the active candidate."""
        for child in list(self.parts_box.get_children()):
            self.parts_box.remove(child)
        self.part_buttons.clear()
        self._active_part_order = []
        self._active_part_images = {}
        self._active_part_surfaces = {}

        if 0 <= self.active_index < len(self.results):
            res = self.results[self.active_index]
            for part_key, img in res.parts.items():
                self._active_part_order.append(part_key)
                self._active_part_images[part_key] = img
                self._active_part_surfaces[part_key] = pil_rgba_to_cairo_surface(img)
            if res.composite_preview is not None:
                self._active_part_order.append("__composite__")
                self._active_part_images["__composite__"] = res.composite_preview
                self._active_part_surfaces["__composite__"] = pil_rgba_to_cairo_surface(
                    res.composite_preview
                )

            if self.active_part_key not in self._active_part_images and self._active_part_order:
                self.active_part_key = self._active_part_order[0]

            if len(self._active_part_order) > 1:
                for p_key in self._active_part_order:
                    lbl = _PART_DISPLAY_NAMES.get(p_key, p_key)
                    btn = Gtk.Button(label=lbl)
                    btn.connect("clicked", self._on_part_selected, p_key)
                    self.parts_box.pack_start(btn, False, False, 0)
                    self.part_buttons[p_key] = btn
                self.parts_box.show_all()

        self._update_active_chip_styles()

        # Keep legacy candidate lists synchronized
        self.candidates = [
            next(iter(r.parts.values())) for r in self.results if r.parts
        ]
        self.candidate_surfaces = [pil_rgba_to_cairo_surface(im) for im in self.candidates]
        self.preview_area_4x.queue_draw()
        self.preview_area_1x.queue_draw()

    def _apply_current_polish_mode(self) -> None:
        """Switch between raw and polished cached results instantaneously (no GPU re-run)."""
        if not self.raw_results:
            return
        use_polish = self.polish_check.get_active()
        rebuilt: List[ComponentResult] = []
        for raw_res in self.raw_results:
            src_map = raw_res.raw_parts if raw_res.raw_parts else raw_res.parts
            if use_polish:
                new_parts = {
                    k: (raw_res.parts[k].copy() if k in raw_res.parts else polish_pixel_ui(v))
                    for k, v in src_map.items()
                }
            else:
                new_parts = {k: v.copy() for k, v in src_map.items()}
            comp_prev = build_composite_preview(raw_res.component, new_parts)
            rebuilt.append(
                ComponentResult(
                    component=raw_res.component,
                    parts=new_parts,
                    raw_parts=raw_res.raw_parts,
                    composite_preview=comp_prev,
                )
            )
        self.results = rebuilt
        self._rebuild_active_surfaces()

    def _on_polish_toggled(self, _btn: Gtk.CheckButton) -> None:
        self._apply_current_polish_mode()

    def _on_part_selected(self, _btn: Gtk.Button, part_key: str) -> None:
        if part_key in self._active_part_images:
            self.active_part_key = part_key
            self._update_active_chip_styles()
            lbl = _PART_DISPLAY_NAMES.get(part_key, part_key)
            self.info_label.set_text(f"Viewing: {lbl} (64×64 RGBA)")
            self.preview_area_4x.queue_draw()
            self.preview_area_1x.queue_draw()

    def _on_variant_selected(self, _btn: Gtk.Button, index: int) -> None:
        if 0 <= index < len(self.results):
            self.active_index = index
            self._rebuild_active_surfaces()
            self.info_label.set_text(f"Selected candidate #{index + 1} (64×64 RGBA)")

    def _get_active_surface(self) -> Optional[cairo.ImageSurface]:
        if self.active_part_key in self._active_part_surfaces:
            return self._active_part_surfaces[self.active_part_key]
        if 0 <= self.active_index < len(self.candidate_surfaces):
            return self.candidate_surfaces[self.active_index]
        return None

    def _draw_surface_nearest(
        self,
        cr: cairo.Context,
        width: int,
        height: int,
        checker: cairo.SurfacePattern,
        scale: float,
    ) -> bool:
        cr.set_source(checker)
        cr.rectangle(0, 0, width, height)
        cr.fill()

        surf = self._get_active_surface()
        if surf is not None:
            cr.save()
            cr.scale(scale, scale)
            cr.set_source_surface(surf, 0, 0)
            cr.get_source().set_filter(cairo.FILTER_NEAREST)
            cr.paint()
            cr.restore()
        return False

    def _on_draw_4x(self, widget: Gtk.DrawingArea, cr: cairo.Context) -> bool:
        alloc = widget.get_allocation()
        scale = min(alloc.width, alloc.height) / 64.0 if alloc.width > 0 else 4.0
        return self._draw_surface_nearest(cr, alloc.width, alloc.height, self._checker_4x, scale)

    def _on_draw_1x(self, widget: Gtk.DrawingArea, cr: cairo.Context) -> bool:
        alloc = widget.get_allocation()
        return self._draw_surface_nearest(cr, alloc.width, alloc.height, self._checker_1x, 1.0)

    def get_active_image(self) -> Optional[Image.Image]:
        if self.active_part_key in self._active_part_images:
            return self._active_part_images[self.active_part_key]
        if 0 <= self.active_index < len(self.candidates):
            return self.candidates[self.active_index]
        return None

    def get_active_result(self) -> Optional[ComponentResult]:
        if 0 <= self.active_index < len(self.results):
            return self.results[self.active_index]
        return None

    def save_active_png(self, output_path: Union[str, Path]) -> Path:
        img = self.get_active_image()
        if img is None:
            raise RuntimeError("No generated 64x64 image available to save")
        assert img.size == (64, 64) and img.mode == "RGBA"
        out = Path(output_path)
        if out.suffix.lower() != ".png":
            out = out.with_suffix(".png")
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out, format="PNG")
        return out

    def save_active_component_set(self, output_dir: Union[str, Path]) -> List[Path]:
        res = self.get_active_result()
        if res is None:
            raise RuntimeError("No generated component set available to save")
        return save_component_results([res], Path(output_dir))

    def _on_generate_clicked(self, _widget: Gtk.Widget) -> None:
        if self._busy or self.bundle is None:
            return

        req = ComponentRequest(
            component=self.get_selected_component(),
            primary_prompt=self.prompt_entry.get_text().strip(),
            secondary_prompt=self.secondary_entry.get_text().strip(),
            mode=self.mode_combo.get_active_id() or "full",
            shape=self.shape_combo.get_active_id() or "shield",
            export_layers=bool(self.export_layers_check.get_active()),
            include_slider_fill=bool(self.include_slider_fill_check.get_active()),
        )
        num_variants = int(self.variants_combo.get_active_text() or "1")
        guidance = float(self.guidance_spin.get_value())
        steps = int(self.steps_spin.get_value())
        seed_val = int(self.seed_spin.get_value())
        seed: Optional[int] = seed_val if seed_val >= 0 else None
        symmetry = bool(self.symmetry_check.get_active())

        self._set_busy(True, f"Generating {req.component}...")
        bundle_ref = self.bundle

        def worker() -> None:
            t0 = time.time()
            try:
                comp_results = generate_ui_component(
                    checkpoint_or_bundle=bundle_ref,
                    request=req,
                    num_variants=num_variants,
                    steps=steps,
                    guidance_scale=guidance,
                    seed=seed,
                    enforce_h_symmetry=symmetry,
                    polish=True,
                )
                dt = time.time() - t0
                GLib.idle_add(self._on_generation_complete, comp_results, dt, None)
            except Exception as exc:
                GLib.idle_add(self._on_generation_complete, [], 0.0, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_generation_complete(
        self,
        raw_items: Sequence[Union[Image.Image, ComponentResult]],
        elapsed_sec: float,
        error_msg: Optional[str],
    ) -> bool:
        if self._destroyed:
            return False
        if error_msg is not None:
            self._set_busy(False, f"Error: {error_msg}")
            return False  # Run once only

        normalized: List[ComponentResult] = []
        raw_imgs_compat: List[Image.Image] = []
        for item in raw_items:
            if isinstance(item, ComponentResult):
                normalized.append(item)
                if item.raw_parts:
                    raw_imgs_compat.append(next(iter(item.raw_parts.values())))
                elif item.parts:
                    raw_imgs_compat.append(next(iter(item.parts.values())))
            else:
                normalized.append(
                    ComponentResult(
                        component="single",
                        parts={"asset": polish_pixel_ui(item)},
                        raw_parts={"asset": item},
                    )
                )
                raw_imgs_compat.append(item)

        self.raw_results = normalized
        self.raw_candidates = raw_imgs_compat
        self.active_index = 0
        self.active_part_key = ""
        self._apply_current_polish_mode()

        for idx, btn in enumerate(self.variant_buttons):
            btn.set_sensitive(idx < len(self.results))

        part_count = len(self.results[0].parts) if self.results else 0
        comp_lbl = self.results[0].component if self.results else "ui"
        self._set_busy(
            False,
            f"{comp_lbl}: {part_count} part(s) ×{len(self.results)} in {elapsed_sec:.2f}s",
        )
        return False  # Crucial: return False so GLib never repeats idle callback

    def _has_custom_pngs(self) -> bool:
        for folder in (self.custom_dir, self.data_dir / "custom"):
            if folder.is_dir():
                for p in folder.rglob("*"):
                    if p.is_file() and not p.name.startswith(".") and p.suffix.lower() == ".png":
                        return True
        return False

    def _on_quick_train_clicked(self, _widget: Gtk.Widget) -> None:
        if self._training:
            self._stop_event.set()
            self.train_button.set_sensitive(False)
            self.info_label.set_text("Cancelling training...")
            return
        if self._busy:
            return

        self._stop_event.clear()
        existing_is_v3 = bool(self.bundle is not None and self.bundle.unet.use_ref_cond)
        fine_tune = self.checkpoint_path.is_file() and existing_is_v3 and self._has_custom_pngs()
        upgrade_v2 = self.checkpoint_path.is_file() and (self.bundle is not None) and (not existing_is_v3)
        mode_msg = (
            "Fine-tuning on custom PNGs..."
            if fine_tune
            else ("Upgrading checkpoint to v3..." if upgrade_v2 else "Bootstrapping & training...")
        )

        self._set_busy(True, mode_msg, training=True)
        self.progress_bar.set_fraction(0.0)
        self.progress_bar.set_text("Preparing 64x64 multi-component UI dataset...")
        self.progress_bar.show()

        def worker() -> None:
            try:
                meta_file = self.data_dir / "metadata.jsonl"
                if not meta_file.is_file():
                    build_component_dataset(out_dir=self.data_dir, num_samples=6000, seed=42)

                cfg = TrainConfig(
                    data_dir=self.data_dir,
                    custom_dir=self.custom_dir if self.custom_dir.is_dir() else None,
                    out_path=self.checkpoint_path,
                    resume_from=self.checkpoint_path if fine_tune else None,
                    upgrade_from=self.checkpoint_path if upgrade_v2 else None,
                    epochs=12 if (fine_tune or upgrade_v2) else 28,
                    batch_size=24,
                    lr=2.0e-4 if (fine_tune or upgrade_v2) else 3.5e-4,
                )

                def on_epoch(epoch: int, total: int, loss: float) -> None:
                    GLib.idle_add(self._update_train_progress, epoch, total, loss)

                result = train_flow_model(
                    cfg,
                    progress_cb=on_epoch,
                    stop_event=self._stop_event,
                    verbose=True,
                )
                GLib.idle_add(self._on_train_complete, None, result.aborted)
            except Exception as exc:
                GLib.idle_add(self._on_train_complete, str(exc), False)

        threading.Thread(target=worker, daemon=True).start()

    def _update_train_progress(self, epoch: int, total: int, loss: float) -> bool:
        if self._destroyed:
            return False
        frac = min(1.0, max(0.0, float(epoch) / float(max(1, total))))
        self.progress_bar.set_fraction(frac)
        self.progress_bar.set_text(f"Epoch {epoch}/{total} — loss {loss:.4f}")
        return False

    def _on_train_complete(self, error_msg: Optional[str], aborted: bool = False) -> bool:
        if self._destroyed:
            return False
        self.progress_bar.hide()
        if error_msg is not None:
            self._set_busy(False, f"Train error: {error_msg}")
            return False
        if aborted:
            self._set_busy(False, "Training cancelled — checkpoint preserved")
            return False

        self._try_load_checkpoint()
        self._set_busy(False, "Training finished — ready to generate!")
        return False

    def _on_save_clicked(self, _widget: Gtk.Widget) -> None:
        if self.get_active_image() is None:
            return

        default_name = (
            f"{self.active_part_key}.png"
            if self.active_part_key and not self.active_part_key.startswith("__")
            else "ui_asset_64x64.png"
        )
        dialog = Gtk.FileChooserDialog(
            title="Save 64x64 RGBA PNG",
            parent=self,
            action=Gtk.FileChooserAction.SAVE,
        )
        dialog.add_buttons(
            Gtk.STOCK_CANCEL,
            Gtk.ResponseType.CANCEL,
            Gtk.STOCK_SAVE,
            Gtk.ResponseType.OK,
        )
        dialog.set_do_overwrite_confirmation(True)
        dialog.set_current_name(default_name)

        png_filter = Gtk.FileFilter()
        png_filter.set_name("PNG Images (*.png)")
        png_filter.add_pattern("*.png")
        dialog.add_filter(png_filter)

        response = dialog.run()
        selected_file = dialog.get_filename()
        dialog.destroy()

        if response == Gtk.ResponseType.OK and selected_file:
            try:
                saved = self.save_active_png(selected_file)
                self.info_label.set_text(f"Saved: {saved.name}")
            except OSError as exc:
                self.info_label.set_text(f"Save error: {exc}")

    def _on_save_set_clicked(self, _widget: Gtk.Widget) -> None:
        if self.get_active_result() is None:
            return

        dialog = Gtk.FileChooserDialog(
            title="Select Folder for Component PNG Set",
            parent=self,
            action=Gtk.FileChooserAction.SELECT_FOLDER,
        )
        dialog.add_buttons(
            Gtk.STOCK_CANCEL,
            Gtk.ResponseType.CANCEL,
            Gtk.STOCK_SAVE,
            Gtk.ResponseType.OK,
        )

        response = dialog.run()
        selected_dir = dialog.get_filename()
        dialog.destroy()

        if response == Gtk.ResponseType.OK and selected_dir:
            try:
                saved = self.save_active_component_set(selected_dir)
                self.info_label.set_text(f"Saved {len(saved)} parts to {Path(selected_dir).name}/")
            except OSError as exc:
                self.info_label.set_text(f"Save error: {exc}")

    def _on_destroy(self, _widget: Gtk.Widget) -> None:
        self._destroyed = True
        self._stop_event.set()


def run_gui(
    checkpoint_path: Optional[Union[str, Path]] = None,
    data_dir: Optional[Union[str, Path]] = None,
    custom_dir: Optional[Union[str, Path]] = None,
) -> int:
    ok, _ = Gtk.init_check(sys.argv)
    if not ok:
        print(
            "Error: Unable to initialize GTK 3 display. Use CLI subcommands "
            "(`dataset`, `train`, `generate`) in headless environments.",
            file=sys.stderr,
        )
        return 1

    win = PixelUIWindow(
        checkpoint_path=checkpoint_path,
        data_dir=data_dir,
        custom_dir=custom_dir,
    )
    win.connect("destroy", Gtk.main_quit)
    win.show_all()
    win._sync_component_controls()
    Gtk.main()
    return 0
