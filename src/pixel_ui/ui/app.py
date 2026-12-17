"""Minimal featherweight GTK 3 window for 64x64 pixel-art UI generation.

Zero continuous timers, zero animation loops, zero live slider recomputations.
GPU/CPU runs strictly on explicit user clicks ('Generate 64x64' or 'Quick Bootstrap & Train').
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import List, Optional, Union

import cairo
import gi
import numpy as np
from PIL import Image

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gdk, GLib, Gtk  # noqa: E402

from pixel_ui.cli import default_project_path  # noqa: E402
from pixel_ui.data.synthetic_ui import build_bootstrap_dataset  # noqa: E402
from pixel_ui.model.flow_sampler import (  # noqa: E402
    ModelBundle,
    load_model_bundle,
    resolve_device,
    sample_ui64,
)
from pixel_ui.model.trainer import TrainConfig, train_flow_model  # noqa: E402
from pixel_ui.postprocess.pixel_polish import polish_pixel_ui  # noqa: E402

SAMPLE_PROMPTS: List[str] = [
    "wooden fantasy panel, gold trim, thick beveled border, ornate corners",
    "pastel pink glossy button, cream border, rounded corners",
    "dark cyberpunk slot, neon cyan border, glowing chamfered corners",
    "gold royal shield badge, crimson fill, thick beveled border",
    "crystal ice bar, cyan fill, white thin glossy border",
    "minimal flat panel, charcoal fill, slate thin border, rounded corners",
    "obsidian dark frame, violet trim, double glowing border, ornate corners",
    "stone fantasy slot, emerald trim, thick riveted border, chunky pixel",
]


def pil_rgba_to_cairo_surface(image: Image.Image) -> cairo.ImageSurface:
    """Convert a PIL Image into an owned Cairo ARGB32 surface (premultiplied native endian)."""
    rgba_img = image.convert("RGBA")
    rgba = np.frombuffer(rgba_img.tobytes(), dtype=np.uint8).reshape(
        (rgba_img.height, rgba_img.width, 4)
    )
    height, width = rgba.shape[:2]

    alpha = rgba[:, :, 3:4].astype(np.uint16)
    r = ((rgba[:, :, 0:1].astype(np.uint16) * alpha + 127) // 255).astype(np.uint8)
    g = ((rgba[:, :, 1:2].astype(np.uint16) * alpha + 127) // 255).astype(np.uint8)
    b = ((rgba[:, :, 2:3].astype(np.uint16) * alpha + 127) // 255).astype(np.uint8)
    a = rgba[:, :, 3:4]

    if sys.byteorder == "little":
        native_bytes = np.concatenate([b, g, r, a], axis=2)
    else:
        native_bytes = np.concatenate([a, r, g, b], axis=2)

    buf = bytearray(np.ascontiguousarray(native_bytes).tobytes())
    stride = cairo.ImageSurface.format_stride_for_width(cairo.FORMAT_ARGB32, width)
    temp_surface = cairo.ImageSurface.create_for_data(
        buf, cairo.FORMAT_ARGB32, width, height, stride
    )

    owned = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
    ctx = cairo.Context(owned)
    ctx.set_operator(cairo.OPERATOR_SOURCE)
    ctx.set_source_surface(temp_surface, 0, 0)
    ctx.paint()
    return owned


def build_checkerboard_pattern(tile_px: int = 8) -> cairo.SurfacePattern:
    """Build a tiny 2x2 dark checkerboard pattern tiled in hardware via EXTEND_REPEAT."""
    size = tile_px * 2
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, size, size)
    ctx = cairo.Context(surf)

    # Dark neutral tile A
    ctx.set_source_rgb(0.13, 0.14, 0.16)
    ctx.rectangle(0, 0, size, size)
    ctx.fill()

    # Slightly lighter neutral tile B
    ctx.set_source_rgb(0.19, 0.20, 0.23)
    ctx.rectangle(tile_px, 0, tile_px, tile_px)
    ctx.rectangle(0, tile_px, tile_px, tile_px)
    ctx.fill()

    pattern = cairo.SurfacePattern(surf)
    pattern.set_extend(cairo.EXTEND_REPEAT)
    pattern.set_filter(cairo.FILTER_NEAREST)
    return pattern


class PixelUIWindow(Gtk.Window):
    """Compact GTK 3 prompt-to-64x64 UI generator window."""

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        data_dir: Optional[Union[str, Path]] = None,
        custom_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        super().__init__(title="PixelUI-64 Generator")
        self.set_default_size(620, 560)
        self.set_border_width(12)
        self.set_resizable(False)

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
        self.raw_candidates: List[Image.Image] = []
        self.candidates: List[Image.Image] = []
        self.candidate_surfaces: List[cairo.ImageSurface] = []
        self.active_index: int = 0
        self._busy: bool = False
        self._training: bool = False
        self._destroyed: bool = False
        self._stop_event = threading.Event()
        self.active_timer_ids: List[int] = []  # Kept strictly empty: zero background timers

        self._checker_4x = build_checkerboard_pattern(tile_px=16)
        self._checker_1x = build_checkerboard_pattern(tile_px=8)

        self._build_widgets()
        self.connect("destroy", self._on_destroy)

        self._try_load_checkpoint()

    def _device_summary(self) -> str:
        dev = self.bundle.device if self.bundle is not None else resolve_device(None)
        if dev.type == "cuda" and __import__("torch").cuda.is_available():
            gpu_name = __import__("torch").cuda.get_device_name(0)
            return f"CUDA: {gpu_name}"
        return "CPU"

    def _build_widgets(self) -> None:
        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        self.add(root)

        # 1. Model status bar + Quick Bootstrap & Train button
        status_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.model_status_label = Gtk.Label(label="Checking checkpoint...")
        self.model_status_label.set_xalign(0.0)
        self.model_status_label.set_hexpand(True)
        self.model_status_label.set_ellipsize(3)  # PANGO_ELLIPSIZE_END

        self.train_button = Gtk.Button(label="Quick Bootstrap & Train")
        self.train_button.set_tooltip_text(
            "Build 64x64 UI dataset (if missing) + train checkpoint in background"
        )
        self.train_button.connect("clicked", self._on_quick_train_clicked)

        status_row.pack_start(self.model_status_label, True, True, 0)
        status_row.pack_end(self.train_button, False, False, 0)
        root.pack_start(status_row, False, False, 0)

        self.progress_bar = Gtk.ProgressBar()
        self.progress_bar.set_show_text(True)
        self.progress_bar.set_no_show_all(True)
        self.progress_bar.hide()
        root.pack_start(self.progress_bar, False, False, 0)

        root.pack_start(Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL), False, False, 0)

        # 2. Stylistic prompt entry + preset dropdown
        prompt_header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        prompt_lbl = Gtk.Label(label="Style Prompt:")
        prompt_lbl.set_xalign(0.0)

        self.preset_combo = Gtk.ComboBoxText()
        self.preset_combo.append_text("Sample Prompts...")
        for sp in SAMPLE_PROMPTS:
            self.preset_combo.append_text(sp)
        self.preset_combo.set_active(0)
        self.preset_combo.connect("changed", self._on_preset_changed)

        prompt_header.pack_start(prompt_lbl, False, False, 0)
        prompt_header.pack_end(self.preset_combo, False, False, 0)
        root.pack_start(prompt_header, False, False, 0)

        self.prompt_entry = Gtk.Entry()
        self.prompt_entry.set_placeholder_text(
            "e.g. wooden fantasy panel, gold trim, thick beveled border"
        )
        self.prompt_entry.set_text(SAMPLE_PROMPTS[0])
        self.prompt_entry.connect("activate", self._on_generate_clicked)
        root.pack_start(self.prompt_entry, False, False, 0)

        # 3. Compact options row (SpinButtons & ComboBox only — zero continuous sliders)
        opts_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)

        opts_row.pack_start(Gtk.Label(label="Variants:"), False, False, 0)
        self.variants_combo = Gtk.ComboBoxText()
        self.variants_combo.append_text("1")
        self.variants_combo.append_text("4")
        self.variants_combo.set_active(0)
        opts_row.pack_start(self.variants_combo, False, False, 0)

        opts_row.pack_start(Gtk.Label(label="Guidance:"), False, False, 0)
        self.guidance_spin = Gtk.SpinButton.new_with_range(1.0, 8.0, 0.5)
        self.guidance_spin.set_digits(1)
        self.guidance_spin.set_value(3.5)
        opts_row.pack_start(self.guidance_spin, False, False, 0)

        opts_row.pack_start(Gtk.Label(label="Steps:"), False, False, 0)
        self.steps_spin = Gtk.SpinButton.new_with_range(10, 50, 5)
        self.steps_spin.set_digits(0)
        self.steps_spin.set_value(25)
        opts_row.pack_start(self.steps_spin, False, False, 0)

        opts_row.pack_start(Gtk.Label(label="Seed:"), False, False, 0)
        self.seed_spin = Gtk.SpinButton.new_with_range(-1, 9999999, 1)
        self.seed_spin.set_digits(0)
        self.seed_spin.set_value(-1)
        self.seed_spin.set_tooltip_text("-1 for random seed")
        opts_row.pack_start(self.seed_spin, False, False, 0)

        root.pack_start(opts_row, False, False, 0)

        checks_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=16)
        self.polish_check = Gtk.CheckButton(label="Crisp Pixel Polish (Hard Alpha + Palette Snap)")
        self.polish_check.set_active(True)
        self.polish_check.connect("toggled", self._on_polish_toggled)

        self.symmetry_check = Gtk.CheckButton(label="Horizontal Symmetry")
        self.symmetry_check.set_active(False)

        checks_row.pack_start(self.polish_check, False, False, 0)
        checks_row.pack_start(self.symmetry_check, False, False, 0)
        root.pack_start(checks_row, False, False, 0)

        # 4. Static Nearest-Neighbor Preview (4x magnified 256x256 + 1x actual 64x64 + variant selector)
        preview_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=16)
        preview_row.set_halign(Gtk.Align.CENTER)

        main_frame = Gtk.Frame(label=" 4x Nearest Preview (64x64) ")
        self.preview_area_4x = Gtk.DrawingArea()
        self.preview_area_4x.set_size_request(256, 256)
        self.preview_area_4x.connect("draw", self._on_draw_4x)
        main_frame.add(self.preview_area_4x)
        preview_row.pack_start(main_frame, False, False, 0)

        side_col = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)

        actual_frame = Gtk.Frame(label=" 1x (64x64) ")
        actual_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        actual_box.set_border_width(8)
        self.preview_area_1x = Gtk.DrawingArea()
        self.preview_area_1x.set_size_request(64, 64)
        self.preview_area_1x.set_halign(Gtk.Align.CENTER)
        self.preview_area_1x.connect("draw", self._on_draw_1x)
        actual_box.pack_start(self.preview_area_1x, False, False, 0)
        actual_frame.add(actual_box)
        side_col.pack_start(actual_frame, False, False, 0)

        variants_frame = Gtk.Frame(label=" Candidate ")
        variants_grid = Gtk.Grid()
        variants_grid.set_row_spacing(4)
        variants_grid.set_column_spacing(4)
        variants_grid.set_border_width(6)
        self.variant_buttons: List[Gtk.Button] = []
        for idx in range(4):
            btn = Gtk.Button(label=f"#{idx + 1}")
            btn.set_size_request(52, 34)
            btn.set_sensitive(False)
            btn.connect("clicked", self._on_variant_selected, idx)
            variants_grid.attach(btn, idx % 2, idx // 2, 1, 1)
            self.variant_buttons.append(btn)
        variants_frame.add(variants_grid)
        side_col.pack_start(variants_frame, False, False, 0)

        self.info_label = Gtk.Label(label="Ready (64x64 RGBA)")
        self.info_label.set_xalign(0.0)
        side_col.pack_start(self.info_label, False, False, 0)

        preview_row.pack_start(side_col, False, False, 0)
        root.pack_start(preview_row, True, True, 0)

        # 5. Action buttons
        action_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        self.generate_button = Gtk.Button(label="Generate 64x64")
        self.generate_button.set_size_request(180, 38)
        self.generate_button.connect("clicked", self._on_generate_clicked)

        self.save_button = Gtk.Button(label="Save 64x64 PNG...")
        self.save_button.set_size_request(160, 38)
        self.save_button.set_sensitive(False)
        self.save_button.connect("clicked", self._on_save_clicked)

        action_row.pack_start(self.generate_button, True, True, 0)
        action_row.pack_start(self.save_button, False, False, 0)
        root.pack_start(action_row, False, False, 0)

    def _try_load_checkpoint(self) -> None:
        if self.checkpoint_path.is_file():
            try:
                self.bundle = load_model_bundle(self.checkpoint_path)
                self.model_status_label.set_text(
                    f"Loaded: {self.checkpoint_path} ({self._device_summary()})"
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
            f"No checkpoint at {self.checkpoint_path} ({self._device_summary()}) — click Quick Bootstrap & Train"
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
        self.save_button.set_sensitive((not busy) and bool(self.candidates))
        if status_msg is not None:
            self.info_label.set_text(status_msg)

    def _on_preset_changed(self, combo: Gtk.ComboBoxText) -> None:
        idx = combo.get_active()
        if idx is not None and idx > 0:
            text = combo.get_active_text()
            if text:
                self.prompt_entry.set_text(text)

    def _apply_current_polish_mode(self) -> None:
        """Switch between raw and polished cached candidates instantaneously (no GPU re-run)."""
        if not self.raw_candidates:
            return
        use_polish = self.polish_check.get_active()
        self.candidates = [
            polish_pixel_ui(img) if use_polish else img.copy()
            for img in self.raw_candidates
        ]
        self.candidate_surfaces = [pil_rgba_to_cairo_surface(img) for img in self.candidates]
        self.preview_area_4x.queue_draw()
        self.preview_area_1x.queue_draw()

    def _on_polish_toggled(self, _btn: Gtk.CheckButton) -> None:
        self._apply_current_polish_mode()

    def _on_variant_selected(self, _btn: Gtk.Button, index: int) -> None:
        if 0 <= index < len(self.candidates):
            self.active_index = index
            self.info_label.set_text(f"Selected candidate #{index + 1} (64x64 RGBA)")
            self.preview_area_4x.queue_draw()
            self.preview_area_1x.queue_draw()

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

        if 0 <= self.active_index < len(self.candidate_surfaces):
            surf = self.candidate_surfaces[self.active_index]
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
        if 0 <= self.active_index < len(self.candidates):
            return self.candidates[self.active_index]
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

    def _on_generate_clicked(self, _widget: Gtk.Widget) -> None:
        if self._busy or self.bundle is None:
            return

        prompt = self.prompt_entry.get_text().strip()
        num_variants = int(self.variants_combo.get_active_text() or "1")
        guidance = float(self.guidance_spin.get_value())
        steps = int(self.steps_spin.get_value())
        seed_val = int(self.seed_spin.get_value())
        seed: Optional[int] = seed_val if seed_val >= 0 else None
        symmetry = bool(self.symmetry_check.get_active())

        self._set_busy(True, "Generating 64x64...")
        bundle_ref = self.bundle

        def worker() -> None:
            t0 = time.time()
            try:
                imgs = sample_ui64(
                    checkpoint_or_bundle=bundle_ref,
                    prompt=prompt,
                    num_images=num_variants,
                    steps=steps,
                    guidance_scale=guidance,
                    seed=seed,
                    enforce_h_symmetry=symmetry,
                    polish=False,
                )
                dt = time.time() - t0
                GLib.idle_add(self._on_generation_complete, imgs, dt, None)
            except Exception as exc:
                GLib.idle_add(self._on_generation_complete, [], 0.0, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_generation_complete(
        self,
        raw_imgs: List[Image.Image],
        elapsed_sec: float,
        error_msg: Optional[str],
    ) -> bool:
        if self._destroyed:
            return False
        if error_msg is not None:
            self._set_busy(False, f"Error: {error_msg}")
            return False  # Run once only

        self.raw_candidates = raw_imgs
        self.active_index = 0
        self._apply_current_polish_mode()

        for idx, btn in enumerate(self.variant_buttons):
            btn.set_sensitive(idx < len(self.candidates))

        self._set_busy(
            False,
            f"64x64 RGBA ({len(self.candidates)}x) in {elapsed_sec:.2f}s",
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
        fine_tune = self.checkpoint_path.is_file() and self._has_custom_pngs()
        mode_msg = "Fine-tuning on custom PNGs..." if fine_tune else "Bootstrapping & training..."

        self._set_busy(True, mode_msg, training=True)
        self.progress_bar.set_fraction(0.0)
        self.progress_bar.set_text("Preparing 64x64 UI dataset...")
        self.progress_bar.show()

        def worker() -> None:
            try:
                meta_file = self.data_dir / "metadata.jsonl"
                if not meta_file.is_file():
                    build_bootstrap_dataset(out_dir=self.data_dir, num_samples=4000, seed=42)

                cfg = TrainConfig(
                    data_dir=self.data_dir,
                    custom_dir=self.custom_dir if self.custom_dir.is_dir() else None,
                    out_path=self.checkpoint_path,
                    resume_from=self.checkpoint_path if fine_tune else None,
                    epochs=12 if fine_tune else 35,
                    batch_size=32,
                    lr=1.5e-4 if fine_tune else 4e-4,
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
        dialog.set_current_name("ui_asset_64x64.png")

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
    Gtk.main()
    return 0
