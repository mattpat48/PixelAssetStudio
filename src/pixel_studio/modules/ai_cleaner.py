"""Module 3 — AI & Image Cleaner: Non-destructive pipeline for converting high-res AI images into crisp pixel art."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageEnhance

from ..core.background_removal import (
    autocrop_and_pad,
    defringe_alpha_edges,
    remove_bg_chroma,
    remove_bg_floodfill,
)
from ..core.color_space import hex_to_rgb
from ..core.exporter import export_asset_png
from ..core.grid_snapper import estimate_pixel_block_size, snap_to_pixel_grid
from ..core.palette import Palette, load_all_palettes
from ..core.pixel_ops import apply_drop_shadow, apply_pixel_outline
from ..core.quantizer import _normalize_dither_mode, harden_alpha, quantize_to_palette


def _ensure_rgb(color: Union[str, Sequence[int]]) -> Tuple[int, int, int]:
    if isinstance(color, str):
        return hex_to_rgb(color)
    return (
        int(np.clip(color[0], 0, 255)),
        int(np.clip(color[1], 0, 255)),
        int(np.clip(color[2], 0, 255)),
    )


@dataclass
class CleanerRecipe:
    """Serializable recipe for the AI & Image Cleaner pipeline."""

    # 1. Pre-fit & Target Preset
    target_w: int = 160
    target_h: int = 160
    resize_mode: Literal["contain_pad", "cover_crop", "autocrop_fit"] = "autocrop_fit"
    padding: int = 4
    contrast: float = 1.0
    saturation: float = 1.0
    brightness: float = 1.0

    # 2. Background Removal
    bg_mode: Literal["none", "corner_floodfill", "chroma_key"] = "corner_floodfill"
    bg_key_color: Tuple[int, int, int] = (255, 255, 255)
    bg_tolerance: float = 28.0
    bg_contiguous: bool = True
    defringe_px: int = 1
    alpha_cutoff: int = 128

    # 3. Anti-Mixell Grid Snap
    snap_enabled: bool = True
    snap_grid_w: int = 0  # 0 means match target_w
    snap_grid_h: int = 0  # 0 means match target_h
    auto_detect_block_size: bool = False
    sampler_mode: Literal["mode", "center", "medoid"] = "mode"

    # 4. Shared Palette & Dithering
    palette_id: str = "icb_gelato_32"
    quantize_enabled: bool = True
    dither_mode: str = "nearest"
    dither_strength: float = 1.0

    # 5. Pixel-Art Finishing
    outline_thickness: int = 1
    outline_color_mode: Literal["auto_dark", "dark_tint", "fixed_hex"] = "auto_dark"
    outline_fixed_hex: str = "#1E152A"
    drop_shadow: bool = False
    shadow_offset: Tuple[int, int] = (0, 3)
    final_export_scale: int = 1

    def __post_init__(self) -> None:
        self.target_w = max(8, int(self.target_w))
        self.target_h = max(8, int(self.target_h))
        self.padding = max(0, int(self.padding))
        self.contrast = float(np.clip(self.contrast, 0.2, 3.0))
        self.saturation = float(np.clip(self.saturation, 0.0, 3.0))
        self.brightness = float(np.clip(self.brightness, 0.2, 3.0))
        self.bg_key_color = _ensure_rgb(self.bg_key_color)
        self.bg_tolerance = float(np.clip(self.bg_tolerance, 0.0, 120.0))
        self.defringe_px = int(np.clip(self.defringe_px, 0, 4))
        self.alpha_cutoff = int(np.clip(self.alpha_cutoff, 1, 254))
        self.snap_grid_w = max(0, int(self.snap_grid_w))
        self.snap_grid_h = max(0, int(self.snap_grid_h))
        self.outline_thickness = int(np.clip(self.outline_thickness, 0, 2))
        self.final_export_scale = int(np.clip(self.final_export_scale, 1, 8))
        if isinstance(self.shadow_offset, list):
            self.shadow_offset = (int(self.shadow_offset[0]), int(self.shadow_offset[1]))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CleanerRecipe":
        valid_keys = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)

    @classmethod
    def from_json(cls, text: str) -> "CleanerRecipe":
        return cls.from_dict(json.loads(text))

    def save_file(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json() + "\n", encoding="utf-8")
        return p

    @classmethod
    def load_file(cls, path: Union[str, Path]) -> "CleanerRecipe":
        p = Path(path)
        return cls.from_json(p.read_text(encoding="utf-8"))


def _apply_color_grading(img: Image.Image, recipe: CleanerRecipe) -> Image.Image:
    rgba = img.convert("RGBA")
    if (
        abs(recipe.brightness - 1.0) < 1e-3
        and abs(recipe.contrast - 1.0) < 1e-3
        and abs(recipe.saturation - 1.0) < 1e-3
    ):
        return rgba

    r, g, b, a = rgba.split()
    rgb = Image.merge("RGB", (r, g, b))
    if abs(recipe.brightness - 1.0) >= 1e-3:
        rgb = ImageEnhance.Brightness(rgb).enhance(recipe.brightness)
    if abs(recipe.contrast - 1.0) >= 1e-3:
        rgb = ImageEnhance.Contrast(rgb).enhance(recipe.contrast)
    if abs(recipe.saturation - 1.0) >= 1e-3:
        rgb = ImageEnhance.Color(rgb).enhance(recipe.saturation)

    r2, g2, b2 = rgb.split()
    return Image.merge("RGBA", (r2, g2, b2, a))


def _fit_aspect_before_snap(
    img: Image.Image,
    out_w: int,
    out_h: int,
    resize_mode: str,
    padding: int,
) -> Image.Image:
    """Prepare image canvas framing prior to or after grid snapping."""
    w, h = img.size
    if resize_mode == "cover_crop":
        target_ratio = out_w / float(out_h)
        src_ratio = w / float(h)
        if src_ratio > target_ratio:
            new_w = max(1, int(round(h * target_ratio)))
            x0 = (w - new_w) // 2
            return img.crop((x0, 0, x0 + new_w, h))
        elif src_ratio < target_ratio:
            new_h = max(1, int(round(w / target_ratio)))
            y0 = (h - new_h) // 2
            return img.crop((0, y0, w, y0 + new_h))
        return img

    if resize_mode == "contain_pad":
        target_ratio = out_w / float(out_h)
        src_ratio = w / float(h)
        if src_ratio > target_ratio:
            canvas_w = w
            canvas_h = max(h, int(round(w / target_ratio)))
        else:
            canvas_h = h
            canvas_w = max(w, int(round(h * target_ratio)))
        canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        canvas.paste(img, ((canvas_w - w) // 2, (canvas_h - h) // 2))
        return canvas

    # "autocrop_fit": crop to tight opaque bounds if there are any opaque pixels
    rgba = np.asarray(img, dtype=np.uint8)
    ys, xs = np.where(rgba[..., 3] > 0)
    if ys.size == 0:
        return img
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    cropped = img.crop((x0, y0, x1, y1))

    # Pad to target aspect ratio so grid snapping preserves proportions
    max_safe_pad = max(0, min(out_w, out_h) // 4)
    padding = max(0, min(int(padding), max_safe_pad))
    cw, ch = cropped.size
    avail_w = max(1, out_w - 2 * padding)
    avail_h = max(1, out_h - 2 * padding)
    target_ratio = avail_w / float(avail_h)
    src_ratio = cw / float(ch)
    if src_ratio > target_ratio:
        box_w = cw
        box_h = max(ch, int(round(cw / target_ratio)))
    else:
        box_h = ch
        box_w = max(cw, int(round(ch * target_ratio)))

    # Add proportional margin matching `padding / out_w`
    pad_x = int(round(box_w * (padding / float(avail_w)))) if padding > 0 else 0
    pad_y = int(round(box_h * (padding / float(avail_h)))) if padding > 0 else 0
    total_w = box_w + 2 * pad_x
    total_h = box_h + 2 * pad_y
    framed = Image.new("RGBA", (total_w, total_h), (0, 0, 0, 0))
    framed.paste(cropped, ((total_w - cw) // 2, (total_h - ch) // 2))
    return framed


def clean_ai_image(
    img: Image.Image,
    recipe: CleanerRecipe,
    palette: Optional[Palette] = None,
) -> Image.Image:
    """
    Execute the complete non-destructive AI & Image Cleaner pipeline on `img`
    according to `recipe`.
    """
    norm_dither = _normalize_dither_mode(recipe.dither_mode)
    do_quantize = bool(recipe.quantize_enabled and norm_dither != "none")

    # Resolve palette if quantization is enabled and no explicit Palette object was passed
    active_palette = palette
    if active_palette is None and do_quantize and recipe.palette_id:
        all_pals = load_all_palettes()
        active_palette = all_pals.get(recipe.palette_id) or next(iter(all_pals.values()), None)
    if active_palette is None:
        do_quantize = False

    resample_nearest = getattr(Image, "Resampling", Image).NEAREST

    # Cap huge multi-megapixel inputs (e.g. 2048x2048 or 4096x4096 AI generations) using
    # mixell-free nearest-neighbor subsampling before full-frame CIELAB floodfill/EDT
    src_img = img.convert("RGBA")
    if not recipe.auto_detect_block_size:
        gw_hint = recipe.snap_grid_w if recipe.snap_grid_w > 0 else recipe.target_w
        gh_hint = recipe.snap_grid_h if recipe.snap_grid_h > 0 else recipe.target_h
        max_work_dim = max(768, max(gw_hint, gh_hint) * 4)
    else:
        max_work_dim = max(1024, max(recipe.target_w, recipe.target_h) * 6)

    if max(src_img.width, src_img.height) > max_work_dim:
        scale_down = max_work_dim / float(max(src_img.width, src_img.height))
        pre_w = max(1, int(round(src_img.width * scale_down)))
        pre_h = max(1, int(round(src_img.height * scale_down)))
        src_img = src_img.resize((pre_w, pre_h), resample=resample_nearest)

    # Step 1: Pre-quantization color grading
    work = _apply_color_grading(src_img, recipe)

    # Step 2: Background removal & edge defringing
    if recipe.bg_mode == "corner_floodfill":
        work = remove_bg_floodfill(
            work,
            tolerance=recipe.bg_tolerance,
            contiguous=recipe.bg_contiguous,
        )
    elif recipe.bg_mode == "chroma_key":
        work = remove_bg_chroma(
            work,
            key_color=recipe.bg_key_color,
            tolerance=recipe.bg_tolerance,
            contiguous=recipe.bg_contiguous,
        )

    if recipe.bg_mode != "none" and recipe.defringe_px > 0:
        work = defringe_alpha_edges(
            work,
            strength=recipe.defringe_px,
            alpha_cutoff=recipe.alpha_cutoff,
        )
    else:
        work = harden_alpha(work, cutoff=recipe.alpha_cutoff)  # type: ignore[assignment]

    # Reserve margin for outline & drop shadow when using autocrop_fit
    extra_margin = recipe.outline_thickness + (
        max(abs(recipe.shadow_offset[0]), abs(recipe.shadow_offset[1])) if recipe.drop_shadow else 0
    )
    max_safe_pad = max(0, min(recipe.target_w, recipe.target_h) // 4)
    eff_padding = (
        min(recipe.padding + extra_margin, max_safe_pad)
        if recipe.resize_mode == "autocrop_fit"
        else 0
    )

    # Step 3: Aspect fit & Anti-Mixell Grid Snap
    work = _fit_aspect_before_snap(
        work,
        out_w=recipe.target_w,
        out_h=recipe.target_h,
        resize_mode=recipe.resize_mode,
        padding=eff_padding,
    )

    if recipe.snap_enabled:
        if recipe.auto_detect_block_size:
            block = estimate_pixel_block_size(work)
            gw = int(np.clip(work.width // max(1, block), 16, recipe.target_w))
            gh = int(np.clip(work.height // max(1, block), 16, recipe.target_h))
        else:
            gw = recipe.snap_grid_w if recipe.snap_grid_w > 0 else recipe.target_w
            gh = recipe.snap_grid_h if recipe.snap_grid_h > 0 else recipe.target_h

        work = snap_to_pixel_grid(
            work,
            target_w=gw,
            target_h=gh,
            mode=recipe.sampler_mode,
            alpha_cutoff=recipe.alpha_cutoff,
        )

    if work.size != (recipe.target_w, recipe.target_h):
        if recipe.resize_mode == "autocrop_fit":
            work = autocrop_and_pad(
                work,
                out_w=recipe.target_w,
                out_h=recipe.target_h,
                padding=max(1, eff_padding),
            )
        else:
            work = work.resize((recipe.target_w, recipe.target_h), resample=resample_nearest)

    # Step 4: Shared Palette Quantization & Dithering
    if do_quantize and active_palette is not None:
        work = quantize_to_palette(
            work,
            palette=active_palette,
            dither_mode=norm_dither,
            alpha_cutoff=recipe.alpha_cutoff,
            dither_strength=recipe.dither_strength,
        )

    # Step 5: Pixel-Art Finishing (Outline, Drop Shadow, and Final Scale)
    if recipe.outline_thickness > 0:
        fixed_rgb = hex_to_rgb(recipe.outline_fixed_hex)
        if do_quantize and active_palette is not None:
            fixed_rgb = active_palette.nearest_color(fixed_rgb)

        mode_str: Literal["dark_tint", "auto_dark", "fixed", "fixed_hex"] = (
            "fixed_hex" if recipe.outline_color_mode == "fixed_hex" else "auto_dark"
        )
        work = apply_pixel_outline(
            work,
            color_mode=mode_str,
            fixed_color=(fixed_rgb[0], fixed_rgb[1], fixed_rgb[2], 255),
            thickness=recipe.outline_thickness,
            eight_connected=False,
        )

    if recipe.drop_shadow:
        shadow_rgb = (20, 15, 30)
        if do_quantize and active_palette is not None:
            shadow_rgb = active_palette.darkest_color()
        work = apply_drop_shadow(
            work,
            offset=recipe.shadow_offset,
            color=(shadow_rgb[0], shadow_rgb[1], shadow_rgb[2], 255),
        )

    # Ensure adaptive outline pixels also adhere strictly to the active palette & binary alpha
    if do_quantize and active_palette is not None:
        work = quantize_to_palette(
            work,
            palette=active_palette,
            dither_mode="nearest",
            alpha_cutoff=recipe.alpha_cutoff,
        )
    else:
        work = harden_alpha(work, cutoff=recipe.alpha_cutoff)  # type: ignore[assignment]

    if recipe.final_export_scale > 1:
        s = recipe.final_export_scale
        work = work.resize((work.width * s, work.height * s), resample=resample_nearest)

    return work


def process_folder(
    input_dir: Union[str, Path],
    output_dir: Union[str, Path],
    recipe: CleanerRecipe,
    palette: Optional[Palette] = None,
    write_sidecar: bool = True,
    progress_callback: Optional[Callable[[int, int, Path], None]] = None,
) -> List[Path]:
    """
    Batch-process all `.png`, `.jpg`, `.jpeg`, `.webp` images in `input_dir` using `recipe`
    and write cleaned PNGs (plus optional `_meta.json`) to `output_dir`.
    """
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    supported_exts = {".png", ".jpg", ".jpeg", ".webp"}
    files = sorted(
        p for p in in_path.iterdir() if p.is_file() and p.suffix.lower() in supported_exts
    )

    exported: List[Path] = []
    total = len(files)
    for idx, src_file in enumerate(files, start=1):
        with Image.open(src_file) as raw_img:
            cleaned = clean_ai_image(raw_img, recipe=recipe, palette=palette)
        dst_file = out_path / f"{src_file.stem}.png"
        png_path, _ = export_asset_png(
            cleaned,
            dst_file,
            write_sidecar=write_sidecar,
            module_name="ai_cleaner",
        )
        exported.append(png_path)
        if progress_callback is not None:
            progress_callback(idx, total, png_path)

    return exported
