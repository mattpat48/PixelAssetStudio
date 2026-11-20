"""Module 4 — Gear & Variant Forge: Built-in Procedural Archetypes, Semantic Color Region Segmentation, and Batch Rarity Matrix Generator."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans

from ..core.color_space import hex_to_rgb, lab_to_srgb, rgb_to_hex, srgb_to_lab, tint_color
from ..core.exporter import export_asset_png
from ..core.palette import Palette
from ..core.pixel_ops import apply_overlay_effect
from ..core.project_profile import ProjectProfile
from ..core.quantizer import quantize_to_palette


BUILTIN_ARCHETYPES: Dict[str, str] = {
    "scoop_spoon": "Scoop Spoon (Mestolo)",
    "gelato_spatula": "Gelato Spatula (Paletta)",
    "cone_blade": "Waffle Cone Blade (Cono-Lama)",
    "chef_apron": "Chef Armor Apron (Grembiule)",
    "chef_hat": "Chef Helmet Hat (Cappello Chef)",
    "frost_ring": "Gelato Gem Ring (Anello)",
}


def _ensure_rgb(color: Union[str, Sequence[int]]) -> Tuple[int, int, int]:
    if isinstance(color, str):
        return hex_to_rgb(color)
    return (
        int(np.clip(color[0], 0, 255)),
        int(np.clip(color[1], 0, 255)),
        int(np.clip(color[2], 0, 255)),
    )


@dataclass
class ColorRegion:
    """Represents a segmented semantic color cluster of an equipment archetype."""

    index: int
    name: str
    base_rgb: Tuple[int, int, int]
    base_lab: Tuple[float, float, float]
    pixel_count: int
    mask: np.ndarray = field(repr=False)

    @property
    def hex_color(self) -> str:
        return rgb_to_hex(self.base_rgb)


@dataclass
class VariantPreset:
    """Configuration for an equipment rarity/elemental variant."""

    id: str
    name: str
    region_colors: List[Tuple[int, int, int]]
    overlay: str = "none"  # "none", "frost", "drip", "glow", "metallic"
    overlay_intensity: float = 0.75
    outline_color: Tuple[int, int, int] = (30, 21, 42)

    def __post_init__(self) -> None:
        self.region_colors = [_ensure_rgb(c) for c in self.region_colors]
        if not self.region_colors:
            self.region_colors = [(200, 233, 255), (200, 138, 81), (255, 255, 255)]
        self.outline_color = _ensure_rgb(self.outline_color)
        self.overlay = self.overlay.strip().lower()
        self.overlay_intensity = float(np.clip(self.overlay_intensity, 0.0, 1.0))

    @classmethod
    def from_profile_rarity(cls, data: Dict[str, Any]) -> "VariantPreset":
        c1 = hex_to_rgb(str(data.get("primary_hex", "#C8E9FF")))
        c2 = hex_to_rgb(str(data.get("secondary_hex", "#C88A51")))
        c3 = hex_to_rgb(str(data.get("accent_hex", "#FFFFFF")))
        c4 = tint_color(c1, lightness_delta=-15.0)
        c5 = tint_color(c3, lightness_delta=-10.0)
        outline = hex_to_rgb(str(data.get("outline_hex", "#2A1E2E")))
        return cls(
            id=str(data.get("id", "variant")),
            name=str(data.get("name", "Variant")),
            region_colors=[c1, c2, c3, c4, c5],
            overlay=str(data.get("overlay", "none")),
            outline_color=outline,
        )


def get_default_variant_presets(profile: Optional[ProjectProfile] = None) -> List[VariantPreset]:
    """Return the rarity/variant presets from `profile` or the built-in ICB Gelato rarity suite."""
    if profile is not None and profile.rarities:
        return [VariantPreset.from_profile_rarity(r) for r in profile.rarities]

    return [
        VariantPreset(
            id="cold",
            name="Cold",
            region_colors=[(200, 233, 255), (200, 138, 81), (255, 245, 228), (158, 227, 255), (242, 196, 155)],
            overlay="none",
            outline_color=(42, 30, 46),
        ),
        VariantPreset(
            id="frozen",
            name="Frozen",
            region_colors=[(102, 217, 255), (94, 126, 168), (230, 255, 255), (76, 212, 176), (212, 255, 242)],
            overlay="frost",
            outline_color=(27, 46, 75),
        ),
        VariantPreset(
            id="licked",
            name="Licked",
            region_colors=[(255, 138, 184), (217, 148, 87), (122, 232, 184), (245, 98, 155), (255, 209, 227)],
            overlay="metallic",
            outline_color=(59, 30, 50),
        ),
        VariantPreset(
            id="bitten",
            name="Bitten",
            region_colors=[(255, 186, 82), (140, 74, 50), (255, 89, 131), (245, 166, 35), (255, 247, 184)],
            overlay="glow",
            outline_color=(56, 27, 24),
        ),
        VariantPreset(
            id="dripping",
            name="Dripping",
            region_colors=[(215, 107, 255), (106, 43, 78), (255, 237, 117), (142, 82, 212), (238, 212, 255)],
            overlay="drip",
            outline_color=(38, 18, 46),
        ),
    ]


def _paint_shaded_mask(
    canvas: np.ndarray,
    mask: np.ndarray,
    base_rgb: Tuple[int, int, int],
) -> None:
    """Fill `mask` on `canvas` with a 3-tone pixel-art shading ramp (highlight, mid, shadow)."""
    if not np.any(mask):
        return
    hi = tint_color(base_rgb, lightness_delta=16.0, chroma_scale=0.92)
    sh = tint_color(base_rgb, lightness_delta=-16.0, chroma_scale=1.05)

    canvas[mask, :3] = base_rgb
    canvas[mask, 3] = 255

    padded = np.pad(mask, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    top_or_left = mask & ((~padded[:-2, 1:-1]) | (~padded[1:-1, :-2]))
    bot_or_right = mask & ((~padded[2:, 1:-1]) | (~padded[1:-1, 2:]))

    canvas[bot_or_right, :3] = sh
    canvas[top_or_left, :3] = hi


def _add_1px_outline(canvas: np.ndarray, outline_rgb: Tuple[int, int, int] = (30, 21, 42)) -> np.ndarray:
    opaque = canvas[..., 3] > 0
    padded = np.pad(opaque, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    neighbors = padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:]
    border = neighbors & (~opaque)
    canvas[border, :3] = outline_rgb
    canvas[border, 3] = 255
    return canvas


def generate_builtin_archetype(
    archetype_id: str = "scoop_spoon",
    size: int = 64,
) -> Image.Image:
    """
    Generate one of the 6 built-in procedural pixel-art equipment archetypes at `(size, size)`.
    Each archetype is constructed with 3 distinct chromatic regions (Primary, Secondary, Accent)
    plus a crisp dark outline for testing semantic segmentation and batch variant generation.
    """
    aid = archetype_id.strip().lower()
    if aid not in BUILTIN_ARCHETYPES:
        aid = "scoop_spoon"

    # Draw on a 32x32 logical grid and scale up cleanly
    lw, lh = 32, 32
    canvas = np.zeros((lh, lw, 4), dtype=np.uint8)
    yy, xx = np.indices((lh, lw))

    # Distinct default archetype palette for clean 3-region clustering:
    # Region 1 (Primary): Steel/Silver Blue
    # Region 2 (Secondary): Warm Waffle Wood/Caramel
    # Region 3 (Accent): Strawberry Pink Gem/Cream
    c_primary = (145, 208, 250)
    c_secondary = (205, 125, 62)
    c_accent = (250, 95, 155)

    if aid == "scoop_spoon":
        # Diagonal handle (bottom-left to center) + round scoop bowl (top-right) + ice cream dollop
        handle = (np.abs((xx - yy) - 0) <= 1) & (xx >= 5) & (xx <= 17) & (yy >= 15) & (yy <= 27)
        # Invert y so handle is bottom-left (x in 5..16, y in 16..27)
        handle = (np.abs((xx + yy) - 32) <= 1) & (xx >= 5) & (xx <= 16) & (yy >= 16) & (yy <= 27)
        ferrule = (np.abs((xx + yy) - 32) <= 2) & (xx >= 15) & (xx <= 18) & (yy >= 14) & (yy <= 17)
        bowl = ((xx - 21) ** 2 + (yy - 11) ** 2) <= 30
        dollop = ((xx - 20) ** 2 + (yy - 9) ** 2) <= 10

        _paint_shaded_mask(canvas, handle, c_secondary)
        _paint_shaded_mask(canvas, bowl | ferrule, c_primary)
        _paint_shaded_mask(canvas, dollop, c_accent)

    elif aid == "gelato_spatula":
        # Broad angled spatula blade + wood grip + decorative gem rivet
        handle = (xx >= 13) & (xx <= 18) & (yy >= 19) & (yy <= 28)
        guard = (xx >= 10) & (xx <= 21) & (yy >= 17) & (yy <= 19)
        blade = (xx >= 11) & (xx <= 20) & (yy >= 4) & (yy <= 17) & ((xx - 11) + (yy - 4) >= 2)
        frosting_tip = blade & (yy <= 8)
        gem = (xx >= 15) & (xx <= 16) & (yy >= 22) & (yy <= 24)

        _paint_shaded_mask(canvas, handle, c_secondary)
        _paint_shaded_mask(canvas, blade, c_primary)
        _paint_shaded_mask(canvas, guard | frosting_tip | gem, c_accent)

    elif aid == "cone_blade":
        # Sword with waffle-cone hilt/core, icy blade edge, and cherry pommel
        blade = (np.abs(xx - 16) <= (4 - yy // 6)) & (yy >= 3) & (yy <= 19)
        core_cone = (np.abs(xx - 16) <= 1) & (yy >= 6) & (yy <= 19)
        guard = (np.abs(xx - 16) <= 6) & (yy >= 19) & (yy <= 21)
        grip = (np.abs(xx - 16) <= 1) & (yy >= 21) & (yy <= 26)
        pommel = ((xx - 16) ** 2 + (yy - 27) ** 2) <= 4

        _paint_shaded_mask(canvas, blade, c_primary)
        _paint_shaded_mask(canvas, guard | grip | core_cone, c_secondary)
        _paint_shaded_mask(canvas, pommel | ((np.abs(xx - 16) <= 1) & (yy == 20)), c_accent)

    elif aid == "chef_apron":
        # Chest armor / chef apron with shoulder straps, waist belt, and front gelato emblem
        body = (xx >= 8) & (xx <= 23) & (yy >= 10) & (yy <= 27)
        neck_cut = (xx >= 12) & (xx <= 19) & (yy >= 10) & (yy <= 12)
        arm_cut_l = (xx <= 10) & (yy <= 15)
        arm_cut_r = (xx >= 21) & (yy <= 15)
        apron = body & (~neck_cut) & (~arm_cut_l) & (~arm_cut_r)

        straps = ((xx == 10) | (xx == 11) | (xx == 20) | (xx == 21)) & (yy >= 5) & (yy <= 15)
        belt = (xx >= 8) & (xx <= 23) & (yy >= 19) & (yy <= 21)
        emblem = ((xx - 16) ** 2 + (yy - 15) ** 2) <= 6

        _paint_shaded_mask(canvas, apron, c_primary)
        _paint_shaded_mask(canvas, straps | belt, c_secondary)
        _paint_shaded_mask(canvas, emblem, c_accent)

    elif aid == "chef_hat":
        # Puffy chef toque helmet + headband + star badge
        puff_l = ((xx - 11) ** 2 + (yy - 11) ** 2) <= 22
        puff_c = ((xx - 16) ** 2 + (yy - 9) ** 2) <= 28
        puff_r = ((xx - 21) ** 2 + (yy - 11) ** 2) <= 22
        crown = (puff_l | puff_c | puff_r) & (yy <= 20)
        band = (xx >= 8) & (xx <= 23) & (yy >= 20) & (yy <= 25)
        rim = (xx >= 9) & (xx <= 22) & (yy == 20)
        badge = (np.abs(xx - 16) + np.abs(yy - 22)) <= 2

        _paint_shaded_mask(canvas, crown, c_primary)
        _paint_shaded_mask(canvas, band, c_secondary)
        _paint_shaded_mask(canvas, rim | badge, c_accent)

    elif aid == "frost_ring":
        # Circular ring band with metallic bezel and large faceted ice-cream gem on top
        dist_sq = (xx - 16) ** 2 + (yy - 19) ** 2
        band = (dist_sq >= 22) & (dist_sq <= 58)
        bezel = (xx >= 11) & (xx <= 21) & (yy >= 9) & (yy <= 13)
        gem = (np.abs(xx - 16) + np.abs(yy - 8)) <= 5

        _paint_shaded_mask(canvas, band, c_secondary)
        _paint_shaded_mask(canvas, bezel, c_primary)
        _paint_shaded_mask(canvas, gem, c_accent)

    _add_1px_outline(canvas)

    scale = max(1, size // 32)
    if scale > 1:
        scaled = np.repeat(np.repeat(canvas, scale, axis=0), scale, axis=1)
    else:
        scaled = canvas

    img = Image.fromarray(scaled, mode="RGBA")
    if img.size != (size, size):
        resample_nearest = getattr(Image, "Resampling", Image).NEAREST
        img = img.resize((size, size), resample=resample_nearest)
    return img


def segment_color_regions(
    img: Image.Image,
    num_regions: int = 3,
    outline_l_threshold: float = 24.0,
    alpha_cutoff: int = 128,
) -> Tuple[List[ColorRegion], np.ndarray]:
    """
    Automatically segment an archetype icon into:
      1. `outline_mask`: dark outline pixels (`L* <= outline_l_threshold`), excluded from region recoloring.
      2. `K` (`2..5`) semantic chromatic regions clustered in chroma-weighted CIELAB space,
         ordered from largest region (Primary) to smallest (Detail/Gem).
    """
    num_regions = int(np.clip(num_regions, 2, 5))
    rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    h, w, _ = rgba.shape
    opaque = rgba[..., 3] >= alpha_cutoff

    if not np.any(opaque):
        empty_mask = np.zeros((h, w), dtype=bool)
        return ([], empty_mask)

    lab_full = srgb_to_lab(rgba[..., :3])
    L_full = lab_full[..., 0]

    outline_mask = opaque & (L_full <= outline_l_threshold)
    interior_mask = opaque & (~outline_mask)
    if not np.any(interior_mask):
        # Fallback if entire sprite is very dark: separate darkest outline quartile if contrast exists
        opaque_l = L_full[opaque]
        if float(np.ptp(opaque_l)) >= 2.5:
            adaptive_thresh = float(np.percentile(opaque_l, 25))
            outline_mask = opaque & (L_full <= adaptive_thresh)
            interior_mask = opaque & (~outline_mask)
        if not np.any(interior_mask):
            interior_mask = opaque
            outline_mask = np.zeros((h, w), dtype=bool)

    ys, xs = np.where(interior_mask)
    pix_rgb = rgba[ys, xs, :3]
    pix_lab = lab_full[ys, xs]

    # Weight chroma (a*, b*) stronger than L* so shaded pixels of the same hue stay in one region
    features = np.stack(
        [
            pix_lab[:, 0] * 0.32,
            pix_lab[:, 1] * 1.25,
            pix_lab[:, 2] * 1.25,
        ],
        axis=1,
    )

    unique_feats = np.unique(np.round(features, 1), axis=0)
    k_eff = min(num_regions, max(1, unique_feats.shape[0]))

    if k_eff == 1:
        labels = np.zeros(pix_rgb.shape[0], dtype=np.int32)
    else:
        kmeans = KMeans(n_clusters=k_eff, random_state=42, n_init=5, max_iter=100)
        labels = kmeans.fit_predict(features)

    # Order clusters by pixel count descending (Region 0 = Primary, Region 1 = Secondary, Region 2 = Accent)
    cluster_Order = sorted(
        range(k_eff),
        key=lambda cid: int(np.count_nonzero(labels == cid)),
        reverse=True,
    )

    role_names = [
        "Region 1 (Primary / Body)",
        "Region 2 (Secondary / Handle)",
        "Region 3 (Accent / Gem)",
        "Region 4 (Trim)",
        "Region 5 (Micro Detail)",
    ]

    regions: List[ColorRegion] = []
    for new_idx, cid in enumerate(cluster_Order):
        sel = labels == cid
        c_ys = ys[sel]
        c_xs = xs[sel]
        reg_mask = np.zeros((h, w), dtype=bool)
        reg_mask[c_ys, c_xs] = True

        mean_lab = np.mean(pix_lab[sel], axis=0)
        rep_rgb_arr = lab_to_srgb(mean_lab.reshape(1, 3))[0]
        rep_rgb = (int(rep_rgb_arr[0]), int(rep_rgb_arr[1]), int(rep_rgb_arr[2]))

        regions.append(
            ColorRegion(
                index=new_idx,
                name=role_names[new_idx] if new_idx < len(role_names) else f"Region {new_idx + 1}",
                base_rgb=rep_rgb,
                base_lab=(float(mean_lab[0]), float(mean_lab[1]), float(mean_lab[2])),
                pixel_count=int(c_ys.size),
                mask=reg_mask,
            )
        )

    return (regions, outline_mask)


def generate_variant(
    img: Image.Image,
    regions: Sequence[ColorRegion],
    outline_mask: np.ndarray,
    preset: VariantPreset,
    palette: Optional[Palette] = None,
    seed: int = 42,
) -> Image.Image:
    """
    Generate a single equipment variant from `img` by remapping each `ColorRegion`
    to `preset.region_colors` while preserving relative CIELAB lightness shading,
    recoloring the outline, and applying the procedural `preset.overlay`.
    """
    rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8).copy()
    lab_full = srgb_to_lab(rgba[..., :3])

    for reg in regions:
        if not np.any(reg.mask):
            continue
        target_rgb = preset.region_colors[reg.index % len(preset.region_colors)]
        target_lab = srgb_to_lab(np.array([[target_rgb[0], target_rgb[1], target_rgb[2]]], dtype=np.uint8))[0]

        reg_lab = lab_full[reg.mask].copy()
        # Preserve relative luminance delta (highlight/shadow contrast) from the archetype
        l_delta = reg_lab[:, 0] - reg.base_lab[0]
        reg_lab[:, 0] = np.clip(target_lab[0] + l_delta * 0.95, 5.0, 98.0)
        reg_lab[:, 1] = target_lab[1]
        reg_lab[:, 2] = target_lab[2]

        rgba[reg.mask, :3] = lab_to_srgb(reg_lab)
        rgba[reg.mask, 3] = 255

    if np.any(outline_mask):
        rgba[outline_mask, :3] = preset.outline_color
        rgba[outline_mask, 3] = 255

    out = Image.fromarray(rgba, mode="RGBA")

    if preset.overlay and preset.overlay != "none":
        accent_c = preset.region_colors[min(2, len(preset.region_colors) - 1)]
        prim_c = preset.region_colors[0]
        out = apply_overlay_effect(
            out,
            effect_kind=preset.overlay,
            intensity=preset.overlay_intensity,
            seed=seed,
            glow_color=accent_c,
            drip_color=prim_c,
        )

    if palette is not None:
        out = quantize_to_palette(out, palette, dither_mode="nearest")

    return out


def render_variant_matrix_preview(
    img: Image.Image,
    presets: Sequence[VariantPreset],
    num_regions: int = 3,
    palette: Optional[Palette] = None,
    padding: int = 6,
    regions: Optional[Sequence[ColorRegion]] = None,
    outline_mask: Optional[np.ndarray] = None,
) -> Image.Image:
    """
    Generate all variants in `presets` and return a horizontal strip preview image
    comparing them side by side.
    """
    if regions is None or outline_mask is None:
        regions, outline_mask = segment_color_regions(img, num_regions=num_regions)

    if not presets:
        return img.convert("RGBA")

    w, h = img.size
    n = len(presets)
    total_w = n * w + (n + 1) * padding
    total_h = h + 2 * padding
    sheet = Image.new("RGBA", (total_w, total_h), (0, 0, 0, 0))

    for idx, preset in enumerate(presets):
        v_img = generate_variant(
            img,
            regions=regions,
            outline_mask=outline_mask,
            preset=preset,
            palette=palette,
            seed=42 + idx * 17,
        )
        x = padding + idx * (w + padding)
        sheet.paste(v_img, (x, padding))

    return sheet


def export_variant_matrix(
    img: Image.Image,
    archetype_name: str,
    output_dir: Union[str, Path],
    presets: Optional[Sequence[VariantPreset]] = None,
    num_regions: int = 3,
    palette: Optional[Palette] = None,
    write_sidecar: bool = True,
    outline_l_threshold: float = 24.0,
    regions: Optional[Sequence[ColorRegion]] = None,
    outline_mask: Optional[np.ndarray] = None,
) -> Tuple[List[Path], Path]:
    """
    Batch-generate and export all variant PNGs (`<archetype_name>_<variant_id>.png`)
    plus `variants_manifest.json` in `output_dir`.
    Returns `(list_of_png_paths, manifest_json_path)`.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    active_presets = list(presets) if presets is not None else get_default_variant_presets()
    if regions is None or outline_mask is None:
        regions, outline_mask = segment_color_regions(
            img,
            num_regions=num_regions,
            outline_l_threshold=outline_l_threshold,
        )

    clean_stem = archetype_name.strip().lower().replace(" ", "_") or "gear"
    png_paths: List[Path] = []
    manifest_variants: List[Dict[str, Any]] = []

    for idx, preset in enumerate(active_presets):
        v_img = generate_variant(
            img,
            regions=regions,
            outline_mask=outline_mask,
            preset=preset,
            palette=palette,
            seed=42 + idx * 17,
        )
        file_name = f"{clean_stem}_{preset.id}.png"
        png_file, sidecar_file = export_asset_png(
            v_img,
            out_path / file_name,
            write_sidecar=write_sidecar,
            module_name="gear_forge",
        )
        png_paths.append(png_file)
        manifest_variants.append(
            {
                "id": preset.id,
                "name": preset.name,
                "file": png_file.name,
                "meta_file": sidecar_file.name if sidecar_file else None,
                "overlay": preset.overlay,
                "region_colors": [rgb_to_hex(c) for c in preset.region_colors],
                "outline_color": rgb_to_hex(preset.outline_color),
            }
        )

    manifest_data = {
        "archetype": clean_stem,
        "width": img.width,
        "height": img.height,
        "num_regions": len(regions),
        "regions": [
            {
                "index": r.index,
                "name": r.name,
                "base_hex": r.hex_color,
                "pixel_count": r.pixel_count,
            }
            for r in regions
        ],
        "variants": manifest_variants,
    }
    manifest_path = out_path / "variants_manifest.json"
    manifest_path.write_text(json.dumps(manifest_data, indent=2) + "\n", encoding="utf-8")
    return (png_paths, manifest_path)
