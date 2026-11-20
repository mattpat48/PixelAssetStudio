"""Shared Pixel Processing Core for PixelAssetStudio."""

from .color_space import (
    cie76_distance,
    cie76_distance_sq,
    hex_to_rgb,
    hex_to_rgba,
    lab_to_srgb,
    relative_luminance,
    rgb_to_hex,
    srgb_to_lab,
    tint_color,
)
from .palette import Palette, extract_palette_from_image, load_all_palettes
from .quantizer import harden_alpha, quantize_to_palette
from .grid_snapper import estimate_pixel_block_size, snap_to_pixel_grid
from .background_removal import (
    autocrop_and_pad,
    defringe_alpha_edges,
    remove_bg_chroma,
    remove_bg_floodfill,
)
from .pixel_ops import (
    apply_drop_shadow,
    apply_overlay_effect,
    apply_pixel_outline,
)
from .project_profile import ProjectProfile, load_all_profiles
from .exporter import AssetMetadata, export_asset_png

__all__ = [
    "AssetMetadata",
    "Palette",
    "ProjectProfile",
    "apply_drop_shadow",
    "apply_overlay_effect",
    "apply_pixel_outline",
    "autocrop_and_pad",
    "cie76_distance",
    "cie76_distance_sq",
    "defringe_alpha_edges",
    "estimate_pixel_block_size",
    "export_asset_png",
    "extract_palette_from_image",
    "harden_alpha",
    "hex_to_rgb",
    "hex_to_rgba",
    "lab_to_srgb",
    "load_all_palettes",
    "load_all_profiles",
    "quantize_to_palette",
    "relative_luminance",
    "remove_bg_chroma",
    "remove_bg_floodfill",
    "rgb_to_hex",
    "snap_to_pixel_grid",
    "srgb_to_lab",
    "tint_color",
]
