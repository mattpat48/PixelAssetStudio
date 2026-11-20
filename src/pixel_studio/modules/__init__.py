"""Specialized asset generation and processing modules for PixelAssetStudio."""

from .ui_forge import (
    STYLE_PRESETS,
    WIDGET_KINDS,
    UIWidgetSpec,
    compute_slice9_insets,
    generate_ui_widget,
    recolor_ui_kit,
    render_9slice_preview,
)
from .pattern_forge import (
    PATTERN_TYPES,
    TileSpec,
    compute_seam_error,
    generate_seamless_tile,
    generate_tile_variants,
    make_image_seamless,
)
from .ai_cleaner import (
    CleanerRecipe,
    clean_ai_image,
    process_folder,
)
from .gear_forge import (
    BUILTIN_ARCHETYPES,
    ColorRegion,
    VariantPreset,
    export_variant_matrix,
    generate_builtin_archetype,
    generate_variant,
    render_variant_matrix_preview,
    segment_color_regions,
)

__all__ = [
    "BUILTIN_ARCHETYPES",
    "CleanerRecipe",
    "ColorRegion",
    "PATTERN_TYPES",
    "STYLE_PRESETS",
    "TileSpec",
    "UIWidgetSpec",
    "VariantPreset",
    "WIDGET_KINDS",
    "clean_ai_image",
    "compute_seam_error",
    "compute_slice9_insets",
    "export_variant_matrix",
    "generate_builtin_archetype",
    "generate_seamless_tile",
    "generate_tile_variants",
    "generate_ui_widget",
    "generate_variant",
    "make_image_seamless",
    "process_folder",
    "recolor_ui_kit",
    "render_9slice_preview",
    "render_variant_matrix_preview",
    "segment_color_regions",
]
