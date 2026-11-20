# PixelAssetStudio

**PixelAssetStudio** is a standalone Python + GTK 3 desktop application for generating, cleaning, and batch-exporting crisp pixel art assets for 2D games (including *Ice Cream Battle* and generic 2D engines).

## Features

1. **UI Forge (`modules/ui_forge.py`)**
   - Procedural pixel-perfect UI widgets: Single buttons, 2-state (`normal`/`pressed`) button spritesheets, 9-slice panels, inventory slots, and HP/resource bar frames.
   - Style presets: *Gelato Drip*, *Waffle Crust*, *Glossy Candy*, *Clean Flat Bevel*, *Metal Plate*.
   - Automatic **9-slice** inset calculation and interactive 9-slice preview stretching.
   - **UI Kit Recolorizer**: Remap existing UI spritesheets onto custom color ramps or project palettes while preserving shading and alpha.

2. **Pattern Forge (`modules/pattern_forge.py`)**
   - 100% seamless procedural tile generators (`compute_seam_error == 0.0`):
     `waffle`, `checkerboard`, `diamond`, `pastel_tiles`, `ice_crystals`, `sprinkles`, `cobble_brick`, `starfield_sky`.
   - External texture seamless converter (`make_image_seamless`) via circular 50% offset wrap, soft seam blending, grid snapping, and palette quantization.
   - Multi-tile variant batch generation (`tile_01.png`, `tile_02.png`, ...) and animated 3×3 live preview.

3. **AI & Image Cleaner (`modules/ai_cleaner.py`)**
   - Non-destructive pipeline (`CleanerRecipe`) for converting high-res AI illustrations into true pixel art:
     - Pre-fit & color grading (`contain_pad`, `cover_crop`, `autocrop_fit`)
     - Background removal (Corner Floodfill in CIELAB space or Chroma Key eyedropper + defringing)
     - Anti-mixell **Grid Snapper** (`mode` majority voting, `center`, or `medoid` CIELAB sampling + automatic pixel block size estimator)
     - Shared Palette Quantization in perceptual CIELAB space (`none`, `nearest`, `bayer_4x4`, `floyd_steinberg`) + hard alpha binarization (`{0, 255}`)
     - Pixel-art finishing: 1-2px outlines (`auto_dark` or fixed color), drop shadows, and integer scaling (`1x`, `2x`, `4x`)
     - Folder batch processing & JSON recipe import/export.

4. **Gear & Variant Forge (`modules/gear_forge.py`)**
   - Built-in procedural equipment archetypes (*Scoop Spoon*, *Gelato Spatula*, *Cone Blade*, *Chef Apron*, *Chef Hat*, *Frost Ring*) or custom PNG imports.
   - Automatic semantic segmentation into `K` (`2..5`) chromatic regions (excluding outlines) with editable region swatches.
   - Batch generation of rarity/elemental variants (*Cold*, *Frozen*, *Licked*, *Bitten*, *Dripping*, *Fire*, *Gold*, etc.) with relative luminance preservation and pixel-aligned procedural overlays (`frost`, `drip`, `glow`, `metallic`) + `variants_manifest.json`.

## Quick Start

```bash
./run.sh
```

Or run the test suite:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
