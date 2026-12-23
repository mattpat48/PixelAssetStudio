"""Curate, normalize to full 62x62 (64x64 RGBA), pixel-polish, and auto-caption CC0 UI packs into data/custom/."""

from __future__ import annotations

import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from pixel_ui.data.synthetic_ui import NAMED_COLORS
from pixel_ui.postprocess.pixel_polish import polish_pixel_ui

NEAREST_RESAMPLE = getattr(Image, "Resampling", Image).NEAREST
LANCZOS_RESAMPLE = getattr(Image, "Resampling", Image).LANCZOS

_COLOR_NAMES = list(NAMED_COLORS.keys())
_COLOR_RGB = np.array([NAMED_COLORS[k] for k in _COLOR_NAMES], dtype=np.float32)


def nearest_named_color(rgb: np.ndarray) -> str:
    """Map an `(R, G, B)` float/uint8 triple to the closest canonical color in `NAMED_COLORS`."""
    c = np.asarray(rgb, dtype=np.float32).reshape(1, 3)
    # Redmean perceptual RGB weighting
    rmean = 0.5 * (c[:, 0:1] + _COLOR_RGB[:, 0:1])
    dr = c[:, 0:1] - _COLOR_RGB[:, 0:1]
    dg = c[:, 1:2] - _COLOR_RGB[:, 1:2]
    db = c[:, 2:3] - _COLOR_RGB[:, 2:3]
    dist = (2.0 + rmean / 256.0) * (dr ** 2) + 4.0 * (dg ** 2) + (2.0 + (255.0 - rmean) / 256.0) * (db ** 2)
    return _COLOR_NAMES[int(np.argmin(dist))]


def analyze_fill_and_border_colors(img: Image.Image) -> Tuple[str, str]:
    """Detect dominant interior fill color and outer border color of a 64x64 RGBA UI asset."""
    arr = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    opaque = arr[:, :, 3] >= 128
    if not np.any(opaque):
        return ("slate", "charcoal")

    ys, xs = np.where(opaque)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    w = max(1, x1 - x0 + 1)
    h = max(1, y1 - y0 + 1)

    # Outer border ring: 2..6px inside bounding box edges (skipping 1px dark outer silhouette outline)
    yy, xx = np.mgrid[0:64, 0:64]
    dist_edge = np.minimum.reduce([xx - x0, x1 - xx, yy - y0, y1 - yy])
    border_ring = opaque & (dist_edge >= 1) & (dist_edge <= max(4, min(w, h) // 8))
    inner_core = opaque & (dist_edge >= max(6, min(w, h) // 5))

    def _dominant_color(mask: np.ndarray, fallback_mask: np.ndarray) -> str:
        sel = arr[mask, :3] if np.count_nonzero(mask) >= 12 else arr[fallback_mask, :3]
        if sel.shape[0] == 0:
            return "slate"
        # Filter out pure black outline pixels if brighter pixels exist
        luma = sel[:, 0].astype(np.float32) * 0.299 + sel[:, 1].astype(np.float32) * 0.587 + sel[:, 2].astype(np.float32) * 0.114
        non_outline = sel[luma > 32.0]
        pts = non_outline if non_outline.shape[0] >= max(8, sel.shape[0] // 5) else sel
        med = np.median(pts, axis=0)
        return nearest_named_color(med)

    border_col = _dominant_color(border_ring, opaque)
    fill_col = _dominant_color(inner_core, opaque)
    return (fill_col, border_col)


def nine_slice_expand(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Expand a square/rectangular 9-slice UI panel cleanly without stretching its corners."""
    w, h = img.size
    if w < 12 or h < 12 or (w >= target_w and h >= target_h):
        return img.resize((target_w, target_h), resample=NEAREST_RESAMPLE)

    cw = min(w // 3, target_w // 3)
    ch = min(h // 3, target_h // 3)
    mid_w = max(1, target_w - 2 * cw)
    mid_h = max(1, target_h - 2 * ch)

    out = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    # 4 corners (exact copy, zero distortion)
    out.paste(img.crop((0, 0, cw, ch)), (0, 0))
    out.paste(img.crop((w - cw, 0, w, ch)), (target_w - cw, 0))
    out.paste(img.crop((0, h - ch, cw, h)), (0, target_h - ch))
    out.paste(img.crop((w - cw, h - ch, w, h)), (target_w - cw, target_h - ch))

    # 4 edges + center stretched via NEAREST
    out.paste(img.crop((cw, 0, w - cw, ch)).resize((mid_w, ch), NEAREST_RESAMPLE), (cw, 0))
    out.paste(img.crop((cw, h - ch, w - cw, h)).resize((mid_w, ch), NEAREST_RESAMPLE), (cw, target_h - ch))
    out.paste(img.crop((0, ch, cw, h - ch)).resize((cw, mid_h), NEAREST_RESAMPLE), (0, ch))
    out.paste(img.crop((w - cw, ch, w, h - ch)).resize((cw, mid_h), NEAREST_RESAMPLE), (target_w - cw, ch))
    out.paste(img.crop((cw, ch, w - cw, h - ch)).resize((mid_w, mid_h), NEAREST_RESAMPLE), (cw, ch))
    return out


def normalize_to_64x64(
    src_path: Path,
    use_nine_slice: bool = False,
    is_native_pixel_art: bool = False,
    max_colors: int = 20,
) -> Optional[Image.Image]:
    """Tight-crop, frame to 62x62 inside 64x64 RGBA (1px margin), and crisp pixel-polish."""
    with Image.open(src_path) as raw:
        rgba = raw.convert("RGBA")

    arr = np.asarray(rgba, dtype=np.uint8)
    opaque = arr[:, :, 3] >= 128
    if np.count_nonzero(opaque) < 64:
        return None

    ys, xs = np.where(opaque)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    cropped = rgba.crop((x0, y0, x1, y1))
    cw, ch = cropped.size

    # Skip extremely skinny strips (> 2.2:1 aspect ratio) that don't fit a 64x64 UI square cleanly
    aspect = max(cw, ch) / float(max(1, min(cw, ch)))
    if aspect > 2.2:
        return None

    target = 62
    if use_nine_slice and cw <= target and ch <= target and aspect <= 1.25:
        fitted = nine_slice_expand(cropped, target, target)
    else:
        # Fit cleanly inside 62x62 preserving aspect ratio (or exact 62x62 if near-square)
        resample = NEAREST_RESAMPLE if is_native_pixel_art else LANCZOS_RESAMPLE
        if aspect <= 1.15:
            fitted = cropped.resize((target, target), resample=resample)
        else:
            scale = min(target / float(cw), target / float(ch))
            nw = max(8, int(round(cw * scale)))
            nh = max(8, int(round(ch * scale)))
            fitted = cropped.resize((nw, nh), resample=resample)

    canvas = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ox = (64 - fitted.width) // 2
    oy = (64 - fitted.height) // 2
    canvas.paste(fitted, (ox, oy))

    polished = polish_pixel_ui(
        canvas,
        alpha_threshold=128,
        snap_palette=True,
        max_colors=max_colors,
        clean_isolated_specks=True,
    )
    # Final sanity check: ensure non-empty opaque pixels
    p_arr = np.asarray(polished, dtype=np.uint8)
    if np.count_nonzero(p_arr[:, :, 3] == 255) < 120:
        return None
    return polished


def _tint_white_fantasy_border(img: Image.Image, target_rgb: Tuple[int, int, int]) -> Image.Image:
    """Multiply a neutral white/light Kenney fantasy border sprite cleanly by a pixel-art color."""
    arr = np.asarray(img.convert("RGBA"), dtype=np.uint8).copy()
    opaque = arr[:, :, 3] > 0
    tr, tg, tb = target_rgb
    for ch, val in enumerate((tr, tg, tb)):
        scaled = (arr[opaque, ch].astype(np.float32) * (val / 255.0))
        arr[opaque, ch] = np.clip(np.rint(scaled), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGBA")


def build_captions(
    category: str,
    material: str,
    theme: str,
    fill_col: str,
    border_col: str,
    details: List[str],
    subshape: str = "",
) -> List[str]:
    shape_str = f"{subshape} " if subshape else ""
    det_str = (", " + ", ".join(details)) if details else ""
    if fill_col == border_col:
        p1 = f"{material} {theme} {shape_str}{category}, {fill_col}{det_str}"
        p2 = f"{fill_col} {material} {shape_str}{category}{det_str}"
    else:
        p1 = f"{material} {theme} {shape_str}{category}, {fill_col} fill, {border_col} trim{det_str}"
        p2 = f"{fill_col} {material} {shape_str}{category} with {border_col} border{det_str}"
    return [" ".join(p1.split()), " ".join(p2.split())]


def ingest_all_packs(raw_dir: Path, custom_dir: Path) -> Dict[str, int]:
    """Extract clean curated 64x64 UI assets from `raw_dir` into `custom_dir`."""
    custom_dir.mkdir(parents=True, exist_ok=True)
    # Clean previously ingested cc0_* files to keep reruns idempotent without touching user files
    for old in custom_dir.glob("cc0_*"):
        if old.is_file():
            old.unlink()

    counts: Counter[str] = Counter()
    saved_idx = 0

    def _save_item(pack_key: str, img: Image.Image, captions: List[str]) -> None:
        nonlocal saved_idx
        stem = f"cc0_{pack_key}_{saved_idx:04d}"
        img.save(custom_dir / f"{stem}.png", format="PNG")
        (custom_dir / f"{stem}.txt").write_text("\n".join(captions) + "\n", encoding="utf-8")
        counts[pack_key] += 1
        saved_idx += 1

    # 1. OpenGameArt Pixel UI Pack (750 assets) — Authentic pixel-art 9-slice panels/buttons/slots
    oga_9s = raw_dir / "oga_pixel_ui_750" / "9-Slice"
    if oga_9s.is_dir():
        for png in sorted(oga_9s.rglob("*.png")):
            rel = str(png.relative_to(oga_9s)).lower()
            img = normalize_to_64x64(png, use_nine_slice=True, is_native_pixel_art=True, max_colors=16)
            if img is None:
                continue
            fill_c, bord_c = analyze_fill_and_border_colors(img)
            if "inlay" in rel:
                cat, details = "slot", ["recessed", "beveled border", "chunky pixel"]
            elif "pressed" in rel:
                cat, details = "button", ["recessed", "beveled border", "chunky pixel"]
            else:
                cat, details = "panel", ["thick beveled border", "chunky pixel"]
            if "ancient" in rel:
                mat, theme = ("wood" if "brown" in rel or "tan" in rel else "stone"), "fantasy"
            elif "space" in rel:
                mat, theme = "cyberpunk", "neon"
            elif "outline" in rel:
                mat, theme = "minimal", "flat"
                details = ["thin border", "clean", "chunky pixel"]
            else:
                mat, theme = "minimal", "retro"
            _save_item("oga_pixel_ui", img, build_captions(cat, mat, theme, fill_c, bord_c, details))

    # 2. OpenGameArt PixUI Asset Pack 1 — Crisp dark/white complete pixel buttons (skip 9-slice Window_* sub-tiles)
    oga_pix = raw_dir / "oga_pixui_1" / "Buttons"
    if oga_pix.is_dir():
        for png in sorted(oga_pix.glob("*.png")):
            name_l = png.name.lower()
            img = normalize_to_64x64(png, use_nine_slice=False, is_native_pixel_art=True, max_colors=16)
            if img is None:
                continue
            fill_c, bord_c = analyze_fill_and_border_colors(img)
            is_dark = "dark" in name_l
            mat = "obsidian" if is_dark else "minimal"
            theme = "dark" if is_dark else "flat"
            details = ["thick border", "chunky pixel"]
            if "outline" in name_l:
                details.append("double border")
            _save_item("oga_pixui", img, build_captions("button", mat, theme, fill_c, bord_c, details))

    # 3. Kenney UI Pack Adventure — Native 64x64 RPG wood/stone/metal panels, riveted frames, badges
    k_adv = raw_dir / "kenney_ui-pack-adventure" / "PNG" / "Default"
    if k_adv.is_dir():
        for png in sorted(k_adv.glob("*.png")):
            n = png.name.lower()
            if not (n.startswith("panel_") or n.startswith("round_") or n.startswith("hexagon_")):
                continue
            img = normalize_to_64x64(png, use_nine_slice=False, is_native_pixel_art=False, max_colors=20)
            if img is None:
                continue
            fill_c, bord_c = analyze_fill_and_border_colors(img)
            subshape = ""
            if n.startswith("round_"):
                cat, subshape = "badge", "medallion"
            elif n.startswith("hexagon_"):
                cat, subshape = "badge", "octagon"
            else:
                cat = "panel"
            mat = "wood" if "brown" in n else ("parchment" if "paper" in n else ("cyberpunk" if "blueprint" in n else "iron"))
            theme = "fantasy" if mat in ("wood", "parchment", "iron") else "tech"
            details = ["thick beveled border"]
            if "bolts" in n:
                details.append("riveted corners")
            elif "corners" in n or "detail" in n:
                details.append("ornate corners")
            if "dark" in n:
                details.append("dark")
            _save_item("kenney_adventure", img, build_captions(cat, mat, theme, fill_c, bord_c, details, subshape))

    # 4. Kenney UI Pack RPG Expansion — Classic RPG panels, inset slots, square & round buttons
    k_rpg = raw_dir / "kenney_ui-pack-rpg-expansion" / "PNG"
    if k_rpg.is_dir():
        for png in sorted(k_rpg.glob("*.png")):
            n = png.name.lower()
            if not (n.startswith("panel") or n.startswith("buttonsquare") or n.startswith("buttonround")):
                continue
            img = normalize_to_64x64(png, use_nine_slice=False, is_native_pixel_art=False, max_colors=20)
            if img is None:
                continue
            fill_c, bord_c = analyze_fill_and_border_colors(img)
            subshape = ""
            if "panelinset" in n:
                cat, details = "slot", ["recessed", "beveled border"]
            elif n.startswith("panel"):
                cat, details = "panel", ["thick beveled border", "rounded corners"]
            elif "buttonround" in n:
                cat, subshape, details = "badge", "medallion", ["glossy", "beveled border"]
            else:
                cat, details = "button", ["beveled border", "rounded corners"]
                if "pressed" in n:
                    details.append("recessed")
            mat = "wood" if "brown" in n else ("parchment" if "beige" in n else ("iron" if "grey" in n else "crystal"))
            _save_item("kenney_rpg", img, build_captions(cat, mat, "fantasy", fill_c, bord_c, details, subshape))

    # 5. Kenney UI Pack Sci-Fi — Native 64x64 sci-fi glass/riveted/chamfered panels & buttons
    k_scifi = raw_dir / "kenney_ui-pack-sci-fi" / "PNG"
    if k_scifi.is_dir():
        for color_dir in sorted(k_scifi.iterdir()):
            d_folder = color_dir / "Default"
            if not d_folder.is_dir():
                continue
            for png in sorted(d_folder.glob("*.png")):
                n = png.name.lower()
                if not (n.startswith("panel_square") or n.startswith("panel_glass") or n.startswith("button_square")):
                    continue
                img = normalize_to_64x64(png, use_nine_slice=False, is_native_pixel_art=False, max_colors=20)
                if img is None:
                    continue
                fill_c, bord_c = analyze_fill_and_border_colors(img)
                cat = "button" if n.startswith("button_") else "panel"
                mat = "crystal" if "glass" in n else "cyberpunk"
                theme = "neon" if mat == "cyberpunk" else "tech"
                details = []
                if "screws" in n:
                    details.append("riveted corners")
                if "notch" in n:
                    details.append("chamfered corners")
                if "depth" in n:
                    details.append("beveled border")
                if "glass" in n:
                    details.append("glossy")
                if not details:
                    details.append("thin border")
                _save_item("kenney_scifi", img, build_captions(cat, mat, theme, fill_c, bord_c, details))

    # 6. Kenney Core UI Pack — Native 64x64 clean flat/glossy/beveled square & round buttons
    k_ui = raw_dir / "kenney_ui-pack" / "PNG"
    if k_ui.is_dir():
        for color_dir in sorted(k_ui.iterdir()):
            d_folder = color_dir / "Default"
            if not d_folder.is_dir():
                continue
            for png in sorted(d_folder.glob("*.png")):
                n = png.name.lower()
                if not (n.startswith("button_square") or n.startswith("button_round") or n.startswith("input_square")):
                    continue
                img = normalize_to_64x64(png, use_nine_slice=False, is_native_pixel_art=False, max_colors=18)
                if img is None:
                    continue
                fill_c, bord_c = analyze_fill_and_border_colors(img)
                subshape = ""
                if n.startswith("input_"):
                    cat = "slot"
                elif "round" in n:
                    cat, subshape = "badge", "medallion"
                else:
                    cat = "button"
                details = ["rounded corners"]
                if "gloss" in n or "gradient" in n:
                    details.append("glossy")
                elif "flat" in n:
                    details.append("matte")
                if "depth" in n:
                    details.append("beveled border")
                elif "border" in n or "outline" in n:
                    details.append("thick border")
                elif "line" in n:
                    details.append("thin border")
                _save_item("kenney_ui", img, build_captions(cat, "minimal", "flat", fill_c, bord_c, details, subshape))

    # 7. Kenney Fantasy UI Borders — 32 ornate RPG panels & frames (48x48 9-slice -> crisp 62x62)
    k_fan = raw_dir / "kenney_fantasy-ui-borders" / "PNG" / "Default"
    if k_fan.is_dir():
        # Include Panel (filled white ornate frames) + subtle authentic RPG material tints (gold, parchment, obsidian)
        panel_dir = k_fan / "Panel"
        if panel_dir.is_dir():
            tints: List[Tuple[str, str, str, Optional[Tuple[int, int, int]]]] = [
                ("parchment", "fantasy", "white", None),
                ("gold", "royal", "gold", (238, 192, 74)),
            ]
            for idx_p, png in enumerate(sorted(panel_dir.glob("*.png"))):
                base_img = normalize_to_64x64(png, use_nine_slice=True, is_native_pixel_art=False, max_colors=12)
                if base_img is None:
                    continue
                # Save crisp original + gold royal ornate variant on every other frame for rich fantasy variety
                mat, theme, _, _ = tints[0]
                fill_c, bord_c = analyze_fill_and_border_colors(base_img)
                _save_item(
                    "kenney_fantasy",
                    base_img,
                    build_captions("panel", mat, theme, fill_c, bord_c, ["ornate corners", "double border"]),
                )
                if idx_p % 2 == 0:
                    tinted = polish_pixel_ui(
                        _tint_white_fantasy_border(base_img, tints[1][3]),  # type: ignore[arg-type]
                        alpha_threshold=128,
                        snap_palette=True,
                        max_colors=12,
                    )
                    _save_item(
                        "kenney_fantasy",
                        tinted,
                        build_captions("panel", "gold", "royal", "gold", "gold", ["ornate corners", "double border"]),
                    )

    # Write attribution & CC0 license ledger inside data/custom/
    license_md = """# Custom UI Dataset Sources & Licenses

All external assets ingested into `data/custom/` are released under **CC0 1.0 Universal (Public Domain)**:

1. **Kenney — Fantasy UI Borders** (CC0 1.0): https://kenney.nl/assets/fantasy-ui-borders
2. **Kenney — UI Pack: Adventure** (CC0 1.0): https://kenney.nl/assets/ui-pack-adventure
3. **Kenney — UI Pack: RPG Expansion** (CC0 1.0): https://kenney.nl/assets/ui-pack-rpg-expansion
4. **Kenney — UI Pack: Sci-Fi** (CC0 1.0): https://kenney.nl/assets/ui-pack-sci-fi
5. **Kenney — UI Pack** (CC0 1.0): https://kenney.nl/assets/ui-pack
6. **Kenney / OpenGameArt — Pixel UI Pack (750 assets)** (CC0 1.0): https://opengameart.org/content/pixel-ui-pack-750-assets
7. **ctatz / OpenGameArt — PixUI Asset Pack 1** (CC0 1.0): https://opengameart.org/content/pixui-asset-pack-1-ctatz
"""
    (custom_dir / "SOURCES_LICENSE.md").write_text(license_md, encoding="utf-8")
    return dict(counts)


if __name__ == "__main__":
    raw = Path("data/raw_packs")
    custom = Path("data/custom")
    stats = ingest_all_packs(raw, custom)
    total = sum(stats.values())
    print(f"Ingested {total} clean 64x64 RGBA UI assets into {custom}:")
    for k, v in sorted(stats.items()):
        print(f"  - {k}: {v}")
    # Remove temporary raw download folder to save disk space
    if raw.is_dir():
        shutil.rmtree(raw)
        print(f"Cleaned temporary download folder: {raw}")
