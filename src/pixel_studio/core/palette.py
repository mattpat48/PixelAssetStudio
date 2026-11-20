"""Palette management (.json, .gpl, .hex) and automatic CIELAB K-Means palette extraction."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans

from .color_space import hex_to_rgb, lab_to_srgb, rgb_to_hex, srgb_to_lab


@dataclass
class Palette:
    """Represents a pixel-art color palette with cached CIELAB coordinates."""

    id: str
    name: str
    colors: List[Tuple[int, int, int]]
    author: str = "PixelAssetStudio"
    _rgb_array: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _lab_array: Optional[np.ndarray] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.colors:
            self.colors = [(0, 0, 0), (255, 255, 255)]
        cleaned: List[Tuple[int, int, int]] = []
        for c in self.colors:
            cleaned.append((int(np.clip(c[0], 0, 255)), int(np.clip(c[1], 0, 255)), int(np.clip(c[2], 0, 255))))
        self.colors = cleaned
        self._invalidate_cache()

    def _invalidate_cache(self) -> None:
        self._rgb_array = np.array(self.colors, dtype=np.uint8)
        self._lab_array = srgb_to_lab(self._rgb_array)

    @property
    def rgb_array(self) -> np.ndarray:
        if self._rgb_array is None:
            self._invalidate_cache()
        return self._rgb_array  # type: ignore[return-value]

    @property
    def lab_array(self) -> np.ndarray:
        if self._lab_array is None:
            self._invalidate_cache()
        return self._lab_array  # type: ignore[return-value]

    @property
    def hex_colors(self) -> List[str]:
        return [rgb_to_hex(c) for c in self.colors]

    @property
    def rgb_set(self) -> Set[Tuple[int, int, int]]:
        return set(self.colors)

    def __len__(self) -> int:
        return len(self.colors)

    def nearest_color(self, rgb: Sequence[int]) -> Tuple[int, int, int]:
        """Return the perceptually closest (R, G, B) color in this palette using CIELAB distance."""
        target_lab = srgb_to_lab(np.array([[rgb[0], rgb[1], rgb[2]]], dtype=np.uint8))
        dists = cdist(target_lab, self.lab_array, metric="sqeuclidean")[0]
        idx = int(np.argmin(dists))
        return self.colors[idx]

    def darkest_color(self) -> Tuple[int, int, int]:
        """Return the color in the palette with the lowest CIELAB L* lightness."""
        idx = int(np.argmin(self.lab_array[:, 0]))
        return self.colors[idx]

    def lightest_color(self) -> Tuple[int, int, int]:
        """Return the color in the palette with the highest CIELAB L* lightness."""
        idx = int(np.argmax(self.lab_array[:, 0]))
        return self.colors[idx]

    @classmethod
    def from_hex_list(
        cls,
        palette_id: str,
        name: str,
        hex_list: Sequence[str],
        author: str = "PixelAssetStudio",
    ) -> "Palette":
        colors = [hex_to_rgb(h) for h in hex_list if h.strip()]
        return cls(id=palette_id, name=name, colors=colors, author=author)

    @classmethod
    def load_file(cls, path: Union[str, Path]) -> "Palette":
        """Load a palette from a .json, .gpl (GIMP/Aseprite), or .hex (Lospec) file."""
        p = Path(path)
        ext = p.suffix.lower()
        stem = p.stem

        if ext == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            pal_id = str(data.get("id", stem))
            name = str(data.get("name", stem))
            author = str(data.get("author", "PixelAssetStudio"))
            raw_colors = data.get("colors", [])
            colors: List[Tuple[int, int, int]] = []
            for item in raw_colors:
                if isinstance(item, str):
                    colors.append(hex_to_rgb(item))
                elif isinstance(item, (list, tuple)) and len(item) >= 3:
                    colors.append((int(item[0]), int(item[1]), int(item[2])))
            return cls(id=pal_id, name=name, colors=colors, author=author)

        if ext == ".gpl":
            name = stem
            colors = []
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("GIMP Palette") or stripped.startswith("Columns:"):
                    continue
                if stripped.startswith("Name:"):
                    name = stripped.split(":", 1)[1].strip() or stem
                    continue
                if stripped.startswith("#"):
                    continue
                parts = stripped.split()
                if len(parts) >= 3:
                    try:
                        r, g, b = int(parts[0]), int(parts[1]), int(parts[2])
                        colors.append((r, g, b))
                    except ValueError:
                        continue
            return cls(id=stem, name=name, colors=colors)

        if ext == ".hex":
            colors = []
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                stripped = line.strip().lstrip("#")
                if len(stripped) >= 6:
                    try:
                        colors.append(hex_to_rgb(stripped[:6]))
                    except ValueError:
                        continue
            return cls(id=stem, name=stem.replace("_", " ").title(), colors=colors)

        raise ValueError(f"Unsupported palette file format: {p}")

    def save_file(self, path: Union[str, Path]) -> Path:
        """Save the palette to .json, .gpl, or .hex based on the file extension."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        ext = p.suffix.lower()

        if ext == ".gpl":
            lines = [
                "GIMP Palette",
                f"Name: {self.name}",
                "Columns: 8",
                "# Generated by PixelAssetStudio",
            ]
            for r, g, b in self.colors:
                lines.append(f"{r:3d} {g:3d} {b:3d}\t{rgb_to_hex((r, g, b))}")
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return p

        if ext == ".hex":
            lines = [rgb_to_hex(c).lstrip("#") for c in self.colors]
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return p

        payload = {
            "id": self.id,
            "name": self.name,
            "author": self.author,
            "colors": self.hex_colors,
        }
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return p


def extract_palette_from_image(
    img: Image.Image,
    num_colors: int = 24,
    name: str = "Extracted Palette",
    alpha_cutoff: int = 128,
    seed: int = 42,
) -> Palette:
    """
    Extract a coherent pixel-art palette of up to `num_colors` colors from a reference image
    using MiniBatchKMeans clustering in perceptual CIELAB space.
    """
    num_colors = int(np.clip(num_colors, 2, 128))
    rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    opaque_mask = rgba[..., 3] >= alpha_cutoff
    rgb_pixels = rgba[opaque_mask][:, :3]

    if rgb_pixels.shape[0] == 0:
        return Palette.from_hex_list(
            "extracted",
            name,
            ["#1E152A", "#FFFFFF", "#FF99C2", "#94F2D7", "#FFE066", "#52BEFF"],
        )

    # Check number of unique colors first
    unique_rgb = np.unique(rgb_pixels, axis=0)
    if unique_rgb.shape[0] <= num_colors:
        labs = srgb_to_lab(unique_rgb)
        order = np.argsort(labs[:, 0])
        sorted_colors = [tuple(int(v) for v in unique_rgb[i]) for i in order]
        return Palette(
            id=name.lower().replace(" ", "_"),
            name=name,
            colors=sorted_colors,  # type: ignore[arg-type]
        )

    # Subsample up to 16384 pixels for fast interactive clustering
    rng = np.random.default_rng(seed)
    if rgb_pixels.shape[0] > 16384:
        indices = rng.choice(rgb_pixels.shape[0], size=16384, replace=False)
        sample_rgb = rgb_pixels[indices]
    else:
        sample_rgb = rgb_pixels

    sample_lab = srgb_to_lab(sample_rgb)
    kmeans = MiniBatchKMeans(
        n_clusters=num_colors,
        random_state=seed,
        batch_size=1024,
        n_init=3,
        max_iter=100,
    )
    kmeans.fit(sample_lab)
    centers_lab = kmeans.cluster_centers_.astype(np.float32)

    # Sort cluster centers by perceptual lightness L*, then hue angle
    order = np.argsort(centers_lab[:, 0])
    centers_lab = centers_lab[order]
    centers_rgb = lab_to_srgb(centers_lab)

    deduped: List[Tuple[int, int, int]] = []
    seen: Set[Tuple[int, int, int]] = set()
    for row in centers_rgb:
        c = (int(row[0]), int(row[1]), int(row[2]))
        if c not in seen:
            seen.add(c)
            deduped.append(c)

    return Palette(
        id=name.lower().replace(" ", "_"),
        name=name,
        colors=deduped,
    )


def get_default_palettes_dir() -> Path:
    """Locate the repository palettes/ directory."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "palettes"
        if candidate.is_dir():
            return candidate
    return Path.cwd() / "palettes"


def load_all_palettes(palettes_dir: Optional[Union[str, Path]] = None) -> Dict[str, Palette]:
    """Load all palettes from the palettes directory, ordered with icb_gelato_32 first."""
    pdir = Path(palettes_dir) if palettes_dir is not None else get_default_palettes_dir()
    loaded: Dict[str, Palette] = {}

    if pdir.is_dir():
        for path in sorted(pdir.iterdir()):
            if path.suffix.lower() in {".json", ".gpl", ".hex"}:
                try:
                    pal = Palette.load_file(path)
                    loaded[pal.id] = pal
                except Exception:
                    continue

    if not loaded:
        fallback = Palette.from_hex_list(
            "icb_gelato_32",
            "ICB Gelato 32",
            [
                "#1E152A", "#36233B", "#543449", "#7A4B56",
                "#FFFFFF", "#FFF5E4", "#FFE3C2", "#F2C49B",
                "#E39C62", "#C4753B", "#944D24", "#632E17",
                "#FFD1E3", "#FF99C2", "#F5629B", "#C9346D",
                "#D4FFF2", "#94F2D7", "#4CD4B0", "#239980",
                "#E0F6FF", "#9EE3FF", "#52BEFF", "#2A7EC4",
                "#FFF7B8", "#FFE066", "#F5A623", "#C76B12",
                "#EED4FF", "#C794FF", "#8E52D4", "#572A94",
            ],
        )
        loaded[fallback.id] = fallback

    if "icb_gelato_32" in loaded:
        ordered = {"icb_gelato_32": loaded["icb_gelato_32"]}
        for k, v in loaded.items():
            if k != "icb_gelato_32":
                ordered[k] = v
        return ordered

    return loaded
