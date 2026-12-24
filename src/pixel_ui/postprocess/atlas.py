"""Grid-based 64x64 pixel-art UI Atlas Builder (merge, move/swap, auto-pack, PNG + JSON export)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

NEAREST_RESAMPLE = getattr(Image, "Resampling", Image).NEAREST
_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_\-]+")


def _clean_sprite_name(name: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", (name or "").strip()).strip("_")
    return cleaned if cleaned else "tile"


def normalize_atlas_tile(image: Image.Image, tile_size: int = 64) -> Image.Image:
    """Ensure a tile is strictly `(tile_size, tile_size)` RGBA with clean zeroed transparent RGB."""
    rgba = image.convert("RGBA")
    if rgba.size != (tile_size, tile_size):
        rgba = rgba.resize((tile_size, tile_size), resample=NEAREST_RESAMPLE)
    arr = np.frombuffer(rgba.tobytes(), dtype=np.uint8).reshape((tile_size, tile_size, 4)).copy()
    arr[arr[:, :, 3] == 0, :3] = 0
    return Image.fromarray(arr, mode="RGBA")


@dataclass
class AtlasItem:
    """Single placed 64x64 UI sprite inside an `AtlasDocument`."""

    uid: int
    name: str
    image: Image.Image
    col: int
    row: int


class AtlasDocument:
    """Mutable grid model for arranging and merging 64x64 RGBA UI tiles into one atlas PNG."""

    def __init__(
        self,
        cols: int = 4,
        rows: int = 4,
        tile_size: int = 64,
        padding: int = 0,
    ) -> None:
        self.tile_size: int = max(8, int(tile_size))
        self.cols: int = max(1, int(cols))
        self.rows: int = max(1, int(rows))
        self.padding: int = max(0, int(padding))
        self.items: List[AtlasItem] = []
        self._next_uid: int = 1

    def _unique_name(self, base_name: str, exclude_uid: Optional[int] = None) -> str:
        stem = _clean_sprite_name(base_name)
        existing = {it.name for it in self.items if it.uid != exclude_uid}
        if stem not in existing:
            return stem
        suffix = 2
        while f"{stem}_{suffix}" in existing:
            suffix += 1
        return f"{stem}_{suffix}"

    def get_item(self, uid: int) -> Optional[AtlasItem]:
        for it in self.items:
            if it.uid == uid:
                return it
        return None

    def item_at(self, col: int, row: int) -> Optional[AtlasItem]:
        for it in self.items:
            if it.col == col and it.row == row:
                return it
        return None

    def first_empty_cell(self) -> Tuple[int, int]:
        occupied = {(it.col, it.row) for it in self.items}
        for r in range(self.rows):
            for c in range(self.cols):
                if (c, r) not in occupied:
                    return (c, r)
        # Grid full -> expand by 1 row cleanly
        new_row = self.rows
        self.rows += 1
        return (0, new_row)

    def set_grid_size(self, cols: int, rows: int) -> None:
        """Resize atlas grid; guarantees all placed items stay inside bounds (auto-reflows overflow)."""
        new_cols = max(1, int(cols))
        new_rows = max(1, int(rows))
        self.cols = new_cols
        self.rows = new_rows

        # Reflow any items that now sit outside the smaller grid into the first open cells
        overflow = [it for it in self.items if it.col >= self.cols or it.row >= self.rows]
        if overflow:
            for it in overflow:
                it.col = -1
                it.row = -1
            for it in overflow:
                c, r = self.first_empty_cell()
                it.col = c
                it.row = r

    def set_padding(self, padding: int) -> None:
        self.padding = max(0, min(32, int(padding)))

    def add_item(
        self,
        name: str,
        image: Image.Image,
        col: Optional[int] = None,
        row: Optional[int] = None,
    ) -> AtlasItem:
        """Insert a 64x64 RGBA tile at `(col, row)` or the next free slot."""
        tile = normalize_atlas_tile(image, tile_size=self.tile_size)
        if col is None or row is None:
            t_col, t_row = self.first_empty_cell()
        else:
            t_col = max(0, int(col))
            t_row = max(0, int(row))
            if t_col >= self.cols:
                self.cols = t_col + 1
            if t_row >= self.rows:
                self.rows = t_row + 1
            if self.item_at(t_col, t_row) is not None:
                t_col, t_row = self.first_empty_cell()

        item = AtlasItem(
            uid=self._next_uid,
            name=self._unique_name(name),
            image=tile,
            col=t_col,
            row=t_row,
        )
        self._next_uid += 1
        self.items.append(item)
        return item

    def add_png_files(self, paths: Sequence[Union[str, Path]]) -> List[AtlasItem]:
        """Load one or more PNG files from disk into the atlas."""
        added: List[AtlasItem] = []
        for raw_p in paths:
            p = Path(raw_p)
            with Image.open(p) as im:
                added.append(self.add_item(name=p.stem, image=im))
        return added

    def rename_item(self, uid: int, new_name: str) -> Optional[str]:
        item = self.get_item(uid)
        if item is None:
            return None
        item.name = self._unique_name(new_name, exclude_uid=uid)
        return item.name

    def move_or_swap(self, uid: int, target_col: int, target_row: int) -> bool:
        """Move `uid` to `(target_col, target_row)`, swapping cleanly if another tile is there."""
        item = self.get_item(uid)
        if item is None:
            return False
        tc = max(0, min(self.cols - 1, int(target_col)))
        tr = max(0, min(self.rows - 1, int(target_row)))
        if item.col == tc and item.row == tr:
            return False

        occupant = self.item_at(tc, tr)
        if occupant is not None and occupant.uid != item.uid:
            occupant.col, occupant.row = item.col, item.row
        item.col, item.row = tc, tr
        return True

    def nudge_item(self, uid: int, dcol: int, drow: int) -> bool:
        item = self.get_item(uid)
        if item is None:
            return False
        return self.move_or_swap(uid, item.col + int(dcol), item.row + int(drow))

    def duplicate_item(self, uid: int) -> Optional[AtlasItem]:
        item = self.get_item(uid)
        if item is None:
            return None
        return self.add_item(name=item.name, image=item.image.copy())

    def remove_item(self, uid: int) -> bool:
        for idx, it in enumerate(self.items):
            if it.uid == uid:
                self.items.pop(idx)
                return True
        return False

    def clear(self) -> None:
        self.items.clear()

    def auto_pack(self, trim_rows: bool = True) -> None:
        """Compact all items in reading order (row-major) with zero gaps."""
        ordered = sorted(self.items, key=lambda it: (it.row, it.col, it.uid))
        for idx, it in enumerate(ordered):
            it.row, it.col = divmod(idx, self.cols)
        if trim_rows and ordered:
            needed_rows = max(1, (len(ordered) + self.cols - 1) // self.cols)
            self.rows = needed_rows

    def pixel_size(self) -> Tuple[int, int]:
        w = self.cols * self.tile_size + max(0, self.cols - 1) * self.padding
        h = self.rows * self.tile_size + max(0, self.rows - 1) * self.padding
        return (w, h)

    def cell_rect(self, col: int, row: int) -> Tuple[int, int, int, int]:
        step = self.tile_size + self.padding
        return (col * step, row * step, self.tile_size, self.tile_size)

    def pixel_to_cell(self, px: float, py: float) -> Optional[Tuple[int, int]]:
        """Map an atlas-space pixel coordinate `(px, py)` to `(col, row)`, or `None` if outside."""
        w, h = self.pixel_size()
        if px < 0 or py < 0 or px >= w or py >= h:
            return None
        step = float(self.tile_size + self.padding)
        col = int(px // step)
        row = int(py // step)
        if 0 <= col < self.cols and 0 <= row < self.rows:
            return (col, row)
        return None

    def render_atlas(self) -> Image.Image:
        """Render the complete merged RGBA atlas image."""
        w, h = self.pixel_size()
        atlas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        for it in self.items:
            if 0 <= it.col < self.cols and 0 <= it.row < self.rows:
                x, y, _, _ = self.cell_rect(it.col, it.row)
                atlas.paste(it.image, (x, y))
        return atlas

    def build_manifest(self, png_filename: str = "atlas.png") -> Dict[str, Any]:
        """Build engine-friendly JSON metadata with exact pixel rectangles for every tile."""
        w, h = self.pixel_size()
        ordered = sorted(self.items, key=lambda it: (it.row, it.col, it.uid))
        sprites: List[Dict[str, Any]] = []
        for it in ordered:
            x, y, sw, sh = self.cell_rect(it.col, it.row)
            sprites.append(
                {
                    "name": it.name,
                    "col": it.col,
                    "row": it.row,
                    "x": x,
                    "y": y,
                    "w": sw,
                    "h": sh,
                }
            )
        return {
            "image": png_filename,
            "atlas_width": w,
            "atlas_height": h,
            "tile_size": self.tile_size,
            "cols": self.cols,
            "rows": self.rows,
            "padding": self.padding,
            "count": len(sprites),
            "sprites": sprites,
        }

    def export_atlas(
        self,
        output_path: Union[str, Path],
        write_json: bool = True,
    ) -> Tuple[Path, Optional[Path]]:
        """Export merged RGBA atlas PNG and optional `<stem>_atlas.json` metadata sidecar."""
        out_png = Path(output_path)
        if out_png.suffix.lower() != ".png":
            out_png = out_png.with_suffix(".png")
        out_png.parent.mkdir(parents=True, exist_ok=True)

        atlas_img = self.render_atlas()
        atlas_img.save(out_png, format="PNG")

        json_path: Optional[Path] = None
        if write_json:
            json_path = out_png.with_name(f"{out_png.stem}_atlas.json")
            manifest = self.build_manifest(png_filename=out_png.name)
            json_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        return (out_png, json_path)
