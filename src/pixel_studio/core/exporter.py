"""PNG asset exporter with optional JSON sidecar metadata (9-slice insets, frame dimensions, seamless score)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from .color_space import rgb_to_hex


@dataclass
class AssetMetadata:
    """Metadata written to `<asset>_meta.json` alongside exported PNGs."""

    width: int
    height: int
    frameWidth: int
    frameHeight: int
    frameCount: int = 1
    slice9: Optional[List[int]] = None  # [left, top, right, bottom]
    palette: List[str] = field(default_factory=list)
    seamlessScore: Optional[float] = None
    module: str = "pixel_studio"
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        if self.slice9 is None:
            data.pop("slice9", None)
        if self.seamlessScore is None:
            data.pop("seamlessScore", None)
        if not self.extra:
            data.pop("extra", None)
        return data


def extract_used_hex_colors(img: Image.Image) -> List[str]:
    """Return sorted list of unique hex colors among opaque pixels in `img`."""
    rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    opaque = rgba[..., 3] > 0
    if not np.any(opaque):
        return []
    uniq = np.unique(rgba[opaque][:, :3], axis=0)
    return [rgb_to_hex(c) for c in uniq]


def export_asset_png(
    img: Image.Image,
    output_path: Union[str, Path],
    metadata: Optional[AssetMetadata] = None,
    write_sidecar: bool = True,
    slice9: Optional[Tuple[int, int, int, int]] = None,
    frame_count: int = 1,
    seamless_score: Optional[float] = None,
    module_name: str = "pixel_studio",
) -> Tuple[Path, Optional[Path]]:
    """
    Save `img` as an optimized RGBA PNG and optionally write `<stem>_meta.json`.
    Returns `(png_path, sidecar_json_path_or_None)`.
    """
    out_png = Path(output_path)
    if out_png.suffix.lower() != ".png":
        out_png = out_png.with_suffix(".png")
    out_png.parent.mkdir(parents=True, exist_ok=True)

    rgba_img = img.convert("RGBA")
    rgba_img.save(out_png, format="PNG", optimize=True)

    if not write_sidecar:
        return out_png, None

    w, h = rgba_img.size
    if metadata is None:
        fw = w // max(1, frame_count) if frame_count > 1 else w
        fh = h
        metadata = AssetMetadata(
            width=w,
            height=h,
            frameWidth=fw,
            frameHeight=fh,
            frameCount=frame_count,
            slice9=list(slice9) if slice9 is not None else None,
            palette=extract_used_hex_colors(rgba_img),
            seamlessScore=seamless_score,
            module=module_name,
        )

    sidecar_path = out_png.with_name(f"{out_png.stem}_meta.json")
    sidecar_path.write_text(json.dumps(metadata.to_dict(), indent=2) + "\n", encoding="utf-8")
    return out_png, sidecar_path
