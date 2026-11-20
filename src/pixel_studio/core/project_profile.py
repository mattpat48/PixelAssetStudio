"""Project profiles defining target resolutions, UI button presets, and rarity tiers."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union


@dataclass
class ProjectProfile:
    """Configuration profile for target asset resolutions and game-specific presets."""

    id: str
    name: str
    description: str = ""
    default_palette: str = "icb_gelato_32"
    presets: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    rarities: List[Dict[str, Any]] = field(default_factory=list)

    def get_resolution(self, preset_key: str, fallback: Tuple[int, int] = (64, 64)) -> Tuple[int, int]:
        p = self.presets.get(preset_key, {})
        w = int(p.get("width", fallback[0]))
        h = int(p.get("height", fallback[1]))
        return (w, h)

    @classmethod
    def load_file(cls, path: Union[str, Path]) -> "ProjectProfile":
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls(
            id=str(data.get("id", p.stem)),
            name=str(data.get("name", p.stem)),
            description=str(data.get("description", "")),
            default_palette=str(data.get("default_palette", "icb_gelato_32")),
            presets=dict(data.get("presets", {})),
            rarities=list(data.get("rarities", [])),
        )


def get_default_profiles_dir() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "profiles"
        if candidate.is_dir():
            return candidate
    return Path.cwd() / "profiles"


def load_all_profiles(profiles_dir: Optional[Union[str, Path]] = None) -> Dict[str, ProjectProfile]:
    """Load all JSON project profiles from `profiles/`, putting `icb_mobile_profile` first if available."""
    pdir = Path(profiles_dir) if profiles_dir is not None else get_default_profiles_dir()
    loaded: Dict[str, ProjectProfile] = {}

    if pdir.is_dir():
        for path in sorted(pdir.iterdir()):
            if path.suffix.lower() == ".json":
                try:
                    prof = ProjectProfile.load_file(path)
                    loaded[prof.id] = prof
                except Exception:
                    continue

    if not loaded:
        default_prof = ProjectProfile(
            id="icb_mobile_profile",
            name="ICB Mobile (Ice Cream Battle)",
            default_palette="icb_gelato_32",
            presets={
                "ui_button": {"width": 110, "height": 80, "frame_count": 2, "grid_scale": 2},
                "ui_panel": {"width": 128, "height": 128, "grid_scale": 2},
                "tile": {"width": 64, "height": 64},
                "icon": {"width": 64, "height": 64},
                "building": {"width": 160, "height": 160},
                "background": {"width": 270, "height": 480},
            },
        )
        loaded[default_prof.id] = default_prof

    # Order with icb_mobile_profile first when present
    if "icb_mobile_profile" in loaded:
        ordered = {"icb_mobile_profile": loaded["icb_mobile_profile"]}
        for k, v in loaded.items():
            if k != "icb_mobile_profile":
                ordered[k] = v
        return ordered

    return loaded
