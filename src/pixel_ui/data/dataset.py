"""PyTorch Dataset for 64x64 RGBA UI training pairs (metadata.jsonl + custom PNGs)."""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from pixel_ui.components import infer_part_type_from_caption, resolve_part_id
from pixel_ui.model.tokenizer import PromptTokenizer

NEAREST_RESAMPLE = getattr(Image, "Resampling", Image).NEAREST
_STEM_CLEAN_RE = re.compile(r"[_\-\.]+")
_WORD_SCAN_RE = re.compile(r"[a-z0-9]+")
_WARM_CUES = frozenset({"wood", "gold", "amber", "orange", "coral", "parchment", "brown"})
_COOL_CUES = frozenset({"ice", "crystal", "cyan", "teal", "blue", "mint"})
_DEEP_CUES = frozenset({"obsidian", "navy", "charcoal", "dark"})
_VIBRANT_CUES = frozenset({"neon", "glowing", "magenta", "pastel", "emerald"})


_COLOR_PROTECT_WORDS = frozenset(
    {
        "pink", "cream", "gold", "crimson", "emerald", "cyan", "violet", "brown",
        "slate", "blue", "navy", "mint", "amber", "orange", "lavender", "teal",
        "coral", "white", "charcoal", "magenta", "fill", "trim", "shield",
        "medallion", "diamond", "octagon", "pill", "panel", "button", "slot",
        "badge", "bar", "header",
        # Multi-component & state protection
        "frame", "empty", "hollow", "full", "unpressed", "pressed", "slider",
        "track", "rail", "handle", "knob", "thumb", "groove", "checkbox",
        "toggle", "switch", "on", "off", "checked", "unchecked", "checkmark",
        "tab", "active", "inactive", "selected", "unselected", "default",
        "trough", "filling", "casing", "bezel",
    }
)


def augment_ui_prompt(base_prompt: str) -> str:
    """Apply color-preserving clause reordering, optional detail drop, and tone enrichment."""
    clauses = [c.strip() for c in base_prompt.split(",") if c.strip()]
    if not clauses:
        return base_prompt

    # 1. Optional non-color detail drop (10% chance): keep all widget/shape/color clauses intact
    if len(clauses) >= 3 and float(torch.rand(1).item()) < 0.10:
        kept: List[str] = [clauses[0]]
        dropped_one = False
        for cl in clauses[1:]:
            cl_words = set(_WORD_SCAN_RE.findall(cl.lower()))
            if not dropped_one and not (cl_words & _COLOR_PROTECT_WORDS):
                dropped_one = True
                continue
            kept.append(cl)
        clauses = kept

    # 2. Order-invariant comma-clause shuffling (20% chance when >= 2 clauses)
    if len(clauses) >= 2 and float(torch.rand(1).item()) < 0.20:
        order = torch.randperm(len(clauses)).tolist()
        clauses = [clauses[idx] for idx in order]

    out = ", ".join(clauses)

    # 3. Semantic tone & UI domain modifier enrichment (12% chance)
    roll = float(torch.rand(1).item())
    if roll < 0.12:
        words = set(_WORD_SCAN_RE.findall(out.lower()))
        if (
            "bar" in words
            and roll < 0.03
            and not (words & {"trough", "filling", "empty", "frame"})
        ):
            prefix = "full" if float(torch.rand(1).item()) < 0.65 else "half"
            out = f"{prefix} {out}"
        elif words & _WARM_CUES:
            out = f"warm {out}"
        elif words & _COOL_CUES:
            out = f"cool {out}"
        elif words & _DEEP_CUES:
            out = f"deep {out}"
        elif words & _VIBRANT_CUES:
            tone = "vibrant" if float(torch.rand(1).item()) < 0.5 else "bright"
            out = f"{tone} {out}"

    if float(torch.rand(1).item()) < 0.08 and "pixel ui" not in out.lower():
        out = f"{out}, pixel ui"

    return out


@dataclass(frozen=True)
class SampleRecord:
    image_path: Path
    prompts: Tuple[str, ...]
    is_custom: bool = False
    ref_path: Optional[Path] = None
    part_type: str = "generic"
    component: str = "single"


def derive_prompt_from_filename(png_path: Path) -> str:
    """Convert filename stem (e.g. `dark_gold_panel.png`) into a clean prompt."""
    cleaned = _STEM_CLEAN_RE.sub(" ", png_path.stem).strip()
    collapsed = " ".join(cleaned.split())
    return collapsed if collapsed else "pixel ui panel"


def pil_to_rgba_uint8(image: Image.Image) -> np.ndarray:
    """Convert a PIL Image to a writable `(H, W, 4)` uint8 array (NumPy 2.x + Pillow 9 safe)."""
    rgba = image.convert("RGBA")
    return np.frombuffer(rgba.tobytes(), dtype=np.uint8).reshape((rgba.height, rgba.width, 4)).copy()


def _find_sidecar_txt(png_path: Path) -> Optional[Path]:
    """Locate `<stem>.txt` sidecar case-insensitively next to `png_path`."""
    for ext in (".txt", ".TXT"):
        candidate = png_path.with_suffix(ext)
        if candidate.is_file():
            return candidate
    target_name = f"{png_path.stem}.txt".lower()
    try:
        for sibling in png_path.parent.iterdir():
            if sibling.is_file() and sibling.name.lower() == target_name:
                return sibling
    except OSError:
        pass
    return None


def load_rgba64_uint8(image_path: Path) -> np.ndarray:
    """Load any PNG/image as a clean `(64, 64, 4)` `uint8` array with zeroed transparent RGB."""
    with Image.open(image_path) as img:
        if img.mode in ("I;16", "I;16L", "I;16B", "I"):
            # Pillow clamps 16-bit/32-bit 'I' images > 255 to pure white on direct .convert('RGBA');
            # scale 16-bit [0..65535] down to 8-bit [0..255] first.
            raw_arr = np.array(img, dtype=np.int64)
            if raw_arr.max() > 255:
                u8_gray = np.clip((raw_arr + 128) // 257, 0, 255).astype(np.uint8)
            else:
                u8_gray = np.clip(raw_arr, 0, 255).astype(np.uint8)
            rgba = Image.fromarray(u8_gray, mode="L").convert("RGBA")
        else:
            rgba = img.convert("RGBA")

        if rgba.size != (64, 64):
            rgba = rgba.resize((64, 64), resample=NEAREST_RESAMPLE)
        arr = pil_to_rgba_uint8(rgba)

    # Zero hidden RGB noise under fully transparent pixels
    transparent = arr[:, :, 3] == 0
    arr[transparent, :3] = 0
    return arr


class PixelUIDataset(Dataset):
    """Loads 64x64 RGBA UI tensors in `[-1, 1]` paired with tokenized prompts."""

    def __init__(
        self,
        data_dir: Union[str, Path],
        tokenizer: Optional[PromptTokenizer] = None,
        custom_dir: Optional[Union[str, Path]] = None,
        augment_prompts: bool = True,
        cache_in_memory: bool = True,
        max_cache_items: int = 20000,
    ) -> None:
        self.data_dir = Path(data_dir)
        ext_custom_dir = Path(custom_dir) if custom_dir is not None else None
        has_data_dir = self.data_dir.exists()
        has_ext_custom = ext_custom_dir is not None and ext_custom_dir.is_dir()
        if not has_data_dir and not has_ext_custom:
            raise FileNotFoundError(f"Dataset directory does not exist: {self.data_dir}")

        self.tokenizer = tokenizer if tokenizer is not None else PromptTokenizer()
        self.augment_prompts = bool(augment_prompts)
        candidate_records: List[SampleRecord] = []
        seen_paths: Set[Path] = set()

        # 1. Load structured records from metadata.jsonl if available
        meta_path = self.data_dir / "metadata.jsonl"
        if has_data_dir and meta_path.is_file():
            with meta_path.open("r", encoding="utf-8") as f:
                for line_no, raw_line in enumerate(f, start=1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    entry = json.loads(line)
                    rel_file = entry.get("file")
                    if not rel_file:
                        raise ValueError(f"Missing 'file' field at {meta_path}:{line_no}")
                    img_path = (self.data_dir / rel_file).resolve()
                    if not img_path.is_file():
                        continue
                    raw_prompts = entry.get("prompts")
                    if isinstance(raw_prompts, list) and raw_prompts:
                        prompts = tuple(str(p).strip() for p in raw_prompts if str(p).strip())
                    else:
                        single = str(entry.get("prompt", "")).strip()
                        prompts = (single,) if single else (derive_prompt_from_filename(img_path),)
                    if not prompts:
                        prompts = (derive_prompt_from_filename(img_path),)
                    raw_ref = entry.get("ref_file")
                    ref_path: Optional[Path] = None
                    if raw_ref:
                        cand_ref = (self.data_dir / str(raw_ref)).resolve()
                        if cand_ref.is_file():
                            ref_path = cand_ref
                    part_type = str(entry.get("part_type") or "generic").strip().lower()
                    component = str(entry.get("component") or entry.get("category") or "single").strip().lower()
                    candidate_records.append(
                        SampleRecord(
                            image_path=img_path,
                            prompts=prompts,
                            is_custom=False,
                            ref_path=ref_path,
                            part_type=part_type,
                            component=component,
                        )
                    )
                    seen_paths.add(img_path)

        # 2. Scan custom PNG folders (data_dir/custom, optional custom_dir, and loose PNGs in data_dir)
        scan_dirs: List[Tuple[Path, bool]] = []
        nested_custom = self.data_dir / "custom"
        if has_data_dir and nested_custom.is_dir():
            scan_dirs.append((nested_custom, True))
        if has_ext_custom and ext_custom_dir is not None:
            if not (has_data_dir and nested_custom.is_dir()) or (
                ext_custom_dir.resolve() != nested_custom.resolve()
            ):
                scan_dirs.append((ext_custom_dir, True))
        # Also allow pointing data_dir directly at a folder of loose PNGs
        if has_data_dir:
            scan_dirs.append((self.data_dir, False))

        for folder, recursive in scan_dirs:
            candidates = sorted(folder.rglob("*") if recursive else folder.glob("*"))
            for path in candidates:
                # Skip hidden dotfiles / macOS AppleDouble resource forks (e.g. `._icon.png`)
                if path.name.startswith("."):
                    continue
                if not path.is_file() or path.suffix.lower() != ".png":
                    continue
                resolved = path.resolve()
                if resolved in seen_paths:
                    continue
                txt_path = _find_sidecar_txt(path)
                prompts_list: List[str] = []
                if txt_path is not None:
                    lines = [
                        ln.strip()
                        for ln in txt_path.read_text(encoding="utf-8", errors="replace").splitlines()
                        if ln.strip()
                    ]
                    prompts_list.extend(lines)
                if not prompts_list:
                    prompts_list.append(derive_prompt_from_filename(path))
                inferred_part = infer_part_type_from_caption(prompts_list[0])
                candidate_records.append(
                    SampleRecord(
                        image_path=resolved,
                        prompts=tuple(prompts_list),
                        is_custom=True,
                        ref_path=None,
                        part_type=inferred_part,
                        component="custom",
                    )
                )
                seen_paths.add(resolved)

        # 3. Validate & optionally preload compact uint8 tensors [N, 4, 64, 64] (~65 MB per 4,000 images)
        self.records: List[SampleRecord] = []
        self._cached_uint8: Optional[torch.Tensor] = None
        self._path_to_cache_idx: Dict[Path, int] = {}

        if cache_in_memory and len(candidate_records) <= max_cache_items:
            loaded_arrays: List[np.ndarray] = []
            for rec in candidate_records:
                try:
                    rgba = load_rgba64_uint8(rec.image_path)
                except (OSError, ValueError, SyntaxError) as exc:
                    warnings.warn(
                        f"Skipping unreadable PNG {rec.image_path}: {exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue
                idx_pos = len(self.records)
                self.records.append(rec)
                self._path_to_cache_idx[rec.image_path] = idx_pos
                loaded_arrays.append(np.transpose(rgba, (2, 0, 1)))
            if loaded_arrays:
                self._cached_uint8 = torch.from_numpy(np.stack(loaded_arrays, axis=0))
        else:
            for rec in candidate_records:
                try:
                    with Image.open(rec.image_path) as probe_im:
                        probe_im.verify()
                except (OSError, ValueError, SyntaxError) as exc:
                    warnings.warn(
                        f"Skipping unreadable PNG {rec.image_path}: {exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue
                self.records.append(rec)

        if not self.records:
            raise ValueError(
                f"No valid 64x64 UI training PNGs found in {self.data_dir} "
                "(expected metadata.jsonl or readable *.png files)."
            )

    def __len__(self) -> int:
        return len(self.records)

    def _load_cached_or_disk_tensor(self, path: Path) -> torch.Tensor:
        if self._cached_uint8 is not None:
            cached_idx = self._path_to_cache_idx.get(path)
            if cached_idx is not None:
                return self._cached_uint8[cached_idx].to(dtype=torch.float32).div_(127.5).sub_(1.0)
        rgba = load_rgba64_uint8(path)
        chw_u8 = torch.from_numpy(np.transpose(rgba, (2, 0, 1)))
        return chw_u8.to(dtype=torch.float32).div_(127.5).sub_(1.0)

    def __getitem__(self, index: int) -> Dict[str, Union[torch.Tensor, str]]:
        rec = self.records[index]
        if self._cached_uint8 is not None:
            chw_u8 = self._cached_uint8[index]
            image_tensor = chw_u8.to(dtype=torch.float32).div_(127.5).sub_(1.0)
        else:
            rgba = load_rgba64_uint8(rec.image_path)
            chw_u8 = torch.from_numpy(np.transpose(rgba, (2, 0, 1)))
            image_tensor = chw_u8.to(dtype=torch.float32).div_(127.5).sub_(1.0)

        if rec.ref_path is not None and rec.ref_path.is_file():
            ref_tensor = self._load_cached_or_disk_tensor(rec.ref_path)
            has_ref = True
        else:
            ref_tensor = torch.zeros((4, 64, 64), dtype=torch.float32)
            has_ref = False

        try:
            part_id_int = resolve_part_id(rec.part_type)
        except ValueError:
            part_id_int = 0

        if self.augment_prompts:
            if len(rec.prompts) > 1:
                choice_idx = int(torch.randint(0, len(rec.prompts), (1,)).item())
                chosen_prompt = rec.prompts[choice_idx]
            else:
                chosen_prompt = rec.prompts[0]
            chosen_prompt = augment_ui_prompt(chosen_prompt)
        else:
            chosen_prompt = rec.prompts[0]

        ids, mask = self.tokenizer.encode(chosen_prompt)
        return {
            "image": image_tensor,
            "ref_image": ref_tensor,
            "has_ref": torch.tensor(has_ref, dtype=torch.bool),
            "part_id": torch.tensor(part_id_int, dtype=torch.long),
            "token_ids": torch.tensor(ids, dtype=torch.long),
            "attn_mask": torch.tensor(mask, dtype=torch.bool),
            "prompt": chosen_prompt,
        }
