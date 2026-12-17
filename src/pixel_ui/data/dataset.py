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

from pixel_ui.model.tokenizer import PromptTokenizer

NEAREST_RESAMPLE = getattr(Image, "Resampling", Image).NEAREST
_STEM_CLEAN_RE = re.compile(r"[_\-\.]+")


@dataclass(frozen=True)
class SampleRecord:
    image_path: Path
    prompts: Tuple[str, ...]
    is_custom: bool = False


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
                    candidate_records.append(
                        SampleRecord(image_path=img_path, prompts=prompts, is_custom=False)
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
                candidate_records.append(
                    SampleRecord(image_path=resolved, prompts=tuple(prompts_list), is_custom=True)
                )
                seen_paths.add(resolved)

        # 3. Validate & optionally preload compact uint8 tensors [N, 4, 64, 64] (~65 MB per 4,000 images)
        self.records: List[SampleRecord] = []
        self._cached_uint8: Optional[torch.Tensor] = None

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
                self.records.append(rec)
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

    def __getitem__(self, index: int) -> Dict[str, Union[torch.Tensor, str]]:
        rec = self.records[index]
        if self._cached_uint8 is not None:
            chw_u8 = self._cached_uint8[index]
        else:
            rgba = load_rgba64_uint8(rec.image_path)
            chw_u8 = torch.from_numpy(np.transpose(rgba, (2, 0, 1)))

        image_tensor = chw_u8.to(dtype=torch.float32).div_(127.5).sub_(1.0)

        if self.augment_prompts and len(rec.prompts) > 1:
            choice_idx = int(torch.randint(0, len(rec.prompts), (1,)).item())
            chosen_prompt = rec.prompts[choice_idx]
        else:
            chosen_prompt = rec.prompts[0]

        ids, mask = self.tokenizer.encode(chosen_prompt)
        return {
            "image": image_tensor,
            "token_ids": torch.tensor(ids, dtype=torch.long),
            "attn_mask": torch.tensor(mask, dtype=torch.bool),
            "prompt": chosen_prompt,
        }
