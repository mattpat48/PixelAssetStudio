"""Coherent multi-state & composable multi-part UI component generation pipeline."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from pixel_ui.components import (
    ASYMMETRIC_PARTS,
    FILL_MODES,
    normalize_badge_shape,
    normalize_component_name,
)
from pixel_ui.model.flow_sampler import ModelBundle, load_model_bundle, sample_ui64
from pixel_ui.postprocess.pixel_polish import polish_pixel_ui


@dataclass
class ComponentRequest:
    component: str = "button"
    primary_prompt: str = ""
    secondary_prompt: str = ""
    mode: str = "full"               # 'full' or 'empty' (for frame & badge)
    shape: str = "shield"            # 'shield' | 'medallion' | 'octagon' | 'diamond' (for badge)
    variant: Optional[str] = None    # 'checkbox' or 'toggle' override
    export_layers: bool = False      # for frame/badge full mode: also include *_border and *_fill
    include_slider_fill: bool = True # for slider: include optional slider_fill


@dataclass
class ComponentResult:
    component: str
    parts: Dict[str, Image.Image]
    raw_parts: Dict[str, Image.Image] = field(default_factory=dict)
    composite_preview: Optional[Image.Image] = None


def _pil_to_arr(img: Image.Image) -> np.ndarray:
    rgba = img.convert("RGBA")
    return np.frombuffer(rgba.tobytes(), dtype=np.uint8).reshape((rgba.height, rgba.width, 4)).copy()


def extract_interior_cavity_mask(border_img: Image.Image, alpha_threshold: int = 128) -> np.ndarray:
    """Return boolean `[64, 64]` mask of transparent pixels strictly enclosed inside `border_img`."""
    arr = _pil_to_arr(border_img)
    h, w = arr.shape[:2]
    transparent = arr[:, :, 3] < alpha_threshold

    outside = np.zeros((h, w), dtype=bool)
    q: deque[Tuple[int, int]] = deque()

    # Seed BFS from all transparent canvas-boundary pixels
    for x in range(w):
        if transparent[0, x] and not outside[0, x]:
            outside[0, x] = True
            q.append((0, x))
        if transparent[h - 1, x] and not outside[h - 1, x]:
            outside[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if transparent[y, 0] and not outside[y, 0]:
            outside[y, 0] = True
            q.append((y, 0))
        if transparent[y, w - 1] and not outside[y, w - 1]:
            outside[y, w - 1] = True
            q.append((y, w - 1))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and transparent[ny, nx] and not outside[ny, nx]:
                outside[ny, nx] = True
                q.append((ny, nx))

    return transparent & (~outside)


def _erode_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Binary 4-connected erosion by `radius` pixels."""
    out = mask.copy()
    for _ in range(max(0, int(radius))):
        padded = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            padded[1:-1, 1:-1]
            & padded[:-2, 1:-1]
            & padded[2:, 1:-1]
            & padded[1:-1, :-2]
            & padded[1:-1, 2:]
        )
    return out


def _mask_image_to_region(img: Image.Image, region_mask: np.ndarray) -> Image.Image:
    """Zero alpha and RGB of `img` everywhere outside `region_mask`."""
    arr = _pil_to_arr(img)
    arr[~region_mask] = 0
    return Image.fromarray(arr, mode="RGBA")


def _composite_border_over_fill(
    border_img: Image.Image,
    fill_img: Image.Image,
    cavity_mask: np.ndarray,
) -> Tuple[Image.Image, Image.Image]:
    """Mask `fill_img` strictly to `cavity_mask` and composite `border_img` cleanly on top."""
    b_arr = _pil_to_arr(border_img)
    f_arr = _pil_to_arr(fill_img)

    masked_fill = np.zeros_like(f_arr)
    # Fill pixels inside the cavity keep their RGB and full opacity
    if np.any(cavity_mask):
        # If any cavity pixel was predicted transparent by the model, fill it from nearest opaque fill pixel
        cav_opaque = cavity_mask & (f_arr[:, :, 3] >= 128)
        masked_fill[cavity_mask, :3] = f_arr[cavity_mask, :3]
        masked_fill[cavity_mask, 3] = 255
        if np.any(cav_opaque) and not np.all(cav_opaque[cavity_mask]):
            med_rgb = np.median(f_arr[cav_opaque, :3], axis=0).astype(np.uint8)
            missing = cavity_mask & (~cav_opaque)
            masked_fill[missing, :3] = med_rgb

    comp = masked_fill.copy()
    b_opaque = b_arr[:, :, 3] >= 128
    comp[b_opaque] = b_arr[b_opaque]
    comp[b_opaque, 3] = 255
    comp[comp[:, :, 3] < 128] = 0

    return (
        Image.fromarray(comp, mode="RGBA"),
        Image.fromarray(masked_fill, mode="RGBA"),
    )


def _clip_fill_inside_casing(
    fill_img: Image.Image,
    casing_img: Image.Image,
    inset_px: int = 2,
) -> Image.Image:
    """Ensure composable fill (`bar_fill` / `slider_fill`) never protrudes outside its paired casing."""
    c_arr = _pil_to_arr(casing_img)
    casing_opaque = c_arr[:, :, 3] >= 128
    if int(casing_opaque.sum()) < 64:
        return fill_img
    # Allow fill strictly inside eroded casing footprint (never protruding outside outer outline)
    safe_inner = _erode_mask(casing_opaque, radius=inset_px)
    if int(safe_inner.sum()) < 16:
        safe_inner = casing_opaque

    clipped = _mask_image_to_region(fill_img, safe_inner)

    # Guard against 1-3px shadowed-wall border spill on symmetric bar/slider casings
    f_arr = _pil_to_arr(clipped)
    f_opaque = f_arr[:, :, 3] >= 128
    if int(f_opaque.sum()) >= 16:
        c_ys, c_xs = np.where(casing_opaque)
        f_ys, f_xs = np.where(f_opaque)
        cx0, cx1 = int(c_xs.min()), int(c_xs.max())
        cy0, cy1 = int(c_ys.min()), int(c_ys.max())
        fx0, fx1 = int(f_xs.min()), int(f_xs.max())
        fy0, fy1 = int(f_ys.min()), int(f_ys.max())
        c_w = cx1 - cx0 + 1
        c_h = cy1 - cy0 + 1
        f_w = fx1 - fx0 + 1
        f_h = fy1 - fy0 + 1

        sym_mask = safe_inner.copy()
        left_in = fx0 - cx0
        right_in = cx1 - fx1
        if (
            f_w >= c_w // 2
            and left_in >= inset_px
            and right_in >= inset_px
            and 1 <= abs(left_in - right_in) <= 3
        ):
            sym_lr = max(left_in, right_in)
            if (cx1 - sym_lr) - (cx0 + sym_lr) >= 4:
                sym_mask[:, : cx0 + sym_lr] = False
                sym_mask[:, cx1 - sym_lr + 1 :] = False

        top_in = fy0 - cy0
        bot_in = cy1 - fy1
        if (
            f_h >= c_h // 3
            and top_in >= inset_px
            and bot_in >= inset_px
            and 1 <= abs(top_in - bot_in) <= 2
        ):
            sym_tb = max(top_in, bot_in)
            if (cy1 - sym_tb) - (cy0 + sym_tb) >= 2:
                sym_mask[: cy0 + sym_tb, :] = False
                sym_mask[cy1 - sym_tb + 1 :, :] = False

        if int((f_opaque & sym_mask).sum()) >= 16:
            clipped = _mask_image_to_region(clipped, sym_mask)

    return clipped


def build_composite_preview(
    component: str,
    parts: Dict[str, Image.Image],
) -> Optional[Image.Image]:
    """Build an aligned 64x64 RGBA overlay preview for composable multi-part components."""
    if component == "bar" and "bar_frame" in parts and "bar_fill" in parts:
        base = _pil_to_arr(parts["bar_frame"])
        fill = _pil_to_arr(parts["bar_fill"])
        # Clip bar fill cleanly at 70% of its horizontal active span to demonstrate live progress
        f_opaque = fill[:, :, 3] >= 128
        if np.any(f_opaque):
            _, xs = np.where(f_opaque)
            x0, x1 = int(xs.min()), int(xs.max())
            cut_x = x0 + max(1, int(round((x1 - x0 + 1) * 0.70)))
            show = f_opaque & (np.arange(64)[None, :] < cut_x)
            base[show] = fill[show]
        return Image.fromarray(base, mode="RGBA")

    if component == "slider" and "slider_track" in parts and "slider_handle" in parts:
        base = _pil_to_arr(parts["slider_track"])
        if "slider_fill" in parts:
            s_fill = _pil_to_arr(parts["slider_fill"])
            f_opaque = s_fill[:, :, 3] >= 128
            # Show active fill on left half of centered handle
            show = f_opaque & (np.arange(64)[None, :] <= 32)
            base[show] = s_fill[show]
        handle = _pil_to_arr(parts["slider_handle"])
        h_opaque = handle[:, :, 3] >= 128
        base[h_opaque] = handle[h_opaque]
        return Image.fromarray(base, mode="RGBA")

    return None


_BAR_FILL_COLOR_TRIGGER_RE = re.compile(
    r"\b(?:health|hp|life|heart|mana|mp|magic|stamina|energy|sp|endurance|"
    r"xp|exp|experience|level|shield|armou?r|frost|rage|fury|fire|heat|"
    r"poison|toxic|acid|shadow|corruption|arcane)[\s\-_]*(?:bar|meter|gauge)\b",
    re.IGNORECASE,
)


def _neutralize_bar_frame_prompt(primary_prompt: str) -> str:
    """Prevent tokenizer bar-fill color expansions (e.g. 'health bar' -> 'crimson fill') from tainting `bar_frame`."""
    if not primary_prompt:
        return ""
    return _BAR_FILL_COLOR_TRIGGER_RE.sub("bar", primary_prompt).strip()


def _compose_prompt(*clauses: str) -> str:
    cleaned = [c.strip().strip(",") for c in clauses if c and c.strip()]
    return ", ".join(cleaned)


def _derive_seed(base_seed: Optional[int], offset: int) -> Optional[int]:
    if base_seed is None or int(base_seed) < 0:
        return None
    return int(base_seed) + int(offset)


def _polish_if_enabled(img: Image.Image, polish: bool, max_colors: int) -> Image.Image:
    if not polish:
        return img
    return polish_pixel_ui(img, snap_palette=True, max_colors=max_colors)


def generate_ui_component(
    checkpoint_or_bundle: Union[ModelBundle, str, Path],
    request: ComponentRequest,
    num_variants: int = 1,
    steps: int = 25,
    guidance_scale: float = 3.5,
    seed: Optional[int] = None,
    enforce_h_symmetry: bool = False,
    solver: str = "midpoint",
    polish: bool = True,
    max_colors: int = 20,
) -> List[ComponentResult]:
    """Generate `num_variants` coherent, aligned 64x64 RGBA UI component sets."""
    if num_variants < 1:
        raise ValueError(f"num_variants ({num_variants}) must be >= 1")

    comp = normalize_component_name(request.component, variant=request.variant)
    mode = (request.mode or "full").strip().lower()
    if mode not in FILL_MODES:
        raise ValueError(f"Unsupported mode {request.mode!r}; expected 'full' or 'empty'")
    shape = normalize_badge_shape(request.shape)

    if isinstance(checkpoint_or_bundle, (str, Path)):
        bundle = load_model_bundle(checkpoint_or_bundle)
    else:
        bundle = checkpoint_or_bundle

    primary = (request.primary_prompt or "").strip()
    secondary = (request.secondary_prompt or "").strip()

    def _sample_part(
        prompt_text: str,
        part_type: str,
        seed_offset: int,
        ref_imgs: Optional[Sequence[Image.Image]] = None,
        gs_override: Optional[float] = None,
        sym_override: Optional[bool] = None,
    ) -> List[Image.Image]:
        sym = bool(
            (enforce_h_symmetry if sym_override is None else sym_override)
            and part_type not in ASYMMETRIC_PARTS
        )
        return sample_ui64(
            checkpoint_or_bundle=bundle,
            prompt=prompt_text,
            num_images=num_variants,
            steps=steps,
            guidance_scale=guidance_scale if gs_override is None else gs_override,
            seed=_derive_seed(seed, seed_offset),
            enforce_h_symmetry=sym,
            solver=solver,
            polish=False,
            max_colors=max_colors,
            ref_image=ref_imgs,
            part_type=part_type,
        )

    def _sample_hollow_border(
        prompt_text: str,
        part_type: str,
        min_cavity: int,
    ) -> Tuple[List[Image.Image], List[Image.Image], List[np.ndarray]]:
        """Sample hollow frame/badge border and retry individual broken edges on v3 models."""
        raw_list = list(_sample_part(prompt_text, part_type, 0))
        clean_list = [polish_pixel_ui(im, snap_palette=False) for im in raw_list]
        cav_list = [extract_interior_cavity_mask(b) for b in clean_list]

        if bundle.unet.use_ref_cond:
            retry_specs = (
                (307, min(float(guidance_scale), 2.2), enforce_h_symmetry),
                (613, min(float(guidance_scale), 2.0), True),
            )
            for idx in range(len(raw_list)):
                if int(cav_list[idx].sum()) >= min_cavity:
                    continue
                best_raw = raw_list[idx]
                best_clean = clean_list[idx]
                best_cav = cav_list[idx]
                for r_off, r_gs, r_sym in retry_specs:
                    r_seed = _derive_seed(seed, r_off + idx * 17)
                    cand_raw = sample_ui64(
                        checkpoint_or_bundle=bundle,
                        prompt=prompt_text,
                        num_images=1,
                        steps=steps,
                        guidance_scale=r_gs,
                        seed=r_seed,
                        enforce_h_symmetry=bool(r_sym),
                        solver=solver,
                        polish=False,
                        max_colors=max_colors,
                        part_type=part_type,
                    )[0]
                    cand_clean = polish_pixel_ui(cand_raw, snap_palette=False)
                    cand_cav = extract_interior_cavity_mask(cand_clean)
                    if int(cand_cav.sum()) > int(best_cav.sum()):
                        best_raw, best_clean, best_cav = cand_raw, cand_clean, cand_cav
                    if int(best_cav.sum()) >= min_cavity:
                        break
                raw_list[idx] = best_raw
                clean_list[idx] = best_clean
                cav_list[idx] = best_cav

        return raw_list, clean_list, cav_list

    # 0. Legacy / single free-prompt asset
    if comp == "single":
        raw_imgs = _sample_part(primary, "generic", 0)
        return [
            ComponentResult(
                component="single",
                parts={"asset": _polish_if_enabled(im, polish, max_colors)},
                raw_parts={"asset": im},
            )
            for im in raw_imgs
        ]

    # 1. Button: coherent Unpressed + Pressed pair
    if comp == "button":
        raw_up = _sample_part(_compose_prompt(primary, "button unpressed"), "button_unpressed", 0)
        ref_up = [polish_pixel_ui(im, snap_palette=False) for im in raw_up]
        raw_dn = _sample_part(
            _compose_prompt(primary, "button pressed"), "button_pressed", 101, ref_imgs=ref_up
        )
        results: List[ComponentResult] = []
        for up_im, dn_im in zip(raw_up, raw_dn):
            parts = {
                "button_unpressed": _polish_if_enabled(up_im, polish, max_colors),
                "button_pressed": _polish_if_enabled(dn_im, polish, max_colors),
            }
            results.append(
                ComponentResult(
                    component="button",
                    parts=parts,
                    raw_parts={"button_unpressed": up_im, "button_pressed": dn_im},
                )
            )
        return results

    # 2. Frame (Empty / Full with independent dual prompt)
    if comp == "frame":
        raw_empty, border_clean, cavities = _sample_hollow_border(
            _compose_prompt(primary, "frame empty hollow"), "frame_empty", min_cavity=64
        )
        if mode == "empty":
            return [
                ComponentResult(
                    component="frame",
                    parts={"frame_empty": _polish_if_enabled(im, polish, max_colors)},
                    raw_parts={"frame_empty": im},
                )
                for im in raw_empty
            ]

        fill_prompt = _compose_prompt(secondary or primary, "frame fill interior")
        raw_fill = _sample_part(fill_prompt, "frame_fill", 101, ref_imgs=border_clean)

        # Fallback full generation if any border lacks a true hollow interior (e.g. legacy v2 checkpoint)
        need_fallback = any(int(c.sum()) < 64 for c in cavities)
        fallback_full: Optional[List[Image.Image]] = None
        if need_fallback:
            fallback_full = _sample_part(
                _compose_prompt(primary, secondary, "frame full"), "frame_full", 202
            )

        results = []
        for idx, (b_raw, f_raw, b_clean, cav) in enumerate(
            zip(raw_empty, raw_fill, border_clean, cavities)
        ):
            b_out = _polish_if_enabled(b_raw, polish, max_colors)
            f_pol = _polish_if_enabled(f_raw, polish, max_colors)
            if int(cav.sum()) >= 64:
                full_out, fill_masked = _composite_border_over_fill(b_out, f_pol, cav)
                raw_full, raw_fill_masked = _composite_border_over_fill(b_clean, f_raw, cav)
            else:
                assert fallback_full is not None
                raw_full = fallback_full[idx]
                full_out = _polish_if_enabled(raw_full, polish, max_colors)
                fill_masked = f_pol
                raw_fill_masked = f_raw

            out_parts: Dict[str, Image.Image] = {"frame_full": full_out}
            raw_map: Dict[str, Image.Image] = {"frame_full": raw_full}
            if request.export_layers:
                out_parts["frame_border"] = b_out
                out_parts["frame_fill"] = fill_masked
                raw_map["frame_border"] = b_raw
                raw_map["frame_fill"] = raw_fill_masked
            results.append(ComponentResult(component="frame", parts=out_parts, raw_parts=raw_map))
        return results

    # 3. Bar: aligned Bar Frame + Bar Filling
    if comp == "bar":
        frame_primary = _neutralize_bar_frame_prompt(primary)
        raw_frame = _sample_part(
            _compose_prompt(frame_primary, "bar frame empty trough"), "bar_frame", 0
        )
        ref_frame = [polish_pixel_ui(im, snap_palette=False) for im in raw_frame]
        fill_p = _compose_prompt(secondary or primary, "bar filling")
        raw_fill = _sample_part(fill_p, "bar_fill", 101, ref_imgs=ref_frame)

        results = []
        for fr_raw, fl_raw, fr_ref in zip(raw_frame, raw_fill, ref_frame):
            fr_out = _polish_if_enabled(fr_raw, polish, max_colors)
            fl_clipped_raw = _clip_fill_inside_casing(fl_raw, fr_ref, inset_px=2)
            fl_out = _clip_fill_inside_casing(
                _polish_if_enabled(fl_raw, polish, max_colors), fr_out, inset_px=2
            )
            parts = {"bar_frame": fr_out, "bar_fill": fl_out}
            results.append(
                ComponentResult(
                    component="bar",
                    parts=parts,
                    raw_parts={"bar_frame": fr_raw, "bar_fill": fl_clipped_raw},
                    composite_preview=build_composite_preview("bar", parts),
                )
            )
        return results

    # 4. Slider: aligned Track + (optional) Active Fill + Handle
    if comp == "slider":
        raw_track = _sample_part(_compose_prompt(primary, "slider track rail"), "slider_track", 0)
        ref_track = [polish_pixel_ui(im, snap_palette=False) for im in raw_track]
        raw_fill = (
            _sample_part(
                _compose_prompt(secondary or primary, "slider fill active groove"),
                "slider_fill",
                101,
                ref_imgs=ref_track,
            )
            if request.include_slider_fill
            else None
        )
        raw_handle = _sample_part(
            _compose_prompt(primary, secondary, "slider handle knob"),
            "slider_handle",
            202,
            ref_imgs=ref_track,
        )

        results = []
        for idx, (tr_raw, tr_ref, hd_raw) in enumerate(zip(raw_track, ref_track, raw_handle)):
            tr_out = _polish_if_enabled(tr_raw, polish, max_colors)
            hd_out = _polish_if_enabled(hd_raw, polish, max_colors)
            parts: Dict[str, Image.Image] = {"slider_track": tr_out}
            raw_map: Dict[str, Image.Image] = {"slider_track": tr_raw}
            if raw_fill is not None:
                fl_raw = raw_fill[idx]
                fl_out = _clip_fill_inside_casing(
                    _polish_if_enabled(fl_raw, polish, max_colors), tr_out, inset_px=1
                )
                parts["slider_fill"] = fl_out
                raw_map["slider_fill"] = _clip_fill_inside_casing(fl_raw, tr_ref, inset_px=1)
            parts["slider_handle"] = hd_out
            raw_map["slider_handle"] = hd_raw
            results.append(
                ComponentResult(
                    component="slider",
                    parts=parts,
                    raw_parts=raw_map,
                    composite_preview=build_composite_preview("slider", parts),
                )
            )
        return results

    # 5. Inventory / Equipment Slot: Default + Selected
    if comp == "slot":
        raw_def = _sample_part(_compose_prompt(primary, "slot default recessed"), "slot_default", 0)
        ref_def = [polish_pixel_ui(im, snap_palette=False) for im in raw_def]
        sel_accent = f"glowing {secondary} highlight" if secondary else "glowing highlight"
        sel_gs = min(float(guidance_scale), 2.6) if bundle.unet.use_ref_cond else guidance_scale
        raw_sel = _sample_part(
            _compose_prompt(primary, "slot selected glowing", sel_accent),
            "slot_selected",
            101,
            ref_imgs=ref_def,
            gs_override=sel_gs,
        )
        return [
            ComponentResult(
                component="slot",
                parts={
                    "slot_default": _polish_if_enabled(d_im, polish, max_colors),
                    "slot_selected": _polish_if_enabled(s_im, polish, max_colors),
                },
                raw_parts={"slot_default": d_im, "slot_selected": s_im},
            )
            for d_im, s_im in zip(raw_def, raw_sel)
        ]

    # 6a. Checkbox: Off + On
    if comp == "checkbox":
        raw_off = _sample_part(
            _compose_prompt(primary, "checkbox off unchecked"), "checkbox_off", 0
        )
        ref_off = [polish_pixel_ui(im, snap_palette=False) for im in raw_off]
        chk_accent = f"{secondary} checkmark" if secondary else "checkmark"
        chk_gs = min(float(guidance_scale), 2.6) if bundle.unet.use_ref_cond else guidance_scale
        raw_on = _sample_part(
            _compose_prompt(primary, "checkbox on checked checkmark", chk_accent),
            "checkbox_on",
            101,
            ref_imgs=ref_off,
            gs_override=chk_gs,
        )
        return [
            ComponentResult(
                component="checkbox",
                parts={
                    "checkbox_off": _polish_if_enabled(off_im, polish, max_colors),
                    "checkbox_on": _polish_if_enabled(on_im, polish, max_colors),
                },
                raw_parts={"checkbox_off": off_im, "checkbox_on": on_im},
            )
            for off_im, on_im in zip(raw_off, raw_on)
        ]

    # 6b. Toggle Switch: Off (Left) + On (Right)
    if comp == "toggle":
        raw_off = _sample_part(_compose_prompt(primary, "toggle switch off"), "toggle_off", 0)
        ref_off = [polish_pixel_ui(im, snap_palette=False) for im in raw_off]
        raw_on = _sample_part(
            _compose_prompt(primary, secondary, "toggle switch on active"),
            "toggle_on",
            101,
            ref_imgs=ref_off,
        )
        return [
            ComponentResult(
                component="toggle",
                parts={
                    "toggle_off": _polish_if_enabled(off_im, polish, max_colors),
                    "toggle_on": _polish_if_enabled(on_im, polish, max_colors),
                },
                raw_parts={"toggle_off": off_im, "toggle_on": on_im},
            )
            for off_im, on_im in zip(raw_off, raw_on)
        ]

    # 7. Tab: Inactive + Active
    if comp == "tab":
        raw_in = _sample_part(_compose_prompt(primary, "tab inactive"), "tab_inactive", 0)
        ref_in = [polish_pixel_ui(im, snap_palette=False) for im in raw_in]
        raw_act = _sample_part(
            _compose_prompt(primary, "tab active"), "tab_active", 101, ref_imgs=ref_in
        )
        return [
            ComponentResult(
                component="tab",
                parts={
                    "tab_inactive": _polish_if_enabled(in_im, polish, max_colors),
                    "tab_active": _polish_if_enabled(act_im, polish, max_colors),
                },
                raw_parts={"tab_inactive": in_im, "tab_active": act_im},
            )
            for in_im, act_im in zip(raw_in, raw_act)
        ]

    # 8. Badge / Emblem: Empty (Bezel) or Full (Dual-Prompt Composite)
    raw_empty, bezel_clean, cavities = _sample_hollow_border(
        _compose_prompt(shape, primary, "badge empty bezel hollow"), "badge_empty", min_cavity=48
    )
    if mode == "empty":
        return [
            ComponentResult(
                component="badge",
                parts={"badge_empty": _polish_if_enabled(im, polish, max_colors)},
                raw_parts={"badge_empty": im},
            )
            for im in raw_empty
        ]

    fill_prompt = _compose_prompt(shape, secondary or primary, "badge fill interior")
    raw_fill = _sample_part(fill_prompt, "badge_fill", 101, ref_imgs=bezel_clean)

    need_fallback = any(int(c.sum()) < 48 for c in cavities)
    fallback_full = (
        _sample_part(_compose_prompt(shape, primary, secondary, "badge full"), "badge_full", 202)
        if need_fallback
        else None
    )

    results = []
    for idx, (b_raw, f_raw, b_clean, cav) in enumerate(
        zip(raw_empty, raw_fill, bezel_clean, cavities)
    ):
        b_out = _polish_if_enabled(b_raw, polish, max_colors)
        f_pol = _polish_if_enabled(f_raw, polish, max_colors)
        if int(cav.sum()) >= 48:
            full_out, fill_masked = _composite_border_over_fill(b_out, f_pol, cav)
            raw_full, raw_fill_masked = _composite_border_over_fill(b_clean, f_raw, cav)
        else:
            assert fallback_full is not None
            raw_full = fallback_full[idx]
            full_out = _polish_if_enabled(raw_full, polish, max_colors)
            fill_masked = f_pol
            raw_fill_masked = f_raw

        out_parts = {"badge_full": full_out}
        raw_map = {"badge_full": raw_full}
        if request.export_layers:
            out_parts["badge_border"] = b_out
            out_parts["badge_fill"] = fill_masked
            raw_map["badge_border"] = b_raw
            raw_map["badge_fill"] = raw_fill_masked
        results.append(ComponentResult(component="badge", parts=out_parts, raw_parts=raw_map))
    return results


def save_component_results(
    results: Sequence[ComponentResult],
    out_path: Union[str, Path],
) -> List[Path]:
    """Save one or more `ComponentResult` sets as clean 64x64 RGBA PNG files.

    - If `out_path` has no `.png` suffix (directory target), writes canonical filenames
      directly inside `out_path` (e.g. `button_unpressed.png`, `button_pressed.png`, or
      `variant_0/button_unpressed.png` when `len(results) > 1`).
    - If `out_path` ends with `.png` (file/prefix target), writes `<stem>_<part>.png`
      (or exact `out_path` when single-part single-variant).
    """
    target = Path(out_path)
    saved: List[Path] = []
    is_dir_mode = target.suffix.lower() != ".png"

    for v_idx, res in enumerate(results):
        if is_dir_mode:
            dest_dir = target if len(results) == 1 else (target / f"variant_{v_idx}")
            dest_dir.mkdir(parents=True, exist_ok=True)
            for part_name, img in res.parts.items():
                p = dest_dir / f"{part_name}.png"
                img.save(p, format="PNG")
                saved.append(p)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            v_suffix = f"_{v_idx}" if len(results) > 1 else ""
            ext = target.suffix or ".png"
            if len(res.parts) == 1:
                only_img = next(iter(res.parts.values()))
                p = target.with_name(f"{target.stem}{v_suffix}{ext}")
                only_img.save(p, format="PNG")
                saved.append(p)
            else:
                comp_prefix = f"{res.component}_"
                for part_name, img in res.parts.items():
                    short_part = (
                        part_name[len(comp_prefix) :]
                        if part_name.startswith(comp_prefix)
                        and target.stem.lower().endswith(res.component)
                        else part_name
                    )
                    p = target.with_name(f"{target.stem}_{short_part}{v_suffix}{ext}")
                    img.save(p, format="PNG")
                    saved.append(p)
    return saved
