"""Rectified-Flow ODE sampler (Midpoint / Euler) with Classifier-Free Guidance."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import torch
from PIL import Image

from pixel_ui.components import resolve_part_id
from pixel_ui.model.text_encoder import TinyPromptEncoder
from pixel_ui.model.tokenizer import DEFAULT_SYNONYMS, PromptTokenizer
from pixel_ui.model.unet64 import ConditionalUNet64
from pixel_ui.postprocess.pixel_polish import polish_pixel_ui

NEAREST_RESAMPLE = getattr(Image, "Resampling", Image).NEAREST


@dataclass
class ModelBundle:
    """Self-contained bundle of tokenizer, prompt encoder, and 64x64 Flow UNet."""

    tokenizer: PromptTokenizer
    text_encoder: TinyPromptEncoder
    unet: ConditionalUNet64
    device: torch.device
    config: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


def resolve_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def normalize_text_encoder_config(raw_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize saved `text_encoder_config` dict, preserving backward compatibility with v1 checkpoints."""
    cfg = dict(raw_cfg)
    cfg.pop("use_phrase_conv", None)
    cfg.setdefault("use_rel_pos", False)
    cfg.setdefault("use_geglu", False)
    cfg.setdefault("use_lexical_skip", False)
    cfg.setdefault("num_pool_queries", 0)
    return cfg


def normalize_unet_config(raw_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize saved `unet_config` dict, preserving backward compatibility with v1/v2 checkpoints."""
    cfg = dict(raw_cfg)
    cfg.setdefault("blocks_per_stage", 1)
    cfg.setdefault("coord_channels", 4)
    cfg.setdefault("multiscale_context", False)
    cfg.setdefault("use_dec1_cross_attn", False)
    cfg.setdefault("use_spatial_ffn", False)
    cfg.setdefault("use_global_context", False)
    cfg.setdefault("res_down_up", False)
    cfg.setdefault("use_ref_cond", False)
    cfg.setdefault("num_part_types", 0)
    return cfg


def pil_to_ref_tensor(
    images: Union[Image.Image, Sequence[Image.Image]],
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Convert one or `batch_size` PIL RGBA images into a normalized `[-1, 1]` `[B, 4, 64, 64]` tensor."""
    if isinstance(images, Image.Image):
        img_list: List[Image.Image] = [images]
    else:
        img_list = list(images)
        if not img_list:
            raise ValueError("ref_image sequence must not be empty")
        if len(img_list) not in (1, batch_size):
            raise ValueError(
                f"Expected 1 or {batch_size} reference images, got {len(img_list)}"
            )

    arrays: List[np.ndarray] = []
    for im in img_list:
        rgba = im.convert("RGBA")
        if rgba.size != (64, 64):
            rgba = rgba.resize((64, 64), resample=NEAREST_RESAMPLE)
        arr = (
            np.frombuffer(rgba.tobytes(), dtype=np.uint8)
            .reshape((64, 64, 4))
            .copy()
        )
        arr[arr[:, :, 3] == 0, :3] = 0
        arrays.append(np.transpose(arr, (2, 0, 1)))

    stacked = np.stack(arrays, axis=0)
    tensor = torch.from_numpy(stacked).to(device=device, dtype=torch.float32).div_(127.5).sub_(1.0)
    if tensor.shape[0] == 1 and batch_size > 1:
        tensor = tensor.expand(batch_size, -1, -1, -1).contiguous()
    return tensor


def load_model_bundle(
    checkpoint_path: Union[str, Path],
    device: Optional[Union[str, torch.device]] = None,
    use_ema: bool = True,
) -> ModelBundle:
    """Load a self-contained `.pt` checkpoint into an inference-ready `ModelBundle`."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_file}")

    dev = resolve_device(device)
    try:
        payload = torch.load(ckpt_file, map_location=dev, weights_only=True)
    except Exception:
        payload = torch.load(ckpt_file, map_location=dev, weights_only=False)

    tok_dict = dict(payload["tokenizer"])
    merged_synonyms = dict(DEFAULT_SYNONYMS)
    merged_synonyms.update(tok_dict.get("synonyms", {}))
    tok_dict["synonyms"] = merged_synonyms
    tokenizer = PromptTokenizer.from_dict(tok_dict)

    te_cfg = normalize_text_encoder_config(payload["text_encoder_config"])
    text_encoder = TinyPromptEncoder(**te_cfg).to(dev)
    unet_cfg = normalize_unet_config(payload["unet_config"])
    unet = ConditionalUNet64(**unet_cfg).to(dev)

    if use_ema and "ema_text_encoder_state_dict" in payload and "ema_unet_state_dict" in payload:
        text_encoder.load_state_dict(payload["ema_text_encoder_state_dict"])
        unet.load_state_dict(payload["ema_unet_state_dict"])
    else:
        text_encoder.load_state_dict(payload["text_encoder_state_dict"])
        unet.load_state_dict(payload["unet_state_dict"])

    text_encoder.eval()
    unet.eval()

    return ModelBundle(
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        unet=unet,
        device=dev,
        config={
            "text_encoder_config": payload["text_encoder_config"],
            "unet_config": payload["unet_config"],
        },
        metadata=dict(payload.get("metadata", {})),
    )


@torch.no_grad()
def sample_ui64(
    checkpoint_or_bundle: Union[ModelBundle, str, Path],
    prompt: str,
    num_images: int = 1,
    steps: int = 25,
    guidance_scale: float = 3.5,
    seed: Optional[int] = None,
    enforce_h_symmetry: bool = False,
    solver: str = "midpoint",
    polish: bool = False,
    max_colors: int = 20,
    ref_image: Optional[Union[Image.Image, Sequence[Image.Image]]] = None,
    part_type: Optional[Union[str, int]] = None,
) -> List[Image.Image]:
    """Generate `num_images` strictly 64x64 RGBA PIL Images from `prompt` (with optional ref & part conditioning)."""
    if num_images < 1:
        raise ValueError(f"num_images ({num_images}) must be >= 1")
    if steps < 1:
        raise ValueError(f"steps ({steps}) must be >= 1")
    solver_key = solver.lower().strip()
    if solver_key not in ("midpoint", "euler"):
        raise ValueError(f"Unsupported solver {solver!r}; expected 'midpoint' or 'euler'")

    if isinstance(checkpoint_or_bundle, (str, Path)):
        bundle = load_model_bundle(checkpoint_or_bundle)
    else:
        bundle = checkpoint_or_bundle

    device = bundle.device
    bundle.text_encoder.eval()
    bundle.unet.eval()

    # Precompute conditional and unconditional prompt embeddings once before ODE integration
    clean_prompt = (prompt or "").strip()
    cond_ids, cond_mask = bundle.tokenizer.encode_batch([clean_prompt] * num_images, device=device)
    cond_seq, cond_pool = bundle.text_encoder(cond_ids, cond_mask)

    use_cfg = bool(clean_prompt) and abs(float(guidance_scale) - 1.0) > 1e-5
    if use_cfg:
        null_ids, null_mask = bundle.tokenizer.null_conditioning_batch(num_images, device=device)
        uncond_seq, uncond_pool = bundle.text_encoder(null_ids, null_mask)
        cat_seq = torch.cat([cond_seq, uncond_seq], dim=0)
        cat_pool = torch.cat([cond_pool, uncond_pool], dim=0)
        cat_mask = torch.cat([cond_mask, null_mask], dim=0)
    else:
        cat_seq = cond_seq
        cat_pool = cond_pool
        cat_mask = cond_mask

    # Optional reference image & component part conditioning (v3)
    if ref_image is not None and bundle.unet.use_ref_cond:
        ref_x = pil_to_ref_tensor(ref_image, batch_size=num_images, device=device)
        ref_mask = torch.ones((num_images,), dtype=torch.float32, device=device)
        cat_ref_x: Optional[torch.Tensor] = torch.cat([ref_x, ref_x], dim=0) if use_cfg else ref_x
        cat_ref_mask: Optional[torch.Tensor] = torch.cat([ref_mask, ref_mask], dim=0) if use_cfg else ref_mask
    else:
        ref_x = None
        ref_mask = None
        cat_ref_x = None
        cat_ref_mask = None

    part_id_val = resolve_part_id(part_type) if part_type is not None else 0
    if bundle.unet.num_part_types > 0:
        p_vec = torch.full((num_images,), part_id_val, dtype=torch.long, device=device)
        cat_part_id: Optional[torch.Tensor] = torch.cat([p_vec, p_vec], dim=0) if use_cfg else p_vec
    else:
        p_vec = None
        cat_part_id = None

    # Initialize Gaussian noise at flow time t = 1.0
    if seed is not None and int(seed) >= 0:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        x = torch.randn((num_images, 4, 64, 64), generator=gen, device=device, dtype=torch.float32)
    else:
        x = torch.randn((num_images, 4, 64, 64), device=device, dtype=torch.float32)

    if enforce_h_symmetry:
        # Preserve exact unit variance on all 64 even-width columns
        x = (x + torch.flip(x, dims=[-1])) / math.sqrt(2.0)

    def predict_velocity(x_state: torch.Tensor, t_scalar: float) -> torch.Tensor:
        if use_cfg:
            x_in = torch.cat([x_state, x_state], dim=0)
            t_vec = torch.full((2 * num_images,), t_scalar, device=device, dtype=torch.float32)
            v_cond, v_uncond = bundle.unet(
                x_in,
                t_vec,
                cat_seq,
                cat_pool,
                cat_mask,
                ref_x=cat_ref_x,
                ref_mask=cat_ref_mask,
                part_id=cat_part_id,
            ).chunk(2, dim=0)
            return v_uncond + float(guidance_scale) * (v_cond - v_uncond)
        t_vec = torch.full((num_images,), t_scalar, device=device, dtype=torch.float32)
        return bundle.unet(
            x_state,
            t_vec,
            cond_seq,
            cond_pool,
            cond_mask,
            ref_x=ref_x,
            ref_mask=ref_mask,
            part_id=p_vec,
        )

    # Low-t refined schedule: slightly denser steps near t -> 0 where crisp pixel edges crystallize
    t_schedule = [(1.0 - float(i) / float(steps)) ** 1.25 for i in range(steps)] + [0.0]
    for step_idx in range(steps):
        t_curr = max(1e-4, t_schedule[step_idx])
        t_next = t_schedule[step_idx + 1]
        dt = t_curr - t_next
        if solver_key == "euler":
            v1 = predict_velocity(x, t_curr)
            x = x - dt * v1
        else:
            v1 = predict_velocity(x, t_curr)
            t_mid = max(1e-4, 0.5 * (t_curr + t_next))
            x_mid = x - 0.5 * dt * v1
            if enforce_h_symmetry:
                x_mid = 0.5 * (x_mid + torch.flip(x_mid, dims=[-1]))
            v2 = predict_velocity(x_mid, t_mid)
            x = x - dt * v2

        if enforce_h_symmetry:
            x = 0.5 * (x + torch.flip(x, dims=[-1]))

    rgba_u8 = (
        torch.clamp((x + 1.0) * 127.5, 0.0, 255.0)
        .round()
        .to(torch.uint8)
        .permute(0, 2, 3, 1)
        .cpu()
        .numpy()
    )

    images: List[Image.Image] = []
    for idx in range(num_images):
        img = Image.fromarray(rgba_u8[idx], mode="RGBA")
        if polish:
            img = polish_pixel_ui(img, snap_palette=True, max_colors=max_colors)
        assert img.size == (64, 64) and img.mode == "RGBA"
        images.append(img)

    return images
