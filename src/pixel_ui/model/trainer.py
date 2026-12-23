"""Rectified-Flow training loop with EMA, edge-weighted velocity loss, and self-contained checkpoints."""

from __future__ import annotations

import copy
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from pixel_ui.data.dataset import PixelUIDataset
from pixel_ui.model.flow_sampler import (
    normalize_text_encoder_config,
    normalize_unet_config,
    resolve_device,
)
from pixel_ui.model.text_encoder import TinyPromptEncoder
from pixel_ui.model.tokenizer import DEFAULT_SYNONYMS, PromptTokenizer
from pixel_ui.model.unet64 import ConditionalUNet64


class EMAModel:
    """Exponential Moving Average shadow weights with step-aware warmup."""

    def __init__(
        self,
        module: nn.Module,
        decay: float = 0.995,
        initial_updates: int = 0,
    ) -> None:
        self.decay = float(decay)
        self.shadow = copy.deepcopy(module).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)
        self.num_updates = max(0, int(initial_updates))

    @torch.no_grad()
    def update(self, module: nn.Module) -> None:
        effective_decay = min(
            self.decay,
            (1.0 + self.num_updates) / (10.0 + self.num_updates),
        )
        self.num_updates += 1
        one_minus = 1.0 - effective_decay

        for s_param, m_param in zip(self.shadow.parameters(), module.parameters()):
            s_param.mul_(effective_decay).add_(m_param.detach(), alpha=one_minus)
        for s_buf, m_buf in zip(self.shadow.buffers(), module.buffers()):
            s_buf.copy_(m_buf)

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.shadow.state_dict().items()}


@dataclass
class TrainConfig:
    data_dir: Union[str, Path]
    out_path: Union[str, Path] = Path("checkpoints/ui64_flow.pt")
    custom_dir: Optional[Union[str, Path]] = None
    resume_from: Optional[Union[str, Path]] = None
    upgrade_from: Optional[Union[str, Path]] = None
    epochs: int = 28
    batch_size: int = 24
    lr: float = 3.5e-4
    min_lr: float = 1.5e-5
    weight_decay: float = 1e-4
    cfg_drop_prob: float = 0.12
    ref_drop_prob: float = 0.10
    ema_decay: float = 0.996
    grad_clip: float = 1.0
    base_channels: int = 64
    blocks_per_stage: int = 2
    d_model: int = 256
    emb_dim: Optional[int] = None
    n_heads: int = 8
    n_text_layers: int = 4
    vocab_size: int = 1536
    max_len: int = 36
    seed: int = 42
    device: Optional[str] = None
    log_every_epochs: int = 1
    custom_target_share: float = 0.18
    max_custom_multiplier: float = 50.0
    grad_loss_weight: float = 0.25


@dataclass
class TrainResult:
    checkpoint_path: Path
    epoch_losses: List[float] = field(default_factory=list)
    total_steps: int = 0
    elapsed_sec: float = 0.0
    device: str = "cpu"
    num_samples: int = 0
    aborted: bool = False


def compute_flow_loss(
    unet: ConditionalUNet64,
    x_0: torch.Tensor,
    token_seq: torch.Tensor,
    pooled_cond: torch.Tensor,
    attn_mask: torch.Tensor,
    t: Optional[torch.Tensor] = None,
    noise: Optional[torch.Tensor] = None,
    grad_loss_weight: float = 0.25,
    ref_x: Optional[torch.Tensor] = None,
    ref_mask: Optional[torch.Tensor] = None,
    part_id: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute foreground/edge-weighted Rectified-Flow velocity MSE + crispness gradient loss."""
    bsz = x_0.shape[0]
    device = x_0.device

    if t is None:
        # 90% logit-normal + 10% uniform so both mid-trajectory and [0, 1] endpoints stay sharp
        logit_t = torch.sigmoid(torch.randn(bsz, device=device) * 1.1)
        unif_t = torch.rand(bsz, device=device)
        use_unif = torch.rand(bsz, device=device) < 0.10
        t = torch.where(use_unif, unif_t, logit_t).clamp(1e-4, 1.0 - 1e-4)

    z = torch.randn_like(x_0) if noise is None else noise
    t_4d = t.view(bsz, 1, 1, 1)
    x_t = (1.0 - t_4d) * x_0 + t_4d * z
    v_target = z - x_0

    v_pred = unet(
        x_t,
        t,
        token_seq,
        pooled_cond,
        attn_mask,
        ref_x=ref_x,
        ref_mask=ref_mask,
        part_id=part_id,
    )

    with torch.no_grad():
        fg = (x_0[:, 3:4] > 0.0).to(dtype=x_0.dtype)
        dx_abs = (x_0[:, :, :, 1:] - x_0[:, :, :, :-1]).abs().mean(dim=1, keepdim=True)
        dy_abs = (x_0[:, :, 1:, :] - x_0[:, :, :-1, :]).abs().mean(dim=1, keepdim=True)
        grad_mag = F.pad(dx_abs, (0, 1, 0, 0)) + F.pad(dy_abs, (0, 0, 0, 1))
        edge = (grad_mag > 0.15).to(dtype=x_0.dtype)
        weights = 1.0 + 0.75 * fg + 1.5 * edge
        weights = weights / weights.mean().clamp(min=1e-6)

    vel_loss = ((v_pred - v_target).pow(2) * weights).mean()

    if grad_loss_weight > 0.0:
        # Implied clean image x0_pred = x_t - t * v_pred; match multi-scale (1px + 2px) crisp transitions
        x0_pred = x_t - t_4d * v_pred
        sharp_w = (1.0 - t_4d).pow(2)
        dx1 = ((x0_pred[:, :, :, 1:] - x0_pred[:, :, :, :-1]) - (x_0[:, :, :, 1:] - x_0[:, :, :, :-1])).abs()
        dy1 = ((x0_pred[:, :, 1:, :] - x0_pred[:, :, :-1, :]) - (x_0[:, :, 1:, :] - x_0[:, :, :-1, :])).abs()
        grad_1px = 0.5 * ((dx1 * sharp_w).mean() + (dy1 * sharp_w).mean())

        dx2 = ((x0_pred[:, :, :, 2:] - x0_pred[:, :, :, :-2]) - (x_0[:, :, :, 2:] - x_0[:, :, :, :-2])).abs()
        dy2 = ((x0_pred[:, :, 2:, :] - x0_pred[:, :, :-2, :]) - (x_0[:, :, 2:, :] - x_0[:, :, :-2, :])).abs()
        grad_2px = 0.5 * ((dx2 * sharp_w).mean() + (dy2 * sharp_w).mean())

        grad_loss = 0.75 * grad_1px + 0.25 * grad_2px
        return vel_loss + float(grad_loss_weight) * grad_loss

    return vel_loss


def transfer_v2_to_v3_weights(
    src_payload: Dict[str, Any],
    text_encoder: TinyPromptEncoder,
    unet: ConditionalUNet64,
) -> Tuple[int, int]:
    """Warm-start a v3 `(text_encoder, unet)` from a trained v2 checkpoint payload.

    Preserves all matching layers verbatim and expands `in_conv.weight` with zero-initialized
    `ref_x` + `ref_mask` channels so step-0 anchor predictions match the v2 checkpoint cleanly.
    """
    src_te = src_payload.get("ema_text_encoder_state_dict", src_payload["text_encoder_state_dict"])
    src_un = src_payload.get("ema_unet_state_dict", src_payload["unet_state_dict"])

    te_copied = 0
    dst_te = text_encoder.state_dict()
    for k, src_w in src_te.items():
        if k in dst_te and dst_te[k].shape == src_w.shape:
            dst_te[k] = src_w.to(device=dst_te[k].device, dtype=dst_te[k].dtype)
            te_copied += 1
    text_encoder.load_state_dict(dst_te, strict=False)

    un_copied = 0
    dst_un = unet.state_dict()
    for k, src_w in src_un.items():
        if k not in dst_un:
            continue
        dst_w = dst_un[k]
        if dst_w.shape == src_w.shape:
            dst_un[k] = src_w.to(device=dst_w.device, dtype=dst_w.dtype)
            un_copied += 1
        elif k == "in_conv.weight" and unet.use_ref_cond:
            # v2 layout: [x(4), coords(C_coord)] -> v3 layout: [x(4), ref_x(4), ref_mask(1), coords(C_coord)]
            in_ch = unet.in_channels
            coord_ch = unet.coord_channels
            if (
                src_w.ndim == 4
                and dst_w.ndim == 4
                and src_w.shape[0] == dst_w.shape[0]
                and src_w.shape[1] == (in_ch + coord_ch)
                and dst_w.shape[1] == (2 * in_ch + 1 + coord_ch)
                and src_w.shape[2:] == dst_w.shape[2:]
            ):
                expanded = torch.zeros_like(dst_w)
                src_cast = src_w.to(device=dst_w.device, dtype=dst_w.dtype)
                expanded[:, :in_ch] = src_cast[:, :in_ch]
                expanded[:, 2 * in_ch + 1 :] = src_cast[:, in_ch:]
                dst_un[k] = expanded
                un_copied += 1

    # Initialize new part embeddings near zero for smooth warm-start adaptation
    if "part_emb.weight" in dst_un and "part_emb.weight" not in src_un:
        nn.init.normal_(dst_un["part_emb.weight"], mean=0.0, std=1e-3)
    if "part_cond_token.weight" in dst_un and "part_cond_token.weight" not in src_un:
        nn.init.normal_(dst_un["part_cond_token.weight"], mean=0.0, std=1e-3)

    unet.load_state_dict(dst_un, strict=False)
    return te_copied, un_copied


def _save_checkpoint_atomic(
    out_path: Path,
    tokenizer: PromptTokenizer,
    text_encoder: TinyPromptEncoder,
    unet: ConditionalUNet64,
    ema_text: EMAModel,
    ema_unet: EMAModel,
    metadata: Dict[str, Any],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    ckpt_format = (
        "pixel_ui_flow64_v3"
        if (unet.use_ref_cond or unet.num_part_types > 0)
        else "pixel_ui_flow64_v2"
    )
    payload = {
        "format": ckpt_format,
        "tokenizer": tokenizer.to_dict(),
        "text_encoder_config": text_encoder.get_config(),
        "unet_config": unet.get_config(),
        "text_encoder_state_dict": {k: v.detach().cpu() for k, v in text_encoder.state_dict().items()},
        "unet_state_dict": {k: v.detach().cpu() for k, v in unet.state_dict().items()},
        "ema_text_encoder_state_dict": ema_text.state_dict(),
        "ema_unet_state_dict": ema_unet.state_dict(),
        "metadata": dict(metadata),
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, out_path)


def train_flow_model(
    config: TrainConfig,
    progress_cb: Optional[Callable[[int, int, float], None]] = None,
    stop_event: Optional[threading.Event] = None,
    verbose: bool = True,
) -> TrainResult:
    """Train the native 64x64 Conditional Rectified-Flow UI model and save self-contained `.pt`."""
    if config.epochs < 1:
        raise ValueError(f"epochs ({config.epochs}) must be >= 1")
    if config.batch_size < 1:
        raise ValueError(f"batch_size ({config.batch_size}) must be >= 1")

    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    device = resolve_device(config.device)
    if device.type == "cuda":
        # Avoid multi-GB cuDNN workspace spikes on 4 GB VRAM GPUs
        torch.backends.cudnn.benchmark = False

    # Initialize, resume, or warm-start upgrade (v2 -> v3) tokenizer & models
    if config.resume_from is not None and config.upgrade_from is not None:
        raise ValueError("Specify either resume_from or upgrade_from, not both")

    resume_payload: Optional[Dict[str, Any]] = None
    upgrade_payload: Optional[Dict[str, Any]] = None
    if config.resume_from is not None:
        resume_path = Path(config.resume_from)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint file not found: {resume_path}")
        try:
            resume_payload = torch.load(resume_path, map_location="cpu", weights_only=True)
        except Exception:
            resume_payload = torch.load(resume_path, map_location="cpu", weights_only=False)
    elif config.upgrade_from is not None:
        upgrade_path = Path(config.upgrade_from)
        if not upgrade_path.is_file():
            raise FileNotFoundError(f"Upgrade source checkpoint file not found: {upgrade_path}")
        try:
            upgrade_payload = torch.load(upgrade_path, map_location="cpu", weights_only=True)
        except Exception:
            upgrade_payload = torch.load(upgrade_path, map_location="cpu", weights_only=False)

    prior_steps = 0
    if resume_payload is not None:
        tok_dict = dict(resume_payload["tokenizer"])
        merged_synonyms = dict(DEFAULT_SYNONYMS)
        merged_synonyms.update(tok_dict.get("synonyms", {}))
        tok_dict["synonyms"] = merged_synonyms
        tokenizer = PromptTokenizer.from_dict(tok_dict)
        te_cfg = normalize_text_encoder_config(resume_payload["text_encoder_config"])
        text_encoder = TinyPromptEncoder(**te_cfg).to(device)
        unet_cfg = normalize_unet_config(resume_payload["unet_config"])
        unet = ConditionalUNet64(**unet_cfg).to(device)
        text_encoder.load_state_dict(
            resume_payload.get("ema_text_encoder_state_dict", resume_payload["text_encoder_state_dict"])
        )
        unet.load_state_dict(
            resume_payload.get("ema_unet_state_dict", resume_payload["unet_state_dict"])
        )
        prior_steps = max(200, int(resume_payload.get("metadata", {}).get("total_steps", 200)))
    elif upgrade_payload is not None:
        te_cfg = normalize_text_encoder_config(upgrade_payload["text_encoder_config"])
        un_cfg = normalize_unet_config(upgrade_payload["unet_config"])
        # Use fresh v3 tokenizer (matching vocab_size/max_len) with all new component curated tokens
        tokenizer = PromptTokenizer(
            vocab_size=int(te_cfg["vocab_size"]),
            max_len=int(te_cfg["max_len"]),
        )
        text_encoder = TinyPromptEncoder(**te_cfg).to(device)
        un_cfg["use_ref_cond"] = True
        un_cfg["num_part_types"] = None  # defaults to full len(PART_TYPES)
        unet = ConditionalUNet64(**un_cfg).to(device)
        te_n, un_n = transfer_v2_to_v3_weights(upgrade_payload, text_encoder, unet)
        if verbose:
            print(
                f"[train] Upgraded v2->v3 from {config.upgrade_from} "
                f"(transferred {te_n} text_encoder + {un_n} unet tensors)"
            )
    else:
        resolved_emb_dim = (
            int(config.emb_dim)
            if config.emb_dim is not None
            else max(64, (int(config.d_model) * 5) // 4)
        )
        tokenizer = PromptTokenizer(vocab_size=config.vocab_size, max_len=config.max_len)
        text_encoder = TinyPromptEncoder(
            vocab_size=config.vocab_size,
            max_len=config.max_len,
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_layers=config.n_text_layers,
        ).to(device)
        unet = ConditionalUNet64(
            in_channels=4,
            out_channels=4,
            base_channels=config.base_channels,
            cond_dim=config.d_model,
            emb_dim=resolved_emb_dim,
            n_heads=config.n_heads,
            blocks_per_stage=config.blocks_per_stage,
        ).to(device)

    dataset = PixelUIDataset(
        data_dir=config.data_dir,
        tokenizer=tokenizer,
        custom_dir=config.custom_dir,
        augment_prompts=True,
    )

    # Balance small custom PNG sets when mixed with large bootstrap synthetic datasets
    num_custom = sum(1 for rec in dataset.records if rec.is_custom)
    num_synth = len(dataset.records) - num_custom
    sampler: Optional[WeightedRandomSampler] = None
    target_share = float(config.custom_target_share)
    if (
        num_custom > 0
        and num_synth > 0
        and 0.0 < target_share < 1.0
        and (float(num_custom) / float(len(dataset.records))) < target_share
    ):
        raw_mult = (target_share / (1.0 - target_share)) * (float(num_synth) / float(num_custom))
        custom_mult = max(1.0, min(float(config.max_custom_multiplier), raw_mult))
        if custom_mult > 1.05:
            sample_weights = [
                custom_mult if rec.is_custom else 1.0 for rec in dataset.records
            ]
            sampler_gen = torch.Generator()
            sampler_gen.manual_seed(config.seed)
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(dataset),
                replacement=True,
                generator=sampler_gen,
            )

    loader = DataLoader(
        dataset,
        batch_size=min(config.batch_size, len(dataset)),
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    params = list(text_encoder.parameters()) + list(unet.parameters())
    # Exclude sparse token embeddings, positional/query tables, norms, and biases from decoupled weight decay
    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    for mod_prefix, module in (("te", text_encoder), ("unet", unet)):
        for p_name, p in module.named_parameters():
            if not p.requires_grad:
                continue
            if (
                p.ndim < 2
                or "token_emb" in p_name
                or "part_emb" in p_name
                or "part_cond_token" in p_name
                or "pos_emb" in p_name
                or "rel_bias" in p_name
                or "pool_queries" in p_name
                or "norm" in p_name
                or "gate" in p_name
            ):
                no_decay_params.append(p)
            else:
                decay_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=config.lr,
        betas=(0.9, 0.99),
    )

    total_steps = max(1, config.epochs * len(loader))
    warmup_steps = min(60, total_steps // 6)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        min_ratio = config.min_lr / max(1e-12, config.lr)
        return min_ratio + (1.0 - min_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    ema_text = EMAModel(text_encoder, decay=config.ema_decay, initial_updates=prior_steps)
    ema_unet = EMAModel(unet, decay=config.ema_decay, initial_updates=prior_steps)

    out_path = Path(config.out_path)
    epoch_losses: List[float] = []
    global_step = 0
    t_start = time.time()

    total_params = sum(p.numel() for p in params)
    if verbose:
        print(
            f"[train] Device={device} | Samples={len(dataset)} | Params={total_params / 1e6:.2f}M | "
            f"Epochs={config.epochs} | Batch={loader.batch_size}"
        )

    text_encoder.train()
    unet.train()

    for epoch in range(1, config.epochs + 1):
        if stop_event is not None and stop_event.is_set():
            break

        running_loss = 0.0
        num_batches = 0

        for batch in loader:
            if stop_event is not None and stop_event.is_set():
                break

            x_0 = batch["image"].to(device, non_blocking=True)
            token_ids = batch["token_ids"].to(device, non_blocking=True)
            attn_mask = batch["attn_mask"].to(device, non_blocking=True)
            ref_x = batch["ref_image"].to(device, non_blocking=True) if "ref_image" in batch else None
            has_ref = batch["has_ref"].to(device, non_blocking=True) if "has_ref" in batch else None
            part_id = batch["part_id"].to(device, non_blocking=True) if "part_id" in batch else None

            if ref_x is not None and has_ref is not None and config.ref_drop_prob > 0.0:
                keep_ref = has_ref & (
                    torch.rand(has_ref.shape[0], device=device) >= float(config.ref_drop_prob)
                )
                ref_mask: Optional[torch.Tensor] = keep_ref.to(dtype=x_0.dtype)
            elif has_ref is not None:
                ref_mask = has_ref.to(dtype=x_0.dtype)
            else:
                ref_mask = None

            token_ids, attn_mask = TinyPromptEncoder.apply_cfg_dropout(
                token_ids, attn_mask, drop_prob=config.cfg_drop_prob
            )

            optimizer.zero_grad(set_to_none=True)
            token_seq, pooled_cond = text_encoder(token_ids, attn_mask)
            loss = compute_flow_loss(
                unet,
                x_0,
                token_seq,
                pooled_cond,
                attn_mask,
                grad_loss_weight=config.grad_loss_weight,
                ref_x=ref_x,
                ref_mask=ref_mask,
                part_id=part_id,
            )

            loss.backward()
            if config.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(params, max_norm=config.grad_clip)
            optimizer.step()
            scheduler.step()

            ema_text.update(text_encoder)
            ema_unet.update(unet)

            running_loss += float(loss.detach().item())
            num_batches += 1
            global_step += 1

        if num_batches == 0:
            break

        avg_loss = running_loss / float(num_batches)
        epoch_losses.append(avg_loss)

        if progress_cb is not None:
            progress_cb(epoch, config.epochs, avg_loss)

        if verbose and (
            epoch == 1
            or epoch == config.epochs
            or (config.log_every_epochs > 0 and epoch % config.log_every_epochs == 0)
        ):
            elapsed = time.time() - t_start
            curr_lr = scheduler.get_last_lr()[0]
            print(
                f"[train] Epoch {epoch:02d}/{config.epochs:02d} | "
                f"loss={avg_loss:.4f} | lr={curr_lr:.2e} | elapsed={elapsed:.1f}s"
            )

    elapsed_total = time.time() - t_start
    aborted = bool((stop_event is not None and stop_event.is_set()) or global_step == 0)
    if aborted:
        if verbose:
            print(
                f"[train] Aborted after {global_step} step(s) ({elapsed_total:.1f}s); "
                f"existing checkpoint {out_path} left untouched."
            )
        return TrainResult(
            checkpoint_path=out_path,
            epoch_losses=epoch_losses,
            total_steps=global_step,
            elapsed_sec=elapsed_total,
            device=str(device),
            num_samples=len(dataset),
            aborted=True,
        )

    metadata = {
        "epochs_completed": len(epoch_losses),
        "total_steps": prior_steps + global_step if resume_payload is not None else global_step,
        "final_loss": epoch_losses[-1] if epoch_losses else None,
        "num_samples": len(dataset),
        "num_custom_samples": num_custom,
        "total_params": total_params,
        "elapsed_sec": round(elapsed_total, 2),
        "trained_device": str(device),
    }
    _save_checkpoint_atomic(
        out_path=out_path,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        unet=unet,
        ema_text=ema_text,
        ema_unet=ema_unet,
        metadata=metadata,
    )

    if verbose:
        print(f"[train] Saved checkpoint to {out_path} ({elapsed_total:.1f}s)")

    return TrainResult(
        checkpoint_path=out_path,
        epoch_losses=epoch_losses,
        total_steps=global_step,
        elapsed_sec=elapsed_total,
        device=str(device),
        num_samples=len(dataset),
        aborted=False,
    )
