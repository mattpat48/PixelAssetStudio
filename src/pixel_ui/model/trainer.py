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
from pixel_ui.model.flow_sampler import resolve_device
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
    epochs: int = 35
    batch_size: int = 32
    lr: float = 4e-4
    min_lr: float = 2e-5
    weight_decay: float = 1e-4
    cfg_drop_prob: float = 0.12
    ema_decay: float = 0.995
    grad_clip: float = 1.0
    base_channels: int = 48
    d_model: int = 192
    vocab_size: int = 1024
    max_len: int = 24
    seed: int = 42
    device: Optional[str] = None
    log_every_epochs: int = 1
    custom_target_share: float = 0.20
    max_custom_multiplier: float = 50.0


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
) -> torch.Tensor:
    """Compute foreground- and edge-weighted Rectified-Flow velocity MSE loss."""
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

    v_pred = unet(x_t, t, token_seq, pooled_cond, attn_mask)

    with torch.no_grad():
        fg = (x_0[:, 3:4] > 0.0).to(dtype=x_0.dtype)
        dx = (x_0[:, :, :, 1:] - x_0[:, :, :, :-1]).abs().mean(dim=1, keepdim=True)
        dy = (x_0[:, :, 1:, :] - x_0[:, :, :-1, :]).abs().mean(dim=1, keepdim=True)
        grad_mag = F.pad(dx, (0, 1, 0, 0)) + F.pad(dy, (0, 0, 0, 1))
        edge = (grad_mag > 0.15).to(dtype=x_0.dtype)
        weights = 1.0 + 0.75 * fg + 1.5 * edge
        weights = weights / weights.mean().clamp(min=1e-6)

    sq_err = (v_pred - v_target).pow(2)
    return (sq_err * weights).mean()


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

    payload = {
        "format": "pixel_ui_flow64_v1",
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

    # Initialize or resume tokenizer & models
    resume_payload: Optional[Dict[str, Any]] = None
    if config.resume_from is not None:
        resume_path = Path(config.resume_from)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint file not found: {resume_path}")
        try:
            resume_payload = torch.load(resume_path, map_location="cpu", weights_only=True)
        except Exception:
            resume_payload = torch.load(resume_path, map_location="cpu", weights_only=False)

    prior_steps = 0
    if resume_payload is not None:
        tok_dict = dict(resume_payload["tokenizer"])
        merged_synonyms = dict(tok_dict.get("synonyms", {}))
        merged_synonyms.update(DEFAULT_SYNONYMS)
        tok_dict["synonyms"] = merged_synonyms
        tokenizer = PromptTokenizer.from_dict(tok_dict)
        text_encoder = TinyPromptEncoder(**resume_payload["text_encoder_config"]).to(device)
        unet = ConditionalUNet64(**resume_payload["unet_config"]).to(device)
        text_encoder.load_state_dict(
            resume_payload.get("ema_text_encoder_state_dict", resume_payload["text_encoder_state_dict"])
        )
        unet.load_state_dict(
            resume_payload.get("ema_unet_state_dict", resume_payload["unet_state_dict"])
        )
        prior_steps = max(200, int(resume_payload.get("metadata", {}).get("total_steps", 200)))
    else:
        tokenizer = PromptTokenizer(vocab_size=config.vocab_size, max_len=config.max_len)
        text_encoder = TinyPromptEncoder(
            vocab_size=config.vocab_size,
            max_len=config.max_len,
            d_model=config.d_model,
        ).to(device)
        unet = ConditionalUNet64(
            in_channels=4,
            out_channels=4,
            base_channels=config.base_channels,
            cond_dim=config.d_model,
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
    optimizer = torch.optim.AdamW(
        params,
        lr=config.lr,
        betas=(0.9, 0.99),
        weight_decay=config.weight_decay,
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

            token_ids, attn_mask = TinyPromptEncoder.apply_cfg_dropout(
                token_ids, attn_mask, drop_prob=config.cfg_drop_prob
            )

            optimizer.zero_grad(set_to_none=True)
            token_seq, pooled_cond = text_encoder(token_ids, attn_mask)
            loss = compute_flow_loss(unet, x_0, token_seq, pooled_cond, attn_mask)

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
