"""Tests for TinyPromptEncoder, ConditionalUNet64, and Rectified-Flow ODE sampler."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pixel_ui.data.dataset import pil_to_rgba_uint8
from pixel_ui.model.flow_sampler import ModelBundle, load_model_bundle, sample_ui64
from pixel_ui.model.text_encoder import TinyPromptEncoder
from pixel_ui.model.tokenizer import PromptTokenizer
from pixel_ui.model.unet64 import ConditionalUNet64


class TestModelAndSampler(unittest.TestCase):
    def _build_tiny_or_full_bundle(
        self,
        device: torch.device,
        full_size: bool = False,
    ) -> ModelBundle:
        tok = PromptTokenizer()
        d_model = 192 if full_size else 64
        base_ch = 56 if full_size else 16
        emb_dim = 256 if full_size else 64

        te = TinyPromptEncoder(
            vocab_size=tok.vocab_size,
            max_len=tok.max_len,
            d_model=d_model,
            n_heads=4,
            n_layers=2,
        ).to(device)
        unet = ConditionalUNet64(
            in_channels=4,
            out_channels=4,
            base_channels=base_ch,
            cond_dim=d_model,
            emb_dim=emb_dim,
            n_heads=4,
        ).to(device)
        return ModelBundle(tokenizer=tok, text_encoder=te, unet=unet, device=device)

    def test_full_architecture_param_budget_and_forward_backward(self) -> None:
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))

        for idx, dev in enumerate(devices):
            full = (dev.type == "cuda") or (len(devices) == 1 and idx == 0)
            bundle = self._build_tiny_or_full_bundle(dev, full_size=full)

            total_params = sum(p.numel() for p in bundle.text_encoder.parameters()) + sum(
                p.numel() for p in bundle.unet.parameters()
            )
            if full:
                self.assertLess(total_params, 12_000_000)
                self.assertGreater(total_params, 4_000_000)

            ids, mask = bundle.tokenizer.encode_batch(
                [
                    "wooden fantasy panel, gold trim, thick border",
                    "",  # Empty prompt must never produce NaNs
                ],
                device=dev,
            )
            x = torch.randn(2, 4, 64, 64, device=dev, requires_grad=True)
            t = torch.tensor([0.25, 0.85], device=dev)

            seq, pooled = bundle.text_encoder(ids, mask)
            self.assertEqual(tuple(seq.shape), (2, bundle.tokenizer.max_len, bundle.text_encoder.d_model))
            self.assertEqual(tuple(pooled.shape), (2, bundle.text_encoder.d_model))

            v_pred = bundle.unet(x, t, seq, pooled, mask)
            self.assertEqual(tuple(v_pred.shape), (2, 4, 64, 64))
            self.assertTrue(bool(torch.isfinite(v_pred).all()))

            loss = v_pred.pow(2).mean()
            loss.backward()
            self.assertIsNotNone(x.grad)
            self.assertTrue(bool(torch.isfinite(x.grad).all()))

    def test_sampler_cfg_seed_reproducibility_and_horizontal_symmetry(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        bundle = self._build_tiny_or_full_bundle(dev, full_size=False)

        imgs_a = sample_ui64(
            bundle,
            prompt="pastel pink glossy button, rounded corners",
            num_images=2,
            steps=6,
            guidance_scale=3.5,
            seed=777,
            enforce_h_symmetry=False,
            solver="midpoint",
        )
        imgs_b = sample_ui64(
            bundle,
            prompt="pastel pink glossy button, rounded corners",
            num_images=2,
            steps=6,
            guidance_scale=3.5,
            seed=777,
            enforce_h_symmetry=False,
            solver="midpoint",
        )
        self.assertEqual(len(imgs_a), 2)
        for im1, im2 in zip(imgs_a, imgs_b):
            self.assertEqual(im1.size, (64, 64))
            self.assertEqual(im1.mode, "RGBA")
            self.assertTrue(np.array_equal(pil_to_rgba_uint8(im1), pil_to_rgba_uint8(im2)))

        # Verify exact pixel-level left-right symmetry when enforce_h_symmetry=True
        sym_imgs = sample_ui64(
            bundle,
            prompt="royal gold shield badge",
            num_images=1,
            steps=6,
            guidance_scale=3.0,
            seed=42,
            enforce_h_symmetry=True,
            solver="euler",
        )
        arr = pil_to_rgba_uint8(sym_imgs[0])
        self.assertEqual(arr.shape, (64, 64, 4))
        self.assertTrue(np.array_equal(arr, arr[:, ::-1, :]))

        # Invalid arguments raise cleanly
        with self.assertRaises(ValueError):
            sample_ui64(bundle, prompt="panel", num_images=0)
        with self.assertRaises(ValueError):
            sample_ui64(bundle, prompt="panel", steps=0)
        with self.assertRaises(ValueError):
            sample_ui64(bundle, prompt="panel", solver="invalid_rk99")

    def test_expanded_v2_default_architecture_gradients_relational_binding_and_v1_compat(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tok = PromptTokenizer()
        te = TinyPromptEncoder(vocab_size=tok.vocab_size, max_len=tok.max_len).to(dev)
        unet = ConditionalUNet64().to(dev)

        total_params = sum(p.numel() for p in te.parameters()) + sum(p.numel() for p in unet.parameters())
        self.assertGreater(total_params, 15_000_000)
        self.assertLess(total_params, 22_000_000)

        # 1. Relational modifier-target binding: swapped roles must NOT collapse to identical pooled vectors
        ids_swap, mask_swap = tok.encode_batch(
            ["crimson fill, gold trim", "gold fill, crimson trim"],
            device=dev,
        )
        seq_swap, pool_swap = te(ids_swap, mask_swap)
        self.assertFalse(bool(torch.allclose(pool_swap[0], pool_swap[1], atol=1e-5)))

        # 2. Step-1 gradient flow across every upgraded v2 layer (phrase conv, GEGLU, 4-query pool,
        #    8-ch coord grid, SE, dw5, 32x32 dec1 cross-attn, spatial FFNs, 4x4 global context)
        x = torch.randn(2, 4, 64, 64, device=dev)
        t = torch.tensor([0.2, 0.75], device=dev)
        v_pred = unet(x, t, seq_swap, pool_swap, mask_swap)
        self.assertEqual(tuple(v_pred.shape), (2, 4, 64, 64))
        loss = (v_pred - torch.randn_like(v_pred)).pow(2).mean()
        loss.backward()

        for mod_name, module in (("text_encoder", te), ("unet", unet)):
            for p_name, param in module.named_parameters():
                if not param.requires_grad:
                    continue
                self.assertIsNotNone(param.grad, f"Missing grad on {mod_name}.{p_name}")
                self.assertTrue(
                    bool(torch.isfinite(param.grad).all()),
                    f"Non-finite grad on {mod_name}.{p_name}",
                )
                # Note: dw5 is zero-initialized so dw5.weight gets non-zero grad on step 1!
                if p_name != "token_emb.weight":
                    self.assertGreater(
                        float(param.grad.abs().sum().item()),
                        0.0,
                        f"All-zero dead grad on {mod_name}.{p_name}",
                    )

        # 3. Over-length sequence truncation & boundary error paths
        over_ids = torch.ones((2, tok.max_len + 12), dtype=torch.long, device=dev)
        seq_over, pool_over = te(over_ids)
        self.assertEqual(tuple(seq_over.shape), (2, tok.max_len, te.d_model))
        self.assertEqual(tuple(pool_over.shape), (2, te.d_model))

        with self.assertRaises(ValueError):
            te(torch.zeros((2, 0), dtype=torch.long, device=dev))
        with self.assertRaises(ValueError):
            unet(torch.zeros((1, 4, 32, 32), device=dev), torch.tensor([0.5], device=dev), seq_over[:1], pool_over[:1])
        with self.assertRaises(ValueError):
            ConditionalUNet64(coord_channels=5)

        # 4. Backward compatibility: legacy v1 checkpoint dict (missing all v2 config keys) loads cleanly
        v1_tok = PromptTokenizer(vocab_size=1024, max_len=24)
        v1_te = TinyPromptEncoder(
            vocab_size=1024,
            max_len=24,
            d_model=32,
            n_heads=4,
            n_layers=2,
            use_rel_pos=False,
            use_geglu=False,
            use_lexical_skip=False,
            num_pool_queries=0,
        )
        v1_unet = ConditionalUNet64(
            base_channels=16,
            cond_dim=32,
            emb_dim=32,
            n_heads=4,
            blocks_per_stage=1,
            coord_channels=4,
            multiscale_context=False,
            use_dec1_cross_attn=False,
            use_spatial_ffn=False,
            use_global_context=False,
            res_down_up=False,
        )
        legacy_payload = {
            "format": "pixel_ui_flow64_v1",
            "tokenizer": v1_tok.to_dict(),
            "text_encoder_config": {
                "vocab_size": 1024,
                "max_len": 24,
                "d_model": 32,
                "n_heads": 4,
                "n_layers": 2,
                "mlp_ratio": 4,
            },
            "unet_config": {
                "in_channels": 4,
                "out_channels": 4,
                "base_channels": 16,
                "channel_mults": [1, 2, 3, 4],
                "cond_dim": 32,
                "emb_dim": 32,
                "n_heads": 4,
            },
            "text_encoder_state_dict": v1_te.state_dict(),
            "unet_state_dict": v1_unet.state_dict(),
        }
        with tempfile.TemporaryDirectory() as tmp:
            v1_ckpt = Path(tmp) / "legacy_v1.pt"
            torch.save(legacy_payload, v1_ckpt)
            loaded_v1 = load_model_bundle(v1_ckpt, device="cpu")
            out_imgs = sample_ui64(loaded_v1, prompt="red button", steps=2, seed=3)
            self.assertEqual(out_imgs[0].size, (64, 64))
            self.assertEqual(out_imgs[0].mode, "RGBA")


if __name__ == "__main__":
    unittest.main()
