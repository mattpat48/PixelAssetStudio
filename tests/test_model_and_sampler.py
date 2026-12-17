"""Tests for TinyPromptEncoder, ConditionalUNet64, and Rectified-Flow ODE sampler."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from pixel_ui.data.dataset import pil_to_rgba_uint8
from pixel_ui.model.flow_sampler import ModelBundle, sample_ui64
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
        base_ch = 48 if full_size else 16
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


if __name__ == "__main__":
    unittest.main()
