"""Tests for Rectified-Flow trainer, checkpoint persistence, CLI, and crisp pixel polish."""

from __future__ import annotations

import os
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from pixel_ui.cli import main as cli_main
from pixel_ui.data.dataset import pil_to_rgba_uint8
from pixel_ui.data.synthetic_ui import build_bootstrap_dataset
from pixel_ui.model.flow_sampler import load_model_bundle, sample_ui64
from pixel_ui.model.trainer import TrainConfig, train_flow_model
from pixel_ui.postprocess.pixel_polish import polish_pixel_ui


class TestTrainerAndPolish(unittest.TestCase):
    def test_short_training_reduces_loss_and_saves_working_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "mini_data"
            ckpt_path = tmp_path / "checkpoints" / "mini_flow.pt"
            out_png = tmp_path / "outputs" / "gen_test.png"

            build_bootstrap_dataset(out_dir=data_dir, num_samples=16, seed=7)

            cfg = TrainConfig(
                data_dir=data_dir,
                out_path=ckpt_path,
                epochs=12,
                batch_size=8,
                lr=8e-4,
                base_channels=16,
                d_model=64,
                seed=7,
            )
            result = train_flow_model(cfg, verbose=False)
            self.assertTrue(ckpt_path.is_file())
            self.assertEqual(len(result.epoch_losses), 12)

            # Compare average of first 3 epochs vs final 3 epochs to verify clear convergence
            early_loss = sum(result.epoch_losses[:3]) / 3.0
            late_loss = sum(result.epoch_losses[-3:]) / 3.0
            self.assertLess(late_loss, early_loss * 0.82)

            # Reload self-contained EMA checkpoint and generate 64x64 RGBA asset
            bundle = load_model_bundle(ckpt_path)
            imgs = sample_ui64(
                bundle,
                prompt="wooden fantasy panel, gold trim",
                num_images=1,
                steps=8,
                seed=11,
                polish=True,
            )
            self.assertEqual(len(imgs), 1)
            self.assertEqual(imgs[0].size, (64, 64))
            self.assertEqual(imgs[0].mode, "RGBA")

            # Also verify CLI `generate` end-to-end
            rc = cli_main(
                [
                    "generate",
                    "--checkpoint",
                    str(ckpt_path),
                    "--prompt",
                    "pastel pink glossy button",
                    "--steps",
                    "6",
                    "--seed",
                    "5",
                    "--out",
                    str(out_png),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_png.is_file())
            with Image.open(out_png) as saved_im:
                self.assertEqual(saved_im.size, (64, 64))
                self.assertEqual(saved_im.mode, "RGBA")

    def test_pixel_polish_binary_alpha_palette_cap_and_edge_cases(self) -> None:
        rng = np.random.default_rng(99)
        noisy = np.zeros((64, 64, 4), dtype=np.uint8)
        # Outer background with faint semi-transparent noise (< 128) + 1 isolated 1px speck
        noisy[:, :, :3] = rng.integers(0, 60, size=(64, 64, 3), dtype=np.uint8)
        noisy[:, :, 3] = rng.integers(0, 90, size=(64, 64), dtype=np.uint8)
        noisy[2, 2] = [255, 255, 255, 240]  # Isolated single-pixel floating speck

        # Foreground UI box with hundreds of micro-noisy RGB colors and soft alpha >= 128
        noisy[12:52, 12:52, :3] = rng.integers(40, 245, size=(40, 40, 3), dtype=np.uint8)
        noisy[12:52, 12:52, 3] = rng.integers(140, 256, size=(40, 40), dtype=np.uint8)

        polished = polish_pixel_ui(
            Image.fromarray(noisy, mode="RGBA"),
            alpha_threshold=128,
            snap_palette=True,
            max_colors=12,
        )
        self.assertEqual(polished.size, (64, 64))
        self.assertEqual(polished.mode, "RGBA")

        arr = pil_to_rgba_uint8(polished)
        # Strictly binary alpha {0, 255}
        self.assertEqual(set(np.unique(arr[:, :, 3]).tolist()), {0, 255})
        # Isolated speck at (2, 2) removed and transparent background RGB zeroed
        self.assertEqual(int(arr[2, 2, 3]), 0)
        self.assertTrue(np.all(arr[arr[:, :, 3] == 0] == 0))

        # Opaque pixel unique color count strictly <= max_colors (12)
        opaque_rgb = arr[arr[:, :, 3] == 255, :3]
        uniq_colors = np.unique(opaque_rgb, axis=0)
        self.assertLessEqual(uniq_colors.shape[0], 12)

        # Edge case: completely transparent image does not crash
        empty_img = Image.fromarray(np.zeros((48, 80, 4), dtype=np.uint8), mode="RGBA")
        polished_empty = polish_pixel_ui(empty_img, max_colors=8)
        self.assertEqual(polished_empty.size, (64, 64))
        self.assertTrue(np.all(pil_to_rgba_uint8(polished_empty) == 0))

    def test_resume_validation_abort_protection_custom_mix_and_external_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "synth_data"
            custom_dir = tmp_path / "custom_data"
            custom_dir.mkdir()
            ckpt_path = tmp_path / "checkpoints" / "flow.pt"

            build_bootstrap_dataset(out_dir=data_dir, num_samples=12, seed=3)

            # 1. Explicit missing resume_from must raise FileNotFoundError (never silently train from scratch)
            with self.assertRaises(FileNotFoundError):
                train_flow_model(
                    TrainConfig(
                        data_dir=data_dir,
                        out_path=ckpt_path,
                        resume_from=tmp_path / "missing_resume.pt",
                        epochs=1,
                        batch_size=4,
                        base_channels=16,
                        d_model=64,
                    ),
                    verbose=False,
                )

            # 2. Explicit missing CLI --custom-dir must raise FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                cli_main(
                    [
                        "train",
                        "--data",
                        str(data_dir),
                        "--custom-dir",
                        str(tmp_path / "nonexistent_custom_dir"),
                        "--out",
                        str(ckpt_path),
                        "--epochs",
                        "1",
                    ]
                )

            # 3. Initial short training + fine-tuning with 1 custom PNG (exercises WeightedRandomSampler + EMA resume)
            base_res = train_flow_model(
                TrainConfig(
                    data_dir=data_dir,
                    out_path=ckpt_path,
                    epochs=2,
                    batch_size=4,
                    base_channels=16,
                    d_model=64,
                    seed=5,
                ),
                verbose=False,
            )
            self.assertFalse(base_res.aborted)
            self.assertTrue(ckpt_path.is_file())

            custom_img = np.zeros((64, 64, 4), dtype=np.uint8)
            custom_img[8:56, 8:56] = [240, 120, 180, 255]
            Image.fromarray(custom_img, mode="RGBA").save(custom_dir / "pink_custom_panel.png")

            ft_res = train_flow_model(
                TrainConfig(
                    data_dir=data_dir,
                    custom_dir=custom_dir,
                    out_path=ckpt_path,
                    resume_from=ckpt_path,
                    epochs=2,
                    batch_size=4,
                    lr=2e-4,
                    base_channels=16,
                    d_model=64,
                    seed=9,
                ),
                verbose=False,
            )
            self.assertFalse(ft_res.aborted)
            self.assertEqual(ft_res.num_samples, 13)
            saved_bytes = ckpt_path.read_bytes()

            # 4. Aborted training (stop_event set) must NOT overwrite existing checkpoint on disk
            stop = threading.Event()
            stop.set()
            aborted_res = train_flow_model(
                TrainConfig(
                    data_dir=data_dir,
                    out_path=ckpt_path,
                    epochs=3,
                    batch_size=4,
                    base_channels=16,
                    d_model=64,
                ),
                stop_event=stop,
                verbose=False,
            )
            self.assertTrue(aborted_res.aborted)
            self.assertEqual(ckpt_path.read_bytes(), saved_bytes)

            # 5. CLI default checkpoint path resolves even when CWD is outside project root
            project_ckpt = Path(__file__).resolve().parents[1] / "checkpoints" / "ui64_flow.pt"
            if project_ckpt.is_file():
                ext_out = tmp_path / "from_external_cwd.png"
                prev_cwd = Path.cwd()
                try:
                    os.chdir(tmp_path)
                    rc = cli_main(
                        [
                            "generate",
                            "--prompt",
                            "red button, gray border",
                            "--steps",
                            "4",
                            "--seed",
                            "1",
                            "--out",
                            str(ext_out),
                        ]
                    )
                finally:
                    os.chdir(prev_cwd)
                self.assertEqual(rc, 0)
                self.assertTrue(ext_out.is_file())


if __name__ == "__main__":
    unittest.main()
