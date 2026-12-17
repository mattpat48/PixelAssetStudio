"""Command-line and GUI entry point for PixelUI-64 (`dataset`, `train`, `generate`, `gui`)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def default_project_path(rel_path: str) -> Path:
    """Resolve a default project path (CWD-first if existing, else project root)."""
    local = Path(rel_path)
    if local.exists():
        return local
    if (PROJECT_ROOT / "pyproject.toml").is_file():
        return PROJECT_ROOT / rel_path
    return local


def _build_parser() -> argparse.ArgumentParser:
    default_ckpt = default_project_path("checkpoints/ui64_flow.pt")
    default_data = default_project_path("data/ui64")

    parser = argparse.ArgumentParser(
        prog="pixel-ui",
        description="Native 64x64 RGBA pixel-art UI generative model (Rectified Flow)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=default_ckpt,
        help="Checkpoint path when launching GUI directly (default: checkpoints/ui64_flow.pt)",
    )

    subparsers = parser.add_subparsers(dest="command")

    # 1. dataset subcommand
    p_data = subparsers.add_parser(
        "dataset",
        help="Generate a bootstrap 64x64 RGBA pixel-art UI dataset",
    )
    p_data.add_argument(
        "--out",
        type=Path,
        default=default_data,
        help="Output dataset directory (default: data/ui64)",
    )
    p_data.add_argument(
        "--count",
        type=int,
        default=4000,
        help="Number of 64x64 RGBA UI samples to generate (default: 4000)",
    )
    p_data.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic dataset generation (default: 42)",
    )

    # 2. train subcommand
    p_train = subparsers.add_parser(
        "train",
        help="Train the native 64x64 Conditional Rectified-Flow UI model",
    )
    p_train.add_argument(
        "--data",
        type=Path,
        default=default_data,
        help="Training dataset directory (metadata.jsonl and/or PNG files)",
    )
    p_train.add_argument(
        "--custom-dir",
        type=Path,
        default=None,
        help="Optional extra custom PNG directory (default: data/custom if present)",
    )
    p_train.add_argument(
        "--out",
        type=Path,
        default=default_ckpt,
        help="Output checkpoint file (default: checkpoints/ui64_flow.pt)",
    )
    p_train.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional existing checkpoint path to fine-tune from",
    )
    p_train.add_argument(
        "--epochs",
        type=int,
        default=35,
        help="Number of training epochs (default: 35)",
    )
    p_train.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Training batch size (default: 32)",
    )
    p_train.add_argument(
        "--lr",
        type=float,
        default=4e-4,
        help="Peak learning rate (default: 4e-4)",
    )
    p_train.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    p_train.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device ('cuda' or 'cpu'; auto-detected if omitted)",
    )

    # 3. generate subcommand
    p_gen = subparsers.add_parser(
        "generate",
        help="Generate strictly 64x64 RGBA UI PNG(s) from a stylistic prompt",
    )
    p_gen.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Stylistic UI prompt (e.g. 'pastel pink glossy button, cream border, rounded')",
    )
    p_gen.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/ui_asset.png"),
        help="Output 64x64 RGBA PNG path (default: outputs/ui_asset.png)",
    )
    p_gen.add_argument(
        "--checkpoint",
        dest="sub_checkpoint",
        type=Path,
        default=None,
        help="Trained checkpoint path (default: checkpoints/ui64_flow.pt)",
    )
    p_gen.add_argument(
        "--count",
        type=int,
        default=1,
        help="Number of 64x64 variants to generate (default: 1)",
    )
    p_gen.add_argument(
        "--steps",
        type=int,
        default=25,
        help="Number of Rectified-Flow ODE steps (default: 25)",
    )
    p_gen.add_argument(
        "--guidance",
        type=float,
        default=3.5,
        help="Classifier-Free Guidance scale (default: 3.5)",
    )
    p_gen.add_argument(
        "--seed",
        type=int,
        default=-1,
        help="Fixed random seed (-1 for random, default: -1)",
    )
    p_gen.add_argument(
        "--solver",
        type=str,
        choices=("euler", "midpoint"),
        default="midpoint",
        help="ODE solver ('midpoint' or 'euler', default: midpoint)",
    )
    p_gen.add_argument(
        "--symmetry",
        action="store_true",
        help="Enforce exact horizontal left-right pixel symmetry",
    )
    p_gen.add_argument(
        "--no-polish",
        action="store_true",
        help="Disable crisp pixel post-processing (hard alpha + palette snap)",
    )
    p_gen.add_argument(
        "--max-colors",
        type=int,
        default=20,
        help="Max foreground colors when pixel polish is enabled (default: 20)",
    )
    p_gen.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device ('cuda' or 'cpu')",
    )

    # 4. explicit gui subcommand
    p_gui = subparsers.add_parser(
        "gui",
        help="Launch the minimal GTK 3 desktop prompt generator",
    )
    p_gui.add_argument(
        "--checkpoint",
        dest="sub_checkpoint",
        type=Path,
        default=None,
        help="Checkpoint path (default: checkpoints/ui64_flow.pt)",
    )

    return parser


def _cmd_dataset(args: argparse.Namespace) -> int:
    from pixel_ui.data.synthetic_ui import build_bootstrap_dataset

    t0 = time.time()
    meta_path = build_bootstrap_dataset(
        out_dir=args.out,
        num_samples=args.count,
        seed=args.seed,
    )
    dt = time.time() - t0
    print(f"[dataset] Generated {args.count} 64x64 RGBA UI samples at {args.out} ({dt:.2f}s)")
    print(f"[dataset] Metadata index: {meta_path}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from pixel_ui.model.trainer import TrainConfig, train_flow_model

    if args.custom_dir is not None:
        if not args.custom_dir.is_dir():
            raise FileNotFoundError(f"Custom PNG directory does not exist: {args.custom_dir}")
        custom_dir: Optional[Path] = args.custom_dir
    else:
        default_custom = default_project_path("data/custom")
        custom_dir = default_custom if default_custom.is_dir() else None

    cfg = TrainConfig(
        data_dir=args.data,
        custom_dir=custom_dir,
        out_path=args.out,
        resume_from=args.resume,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
    )
    train_flow_model(cfg, verbose=True)
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    from pixel_ui.model.flow_sampler import load_model_bundle, sample_ui64

    ckpt_path = getattr(args, "sub_checkpoint", None) or args.checkpoint
    t0 = time.time()
    bundle = load_model_bundle(ckpt_path, device=args.device)
    seed: Optional[int] = args.seed if args.seed >= 0 else None

    images = sample_ui64(
        checkpoint_or_bundle=bundle,
        prompt=args.prompt,
        num_images=args.count,
        steps=args.steps,
        guidance_scale=args.guidance,
        seed=seed,
        enforce_h_symmetry=args.symmetry,
        solver=args.solver,
        polish=(not args.no_polish),
        max_colors=args.max_colors,
    )
    dt = time.time() - t0

    out_path = Path(args.out)
    if out_path.suffix.lower() != ".png":
        out_path = out_path.with_suffix(".png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    saved_paths: List[Path] = []
    if len(images) == 1:
        images[0].save(out_path, format="PNG")
        saved_paths.append(out_path)
    else:
        for idx, img in enumerate(images):
            variant_path = out_path.with_name(f"{out_path.stem}_{idx}{out_path.suffix}")
            img.save(variant_path, format="PNG")
            saved_paths.append(variant_path)

    joined = ", ".join(str(p) for p in saved_paths)
    print(f"[generate] Saved {len(saved_paths)} 64x64 RGBA PNG(s) in {dt:.2f}s -> {joined}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "dataset":
        return _cmd_dataset(args)
    if args.command == "train":
        return _cmd_train(args)
    if args.command == "generate":
        return _cmd_generate(args)

    from pixel_ui.ui.app import run_gui

    ckpt_path = getattr(args, "sub_checkpoint", None) or args.checkpoint
    return run_gui(checkpoint_path=ckpt_path)


if __name__ == "__main__":
    sys.exit(main())
