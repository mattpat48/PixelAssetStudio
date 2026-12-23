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
        default=6000,
        help="Number of 64x64 RGBA UI samples to generate (default: 6000)",
    )
    p_data.add_argument(
        "--mode",
        type=str,
        choices=("components", "legacy"),
        default="components",
        help="Dataset mode: 'components' (multi-part/multi-state pairs) or 'legacy' (default: components)",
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
        "--upgrade-from",
        type=Path,
        default=None,
        help="Optional v2 checkpoint path to warm-start a v3 multi-component model from",
    )
    p_train.add_argument(
        "--epochs",
        type=int,
        default=28,
        help="Number of training epochs (default: 28)",
    )
    p_train.add_argument(
        "--batch-size",
        type=int,
        default=24,
        help="Training batch size (default: 24)",
    )
    p_train.add_argument(
        "--lr",
        type=float,
        default=3.5e-4,
        help="Peak learning rate (default: 3.5e-4)",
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
        help="Generate strictly 64x64 RGBA UI PNG(s) or multi-part UI component sets",
    )
    p_gen.add_argument(
        "--component",
        type=str,
        default="single",
        help=(
            "UI component type: single, button, frame, bar, slider, slot, "
            "checkbox, toggle, tab, badge (default: single)"
        ),
    )
    p_gen.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Primary stylistic UI prompt (e.g. 'pastel pink glossy button, cream border, rounded')",
    )
    p_gen.add_argument(
        "--fill-prompt",
        "--secondary-prompt",
        dest="secondary_prompt",
        type=str,
        default="",
        help=(
            "Optional secondary prompt for frame/badge interior fill, bar filling, "
            "or slider/slot/checkbox/toggle active accent"
        ),
    )
    p_gen.add_argument(
        "--mode",
        type=str,
        choices=("full", "empty"),
        default="full",
        help="Fill mode for frame and badge components ('full' or 'empty', default: full)",
    )
    p_gen.add_argument(
        "--shape",
        type=str,
        choices=("shield", "medallion", "circle", "octagon", "diamond"),
        default="shield",
        help="Shape for badge component (shield, medallion/circle, octagon, diamond; default: shield)",
    )
    p_gen.add_argument(
        "--variant",
        type=str,
        choices=("checkbox", "toggle"),
        default=None,
        help="Optional variant override for checkbox/toggle components",
    )
    p_gen.add_argument(
        "--export-layers",
        action="store_true",
        help="For full frame/badge, also save separate *_border.png and *_fill.png layers",
    )
    p_gen.add_argument(
        "--no-slider-fill",
        action="store_true",
        help="For slider component, omit optional slider_fill.png",
    )
    p_gen.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/ui_asset.png"),
        help="Output PNG path or output directory for multi-part component sets",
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
    t0 = time.time()
    if getattr(args, "mode", "components") == "legacy":
        from pixel_ui.data.synthetic_ui import build_bootstrap_dataset

        meta_path = build_bootstrap_dataset(
            out_dir=args.out,
            num_samples=args.count,
            seed=args.seed,
        )
    else:
        from pixel_ui.data.component_ui import build_component_dataset

        meta_path = build_component_dataset(
            out_dir=args.out,
            num_samples=args.count,
            seed=args.seed,
        )
    dt = time.time() - t0
    print(f"[dataset] Generated {args.count} 64x64 RGBA UI samples ({args.mode}) at {args.out} ({dt:.2f}s)")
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
        upgrade_from=args.upgrade_from,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
    )
    train_flow_model(cfg, verbose=True)
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    from pixel_ui.components import normalize_component_name
    from pixel_ui.model.component_sampler import (
        ComponentRequest,
        generate_ui_component,
        save_component_results,
    )
    from pixel_ui.model.flow_sampler import load_model_bundle, sample_ui64

    ckpt_path = getattr(args, "sub_checkpoint", None) or args.checkpoint
    t0 = time.time()
    bundle = load_model_bundle(ckpt_path, device=args.device)
    seed: Optional[int] = args.seed if args.seed >= 0 else None
    comp_key = normalize_component_name(args.component, variant=args.variant)

    if comp_key == "single":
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
    else:
        req = ComponentRequest(
            component=comp_key,
            primary_prompt=args.prompt,
            secondary_prompt=args.secondary_prompt,
            mode=args.mode,
            shape=args.shape,
            variant=args.variant,
            export_layers=bool(args.export_layers),
            include_slider_fill=(not bool(args.no_slider_fill)),
        )
        results = generate_ui_component(
            checkpoint_or_bundle=bundle,
            request=req,
            num_variants=args.count,
            steps=args.steps,
            guidance_scale=args.guidance,
            seed=seed,
            enforce_h_symmetry=args.symmetry,
            solver=args.solver,
            polish=(not args.no_polish),
            max_colors=args.max_colors,
        )
        dt = time.time() - t0
        saved_paths = save_component_results(results, args.out)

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
