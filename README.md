# PixelAssetStudio (`pixel-ui`)

A focused, pure-PyTorch **text-conditioned `64×64` RGBA pixel-art UI generative model** built with Rectified Flow matching. Designed for 4 GB VRAM GPUs (e.g. GTX 1650) with zero multi-gigabyte external model downloads and zero background rendering loops.

## Features

- **Strictly `64×64` RGBA UI Output**: Generates crisp `64×64` transparent-background UI widgets (`panel`, `button`, `slot`, `badge`, `bar`).
- **Manual Stylistic Prompts**: Condition generation with natural style prompts such as `"wooden fantasy panel, gold trim, thick beveled border"`, `"pastel pink glossy button, cream border, rounded"`, or `"dark cyberpunk slot, neon cyan glow, chamfered"`.
- **Built-in Dataset Bootstrapper + Custom PNG Loader**: Bootstrap 4,000 `64×64` UI training pairs out of the box and drop custom PNGs (with optional `<name>.txt` prompts) into `data/custom/` anytime.
- **Minimal GTK 3 Desktop Window + CLI**: Static nearest-neighbor preview with zero idle CPU/GPU usage.

## Quick Start

```bash
# Launch the minimal desktop GUI (uses checkpoints/ui64_flow.pt if present)
./run.sh

# 1. Generate a 4,000-sample 64x64 RGBA UI bootstrap dataset
./run.sh dataset --out data/ui64 --count 4000

# 2. Train the native 64x64 Flow-Matching UNet
./run.sh train --data data/ui64 --epochs 35 --batch-size 32 --out checkpoints/ui64_flow.pt

# 3. Generate a 64x64 UI asset from the CLI
./run.sh generate --prompt "pastel pink glossy button, cream border, rounded" --out button.png
```

## Adding Your Own UI PNGs

Place custom PNGs inside `data/custom/` (or any directory passed to `--custom-dir` / `--data`):
- Add an optional `<stem>.txt` file next to `<stem>.png` containing its style prompt, or let the loader derive a prompt from the filename (e.g. `dark_gold_panel.png` -> `"dark gold panel"`).
- Non-`64×64` PNGs are resized with nearest-neighbor resampling automatically.

## Running Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
