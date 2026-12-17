# Implementation Plan — 64×64 Pixel-Art UI Generative Model (`PixelAssetStudio`)

## Status

- [x] Project bootstrap ([.gitignore](file:///home/vainn/Progetti/PixelAssetStudio/.gitignore), [pyproject.toml](file:///home/vainn/Progetti/PixelAssetStudio/pyproject.toml), [run.sh](file:///home/vainn/Progetti/PixelAssetStudio/run.sh), [README.md](file:///home/vainn/Progetti/PixelAssetStudio/README.md))
- [x] `64×64` RGBA UI dataset bootstrapper & custom PNG folder loader (`src/pixel_ui/data/`)
- [x] Synonym-aware tokenizer, 2-layer Transformer prompt encoder, and native `64×64` Conditional Rectified-Flow UNet (`src/pixel_ui/model/`)
- [x] Foreground/edge-weighted Flow-Matching trainer with EMA & Classifier-Free Guidance (`src/pixel_ui/model/trainer.py`, `src/pixel_ui/model/flow_sampler.py`)
- [x] Crisp pixel-art post-processor (`src/pixel_ui/postprocess/pixel_polish.py`)
- [x] Minimal zero-idle-loop GTK 3 desktop GUI & CLI (`src/pixel_ui/ui/app.py`, `src/pixel_ui/cli.py`)
- [x] Automated unit & smoke tests (15/15 passing in `tests/`)
- [x] Local bootstrap dataset (`data/ui64/`, 4,000 samples) & GPU-trained checkpoint (`checkpoints/ui64_flow.pt`)

---

## Goal Description

A focused, lightweight **text-conditioned `64×64` pixel-art UI generative model** built from scratch in pure PyTorch (`torch 2.7.1+cu118`, `NVIDIA GeForce GTX 1650`, 4 GB VRAM) — with zero multi-gigabyte external model downloads and zero heavy live-rendering loops:

1. Accepts manual **stylistic preference prompts** (e.g. `"wooden fantasy panel, gold trim, thick beveled border"`, `"pastel pink glossy button, cream border, rounded corners"`, `"dark cyberpunk slot, neon cyan border, glowing chamfered corners"`).
2. Runs a native **`64×64` RGBA Conditional Rectified-Flow UNet** (`~8.2M` parameters total with `TinyPromptEncoder`) with Classifier-Free Guidance.
3. Outputs strictly **`64×64` RGBA PNG** UI assets via a minimal GTK 3 desktop window or CLI commands.

---

## Architecture Overview

```mermaid
flowchart TD
    DataGen["Dataset Bootstrapper & Custom PNG Importer (data/)"] --> Train["Rectified-Flow Trainer + EMA (model/trainer.py)"]
    Train --> Ckpt["Saved Checkpoint (checkpoints/ui64_flow.pt)"]

    Prompt["User Style Prompt"] --> Tok["Synonym-Aware Word + Hash Tokenizer"]
    Tok --> TxtEnc["TinyPromptEncoder (2-Layer Transformer)"]

    TxtEnc -->|"Global Style Vector (AdaGN) + Token Cross-Attn"| UNet["Conditional 64x64 RGBA Flow UNet"]
    Ckpt --> UNet

    UNet -->|"25-Step Midpoint/Euler ODE + CFG"| Post["Optional Crisp Pixel Polish (Hard Alpha + Palette Snap)"]
    Post --> Out["Final 64x64 RGBA PNG"]

    CLI["CLI (dataset / train / generate)"] --> Train
    CLI --> UNet
    GUI["Minimal GTK 3 Prompt Window (ui/app.py)"] --> UNet
```

## Future Iteration Ideas (Optional Next Steps)

- Decouple theme tags (`fantasy`, `royal`, `dark`, `neon`) from 1-to-1 material defaults in `synthetic_ui.py` for even broader cross-theme single-color prompt combinations.
- Curate or drop real hand-drawn `64×64` UI PNGs (+ optional `.txt` captions) into `data/custom/` and fine-tune via `./run.sh train --resume checkpoints/ui64_flow.pt --epochs 12 --lr 1.5e-4`.
