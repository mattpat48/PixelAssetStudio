# PixelAssetStudio (`pixel-ui`)

A focused, pure-PyTorch **text-conditioned `64×64` RGBA pixel-art UI generative model** built with Reference-Conditioned Rectified Flow matching (`v3`). Designed for 4 GB VRAM GPUs (e.g. NVIDIA GTX 1650) with zero multi-gigabyte external model downloads and zero background rendering loops.

## Features

- **Distinct Multi-State & Composable Multi-Part UI Components**: Generates coherent, pixel-aligned `64×64` RGBA game-engine-ready sets for every core UI element in [`ui_description.md`](ui_description.md):
  1. **Buttons** (`button`): paired `button_unpressed.png` + `button_pressed.png`
  2. **Frames / Panels** (`frame`): `empty` (hollow transparent interior `frame_empty.png`) or `full` (`frame_full.png` with independent primary border prompt + secondary interior fill prompt, plus optional separate `frame_border.png` + `frame_fill.png` layers)
  3. **Bars** (`bar`): aligned `bar_frame.png` (casing + empty trough) + `bar_fill.png` (masked to trough interior for `0%–100%` clipping)
  4. **Sliders** (`slider`): aligned `slider_track.png` + `slider_fill.png` + `slider_handle.png`
  5. **Inventory / Equipment Slots** (`slot`): paired `slot_default.png` + `slot_selected.png`
  6. **Checkboxes & Toggle Switches** (`checkbox` / `toggle`): paired `checkbox_off.png` + `checkbox_on.png` and `toggle_off.png` + `toggle_on.png`
  7. **Tabs** (`tab`): paired `tab_inactive.png` (closed bottom) + `tab_active.png` (raised top + open bottom edge)
  8. **Badges & Emblems** (`badge`): `shield`, `medallion`, `octagon`, or `diamond` in `empty` (hollow bezel `badge_empty.png`) or `full` (`badge_full.png` with dual-prompt border + fill)
- **Reference-Conditioned Flow UNet (`v3`)**: Pairs explicit component/part conditioning embeddings with pixel-aligned `64×64` reference image conditioning so derived states (`pressed`, `selected`, `on`, `active`) and composable parts (`bar_fill`, `slider_fill`, `slider_handle`, `frame_fill`) match their anchor's exact geometry, palette, material, and pixel scale.
- **Built-in Multi-Component Dataset Bootstrapper + Custom PNG Fine-Tuning**: Bootstrap paired `64×64` UI component sets out of the box and drop custom PNGs (with optional `<name>.txt` prompts) into `data/custom/` anytime.
- **Minimal GTK 3 Desktop Studio + CLI**: Static nearest-neighbor preview with part/state switcher, live composite overlay preview (for Bars & Sliders), and zero idle CPU/GPU usage.

---

## 1. Launching the Desktop GUI

If a trained checkpoint exists at `checkpoints/ui64_flow.pt`, `./run.sh` loads it automatically:

```bash
./run.sh
# or specify a different checkpoint:
./run.sh --checkpoint path/to/my_model.pt
```

### Using the GUI
1. **Model Status Bar**: Shows the loaded checkpoint (`v3` or `legacy`) and active compute device (`CUDA` or `CPU`). Click **`Quick Bootstrap & Train`** to build/train or upgrade a checkpoint in the background (click **`Cancel Training`** anytime to abort safely).
2. **Component Selector**: Choose `Button`, `Frame / Panel`, `Bar`, `Slider`, `Inventory Slot`, `Checkbox`, `Toggle Switch`, `Tab`, `Badge / Emblem`, or `Free Prompt (Single)`.
   - **Mode** (`Full` / `Empty`) appears for `Frame` and `Badge` (along with **Separate Layers** in `Full` mode).
   - **Shape** (`Shield` / `Medallion` / `Octagon` / `Diamond`) appears for `Badge`.
3. **Primary & Secondary Prompts**: Enter your primary border/style prompt (or pick from **`Sample Presets...`**), plus the contextual secondary prompt when applicable (interior fill for `Frame`/`Badge`, progress filling for `Bar`, or active accent color for `Slider`/`Slot`/`Checkbox`/`Toggle`).
4. **Generation Options**:
   - **Variants** (`1` or `4`), **Guidance** (`1.0–8.0`), **Steps** (`10–50`), **Seed** (`-1` = random).
   - **Crisp Pixel Polish**: Enforces binary alpha (`0`/`255`), removes isolated 1px specks, and snaps colors without re-running the GPU.
   - **Horizontal Symmetry**: Enforces left-right symmetry on symmetric parts (automatically bypassed on asymmetric states like `checkbox_on` and `toggle_off`/`toggle_on`).
5. Click **`Generate 64×64`**, switch between generated states/parts (and **Composite** preview for Bars/Sliders), then click **`Save 64x64 PNG...`**, **`Save All Parts...`**, or **`+ Add Part to Atlas`** / **`+ Add All Parts to Atlas`**.

### Using the Built-in Atlas Builder Tab
Switch to **`Atlas Builder`** in the top Studio header to combine multiple `64×64` UI assets into a single sprite atlas:
1. **Add Assets**: Click **`+ Add 64x64 PNG(s)...`** to import existing PNG files from disk, or send newly generated parts straight from the **Generator** tab.
2. **Arrange with Live Preview**: Click and **drag any `64×64` tile** directly on the merged preview canvas to move it to an empty cell (green highlight) or swap it with another tile (gold highlight), or use the **▲ ◀ ▶ ▼** nudge pad, **Duplicate**, **Remove**, and **Auto-Pack**.
3. **Customize Grid & Export**: Adjust **Cols**, **Rows**, **Pad (px)**, **Zoom** (`1×–4×`), and **Grid** overlay, rename any selected sprite for clean metadata, and click **`Export Atlas PNG...`** to save the merged RGBA PNG (plus an optional `<name>_atlas.json` sprite coordinate manifest).

---

## 2. Generating via CLI

### Generate Multi-Part / Multi-State UI Components
Pass `--component` and point `--out` at a directory to save canonical filenames (`button_unpressed.png`, `button_pressed.png`, etc.), or at a `.png` prefix:

```bash
# 1. Button (button_unpressed.png + button_pressed.png)
./run.sh generate --component button \
  --prompt "pastel pink glossy button, cream border, rounded corners" \
  --out outputs/pink_button

# 2. Frame — Empty (hollow transparent interior) vs Full (dual-prompt border + fill)
./run.sh generate --component frame --mode empty \
  --prompt "gold ornate frame, thick beveled border, ornate corners" \
  --out outputs/gold_frame_empty

./run.sh generate --component frame --mode full --export-layers \
  --prompt "gold royal frame, thick beveled border, ornate corners" \
  --fill-prompt "dark obsidian stone" \
  --out outputs/gold_obsidian_frame

# 3. Bar (bar_frame.png + bar_fill.png aligned on 64x64)
./run.sh generate --component bar \
  --prompt "iron fantasy bar frame, gold trim, thick beveled border" \
  --fill-prompt "glowing crimson glossy liquid" \
  --out outputs/hp_bar

# 4. Slider (slider_track.png + slider_fill.png + slider_handle.png)
./run.sh generate --component slider \
  --prompt "dark iron slider, slate beveled border, riveted corners" \
  --fill-prompt "glowing cyan crystal" \
  --out outputs/cyber_slider

# 5. Inventory Slot (slot_default.png + slot_selected.png)
./run.sh generate --component slot \
  --prompt "stone fantasy slot, dark slate trim, chamfered corners" \
  --fill-prompt "glowing gold" \
  --out outputs/inv_slot

# 6. Checkbox & Toggle Switch
./run.sh generate --component checkbox \
  --prompt "wood fantasy checkbox, gold trim, rounded corners" \
  --fill-prompt "bright emerald" \
  --out outputs/wood_checkbox

./run.sh generate --component toggle \
  --prompt "dark cyberpunk toggle, slate border, rounded corners" \
  --fill-prompt "neon cyan glowing" \
  --out outputs/cyber_toggle

# 7. Tab (tab_inactive.png + tab_active.png)
./run.sh generate --component tab \
  --prompt "wood fantasy tab, brown fill, gold trim, rounded corners" \
  --out outputs/wood_tab

# 8. Badge / Emblem (shield | medallion | octagon | diamond; empty | full)
./run.sh generate --component badge --shape shield --mode full \
  --prompt "gold royal badge, thick beveled border" \
  --fill-prompt "glossy crimson crystal gem" \
  --out outputs/royal_shield
```

### Single Free-Prompt Generation (Classic Mode)
Omitting `--component` (or passing `--component single`) generates a standalone `64×64` RGBA PNG:

```bash
./run.sh generate \
  --prompt "wooden fantasy panel, gold trim, thick beveled border, ornate corners" \
  --out outputs/wood_panel.png
```

---

## 3. Bootstrapping a Multi-Component Dataset & Training

### Step 1 — Generate the Multi-Component Paired Dataset
Creates paired `64×64` RGBA component sets across all 9 component families (`button`, `frame`, `bar`, `slider`, `slot`, `checkbox`, `toggle`, `tab`, `badge`) with reference links in `data/ui64/metadata.jsonl`:

```bash
./run.sh dataset --out data/ui64 --count 6000 --mode components --seed 42
```

### Step 2 — Train from Scratch or Warm-Start from an Existing v2 Checkpoint
Train a `v3` Reference-Conditioned Rectified-Flow UNet (`~17.80M` params) from scratch:

```bash
./run.sh train \
  --data data/ui64 \
  --epochs 28 \
  --batch-size 24 \
  --lr 3.5e-4 \
  --out checkpoints/ui64_flow.pt
```

Or warm-start upgrade an existing trained `v2` checkpoint cleanly into `v3` (preserving learned materials/colors while adding reference-image & component-part conditioning):

```bash
./run.sh train \
  --data data/ui64 \
  --upgrade-from checkpoints/ui64_flow_v2.pt \
  --epochs 10 \
  --batch-size 24 \
  --lr 2.5e-4 \
  --out checkpoints/ui64_flow.pt
```

---

## 4. Fine-Tuning on Your Own UI PNGs

Place custom `.png` files (with optional `<stem>.txt` prompt sidecars) inside `data/custom/` and resume training:

```bash
./run.sh train \
  --data data/ui64 \
  --custom-dir data/custom \
  --resume checkpoints/ui64_flow.pt \
  --epochs 12 \
  --lr 1.5e-4 \
  --out checkpoints/ui64_flow.pt
```

---

## 5. Running Tests & Repository Hygiene

Run the full unit, multi-component, and GTK 3 smoke test suite:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Generated datasets (`/data/`), trained model weights (`/checkpoints/*.pt`), and sample outputs (`/outputs/`) are excluded in `.gitignore`.
