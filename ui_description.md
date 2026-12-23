# UI Components Specification — PixelAssetStudio (64×64)

The model should clearly distinguish between distinct UI components so that specifying a component type (such as `button`, `frame`, `bar`, `slider`, etc.) produces game-engine-ready `64×64` RGBA pixel-art assets with the exact **states** and **composable parts** required by a 2D UI system.

All generated parts follow these global rules:
- **Canvas**: Strictly `64×64` RGBA with binary alpha (`0` or `255`), maximizing usable texture area (`62×62` active pixels with a clean `1px` transparent outer margin where applicable, unless a part like a slider knob or toggle thumb is intentionally proportioned to fit its paired track).
- **Coherence**: Whenever a component outputs multiple **states** (e.g. Unpressed / Pressed) or multiple **parts** (e.g. Frame + Filling), every generated image in the set must share the same palette, material, border style, corner geometry, pixel scale, and lighting direction.
- **Composability**: Multi-part components align on the exact same `64×64` pixel coordinate space so overlaying Part B onto Part A in a game engine requires zero manual pixel nudging.

---

## Core UI Elements Description

### 1. Buttons

Buttons are interactive triggers with **two required coherent states**:
- **Unpressed (Normal)**: Raised 3D silhouette with a shaded bottom press-ledge, top-left bevel highlight, and bright cap surface.
- **Pressed**: Coherent depressed version of the exact same button—the bottom press-ledge collapses/flattens, the cap shifts down by `2–3px`, the interior darkens slightly, and the top/left bevel inverts into an inset shadow so the click feedback feels tactile.

**Generation requirements**:
- **Prompt inputs**: Single primary style prompt (material, colors, border, corners, finish).
- **Outputs**: Paired `button_unpressed.png` + `button_pressed.png` (both `64×64` RGBA, exact same silhouette width, palette, and corner decorations).
- **Optional future states**: `Hover` (brightened highlight rim) and `Disabled` (desaturated/low-contrast muted tone).

---

### 2. Frames (Panels / Windows)

Frames are container boxes used for dialogs, menus, tooltips, and cards. They support **two modes**:
- **Empty (Hollow)**: Generates **only the outer silhouette, sculpted border, and corner decorations**; the entire interior inside the border is strictly transparent (`alpha = 0`). Ideal for overlaying decorative borders onto portraits, maps, or dynamically tinted backgrounds.
- **Full (Filled)**: Generates both the decorated border **and** an interior fill texture/material.

**Generation requirements**:
- **Prompt inputs**:
  - Primary prompt (border/frame material, border weight, corners, trim color, shading).
  - Mode flag: `empty` vs. `full`.
  - Secondary prompt (used when `full`): describes the interior filling independently (e.g., `"dark wood planks"`, `"aged parchment paper"`, `"brushed navy steel"`, `"glossy pastel pink"`), enabling mixed styles like a *gold ornate frame* with a *dark obsidian stone* interior.
- **Outputs**: `frame_empty.png` (transparent interior) or `frame_full.png` (or optionally separate `frame_border.png` + `frame_fill.png` layers).

---

### 3. Bars (Progress / Health / Mana / XP)

A bar progressively displays a value from `0%` to `100%`, so it must be generated as **two aligned, composable parts** (rather than a single baked static percentage):
- **Bar Frame (Casing + Empty Trough)**: The outer decorated border and dark recessed empty background channel (optionally with subtle segment ticks or hollow transparent interior if overlaid on top).
- **Bar Filling**: The inner progress fill texture (glossy highlight band, shading ramp, optional segments/glow) masked cleanly to the exact interior bounds of the paired Bar Frame so the game engine can clip/scale it from `0%` to `100%` without overlapping the frame border.

**Generation requirements**:
- **Prompt inputs**:
  - Primary prompt for the bar frame/casing style.
  - Secondary prompt (or color/style clause) for the filling (e.g., `"glowing crimson liquid"`, `"segmented emerald energy"`, `"icy cyan crystal"`).
- **Outputs**: Paired `bar_frame.png` + `bar_fill.png` (strictly aligned on `64×64` coordinates).

---

### 4. Sliders

Sliders let the player drag a value continuously along a rail. Like Bars, a slider requires **coherent composable parts** that share one theme and scale cleanly together:
- **Slider Track (Rail)**: The horizontal recessed channel/groove the handle travels along (full width inside `64×64`, vertically centered).
- **Slider Fill** *(optional)*: The highlighted active rail texture (matching the track's inner groove height) rendered to the left of the handle.
- **Slider Handle (Thumb / Knob)**: The centered draggable knob/emblem (e.g., beveled square, circular gem, or wooden peg) proportioned to sit crisply over the Track's height.

**Generation requirements**:
- **Prompt inputs**: Primary style prompt (plus optional accent color for the active fill and knob).
- **Outputs**: Paired `slider_track.png`, `slider_handle.png` (and optional `slider_fill.png`).

---

### 5. Inventory / Equipment Slots

Slots are dedicated square or chamfered item sockets used in inventories, hotbars, and crafting grids. They need **two coherent states**:
- **Default (Unselected)**: Deeply recessed dark interior socket with strong top-left inner cast shadow, subtle bottom-right bounce rim, and optional low-contrast center watermark/reticle so an item icon reads clearly on top.
- **Selected (Focused / Equipped)**: Exact same slot geometry and texture, with an energized/brightened border highlight, glowing inner rim, or highlighted corner brackets to indicate active selection.

**Generation requirements**:
- **Prompt inputs**: Primary style prompt + optional selection highlight accent color.
- **Outputs**: Paired `slot_default.png` + `slot_selected.png` (optional future state: `slot_locked.png`).

---

### 6. Checkboxes & Toggle Switches

Binary on/off controls for settings menus and filters, requiring **two coherent states**:
- **Off / Unchecked**: Recessed empty box (for checkboxes) or track with the thumb positioned on the left and muted fill (for toggle switches).
- **On / Checked**: Exact same outer frame with a crisp pixel-art checkmark/gem/lit indicator inside (checkbox) or the thumb shifted to the right with an active accent fill (toggle switch).

**Generation requirements**:
- **Prompt inputs**: Primary style prompt + variant (`checkbox` or `toggle`) + active accent color.
- **Outputs**: Paired `checkbox_off.png` + `checkbox_on.png` (or `toggle_off.png` + `toggle_on.png`).

---

### 7. Tabs

Menu section headers attached to the top edge of a Frame/Window, requiring **two coherent states**:
- **Inactive (Unselected)**: Slightly recessed, darker tone, closed bottom border separating it from the panel below.
- **Active (Selected)**: Raised slightly (`1–2px` taller at the top), brighter interior matching the parent Frame's fill, and an open/blended bottom edge so it seamlessly merges with the Frame underneath.

**Generation requirements**:
- **Prompt inputs**: Primary style prompt matching the target menu/frame.
- **Outputs**: Paired `tab_inactive.png` + `tab_active.png`.

---

### 8. Badges & Emblems

Non-rectangular decorative UI containers (`shield`, `medallion`/circle, `octagon`, `diamond`) used for player portraits, ranks, currency icons, or skill frames. Like Frames, they support **two modes**:
- **Empty (Bezel Only)**: Only the shaped outer rim and corner/edge ornaments with a transparent center (`alpha = 0`) for framing portraits or custom icons.
- **Full**: Outer rim plus a styled interior fill (from a secondary filling prompt) such as a faceted gem, brushed metal crest, or glossy enamel face.

**Generation requirements**:
- **Prompt inputs**: Shape + primary border prompt + `empty`/`full` mode (+ secondary filling prompt when `full`).
- **Outputs**: `badge_empty.png` or `badge_full.png`.

---

## Optional Future Components (Nice-to-Have)

If needed later for more complex menus, the same multi-part pattern extends naturally to:
- **Scrollbars**: Coherent `scrollbar_track.png` (recessed channel) + `scrollbar_thumb.png` (draggable grip cap).
- **Text Input Fields**: Recessed typing container with `input_unfocused.png` and `input_focused.png` (accent border glow).
- **Title Banners & Dividers**: Decorative `banner.png` (ribbon/plaque header) and `divider.png` (ornamental horizontal separator) matched to the active UI theme.
