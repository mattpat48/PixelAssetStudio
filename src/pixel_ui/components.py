"""Authoritative specification registry for 64x64 multi-state and multi-part UI components."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Tuple

# Canonical neural conditioning part/state IDs (0 = legacy / free-form single UI asset).
PART_TYPES: Tuple[str, ...] = (
    "generic",
    "button_unpressed",
    "button_pressed",
    "frame_empty",
    "frame_fill",
    "frame_full",
    "bar_frame",
    "bar_fill",
    "slider_track",
    "slider_fill",
    "slider_handle",
    "slot_default",
    "slot_selected",
    "checkbox_off",
    "checkbox_on",
    "toggle_off",
    "toggle_on",
    "tab_inactive",
    "tab_active",
    "badge_empty",
    "badge_fill",
    "badge_full",
)

PART_TYPE_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(PART_TYPES)}
ID_TO_PART_TYPE: Dict[int, str] = {idx: name for idx, name in enumerate(PART_TYPES)}

# Parts that are intentionally left-right asymmetric (must not have horizontal symmetry forced).
ASYMMETRIC_PARTS = frozenset({"checkbox_on", "toggle_off", "toggle_on"})

BADGE_SHAPES: Tuple[str, ...] = ("shield", "medallion", "octagon", "diamond")
BADGE_SHAPE_ALIASES: Dict[str, str] = {
    "circle": "medallion",
    "circular": "medallion",
    "round": "medallion",
    "medal": "medallion",
    "disc": "medallion",
    "disk": "medallion",
    "hex": "octagon",
    "hexagon": "octagon",
    "rhombus": "diamond",
    "lozenge": "diamond",
    "crest": "shield",
}
FILL_MODES: Tuple[str, ...] = ("full", "empty")

COMPONENT_TYPES: Tuple[str, ...] = (
    "button",
    "frame",
    "bar",
    "slider",
    "slot",
    "checkbox",
    "toggle",
    "tab",
    "badge",
    "single",
)

COMPONENT_ALIASES: Dict[str, str] = {
    "panel": "frame",
    "window": "frame",
    "dialog": "frame",
    "dialogue": "frame",
    "btn": "button",
    "buttons": "button",
    "frames": "frame",
    "panels": "frame",
    "bars": "bar",
    "meter": "bar",
    "gauge": "bar",
    "progress": "bar",
    "healthbar": "bar",
    "sliders": "slider",
    "slots": "slot",
    "inventory": "slot",
    "socket": "slot",
    "checkboxes": "checkbox",
    "check": "checkbox",
    "switch": "toggle",
    "switches": "toggle",
    "toggles": "toggle",
    "tabs": "tab",
    "badges": "badge",
    "emblem": "badge",
    "emblems": "badge",
    "crest": "badge",
    "free": "single",
    "auto": "single",
}


@dataclass(frozen=True)
class ComponentDefinition:
    name: str
    display_name: str
    supports_mode: bool = False
    supports_shape: bool = False
    supports_secondary_prompt: bool = False
    secondary_label: str = "Secondary Prompt:"
    secondary_placeholder: str = ""
    default_primary_prompt: str = ""
    default_secondary_prompt: str = ""
    part_labels: Tuple[Tuple[str, str], ...] = ()
    has_composite_preview: bool = False


COMPONENT_SPECS: Dict[str, ComponentDefinition] = {
    "button": ComponentDefinition(
        name="button",
        display_name="Button (Unpressed / Pressed)",
        supports_secondary_prompt=False,
        default_primary_prompt="pastel pink glossy button, cream border, rounded corners",
        part_labels=(
            ("button_unpressed", "Unpressed"),
            ("button_pressed", "Pressed"),
        ),
    ),
    "frame": ComponentDefinition(
        name="frame",
        display_name="Frame / Panel (Empty / Full)",
        supports_mode=True,
        supports_secondary_prompt=True,
        secondary_label="Interior Fill Prompt (Full mode):",
        secondary_placeholder="e.g. dark obsidian stone, aged parchment paper, dark wood planks",
        default_primary_prompt="gold ornate frame, thick beveled border, ornate corners",
        default_secondary_prompt="dark obsidian stone",
        part_labels=(
            ("frame_full", "Full"),
            ("frame_empty", "Empty (Hollow)"),
            ("frame_border", "Border Layer"),
            ("frame_fill", "Fill Layer"),
        ),
    ),
    "bar": ComponentDefinition(
        name="bar",
        display_name="Bar (Frame + Filling)",
        supports_secondary_prompt=True,
        secondary_label="Bar Filling Prompt:",
        secondary_placeholder="e.g. glowing crimson liquid, segmented emerald energy, icy cyan crystal",
        default_primary_prompt="iron fantasy bar frame, gold trim, thick beveled border",
        default_secondary_prompt="glowing crimson glossy liquid",
        part_labels=(
            ("bar_frame", "Bar Frame"),
            ("bar_fill", "Bar Fill"),
        ),
        has_composite_preview=True,
    ),
    "slider": ComponentDefinition(
        name="slider",
        display_name="Slider (Track + Fill + Handle)",
        supports_secondary_prompt=True,
        secondary_label="Active Fill & Knob Accent:",
        secondary_placeholder="e.g. glowing cyan neon, emerald gem, gold trim",
        default_primary_prompt="dark iron slider, slate beveled border, riveted corners",
        default_secondary_prompt="glowing cyan crystal",
        part_labels=(
            ("slider_track", "Track"),
            ("slider_fill", "Active Fill"),
            ("slider_handle", "Handle / Knob"),
        ),
        has_composite_preview=True,
    ),
    "slot": ComponentDefinition(
        name="slot",
        display_name="Inventory Slot (Default / Selected)",
        supports_secondary_prompt=True,
        secondary_label="Selection Highlight Accent:",
        secondary_placeholder="e.g. glowing gold, neon cyan, bright emerald",
        default_primary_prompt="stone fantasy slot, dark slate trim, thick beveled border",
        default_secondary_prompt="glowing gold",
        part_labels=(
            ("slot_default", "Default"),
            ("slot_selected", "Selected"),
        ),
    ),
    "checkbox": ComponentDefinition(
        name="checkbox",
        display_name="Checkbox (Off / On)",
        supports_secondary_prompt=True,
        secondary_label="Checkmark Accent Color:",
        secondary_placeholder="e.g. bright emerald, glowing cyan, gold",
        default_primary_prompt="wood fantasy checkbox, gold trim, thick beveled border",
        default_secondary_prompt="bright emerald glowing",
        part_labels=(
            ("checkbox_off", "Off (Unchecked)"),
            ("checkbox_on", "On (Checked)"),
        ),
    ),
    "toggle": ComponentDefinition(
        name="toggle",
        display_name="Toggle Switch (Off / On)",
        supports_secondary_prompt=True,
        secondary_label="Active Track Accent:",
        secondary_placeholder="e.g. neon cyan, bright emerald, pastel pink",
        default_primary_prompt="minimal dark charcoal toggle, slate border, rounded corners",
        default_secondary_prompt="glowing emerald",
        part_labels=(
            ("toggle_off", "Off (Left)"),
            ("toggle_on", "On (Right)"),
        ),
    ),
    "tab": ComponentDefinition(
        name="tab",
        display_name="Tab (Inactive / Active)",
        supports_secondary_prompt=False,
        default_primary_prompt="wood fantasy tab, brown fill, gold trim, thick beveled border",
        part_labels=(
            ("tab_inactive", "Inactive"),
            ("tab_active", "Active"),
        ),
    ),
    "badge": ComponentDefinition(
        name="badge",
        display_name="Badge / Emblem (Empty / Full)",
        supports_mode=True,
        supports_shape=True,
        supports_secondary_prompt=True,
        secondary_label="Interior Fill Prompt (Full mode):",
        secondary_placeholder="e.g. glossy crimson gem, brushed navy metal, icy cyan crystal",
        default_primary_prompt="gold royal badge, thick beveled border, ornate corners",
        default_secondary_prompt="glossy crimson crystal gem",
        part_labels=(
            ("badge_full", "Full"),
            ("badge_empty", "Empty (Bezel)"),
            ("badge_border", "Bezel Layer"),
            ("badge_fill", "Fill Layer"),
        ),
    ),
    "single": ComponentDefinition(
        name="single",
        display_name="Free Prompt (Single 64x64)",
        supports_secondary_prompt=False,
        default_primary_prompt="wooden fantasy panel, gold trim, thick beveled border, ornate corners",
        part_labels=(("asset", "Asset"),),
    ),
}

COMPONENT_SAMPLE_PRESETS: List[Tuple[str, str, str, str, str, str]] = [
    # (label, component, mode, shape, primary_prompt, secondary_prompt)
    (
        "Button — Pastel Pink Glossy",
        "button",
        "full",
        "shield",
        "pastel pink glossy button, cream border, rounded corners",
        "",
    ),
    (
        "Button — Wooden RPG Beveled",
        "button",
        "full",
        "shield",
        "wood fantasy button, brown fill, gold trim, thick beveled border, riveted corners",
        "",
    ),
    (
        "Frame (Full) — Gold Ornate + Obsidian Stone",
        "frame",
        "full",
        "shield",
        "gold royal frame, thick beveled border, ornate corners",
        "dark obsidian stone",
    ),
    (
        "Frame (Full) — Wood + Aged Parchment",
        "frame",
        "full",
        "shield",
        "wood fantasy frame, thick beveled border, riveted corners",
        "aged parchment paper, cream",
    ),
    (
        "Frame (Empty) — Hollow Cyberpunk Neon Cyan",
        "frame",
        "empty",
        "shield",
        "cyberpunk neon frame, cyan glowing border, chamfered corners",
        "",
    ),
    (
        "Bar — Iron Fantasy HP (Crimson Liquid)",
        "bar",
        "full",
        "shield",
        "iron fantasy bar frame, gold trim, thick beveled border",
        "glowing crimson glossy liquid",
    ),
    (
        "Bar — Cyberpunk Mana (Icy Cyan Crystal)",
        "bar",
        "full",
        "shield",
        "dark cyberpunk bar frame, violet neon border, chamfered corners",
        "icy cyan crystal glowing",
    ),
    (
        "Slider — Riveted Steel + Cyan Active Rail",
        "slider",
        "full",
        "shield",
        "iron dark slider, slate thick beveled border, riveted corners",
        "glowing cyan crystal",
    ),
    (
        "Slot — Stone Inventory + Gold Selection",
        "slot",
        "full",
        "shield",
        "stone fantasy slot, dark slate trim, thick beveled border, chamfered corners",
        "glowing gold",
    ),
    (
        "Checkbox — Wood Fantasy + Emerald Check",
        "checkbox",
        "full",
        "shield",
        "wood fantasy checkbox, gold trim, thick beveled border",
        "bright emerald glowing",
    ),
    (
        "Toggle — Dark Cyberpunk + Neon Cyan",
        "toggle",
        "full",
        "shield",
        "cyberpunk dark toggle, slate border, rounded corners",
        "neon cyan glowing",
    ),
    (
        "Tab — Wood & Gold RPG Menu",
        "tab",
        "full",
        "shield",
        "wood fantasy tab, brown fill, gold trim, thick beveled border, rounded corners",
        "",
    ),
    (
        "Badge (Full) — Gold Shield + Crimson Gem",
        "badge",
        "full",
        "shield",
        "gold royal badge, thick beveled border, ornate corners",
        "glossy crimson crystal gem",
    ),
    (
        "Badge (Empty) — Silver Medallion Bezel",
        "badge",
        "empty",
        "medallion",
        "silver iron badge, thin beveled border, ornate corners",
        "",
    ),
]


def normalize_badge_shape(shape: Optional[str]) -> str:
    """Resolve user-supplied badge shape/alias (e.g. 'circle' -> 'medallion') into `BADGE_SHAPES`."""
    if not shape:
        return "shield"
    key = shape.strip().lower().replace("-", "_").replace(" ", "_")
    key = BADGE_SHAPE_ALIASES.get(key, key)
    if key not in BADGE_SHAPES:
        valid = ", ".join(BADGE_SHAPES)
        raise ValueError(f"Unsupported badge shape {shape!r}; expected one of: {valid} (or alias 'circle')")
    return key


def normalize_component_name(component: Optional[str], variant: Optional[str] = None) -> str:
    """Resolve user-supplied component name/alias into a canonical key in `COMPONENT_TYPES`."""
    if not component:
        return "single"
    key = component.strip().lower().replace("-", "_").replace(" ", "_")
    key = COMPONENT_ALIASES.get(key, key)
    if key in ("checkbox", "toggle") and variant:
        v = variant.strip().lower().replace("-", "_").replace(" ", "_")
        if v in ("toggle", "switch"):
            return "toggle"
        if v in ("checkbox", "check"):
            return "checkbox"
    if key not in COMPONENT_SPECS:
        valid = ", ".join(COMPONENT_TYPES)
        raise ValueError(f"Unsupported component {component!r}; expected one of: {valid}")
    return key


def resolve_part_id(part_type: Optional[str | int]) -> int:
    """Resolve a canonical part name or integer ID into a valid index in `PART_TYPES`."""
    if part_type is None:
        return 0
    if isinstance(part_type, int):
        if 0 <= part_type < len(PART_TYPES):
            return part_type
        raise ValueError(f"part_id ({part_type}) out of range [0, {len(PART_TYPES) - 1}]")
    key = str(part_type).strip().lower()
    if key not in PART_TYPE_TO_ID:
        raise ValueError(f"Unknown part_type {part_type!r}; expected one of {PART_TYPES}")
    return PART_TYPE_TO_ID[key]


_CAPTION_WORD_RE = re.compile(r"[a-z0-9]+")


def infer_part_type_from_caption(caption: str) -> str:
    """Infer a best-effort canonical `part_type` for unannotated custom PNGs using whole-word matching."""
    text = (caption or "").lower()
    words = set(_CAPTION_WORD_RE.findall(text))
    if not words:
        return "generic"

    if words & {"slider", "sliders"}:
        if words & {"handle", "knob", "thumb"}:
            return "slider_handle"
        if words & {"fill", "filling", "groove"}:
            return "slider_fill"
        return "slider_track"
    if words & {"toggle", "toggles", "switch", "switches"}:
        if (words & {"on", "active"}) and not (words & {"off", "inactive"}):
            return "toggle_on"
        return "toggle_off"
    if (words & {"checkbox", "checkboxes"}) or ({"check", "box"} <= words):
        if (words & {"checked", "checkmark", "on", "active"}) and not (words & {"unchecked", "off"}):
            return "checkbox_on"
        return "checkbox_off"
    if words & {"tab", "tabs"}:
        if ("active" in words) and ("inactive" not in words):
            return "tab_active"
        return "tab_inactive"
    if words & {"bar", "bars", "meter", "gauge", "healthbar", "manabar", "progressbar"}:
        if words & {"filling", "fill"} and not (words & {"frame", "trough", "empty", "casing"}):
            return "bar_fill"
        if words & {"trough", "empty", "frame", "casing"}:
            return "bar_frame"
        return "generic"
    if words & {"badge", "badges", "emblem", "emblems", "shield", "medallion", "octagon", "diamond"}:
        if words & {"empty", "hollow", "bezel"}:
            return "badge_empty"
        return "badge_full"
    if words & {"slot", "slots", "socket", "inventory"}:
        if (words & {"selected", "equipped", "focused"}) and not (words & {"unselected", "default"}):
            return "slot_selected"
        return "slot_default"
    if words & {"button", "buttons", "btn"}:
        if (words & {"pressed", "depressed", "clicked"}) and not (words & {"unpressed", "normal", "released"}):
            return "button_pressed"
        return "button_unpressed"
    if words & {"panel", "panels", "frame", "frames", "window"}:
        if words & {"empty", "hollow"}:
            return "frame_empty"
        return "frame_full"
    return "generic"
