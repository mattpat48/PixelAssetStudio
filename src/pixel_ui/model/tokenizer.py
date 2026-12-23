"""Synonym-aware, phrase/hex-normalizing, typo-resilient tokenizer for 64x64 UI style prompts."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2

# Canonical 20 rendered pixel-art base RGB hues for perceptual #hex / rgb(...) color matching.
_CANONICAL_COLOR_RGB: Tuple[Tuple[str, Tuple[int, int, int]], ...] = (
    ("pink", (244, 132, 176)),
    ("cream", (246, 232, 202)),
    ("gold", (238, 184, 48)),
    ("crimson", (200, 46, 68)),
    ("emerald", (46, 182, 108)),
    ("cyan", (52, 216, 236)),
    ("violet", (150, 90, 228)),
    ("brown", (142, 86, 48)),
    ("slate", (106, 120, 142)),
    ("blue", (58, 124, 224)),
    ("navy", (38, 56, 112)),
    ("mint", (132, 230, 184)),
    ("amber", (234, 146, 42)),
    ("orange", (238, 112, 48)),
    ("lavender", (188, 156, 238)),
    ("teal", (40, 158, 166)),
    ("coral", (242, 116, 106)),
    ("white", (236, 240, 248)),
    ("charcoal", (50, 54, 66)),
    ("magenta", (226, 64, 170)),
)

# Curated core vocabulary covering UI widgets, materials, colors, borders, corners, finishes, and modifiers.
CURATED_TOKENS: Tuple[str, ...] = (
    PAD_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    # Widget categories & sub-shapes
    "panel",
    "frame",
    "button",
    "slot",
    "badge",
    "bar",
    "card",
    "banner",
    "tab",
    "orb",
    "meter",
    "shield",
    "medallion",
    "diamond",
    "octagon",
    "pill",
    "square",
    "wide",
    "compact",
    "circle",
    "icon",
    # Materials & themes
    "wood",
    "stone",
    "gold",
    "iron",
    "steel",
    "metal",
    "silver",
    "bronze",
    "copper",
    "pastel",
    "gelato",
    "candy",
    "cyberpunk",
    "neon",
    "tech",
    "minimal",
    "flat",
    "clean",
    "modern",
    "crystal",
    "ice",
    "glass",
    "obsidian",
    "dark",
    "shadow",
    "parchment",
    "paper",
    "scroll",
    "fantasy",
    "retro",
    "arcade",
    "royal",
    "ancient",
    "gothic",
    "cozy",
    "cute",
    # Colors (20+ named primary & accent hues)
    "pink",
    "cream",
    "crimson",
    "red",
    "emerald",
    "green",
    "mint",
    "lime",
    "cyan",
    "blue",
    "navy",
    "cobalt",
    "sky",
    "violet",
    "purple",
    "lavender",
    "magenta",
    "brown",
    "tan",
    "beige",
    "amber",
    "orange",
    "peach",
    "yellow",
    "slate",
    "gray",
    "white",
    "black",
    "charcoal",
    "teal",
    "coral",
    "ivory",
    # Structural parts & details
    "trim",
    "border",
    "outline",
    "edge",
    "fill",
    "center",
    "inner",
    "outer",
    "corner",
    "corners",
    "header",
    "divider",
    "gem",
    "gems",
    "rivets",
    "bracket",
    # Corner & border styles
    "sharp",
    "rounded",
    "chamfered",
    "beveled",
    "ornate",
    "riveted",
    "thin",
    "thick",
    "double",
    "heavy",
    "slim",
    # Shading, surface finishes & pixel density
    "glossy",
    "shiny",
    "matte",
    "soft",
    "glowing",
    "glow",
    "recessed",
    "inset",
    "raised",
    "embossed",
    "textured",
    "grain",
    "striped",
    "segmented",
    "chunky",
    "crisp",
    "pixel",
    "ui",
    # Tone modifiers & relational connectors
    "light",
    "bright",
    "deep",
    "warm",
    "cool",
    "muted",
    "vibrant",
    "solid",
    "hollow",
    "full",
    "half",
    "with",
    "and",
    "on",
    "in",
    "no",
    "without",
    # Multi-component UI types, states & composable parts (v3)
    "slider",
    "track",
    "rail",
    "handle",
    "knob",
    "thumb",
    "groove",
    "checkbox",
    "toggle",
    "switch",
    "checked",
    "unchecked",
    "checkmark",
    "off",
    "unpressed",
    "pressed",
    "empty",
    "trough",
    "filling",
    "casing",
    "selected",
    "unselected",
    "active",
    "inactive",
    "bezel",
    "default",
    "liquid",
    "energy",
)

# Synonym normalization so varied free-form user prompts align with canonical trained tokens.
DEFAULT_SYNONYMS: Dict[str, str] = {
    # Widgets — Panels, Windows, HUDs, Cards
    "dialog": "panel",
    "dialogue": "panel",
    "window": "panel",
    "box": "panel",
    "popup": "panel",
    "modal": "panel",
    "tooltip": "panel",
    "toast": "panel",
    "notification": "panel",
    "alert": "panel",
    "hud": "panel",
    "container": "panel",
    "menu": "panel",
    "plate": "panel",
    "board": "panel",
    "placard": "panel",
    "plaque": "panel",
    "signboard": "panel",
    "nameplate": "panel",
    "textbox": "panel",
    "chatbox": "panel",
    "dialoguebox": "panel",
    "windowframe": "panel",
    "backdrop": "panel",
    "pane": "panel",
    "frame": "panel",
    "card": "panel",
    "banner": "panel",
    "framing": "panel",
    # Widgets — Buttons, Tabs, Toggles & Checkboxes
    "btn": "button",
    "cta": "button",
    "keycap": "button",
    "pushbutton": "button",
    "clickable": "button",
    "trigger": "button",
    "switch": "toggle",
    "capsule": "pill",
    "pillbox": "pill",
    "oval": "pill",
    # Widgets — Slots, Sockets & Inputs
    "socket": "slot",
    "inventory": "slot",
    "cell": "slot",
    "holder": "slot",
    "pocket": "slot",
    "quickslot": "slot",
    "hotkey": "slot",
    "input": "slot",
    "inputbox": "slot",
    "textfield": "slot",
    "dropdown": "slot",
    "stash": "slot",
    "compartment": "slot",
    "tray": "slot",
    "well": "slot",
    # Widgets — Badges, Medallions, Shields, Octagons & Diamonds
    "emblem": "badge",
    "crest": "badge",
    "insignia": "badge",
    "achievement": "badge",
    "trophy": "badge",
    "award": "badge",
    "rank": "badge",
    "stamp": "badge",
    "sticker": "badge",
    "orb": "badge",
    "icon": "badge",
    "medal": "medallion",
    "circle": "medallion",
    "circular": "medallion",
    "coin": "medallion",
    "token": "medallion",
    "avatar": "medallion",
    "portrait": "medallion",
    "ring": "medallion",
    "seal": "medallion",
    "disc": "medallion",
    "disk": "medallion",
    "roundel": "medallion",
    "octagonal": "octagon",
    "hex": "octagon",
    "hexagon": "octagon",
    "hexagonal": "octagon",
    "rhombus": "diamond",
    "lozenge": "diamond",
    "gemstone": "diamond",
    "jewel": "diamond",
    "rune": "diamond",
    "sigil": "diamond",
    "aegis": "shield",
    "buckler": "shield",
    "heraldic": "shield",
    "escutcheon": "shield",
    # Widgets — Bars, Meters & Gauges
    "gauge": "bar",
    "meter": "bar",
    "metre": "bar",
    "healthbar": "bar",
    "lifebar": "bar",
    "hpbar": "bar",
    "manabar": "bar",
    "mpbar": "bar",
    "xpbar": "bar",
    "expbar": "bar",
    "energybar": "bar",
    "powerbar": "bar",
    "shieldbar": "bar",
    "loadingbar": "bar",
    "castbar": "bar",
    "progressbar": "bar",
    "progress": "bar",
    "health": "bar",
    "mana": "bar",
    "stamina": "bar",
    "scrollbar": "bar",
    "tracker": "bar",
    "indicator": "bar",
    # Component parts & states
    "knob": "handle",
    "rail": "track",
    "normal": "unpressed",
    "released": "unpressed",
    "equipped": "selected",
    "check": "checkmark",
    # Materials & Themes
    "wooden": "wood",
    "oak": "wood",
    "plank": "wood",
    "timber": "wood",
    "mahogany": "wood",
    "pine": "wood",
    "birch": "wood",
    "cedar": "wood",
    "teak": "wood",
    "bamboo": "wood",
    "bark": "wood",
    "lumber": "wood",
    "woody": "wood",
    "rock": "stone",
    "rocky": "stone",
    "stony": "stone",
    "granite": "stone",
    "marble": "stone",
    "cobble": "stone",
    "cobblestone": "stone",
    "brick": "stone",
    "masonry": "stone",
    "basalt": "stone",
    "concrete": "stone",
    "cement": "stone",
    "clay": "stone",
    "ceramic": "stone",
    "porcelain": "stone",
    "golden": "gold",
    "gilded": "gold",
    "gilt": "gold",
    "brass": "gold",
    "bullion": "gold",
    "auric": "gold",
    "goldish": "gold",
    "bronze": "amber",
    "copper": "orange",
    "metal": "iron",
    "metallic": "iron",
    "steel": "iron",
    "titanium": "iron",
    "alloy": "iron",
    "armor": "iron",
    "armour": "iron",
    "forged": "iron",
    "anvil": "iron",
    "chainmail": "iron",
    "silver": "white",
    "chrome": "white",
    "platinum": "white",
    "medieval": "fantasy",
    "rpg": "fantasy",
    "magical": "fantasy",
    "magic": "fantasy",
    "dungeon": "fantasy",
    "elven": "fantasy",
    "dwarven": "fantasy",
    "ancient": "fantasy",
    "aged": "fantasy",
    "knight": "fantasy",
    "castle": "fantasy",
    "quest": "fantasy",
    "mythic": "fantasy",
    "enchanted": "fantasy",
    "regal": "royal",
    "imperial": "royal",
    "noble": "royal",
    "kingly": "royal",
    "luxury": "royal",
    "luxurious": "royal",
    "gothic": "obsidian",
    "shadow": "dark",
    "shadowy": "dark",
    "dim": "dark",
    "gloomy": "dark",
    "scifi": "cyberpunk",
    "futuristic": "cyberpunk",
    "cyber": "cyberpunk",
    "cybernetic": "cyberpunk",
    "tech": "cyberpunk",
    "arcade": "cyberpunk",
    "digital": "cyberpunk",
    "mecha": "cyberpunk",
    "mech": "cyberpunk",
    "starship": "cyberpunk",
    "galactic": "cyberpunk",
    "hologram": "neon",
    "holographic": "neon",
    "laser": "neon",
    "fluorescent": "neon",
    "sweet": "pastel",
    "candy": "pastel",
    "cozy": "pastel",
    "cute": "pastel",
    "icecream": "gelato",
    "kawaii": "pastel",
    "chibi": "pastel",
    "macaron": "pastel",
    "marshmallow": "pastel",
    "frosting": "pastel",
    "cupcake": "pastel",
    "sherbet": "gelato",
    "sorbet": "gelato",
    "creamy": "cream",
    "minimalist": "minimal",
    "simple": "minimal",
    "clean": "minimal",
    "modern": "minimal",
    "sleek": "minimal",
    "flatdesign": "minimal",
    "neumorphic": "minimal",
    "crystalline": "crystal",
    "glass": "crystal",
    "quartz": "crystal",
    "prism": "crystal",
    "acrylic": "crystal",
    "translucent": "crystal",
    "transparent": "crystal",
    "opal": "crystal",
    "icy": "ice",
    "frozen": "ice",
    "frost": "ice",
    "frosty": "ice",
    "glacier": "ice",
    "ebony": "obsidian",
    "volcanic": "obsidian",
    "void": "obsidian",
    "onyx": "obsidian",
    "abyssal": "obsidian",
    "vellum": "parchment",
    "paper": "parchment",
    "scroll": "parchment",
    "papyrus": "parchment",
    "manuscript": "parchment",
    "linen": "parchment",
    "canvas": "parchment",
    "leather": "brown",
    "retro": "chunky",
    # Colors (always map onto the 20 rendered canonical hues)
    "red": "crimson",
    "reddish": "crimson",
    "ruby": "crimson",
    "scarlet": "crimson",
    "maroon": "crimson",
    "burgundy": "crimson",
    "cherry": "crimson",
    "carmine": "crimson",
    "vermilion": "crimson",
    "garnet": "crimson",
    "claret": "crimson",
    "wine": "crimson",
    "blood": "crimson",
    "rose": "pink",
    "rosy": "pink",
    "pinkish": "pink",
    "strawberry": "pink",
    "bubblegum": "pink",
    "blush": "pink",
    "sakura": "pink",
    "carnation": "pink",
    "vanilla": "cream",
    "milk": "cream",
    "milky": "cream",
    "eggshell": "cream",
    "beige": "cream",
    "ivory": "cream",
    "sand": "cream",
    "sandy": "cream",
    "khaki": "cream",
    "oat": "cream",
    "oatmeal": "cream",
    "alabaster": "cream",
    "champagne": "cream",
    "ecru": "cream",
    "bisque": "cream",
    "green": "emerald",
    "greenish": "emerald",
    "jade": "emerald",
    "forest": "emerald",
    "olive": "emerald",
    "moss": "emerald",
    "mossy": "emerald",
    "viridian": "emerald",
    "malachite": "emerald",
    "shamrock": "emerald",
    "clover": "emerald",
    "spruce": "emerald",
    "lime": "mint",
    "sage": "mint",
    "pistachio": "mint",
    "seafoam": "mint",
    "chartreuse": "mint",
    "celadon": "mint",
    "matcha": "mint",
    "aqua": "cyan",
    "aquamarine": "cyan",
    "sky": "cyan",
    "skyblue": "cyan",
    "iceblue": "cyan",
    "babyblue": "cyan",
    "azure": "cyan",
    "electric": "cyan",
    "turquoise": "teal",
    "verdigris": "teal",
    "peacock": "teal",
    "sapphire": "blue",
    "cobalt": "blue",
    "cerulean": "blue",
    "ultramarine": "blue",
    "cornflower": "blue",
    "denim": "blue",
    "bluish": "blue",
    "indigo": "navy",
    "midnightblue": "navy",
    "midnight": "dark",
    "purple": "violet",
    "purplish": "violet",
    "amethyst": "violet",
    "plum": "violet",
    "orchid": "violet",
    "grape": "violet",
    "eggplant": "violet",
    "aubergine": "violet",
    "iris": "violet",
    "lilac": "lavender",
    "mauve": "lavender",
    "wisteria": "lavender",
    "heather": "lavender",
    "periwinkle": "lavender",
    "fuchsia": "magenta",
    "cerise": "magenta",
    "hotpink": "magenta",
    "berry": "magenta",
    "mulberry": "magenta",
    "cocoa": "brown",
    "chocolate": "brown",
    "walnut": "brown",
    "chestnut": "brown",
    "tan": "brown",
    "brownish": "brown",
    "sienna": "brown",
    "umber": "brown",
    "sepia": "brown",
    "mocha": "brown",
    "coffee": "brown",
    "espresso": "brown",
    "hazel": "brown",
    "honey": "amber",
    "ochre": "amber",
    "ocher": "amber",
    "caramel": "amber",
    "butterscotch": "amber",
    "topaz": "amber",
    "tangerine": "orange",
    "mandarin": "orange",
    "pumpkin": "orange",
    "terracotta": "orange",
    "rust": "orange",
    "rusty": "orange",
    "persimmon": "orange",
    "peach": "coral",
    "peachy": "coral",
    "apricot": "coral",
    "salmon": "coral",
    "flamingo": "coral",
    "watermelon": "coral",
    "raspberry": "coral",
    "yellow": "gold",
    "yellowish": "gold",
    "lemon": "gold",
    "sunflower": "gold",
    "marigold": "gold",
    "mustard": "gold",
    "canary": "gold",
    "saffron": "gold",
    "citrine": "gold",
    "butter": "gold",
    "gray": "slate",
    "grey": "slate",
    "grayish": "slate",
    "greyish": "slate",
    "ash": "slate",
    "pewter": "slate",
    "smoke": "slate",
    "smoky": "slate",
    "nickel": "slate",
    "gunmetal": "charcoal",
    "soot": "charcoal",
    "black": "charcoal",
    "blackish": "charcoal",
    "jet": "charcoal",
    "graphite": "charcoal",
    "carbon": "charcoal",
    "anthracite": "charcoal",
    "pitch": "charcoal",
    "ink": "charcoal",
    "raven": "charcoal",
    "snow": "white",
    "snowy": "white",
    "pearl": "white",
    "pearly": "white",
    "chalk": "white",
    "whitish": "white",
    # Corners, Borders, Finishes & Interactive States
    "outline": "border",
    "outlined": "border",
    "bordered": "border",
    "edge": "border",
    "rimmed": "border",
    "rim": "border",
    "edged": "border",
    "trimmed": "trim",
    "filled": "fill",
    "interior": "fill",
    "background": "fill",
    "centre": "center",
    "corner": "corners",
    "gem": "ornate",
    "gems": "ornate",
    "bracket": "ornate",
    "brackets": "ornate",
    "round": "rounded",
    "curved": "rounded",
    "smooth": "rounded",
    "angled": "chamfered",
    "cut": "chamfered",
    "clipped": "chamfered",
    "notched": "chamfered",
    "notch": "chamfered",
    "mitered": "chamfered",
    "mitred": "chamfered",
    "pointy": "sharp",
    "squared": "sharp",
    "boxy": "sharp",
    "rectangular": "sharp",
    "bevel": "beveled",
    "bevelled": "beveled",
    "chiseled": "beveled",
    "chiselled": "beveled",
    "sculpted": "beveled",
    "faceted": "beveled",
    "molded": "beveled",
    "extruded": "beveled",
    "3d": "beveled",
    "raised": "beveled",
    "embossed": "beveled",
    "fancy": "ornate",
    "decorated": "ornate",
    "decorative": "ornate",
    "filigree": "ornate",
    "baroque": "ornate",
    "jewelled": "ornate",
    "jeweled": "ornate",
    "engraved": "ornate",
    "scrollwork": "ornate",
    "flourish": "ornate",
    "intricate": "ornate",
    "elaborate": "ornate",
    "embellished": "ornate",
    "bolted": "riveted",
    "bolts": "riveted",
    "bolt": "riveted",
    "studded": "riveted",
    "studs": "riveted",
    "stud": "riveted",
    "rivet": "riveted",
    "rivets": "riveted",
    "screwed": "riveted",
    "screws": "riveted",
    "screw": "riveted",
    "nailed": "riveted",
    "nails": "riveted",
    "pinned": "riveted",
    "bold": "thick",
    "heavy": "thick",
    "wideborder": "thick",
    "sturdy": "thick",
    "massive": "thick",
    "fine": "thin",
    "slim": "thin",
    "narrow": "thin",
    "hairline": "thin",
    "delicate": "thin",
    "slender": "thin",
    "dual": "double",
    "layered": "double",
    "twin": "double",
    "grooved": "double",
    "inlaid": "double",
    "triple": "double",
    "shiny": "glossy",
    "polished": "glossy",
    "glassy": "glossy",
    "lustrous": "glossy",
    "specular": "glossy",
    "lacquered": "glossy",
    "glazed": "glossy",
    "enamel": "glossy",
    "reflective": "glossy",
    "gleaming": "glossy",
    "soft": "matte",
    "dull": "matte",
    "unlit": "matte",
    "satin": "matte",
    "frosted": "matte",
    "disabled": "matte",
    "glow": "glowing",
    "luminous": "glowing",
    "radiant": "glowing",
    "lit": "glowing",
    "backlit": "glowing",
    "illuminated": "glowing",
    "emissive": "glowing",
    "hovered": "glowing",
    "highlighted": "glowing",
    "focused": "glowing",
    "inset": "recessed",
    "sunken": "recessed",
    "clicked": "pressed",
    "depressed": "pressed",
    "carved": "recessed",
    "indented": "recessed",
    "titled": "header",
    "heading": "header",
    "pixelated": "pixel",
    "retro8bit": "chunky",
    "16bit": "pixel",
    "8bit": "chunky",
    "lowres": "chunky",
    "2x": "chunky",
    "1x": "pixel",
    "crisp": "pixel",
}

# Single-word composite genre/theme expansions into trained visual primitives.
_COMPOSITE_WORD_EXPANSIONS: Dict[str, Tuple[str, ...]] = {
    "steampunk": ("amber", "iron", "riveted"),
    "clockwork": ("gold", "iron", "riveted"),
    "industrial": ("iron", "slate", "riveted"),
    "synthwave": ("cyberpunk", "neon", "magenta", "cyan"),
    "vaporwave": ("cyberpunk", "pastel", "magenta", "cyan"),
    "outrun": ("cyberpunk", "neon", "magenta", "orange"),
    "matrix": ("cyberpunk", "dark", "emerald", "glowing"),
    "terminal": ("cyberpunk", "dark", "emerald", "thin"),
    "hacker": ("cyberpunk", "dark", "emerald"),
    "blueprint": ("cyberpunk", "blue", "white", "thin"),
    "lava": ("obsidian", "glowing", "orange", "crimson"),
    "magma": ("obsidian", "glowing", "orange", "crimson"),
    "molten": ("obsidian", "glowing", "amber", "orange"),
    "infernal": ("obsidian", "dark", "crimson", "glowing"),
    "hellfire": ("obsidian", "glowing", "crimson", "orange"),
    "fiery": ("glowing", "orange", "crimson"),
    "flaming": ("glowing", "orange", "crimson"),
    "flame": ("glowing", "orange", "crimson"),
    "paladin": ("gold", "white", "royal", "ornate"),
    "celestial": ("gold", "cyan", "royal", "glowing", "ornate"),
    "divine": ("gold", "white", "royal", "glowing"),
    "angelic": ("gold", "white", "royal", "ornate"),
    "necromancer": ("obsidian", "dark", "emerald", "glowing", "ornate"),
    "undead": ("obsidian", "dark", "emerald", "ornate"),
    "cursed": ("obsidian", "dark", "violet", "glowing"),
    "demonic": ("obsidian", "dark", "crimson", "ornate"),
    "vampire": ("obsidian", "dark", "crimson", "ornate"),
    "vampiric": ("obsidian", "dark", "crimson", "ornate"),
    "pirate": ("wood", "amber", "riveted", "fantasy"),
    "tavern": ("wood", "brown", "amber", "fantasy"),
    "rustic": ("wood", "brown", "fantasy"),
    "viking": ("stone", "iron", "riveted", "fantasy"),
    "nordic": ("stone", "iron", "ornate", "fantasy"),
    "runic": ("stone", "cyan", "glowing", "fantasy"),
    "druid": ("wood", "emerald", "ornate", "fantasy"),
    "botanical": ("wood", "emerald", "mint", "ornate"),
    "glacial": ("crystal", "ice", "cyan", "white"),
    "arctic": ("crystal", "ice", "cyan", "white"),
    "winter": ("crystal", "ice", "cyan", "white"),
    "aquatic": ("crystal", "teal", "blue", "glossy"),
    "ocean": ("crystal", "teal", "blue", "glossy"),
    "oceanic": ("crystal", "teal", "blue", "glossy"),
    "marine": ("crystal", "teal", "navy", "glossy"),
    "nautical": ("wood", "navy", "gold", "riveted"),
    "underwater": ("crystal", "teal", "cyan", "glowing"),
    "desert": ("stone", "gold", "amber", "fantasy"),
    "egyptian": ("gold", "amber", "teal", "royal", "ornate"),
    "sandstone": ("stone", "cream", "amber"),
}

_MULTIWORD_NORMALIZATIONS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    # Genres & Pixel Density
    (re.compile(r"\bsci[\s\-_]*fi\b"), "cyberpunk"),
    (re.compile(r"\bscience[\s\-_]+fiction\b"), "cyberpunk"),
    (re.compile(r"\bhi(?:gh)?[\s\-_]+tech\b"), "cyberpunk"),
    (re.compile(r"\bice[\s\-_]*cream\b"), "gelato"),
    (re.compile(r"\bpixel[\s\-_]+art\b"), "pixel"),
    (re.compile(r"\b(?:9|nine)[\s\-_]*(?:slice|patch)\b"), "panel border"),
    (re.compile(r"\bstained[\s\-_]+glass\b"), "crystal ornate glowing"),
    (re.compile(r"\bfrosted[\s\-_]+glass\b"), "crystal ice matte"),
    (re.compile(r"\b(?:wrought|cast)[\s\-_]+iron\b"), "iron dark"),
    (re.compile(r"\bbrushed[\s\-_]+(?:metal|steel)\b"), "iron glossy"),
    (re.compile(r"\bdark[\s\-_]+mode\b"), "minimal dark charcoal"),
    (re.compile(r"\blight[\s\-_]+mode\b"), "minimal flat white"),
    # Multi-word Bars & Gauges
    (re.compile(r"\b(?:health|hp|life|heart)[\s\-_]*(?:bar|meter|gauge)\b"), "crimson fill bar"),
    (re.compile(r"\b(?:mana|mp|magic)[\s\-_]*(?:bar|meter|gauge)\b"), "blue fill bar"),
    (re.compile(r"\b(?:stamina|energy|sp|endurance)[\s\-_]*(?:bar|meter|gauge)\b"), "emerald fill bar"),
    (re.compile(r"\b(?:xp|exp|experience|level)[\s\-_]*(?:bar|meter|gauge)\b"), "gold fill bar"),
    (re.compile(r"\b(?:shield|armou?r|frost)[\s\-_]*(?:bar|meter|gauge)\b"), "cyan fill bar"),
    (re.compile(r"\b(?:rage|fury|fire|heat)[\s\-_]*(?:bar|meter|gauge)\b"), "orange fill bar"),
    (re.compile(r"\b(?:poison|toxic|acid)[\s\-_]*(?:bar|meter|gauge)\b"), "mint fill bar"),
    (re.compile(r"\b(?:shadow|corruption|arcane)[\s\-_]*(?:bar|meter|gauge)\b"), "violet fill bar"),
    (re.compile(r"\b(?:progress|loading|cast|cooldown|timer|status)[\s\-_]*(?:bar|meter|gauge)\b"), "bar"),
    # Multi-word UI Widgets
    (re.compile(r"\btitle[\s\-_]*bar\b"), "panel header divider"),
    (re.compile(r"\b(?:panel|window|frame|box)[\s\-_]+with[\s\-_]+header\b"), "panel header divider"),
    (
        re.compile(
            r"\b(?:inventory|item|skill|spell|quick|action|equip(?:ment)?|loot|gear|rune|gem)[\s\-_]*slot\b"
        ),
        "recessed slot",
    ),
    (re.compile(r"\b(?:input|text|search)[\s\-_]+(?:field|box)\b"), "recessed slot"),
    (re.compile(r"\bcheck[\s\-_]*box\b"), "checkbox"),
    (re.compile(r"\btoggle[\s\-_]+(?:button|switch)\b"), "toggle"),
    (re.compile(r"\b(?:dialog(?:ue)?|message|chat|speech|tooltip|info|modal|popup|quest|stat(?:us)?)[\s\-_]+(?:box|window|panel|bubble|log)\b"), "panel"),
    (re.compile(r"\b(?:pill|capsule)[\s\-_]+(?:button|switch)\b"), "pill rounded button"),
    (re.compile(r"\bcall[\s\-_]+to[\s\-_]+action\b"), "button"),
    (re.compile(r"\bcoat[\s\-_]+of[\s\-_]+arms\b"), "shield badge"),
    (re.compile(r"\b(?:guild|clan|royal)[\s\-_]+crest\b"), "shield badge"),
    (re.compile(r"\b(?:avatar|portrait)[\s\-_]+frame\b"), "medallion badge"),
    (re.compile(r"\b(?:skill|ability)[\s\-_]+icon\b"), "badge"),
    # Multi-word Color Shades
    (re.compile(r"\b(?:dark|deep|midnight)[\s\-_]+blue\b"), "navy"),
    (re.compile(r"\b(?:light|sky|baby|ice|pale|electric)[\s\-_]+blue\b"), "cyan"),
    (re.compile(r"\b(?:royal|steel)[\s\-_]+blue\b"), "blue"),
    (re.compile(r"\b(?:dark|deep|blood|wine)[\s\-_]+red\b"), "dark crimson"),
    (re.compile(r"\b(?:dark|deep|forest|pine)[\s\-_]+green\b"), "dark emerald"),
    (re.compile(r"\b(?:light|bright|lime|mint|neon|sea)[\s\-_]+green\b"), "mint"),
    (re.compile(r"\b(?:hot|neon|shocking)[\s\-_]+pink\b"), "magenta"),
    (re.compile(r"\b(?:light|baby|soft|pale)[\s\-_]+pink\b"), "pastel pink"),
    (re.compile(r"\brose[\s\-_]+gold\b"), "coral gold"),
    (re.compile(r"\b(?:antique|old|aged)[\s\-_]+gold\b"), "amber gold"),
    (re.compile(r"\b(?:white|pale)[\s\-_]+gold\b"), "cream gold"),
    (re.compile(r"\b(?:dark|deep)[\s\-_]+purple\b"), "dark violet"),
    (re.compile(r"\b(?:light|pale|soft)[\s\-_]+purple\b"), "lavender"),
    (re.compile(r"\b(?:dark|charcoal|slate)[\s\-_]+gr[ae]y\b"), "charcoal"),
    (re.compile(r"\b(?:light|pale|silver)[\s\-_]+gr[ae]y\b"), "white slate"),
    (re.compile(r"\b(?:off|warm|antique)[\s\-_]+white\b"), "cream"),
    (re.compile(r"\b(?:jet|pitch|matte)[\s\-_]+black\b"), "charcoal"),
)

_RGB_FUNC_RE = re.compile(r"\brgb\s*\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})\s*\)")
_HEX6_RE = re.compile(r"(?<![a-z0-9])#([0-9a-f]{6})\b")
_HEX3_RE = re.compile(r"(?<![a-z0-9])#([0-9a-f]{3})\b")
_PERCENT_RE = re.compile(r"\b(\d{1,3})\s*%")
_TOKEN_SPLIT_RE = re.compile(r"[a-z0-9]+")


def nearest_canonical_color_name(r: int, g: int, b: int) -> str:
    """Map an 8-bit `(r, g, b)` triple to the closest canonical palette color via redmean distance."""
    rc = max(0, min(255, int(r)))
    gc = max(0, min(255, int(g)))
    bc = max(0, min(255, int(b)))
    best_name = "slate"
    best_dist = float("inf")
    for name, (tr, tg, tb) in _CANONICAL_COLOR_RGB:
        rmean = 0.5 * (rc + tr)
        dr = rc - tr
        dg = gc - tg
        db = bc - tb
        dist = (2.0 + rmean / 256.0) * (dr * dr) + 4.0 * (dg * dg) + (2.0 + (255.0 - rmean) / 256.0) * (db * db)
        if dist < best_dist:
            best_dist = dist
            best_name = name
    return best_name


def _is_damerau_dist_one(a: str, b: str) -> bool:
    """Exact check for Damerau-Levenshtein edit distance == 1 (sub, ins, del, adjacent transpose)."""
    la, lb = len(a), len(b)
    if abs(la - lb) > 1 or a == b:
        return False

    if la == lb:
        # Either 1 substitution or 1 adjacent transposition
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) == 1:
            return True
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1:
            i = diffs[0]
            return a[i] == b[i + 1] and a[i + 1] == b[i]
        return False

    # Ensure `short` has length L and `long` has length L + 1
    short, long_s = (a, b) if la < lb else (b, a)
    i = 0
    ls = len(short)
    while i < ls and short[i] == long_s[i]:
        i += 1
    return short[i:] == long_s[i + 1 :]


class PromptTokenizer:
    """Deterministic synonym-, phrase-, hex-color-, and typo-aware word + hash-bucket tokenizer."""

    def __init__(
        self,
        vocab_size: int = 1536,
        max_len: int = 36,
        curated_tokens: Sequence[str] = CURATED_TOKENS,
        synonyms: Optional[Dict[str, str]] = None,
    ) -> None:
        if vocab_size <= len(curated_tokens) + 16:
            raise ValueError(
                f"vocab_size ({vocab_size}) must exceed curated vocab ({len(curated_tokens)}) by >= 17"
            )
        if max_len < 4:
            raise ValueError(f"max_len ({max_len}) must be >= 4")

        self.vocab_size = int(vocab_size)
        self.max_len = int(max_len)
        self.curated_tokens: Tuple[str, ...] = tuple(curated_tokens)
        self.token_to_id: Dict[str, int] = {
            tok: idx for idx, tok in enumerate(self.curated_tokens)
        }
        self.id_to_token: Dict[int, str] = {
            idx: tok for idx, tok in enumerate(self.curated_tokens)
        }
        self.num_curated = len(self.curated_tokens)
        self.hash_buckets = self.vocab_size - self.num_curated
        self.synonyms: Dict[str, str] = dict(
            DEFAULT_SYNONYMS if synonyms is None else synonyms
        )

        # Pre-index alphabetic known vocabulary by length for fast, deterministic 1-edit typo recovery.
        # Priority order: curated tokens first, then composite keys, then synonym keys (alphabetical).
        ordered_known: List[str] = []
        seen_known = set()
        for w in list(self.curated_tokens[3:]) + sorted(_COMPOSITE_WORD_EXPANSIONS.keys()) + sorted(self.synonyms.keys()):
            if len(w) >= 5 and w.isalpha() and w not in seen_known:
                ordered_known.append(w)
                seen_known.add(w)
        self._known_by_len: Dict[int, List[str]] = {}
        for w in ordered_known:
            self._known_by_len.setdefault(len(w), []).append(w)
        self._typo_cache: Dict[str, Optional[str]] = {}

    def _hash_token(self, token: str) -> int:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
        bucket = int.from_bytes(digest, byteorder="little", signed=False) % self.hash_buckets
        return self.num_curated + bucket

    def _normalize_color_and_percent_literals(self, text: str) -> str:
        if "rgb(" in text or "rgb (" in text:
            text = _RGB_FUNC_RE.sub(
                lambda m: f" {nearest_canonical_color_name(int(m.group(1)), int(m.group(2)), int(m.group(3)))} ",
                text,
            )
        if "#" in text:
            text = _HEX6_RE.sub(
                lambda m: f" {nearest_canonical_color_name(int(m.group(1)[0:2], 16), int(m.group(1)[2:4], 16), int(m.group(1)[4:6], 16))} ",
                text,
            )
            text = _HEX3_RE.sub(
                lambda m: f" {nearest_canonical_color_name(int(m.group(1)[0] * 2, 16), int(m.group(1)[1] * 2, 16), int(m.group(1)[2] * 2, 16))} ",
                text,
            )
        if "%" in text:
            def _pct_to_word(match: re.Match[str]) -> str:
                pct = int(match.group(1))
                if pct >= 80:
                    return " full "
                if pct >= 25:
                    return " half "
                return " recessed "

            text = _PERCENT_RE.sub(_pct_to_word, text)
        return text

    def _stem_candidates(self, word: str) -> List[str]:
        """Generate morphological stem candidates (plurals, -ies, -ing, -ed, -ish, doubled -lled)."""
        cands: List[str] = []
        n = len(word)
        if n >= 5 and word.endswith("ies"):
            cands.append(word[:-3] + "y")
        if n >= 5 and word.endswith("ves"):
            cands.append(word[:-3] + "f")
            cands.append(word[:-3] + "fe")
        if n >= 4 and word.endswith("s") and not word.endswith("ss"):
            cands.append(word[:-1])
            if n >= 5 and word.endswith("es"):
                cands.append(word[:-2])
        if n >= 6 and word.endswith("lled"):
            cands.append(word[:-3] + "ed")
            cands.append(word[:-4] + "l")
        if n >= 6 and word.endswith("ing"):
            base = word[:-3]
            cands.append(base)
            cands.append(base + "e")
            if len(base) >= 3 and base[-1] == base[-2]:
                cands.append(base[:-1])
        if n >= 5 and word.endswith("ed"):
            cands.append(word[:-1])
            cands.append(word[:-2])
            if len(word) >= 6 and word[-3] == word[-4]:
                cands.append(word[:-3])
        if n >= 6 and word.endswith("ish"):
            base = word[:-3]
            cands.append(base)
            cands.append(base + "e")
            if len(base) >= 3 and base[-1] == base[-2]:
                cands.append(base[:-1])
        return cands

    def _recover_typo(self, word: str) -> Optional[str]:
        """Deterministically recover 1-edit alphabetic typos for words of length >= 5."""
        if len(word) < 5 or not word.isalpha():
            return None
        if word in self._typo_cache:
            return self._typo_cache[word]

        lw = len(word)
        found: Optional[str] = None
        for cand_len in (lw, lw + 1, lw - 1):
            for known in self._known_by_len.get(cand_len, ()):
                if _is_damerau_dist_one(word, known):
                    found = known
                    break
            if found is not None:
                break

        self._typo_cache[word] = found
        return found

    def _resolve_single_word(self, word: str) -> Tuple[str, ...]:
        """Resolve a single lowercase alphanumeric word to one or more canonical tokens."""
        if word in _COMPOSITE_WORD_EXPANSIONS:
            return _COMPOSITE_WORD_EXPANSIONS[word]

        if word in self.synonyms:
            return (self.synonyms[word],)
        if word in self.token_to_id:
            return (word,)

        # 1. Morphological stem resolution
        for stem in self._stem_candidates(word):
            if stem in _COMPOSITE_WORD_EXPANSIONS:
                return _COMPOSITE_WORD_EXPANSIONS[stem]
            resolved = self.synonyms.get(stem, stem)
            if resolved in self.token_to_id:
                return (resolved,)

        # 2. Bounded 1-edit typo recovery against known vocabulary
        recovered = self._recover_typo(word)
        if recovered is not None:
            if recovered in _COMPOSITE_WORD_EXPANSIONS:
                return _COMPOSITE_WORD_EXPANSIONS[recovered]
            return (self.synonyms.get(recovered, recovered),)

        return (word,)

    def canonicalize_tokens(self, prompt: Optional[str]) -> List[str]:
        """Normalize free-form prompt text into canonical word tokens."""
        if not prompt:
            return []
        text = prompt.lower().strip()
        if not text:
            return []

        text = self._normalize_color_and_percent_literals(text)

        for pattern, replacement in _MULTIWORD_NORMALIZATIONS:
            text = pattern.sub(replacement, text)

        raw_words = _TOKEN_SPLIT_RE.findall(text)
        result: List[str] = []
        for word in raw_words:
            for mapped in self._resolve_single_word(word):
                # Collapse consecutive duplicate canonical tokens (e.g. "dialog box" -> "panel")
                if not result or result[-1] != mapped:
                    result.append(mapped)
        return result

    def token_id(self, token: str) -> int:
        """Map a canonical token to its curated ID or deterministic hash bucket."""
        known = self.token_to_id.get(token)
        if known is not None:
            return known
        return self._hash_token(token)

    def encode(self, prompt: Optional[str]) -> Tuple[List[int], List[bool]]:
        """Encode a single prompt into `(token_ids, attn_mask)` of length `max_len`.

        Empty prompts encode as `[BOS_ID, PAD_ID, ...]` so `attn_mask[0]` is always `True`
        (preventing all-masked NaN rows in cross-attention during CFG unconditional passes).
        """
        words = self.canonicalize_tokens(prompt)
        if not words:
            ids = [BOS_ID] + [PAD_ID] * (self.max_len - 1)
            mask = [True] + [False] * (self.max_len - 1)
            return ids, mask

        max_words = self.max_len - 2
        trimmed = words[:max_words]
        content_ids = [self.token_id(w) for w in trimmed]
        seq = [BOS_ID] + content_ids + [EOS_ID]
        pad_count = self.max_len - len(seq)
        ids = seq + [PAD_ID] * pad_count
        mask = [True] * len(seq) + [False] * pad_count
        return ids, mask

    def encode_batch(
        self,
        prompts: Sequence[Optional[str]],
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Batch-encode prompts into `(token_ids [B, L], attn_mask [B, L])` tensors."""
        batch_ids: List[List[int]] = []
        batch_masks: List[List[bool]] = []
        for p in prompts:
            ids, mask = self.encode(p)
            batch_ids.append(ids)
            batch_masks.append(mask)
        ids_tensor = torch.tensor(batch_ids, dtype=torch.long, device=device)
        mask_tensor = torch.tensor(batch_masks, dtype=torch.bool, device=device)
        return ids_tensor, mask_tensor

    def null_conditioning_batch(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create unconditional `[B, L]` `(token_ids, attn_mask)` for Classifier-Free Guidance."""
        ids, mask = self.encode("")
        ids_t = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1).clone()
        mask_t = torch.tensor(mask, dtype=torch.bool, device=device).unsqueeze(0).expand(batch_size, -1).clone()
        return ids_t, mask_t

    def to_dict(self) -> Dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "max_len": self.max_len,
            "curated_tokens": list(self.curated_tokens),
            "synonyms": dict(self.synonyms),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PromptTokenizer":
        return cls(
            vocab_size=int(data.get("vocab_size", 1024)),
            max_len=int(data.get("max_len", 24)),
            curated_tokens=data.get("curated_tokens", CURATED_TOKENS),
            synonyms=data.get("synonyms", DEFAULT_SYNONYMS),
        )
