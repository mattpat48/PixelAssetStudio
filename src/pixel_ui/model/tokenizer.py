"""Synonym-aware word + deterministic hash tokenizer for 64x64 UI style prompts."""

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

# Curated core vocabulary covering UI widgets, materials, colors, borders, corners, and finishes.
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
)

# Synonym normalization so varied free-form user prompts align with canonical tokens.
DEFAULT_SYNONYMS: Dict[str, str] = {
    # Widgets
    "dialog": "panel",
    "dialogue": "panel",
    "window": "panel",
    "box": "panel",
    "popup": "panel",
    "container": "panel",
    "menu": "panel",
    "plate": "panel",
    "board": "panel",
    "btn": "button",
    "cta": "button",
    "keycap": "button",
    "socket": "slot",
    "inventory": "slot",
    "cell": "slot",
    "holder": "slot",
    "pocket": "slot",
    "emblem": "badge",
    "crest": "badge",
    "insignia": "badge",
    "medal": "medallion",
    "gauge": "bar",
    "healthbar": "bar",
    "manabar": "bar",
    "progressbar": "bar",
    "progress": "bar",
    "health": "bar",
    "mana": "bar",
    "stamina": "bar",
    # Materials & themes
    "wooden": "wood",
    "oak": "wood",
    "plank": "wood",
    "timber": "wood",
    "mahogany": "wood",
    "pine": "wood",
    "rock": "stone",
    "granite": "stone",
    "marble": "stone",
    "cobble": "stone",
    "brick": "stone",
    "golden": "gold",
    "gilded": "gold",
    "brass": "gold",
    "bronze": "amber",
    "copper": "orange",
    "metal": "iron",
    "metallic": "iron",
    "steel": "iron",
    "titanium": "iron",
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
    "gothic": "obsidian",
    "shadow": "dark",
    "scifi": "cyberpunk",
    "futuristic": "cyberpunk",
    "cyber": "cyberpunk",
    "tech": "cyberpunk",
    "arcade": "cyberpunk",
    "hologram": "neon",
    "holographic": "neon",
    "laser": "neon",
    "sweet": "pastel",
    "candy": "pastel",
    "cozy": "pastel",
    "cute": "pastel",
    "icecream": "gelato",
    "kawaii": "pastel",
    "creamy": "cream",
    "minimalist": "minimal",
    "simple": "minimal",
    "clean": "minimal",
    "modern": "minimal",
    "crystalline": "crystal",
    "glass": "crystal",
    "icy": "ice",
    "frozen": "ice",
    "frost": "ice",
    "ebony": "obsidian",
    "volcanic": "obsidian",
    "void": "obsidian",
    "vellum": "parchment",
    "paper": "parchment",
    "scroll": "parchment",
    "retro": "chunky",
    # Extra widget aliases
    "frame": "panel",
    "card": "panel",
    "banner": "panel",
    "tab": "panel",
    "meter": "bar",
    "orb": "badge",
    "icon": "badge",
    "circle": "medallion",
    # Colors (always map onto the 20 rendered canonical hues)
    "red": "crimson",
    "rose": "pink",
    "strawberry": "pink",
    "bubblegum": "pink",
    "blush": "pink",
    "sakura": "pink",
    "vanilla": "cream",
    "milk": "cream",
    "eggshell": "cream",
    "beige": "cream",
    "ivory": "cream",
    "sand": "cream",
    "khaki": "cream",
    "ruby": "crimson",
    "scarlet": "crimson",
    "maroon": "crimson",
    "burgundy": "crimson",
    "cherry": "crimson",
    "green": "emerald",
    "jade": "emerald",
    "forest": "emerald",
    "olive": "emerald",
    "moss": "emerald",
    "lime": "mint",
    "sage": "mint",
    "pistachio": "mint",
    "aqua": "cyan",
    "aquamarine": "cyan",
    "sky": "cyan",
    "azure": "cyan",
    "turquoise": "teal",
    "electric": "cyan",
    "sapphire": "blue",
    "cobalt": "blue",
    "cerulean": "blue",
    "indigo": "navy",
    "midnight": "dark",
    "purple": "violet",
    "amethyst": "violet",
    "plum": "violet",
    "orchid": "violet",
    "lilac": "lavender",
    "fuchsia": "magenta",
    "cocoa": "brown",
    "chocolate": "brown",
    "walnut": "brown",
    "chestnut": "brown",
    "tan": "brown",
    "honey": "amber",
    "ochre": "amber",
    "tangerine": "orange",
    "peach": "coral",
    "apricot": "coral",
    "salmon": "coral",
    "yellow": "gold",
    "lemon": "gold",
    "sunflower": "gold",
    "gray": "slate",
    "grey": "slate",
    "ash": "slate",
    "gunmetal": "charcoal",
    "soot": "charcoal",
    "black": "charcoal",
    "jet": "charcoal",
    "snow": "white",
    "pearl": "white",
    # Corners, borders, finishes
    "outline": "border",
    "edge": "border",
    "corner": "corners",
    "gem": "ornate",
    "gems": "ornate",
    "bracket": "ornate",
    "round": "rounded",
    "curved": "rounded",
    "smooth": "rounded",
    "angled": "chamfered",
    "octagonal": "octagon",
    "cut": "chamfered",
    "clipped": "chamfered",
    "pointy": "sharp",
    "squared": "sharp",
    "bevel": "beveled",
    "chiseled": "beveled",
    "3d": "beveled",
    "raised": "beveled",
    "embossed": "beveled",
    "fancy": "ornate",
    "decorated": "ornate",
    "decorative": "ornate",
    "filigree": "ornate",
    "baroque": "ornate",
    "bolted": "riveted",
    "bolts": "riveted",
    "studded": "riveted",
    "studs": "riveted",
    "rivet": "riveted",
    "rivets": "riveted",
    "bold": "thick",
    "heavy": "thick",
    "wideborder": "thick",
    "fine": "thin",
    "slim": "thin",
    "narrow": "thin",
    "dual": "double",
    "layered": "double",
    "shiny": "glossy",
    "polished": "glossy",
    "glassy": "glossy",
    "lustrous": "glossy",
    "specular": "glossy",
    "soft": "matte",
    "dull": "matte",
    "unlit": "matte",
    "glow": "glowing",
    "luminous": "glowing",
    "radiant": "glowing",
    "inset": "recessed",
    "sunken": "recessed",
    "pressed": "recessed",
    "carved": "recessed",
    "indented": "recessed",
    "pixelated": "pixel",
    "retro8bit": "chunky",
    "16bit": "pixel",
    "8bit": "chunky",
    "lowres": "chunky",
    "2x": "chunky",
    "1x": "pixel",
    "crisp": "pixel",
    "rimmed": "border",
    "rim": "border",
    "edged": "border",
    "framing": "panel",
}

_MULTIWORD_NORMALIZATIONS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsci[\s\-_]*fi\b"), "cyberpunk"),
    (re.compile(r"\bice[\s\-_]*cream\b"), "gelato"),
    (re.compile(r"\bdark[\s\-_]+blue\b"), "navy"),
    (re.compile(r"\blight[\s\-_]+blue\b"), "cyan"),
    (re.compile(r"\bhealth[\s\-_]*bar\b"), "crimson fill bar"),
    (re.compile(r"\bmana[\s\-_]*bar\b"), "blue fill bar"),
    (re.compile(r"\bstamina[\s\-_]*bar\b"), "emerald fill bar"),
    (re.compile(r"\bprogress[\s\-_]*bar\b"), "bar"),
)

_TOKEN_SPLIT_RE = re.compile(r"[a-z0-9]+")


class PromptTokenizer:
    """Deterministic synonym-aware word + hash-bucket tokenizer."""

    def __init__(
        self,
        vocab_size: int = 1024,
        max_len: int = 24,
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

    def _hash_token(self, token: str) -> int:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
        bucket = int.from_bytes(digest, byteorder="little", signed=False) % self.hash_buckets
        return self.num_curated + bucket

    def canonicalize_tokens(self, prompt: Optional[str]) -> List[str]:
        """Normalize free-form prompt text into canonical word tokens."""
        if not prompt:
            return []
        text = prompt.lower().strip()
        if not text:
            return []

        for pattern, replacement in _MULTIWORD_NORMALIZATIONS:
            text = pattern.sub(replacement, text)

        raw_words = _TOKEN_SPLIT_RE.findall(text)
        result: List[str] = []
        for word in raw_words:
            mapped = self.synonyms.get(word, word)
            # Handle plural strip fallback if singular (or its synonym) is known
            if (
                mapped not in self.token_to_id
                and len(mapped) >= 4
                and mapped.endswith("s")
                and not mapped.endswith("ss")
            ):
                candidates = [mapped[:-1]]
                if mapped.endswith("es") and len(mapped) >= 5:
                    candidates.append(mapped[:-2])
                for stem in candidates:
                    resolved = self.synonyms.get(stem, stem)
                    if resolved in self.token_to_id:
                        mapped = resolved
                        break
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
