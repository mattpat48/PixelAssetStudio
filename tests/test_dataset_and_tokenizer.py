"""Tests for 64x64 synthetic UI bootstrapper, custom PNG dataset loader, and PromptTokenizer."""

from __future__ import annotations

import json
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

from pixel_ui.data.dataset import PixelUIDataset, augment_ui_prompt, pil_to_rgba_uint8
from pixel_ui.data.synthetic_ui import (
    CATEGORIES,
    UIAssetSpec,
    build_bootstrap_dataset,
    build_prompt_variants,
)
from pixel_ui.model.tokenizer import BOS_ID, EOS_ID, PAD_ID, PromptTokenizer


class TestDatasetAndTokenizer(unittest.TestCase):
    def test_bootstrap_dataset_strict_64x64_rgba_and_categories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "ui64"
            meta_path = build_bootstrap_dataset(out_dir=out_dir, num_samples=25, seed=123)
            self.assertTrue(meta_path.is_file())

            lines = [ln for ln in meta_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), 25)

            seen_categories = set()
            for line in lines:
                rec = json.loads(line)
                seen_categories.add(rec["category"])
                self.assertTrue(rec["prompt"].strip())
                self.assertGreaterEqual(len(rec["prompts"]), 2)

                img_path = out_dir / rec["file"]
                self.assertTrue(img_path.is_file())
                with Image.open(img_path) as img:
                    self.assertEqual(img.size, (64, 64))
                    self.assertEqual(img.mode, "RGBA")
                    arr = pil_to_rgba_uint8(img)

                # Alpha must be strictly binary {0, 255} with both foreground and 1-2px transparent margin
                unique_alphas = set(np.unique(arr[:, :, 3]).tolist())
                self.assertEqual(unique_alphas, {0, 255})
                # Transparent pixels must have clean zeroed RGB
                self.assertTrue(np.all(arr[arr[:, :, 3] == 0, :3] == 0))
                # Full optimized 64x64 texture coverage: bounding box spans >= 60x60 (1px margin in 1x, 2px in 2x)
                ys, xs = np.where(arr[:, :, 3] == 255)
                expected_margin = 2 if rec["pixel_scale"] == 2 else 1
                self.assertEqual(int(xs.min()), expected_margin)
                self.assertEqual(int(xs.max()), 63 - expected_margin)
                self.assertEqual(int(ys.min()), expected_margin)
                self.assertEqual(int(ys.max()), 63 - expected_margin)

            self.assertEqual(seen_categories, set(CATEGORIES))

    def test_bootstrap_invalid_count_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                build_bootstrap_dataset(out_dir=Path(tmp) / "bad", num_samples=0)

    def test_custom_png_folder_loader_and_normalization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            custom_root = Path(tmp) / "my_custom_pngs"
            custom_root.mkdir(parents=True)

            # 1. Non-64x64 image with paired .txt prompt and dirty RGB under alpha=0
            arr32 = np.zeros((32, 32, 4), dtype=np.uint8)
            arr32[:, :, :3] = 99  # Dirty RGB on transparent background
            arr32[8:24, 8:24] = [255, 128, 0, 255]
            Image.fromarray(arr32, mode="RGBA").save(custom_root / "custom_btn.png")
            (custom_root / "custom_btn.txt").write_text(
                "pastel orange glossy button, rounded corners\n", encoding="utf-8"
            )

            # 2. 64x64 image without .txt -> filename stem fallback
            arr64 = np.zeros((64, 64, 4), dtype=np.uint8)
            arr64[10:54, 10:54] = [20, 40, 60, 255]
            Image.fromarray(arr64, mode="RGBA").save(custom_root / "dark_gold_panel.png")

            ds = PixelUIDataset(data_dir=custom_root, augment_prompts=False)
            self.assertEqual(len(ds), 2)

            prompts_found = set()
            for idx in range(len(ds)):
                item = ds[idx]
                img_t = item["image"]
                self.assertEqual(tuple(img_t.shape), (4, 64, 64))
                self.assertGreaterEqual(float(img_t.min()), -1.0 - 1e-5)
                self.assertLessEqual(float(img_t.max()), 1.0 + 1e-5)
                # Transparent corner (0, 0) must be normalized to (-1, -1, -1, -1) with zeroed dirty RGB
                self.assertTrue(np.allclose(img_t[:, 0, 0].numpy(), [-1.0, -1.0, -1.0, -1.0], atol=1e-4))
                prompts_found.add(item["prompt"])

            self.assertIn("pastel orange glossy button, rounded corners", prompts_found)
            self.assertIn("dark gold panel", prompts_found)

    def test_empty_dataset_dir_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                PixelUIDataset(data_dir=tmp)

    def test_tokenizer_synonyms_empty_punctuation_and_oov_determinism(self) -> None:
        tok = PromptTokenizer(vocab_size=1024, max_len=16)

        # Synonym canonicalization
        canon_a = tok.canonicalize_tokens("Medieval wooden dialog box, aqua & rose border!")
        canon_b = tok.canonicalize_tokens("fantasy wood panel, cyan and pink border")
        self.assertIn("fantasy", canon_a)
        self.assertIn("wood", canon_a)
        self.assertIn("panel", canon_a)
        self.assertIn("cyan", canon_a)
        self.assertIn("pink", canon_a)
        self.assertEqual(
            [w for w in canon_a if w != "and"],
            [w for w in canon_b if w != "and"],
        )

        # Empty / whitespace / punctuation-only prompts for CFG safety
        for empty_input in ("", "   ", "!!! --- ...", None):
            ids, mask = tok.encode(empty_input)
            self.assertEqual(len(ids), 16)
            self.assertEqual(len(mask), 16)
            self.assertEqual(ids[0], BOS_ID)
            self.assertTrue(mask[0])
            self.assertTrue(all(x == PAD_ID for x in ids[1:]))
            self.assertTrue(all(not m for m in mask[1:]))

        # Unseen out-of-vocabulary words hash deterministically within vocab bounds
        oov_prompt = "zyxwvut_hyper_chronos_widget_999"
        ids1, mask1 = tok.encode(oov_prompt)
        tok2 = PromptTokenizer.from_dict(tok.to_dict())
        ids2, mask2 = tok2.encode(oov_prompt)
        self.assertEqual(ids1, ids2)
        self.assertEqual(mask1, mask2)
        self.assertTrue(all(0 <= i < tok.vocab_size for i in ids1))
        self.assertIn(EOS_ID, ids1)

        # Consecutive duplicate tokens collapse cleanly
        self.assertEqual(tok.canonicalize_tokens("gold gold gold"), ["gold"])

        # Long distinct-token prompts truncate cleanly while preserving BOS and EOS
        long_prompt = " ".join(f"styleword{i}" for i in range(50))
        long_ids, long_mask = tok.encode(long_prompt)
        self.assertEqual(len(long_ids), 16)
        self.assertEqual(long_ids[0], BOS_ID)
        self.assertEqual(long_ids[-1], EOS_ID)
        self.assertTrue(all(long_mask))

    def test_everyday_synonyms_plurals_and_material_implied_prompts(self) -> None:
        tok = PromptTokenizer()

        # Everyday colors/widgets/finishes must map onto trained canonical tokens (not dead IDs)
        self.assertEqual(
            tok.canonicalize_tokens("red button, gray border"),
            ["crimson", "button", "slate", "border"],
        )
        self.assertEqual(
            tok.canonicalize_tokens("green meter, black outline"),
            ["emerald", "bar", "charcoal", "border"],
        )
        self.assertEqual(
            tok.canonicalize_tokens("purple frame, yellow corner, shiny"),
            ["violet", "panel", "gold", "corners", "glossy"],
        )
        self.assertEqual(
            tok.canonicalize_tokens("dark blue card, silver metal trim"),
            ["navy", "panel", "white", "iron", "trim"],
        )
        # 4-letter and -es plurals strip cleanly
        self.assertEqual(
            tok.canonicalize_tokens("gold bars, wooden boxes"),
            ["gold", "bar", "wood", "panel"],
        )

        # Material-implied single-part color prompts are emitted for natural wood & gold frames
        wood_spec = UIAssetSpec(
            category="panel",
            material="wood",
            fill_color="brown",
            border_color="gold",
            corner_style="ornate",
            border_weight="thick",
            shading="beveled",
            pixel_scale=1,
            subshape="rect",
            has_header=False,
            fill_ratio=1.0,
        )
        wood_prompts = build_prompt_variants(wood_spec)
        self.assertTrue(any("brown" not in p and "gold trim" in p for p in wood_prompts))

        gold_badge_spec = UIAssetSpec(
            category="badge",
            material="gold",
            fill_color="crimson",
            border_color="gold",
            corner_style="sharp",
            border_weight="thick",
            shading="beveled",
            pixel_scale=1,
            subshape="shield",
            has_header=False,
            fill_ratio=1.0,
        )
        gold_prompts = build_prompt_variants(gold_badge_spec)
        self.assertTrue(any("crimson fill" in p and "gold trim" not in p for p in gold_prompts))

    def test_custom_loader_16bit_palette_dotfiles_corrupt_and_missing_primary_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            custom_dir = t / "custom_only"
            custom_dir.mkdir()

            # 1. 16-bit grayscale PNG (40000 / 257 ~= 156 mid-gray, must NOT clamp to 255 white)
            Image.fromarray(np.full((32, 32), 40000, dtype=np.uint16)).save(
                custom_dir / "stone_16bit.PNG"
            )
            (custom_dir / "stone_16bit.TXT").write_bytes(b"stone panel, gold trim\xff\n")

            # 2. Palette-indexed PNG with byte transparency
            pal = Image.new("P", (64, 64), 0)
            pal.putpalette([0, 0, 0, 40, 200, 120] + [0] * (256 * 3 - 6))
            px = np.zeros((64, 64), dtype=np.uint8)
            px[16:48, 16:48] = 1
            pal.frombytes(px.tobytes())
            pal.save(custom_dir / "emerald_badge.png", transparency=b"\x00\xff")

            # 3. macOS AppleDouble hidden resource fork + truncated corrupt PNG
            (custom_dir / "._emerald_badge.png").write_bytes(b"\x00\x05\x16\x07MacOSX")
            (custom_dir / "broken.png").write_bytes(b"\x89PNG\r\n\x1a\ntruncated")

            # Missing primary data_dir succeeds when custom_dir has valid PNGs
            missing_primary = t / "no_ui64_yet"
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                ds = PixelUIDataset(
                    data_dir=missing_primary,
                    custom_dir=custom_dir,
                    augment_prompts=False,
                )
            self.assertEqual(len(ds), 2)
            self.assertTrue(any("broken.png" in str(w.message) for w in caught))

            by_name = {rec.image_path.name: ds[i] for i, rec in enumerate(ds.records)}
            # Verify uppercase .TXT sidecar decoded safely with replacement instead of crashing
            self.assertIn("stone panel, gold trim", str(by_name["stone_16bit.PNG"]["prompt"]))
            # Verify 16-bit 40000 scaled to mid-gray (~0.22 in [-1, 1]), NOT 1.0 pure white
            mid_val = float(by_name["stone_16bit.PNG"]["image"][0, 16, 16])
            self.assertGreater(mid_val, 0.15)
            self.assertLess(mid_val, 0.30)
            # Verify palette transparency corner is -1.0 and center is opaque 1.0
            pal_t = by_name["emerald_badge.png"]["image"]
            self.assertAlmostEqual(float(pal_t[3, 0, 0]), -1.0, places=4)
            self.assertAlmostEqual(float(pal_t[3, 32, 32]), 1.0, places=4)

    def test_expanded_input_recognition_hex_phrases_composites_stems_and_typos(self) -> None:
        tok = PromptTokenizer()
        self.assertEqual(tok.vocab_size, 1536)
        self.assertEqual(tok.max_len, 36)

        # 1. Hex (#RRGGBB, #RGB), rgb(...), and percentage literals
        self.assertEqual(
            tok.canonicalize_tokens("#ffd700 shield badge, #c82e44 fill, #fff trim"),
            ["gold", "shield", "badge", "crimson", "fill", "white", "trim"],
        )
        self.assertEqual(
            tok.canonicalize_tokens("rgb(52, 216, 236) 95% xp bar, 50% mana gauge, 10% hp meter"),
            ["cyan", "full", "gold", "fill", "bar", "half", "blue", "fill", "bar", "recessed", "crimson", "fill", "bar"],
        )
        # Malformed hex / extreme rgb values must not crash
        malformed = tok.canonicalize_tokens("#xyz123 rgb(999, 0, 0) panel")
        self.assertIn("crimson", malformed)
        self.assertIn("panel", malformed)

        # 2. Multi-word game UI widgets, compound color shades, and composite genres
        self.assertEqual(
            tok.canonicalize_tokens("rose gold coat of arms, forest green inventory slot"),
            ["coral", "gold", "shield", "badge", "dark", "emerald", "recessed", "slot"],
        )
        self.assertEqual(
            tok.canonicalize_tokens("baby pink pill button, window with header, stained glass"),
            ["pastel", "pink", "pill", "rounded", "button", "panel", "header", "divider", "crystal", "ornate", "glowing"],
        )
        for genre, expected_tok in (
            ("steampunk panel", "riveted"),
            ("synthwave slot", "magenta"),
            ("necromancer frame", "obsidian"),
            ("glacial badge", "ice"),
        ):
            self.assertIn(expected_tok, tok.canonicalize_tokens(genre))

        # 3. Morphological stems & British spellings
        self.assertEqual(
            tok.canonicalize_tokens("bevelled & jewelled candies, rubies"),
            ["beveled", "ornate", "pastel", "crimson"],
        )

        # 4. Bounded 1-edit Damerau-Levenshtein typo recovery
        self.assertEqual(
            tok.canonicalize_tokens("cyberpnuk slot, emrald trim, parchemnt fill, medalion, lavendar buton, panle"),
            ["cyberpunk", "slot", "emerald", "trim", "parchment", "fill", "medallion", "lavender", "button", "panel"],
        )

        # 5. Compositional prompt augmentation edge cases (empty, single-clause, multi-clause)
        self.assertEqual(augment_ui_prompt(""), "")
        self.assertTrue(augment_ui_prompt("panel").strip())
        base = "wood fantasy panel, brown fill, gold trim, ornate corners"
        seen_aug = {augment_ui_prompt(base) for _ in range(40)}
        self.assertGreater(len(seen_aug), 2)
        for variant in seen_aug:
            ids, mask = tok.encode(variant)
            self.assertEqual(len(ids), tok.max_len)
            self.assertTrue(mask[0])


if __name__ == "__main__":
    unittest.main()
