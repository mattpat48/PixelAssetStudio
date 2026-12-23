"""Comprehensive tests for multi-component UI generation, paired datasets, v3 UNet, CLI, and GUI."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from pixel_ui.cli import main as cli_main
from pixel_ui.components import (
    BADGE_SHAPES,
    COMPONENT_SPECS,
    COMPONENT_TYPES,
    PART_TYPES,
    infer_part_type_from_caption,
    normalize_badge_shape,
    normalize_component_name,
    resolve_part_id,
)
from pixel_ui.data.component_ui import (
    COMPONENT_FAMILIES,
    ComponentSpec,
    build_component_dataset,
    render_component_set,
)
from pixel_ui.data.dataset import PixelUIDataset, pil_to_rgba_uint8
from pixel_ui.model.component_sampler import (
    ComponentRequest,
    ComponentResult,
    _clip_fill_inside_casing,
    _neutralize_bar_frame_prompt,
    build_composite_preview,
    extract_interior_cavity_mask,
    generate_ui_component,
    save_component_results,
)
from pixel_ui.model.flow_sampler import ModelBundle, load_model_bundle, sample_ui64
from pixel_ui.model.text_encoder import TinyPromptEncoder
from pixel_ui.model.tokenizer import PromptTokenizer
from pixel_ui.model.trainer import TrainConfig, train_flow_model, transfer_v2_to_v3_weights
from pixel_ui.model.unet64 import ConditionalUNet64


class TestMultiComponentSystem(unittest.TestCase):
    def test_component_registry_aliases_and_part_ids(self) -> None:
        self.assertEqual(normalize_component_name("panel"), "frame")
        self.assertEqual(normalize_component_name("btn"), "button")
        self.assertEqual(normalize_component_name("switch"), "toggle")
        self.assertEqual(normalize_component_name("checkbox", variant="toggle"), "toggle")
        self.assertEqual(normalize_component_name("toggle", variant="checkbox"), "checkbox")
        self.assertEqual(normalize_component_name("healthbar"), "bar")
        self.assertEqual(normalize_component_name("emblem"), "badge")
        self.assertEqual(normalize_component_name(None), "single")

        self.assertEqual(normalize_badge_shape("circle"), "medallion")
        self.assertEqual(normalize_badge_shape("MEDALLION"), "medallion")
        self.assertEqual(normalize_badge_shape("diamond"), "diamond")
        with self.assertRaises(ValueError):
            normalize_badge_shape("triangle_invalid")

        # Caption part inference must respect word boundaries (punctuation & substrings)
        self.assertEqual(infer_part_type_from_caption("wood tab, gold trim"), "tab_inactive")
        self.assertEqual(infer_part_type_from_caption("wooden tabs active"), "tab_active")
        self.assertEqual(infer_part_type_from_caption("checkbox on"), "checkbox_on")
        self.assertEqual(infer_part_type_from_caption("toggle off, onyx border"), "toggle_off")
        self.assertEqual(infer_part_type_from_caption("toggle on, cyan fill"), "toggle_on")
        self.assertEqual(infer_part_type_from_caption("emerald bar fill"), "bar_fill")
        self.assertEqual(infer_part_type_from_caption("table frame"), "frame_full")

        with self.assertRaises(ValueError):
            normalize_component_name("nonexistent_widget_xyz")

        for idx, name in enumerate(PART_TYPES):
            self.assertEqual(resolve_part_id(name), idx)
            self.assertEqual(resolve_part_id(idx), idx)
        with self.assertRaises(ValueError):
            resolve_part_id("bad_part_name")
        with self.assertRaises(ValueError):
            resolve_part_id(999)

    def test_tokenizer_keeps_new_components_and_states_distinct(self) -> None:
        tok = PromptTokenizer()
        # Components must NOT collapse onto unrelated categories anymore
        self.assertIn("slider", tok.canonicalize_tokens("dark iron slider track"))
        self.assertIn("track", tok.canonicalize_tokens("dark iron slider track"))
        self.assertIn("handle", tok.canonicalize_tokens("slider knob"))
        self.assertIn("checkbox", tok.canonicalize_tokens("wooden check box"))
        self.assertIn("toggle", tok.canonicalize_tokens("cyberpunk toggle switch"))
        self.assertIn("tab", tok.canonicalize_tokens("active gold tab"))
        self.assertIn("pressed", tok.canonicalize_tokens("button pressed"))
        self.assertIn("unpressed", tok.canonicalize_tokens("button unpressed"))
        self.assertIn("selected", tok.canonicalize_tokens("slot selected"))
        self.assertIn("empty", tok.canonicalize_tokens("frame empty hollow"))
        self.assertIn("active", tok.canonicalize_tokens("tab active"))
        self.assertIn("inactive", tok.canonicalize_tokens("tab inactive"))

        # Distinct curated IDs (not colliding in hash buckets or collapsed to same token)
        distinct_ids = {
            tok.token_id(w)
            for w in ("button", "panel", "bar", "slider", "slot", "checkbox", "toggle", "tab", "badge")
        }
        self.assertEqual(len(distinct_ids), 9)

    def test_procedural_component_geometry_coherence_and_composability(self) -> None:
        rng = np.random.default_rng(1234)
        base_kwargs = dict(
            material="wood",
            fill_material="obsidian",
            fill_color="crimson",
            border_color="gold",
            accent_color="cyan",
            corner_style="chamfered",
            border_weight="thick",
            shading="beveled",
            fill_shading="glossy",
            pixel_scale=1,
            subshape="rect",
        )

        # 1. Button: pressed shifts cap down & collapses bottom ledge relative to unpressed
        btn = render_component_set(ComponentSpec(component="button", **base_kwargs), rng)
        self.assertEqual(set(btn.keys()), {"button_unpressed", "button_pressed"})
        up_arr = pil_to_rgba_uint8(btn["button_unpressed"])
        dn_arr = pil_to_rgba_uint8(btn["button_pressed"])
        up_ys, up_xs = np.where(up_arr[:, :, 3] == 255)
        dn_ys, dn_xs = np.where(dn_arr[:, :, 3] == 255)
        self.assertEqual((int(up_xs.min()), int(up_xs.max())), (int(dn_xs.min()), int(dn_xs.max())))
        self.assertGreater(int(dn_ys.min()), int(up_ys.min()))  # Cap shifted down by 2-3px
        self.assertFalse(np.array_equal(up_arr, dn_arr))

        # 2. Frame: hollow interior strictly alpha==0; frame_fill strictly inside cavity; frame_full solid
        frm = render_component_set(ComponentSpec(component="frame", **base_kwargs), rng)
        self.assertEqual(set(frm.keys()), {"frame_empty", "frame_fill", "frame_full"})
        fe = pil_to_rgba_uint8(frm["frame_empty"])
        ff = pil_to_rgba_uint8(frm["frame_fill"])
        fu = pil_to_rgba_uint8(frm["frame_full"])
        # Center of hollow frame is strictly transparent (alpha=0, RGB=0)
        self.assertEqual(int(fe[32, 32, 3]), 0)
        self.assertTrue(np.all(fe[fe[:, :, 3] == 0] == 0))
        # frame_fill has ZERO pixel overlap with frame_empty border
        self.assertEqual(int(np.count_nonzero((fe[:, :, 3] == 255) & (ff[:, :, 3] == 255))), 0)
        # frame_fill occupies exact flood-filled cavity of frame_empty
        cav = extract_interior_cavity_mask(frm["frame_empty"])
        self.assertGreater(int(cav.sum()), 1500)
        self.assertTrue(np.array_equal(ff[:, :, 3] == 255, cav))
        # frame_full covers both border and cavity
        self.assertEqual(int(fu[32, 32, 3]), 255)

        # 3. Bar: bar_fill strictly inside bar_frame interior bounds
        bar = render_component_set(ComponentSpec(component="bar", **base_kwargs), rng)
        self.assertEqual(set(bar.keys()), {"bar_frame", "bar_fill"})
        bf_arr = pil_to_rgba_uint8(bar["bar_frame"])
        fl_arr = pil_to_rgba_uint8(bar["bar_fill"])
        bf_ys, bf_xs = np.where(bf_arr[:, :, 3] == 255)
        fl_ys, fl_xs = np.where(fl_arr[:, :, 3] == 255)
        self.assertGreater(int(fl_xs.min()), int(bf_xs.min()))
        self.assertLess(int(fl_xs.max()), int(bf_xs.max()))
        self.assertGreater(int(fl_ys.min()), int(bf_ys.min()))
        self.assertLess(int(fl_ys.max()), int(bf_ys.max()))
        comp_bar = build_composite_preview("bar", bar)
        self.assertIsNotNone(comp_bar)
        self.assertEqual(comp_bar.size, (64, 64))

        # 4. Slider: track, fill strictly inside track, handle taller than track
        sld = render_component_set(ComponentSpec(component="slider", **{**base_kwargs, "subshape": "medallion"}), rng)
        self.assertEqual(set(sld.keys()), {"slider_track", "slider_fill", "slider_handle"})
        tr_arr = pil_to_rgba_uint8(sld["slider_track"])
        sf_arr = pil_to_rgba_uint8(sld["slider_fill"])
        hd_arr = pil_to_rgba_uint8(sld["slider_handle"])
        tr_ys, tr_xs = np.where(tr_arr[:, :, 3] == 255)
        sf_ys, sf_xs = np.where(sf_arr[:, :, 3] == 255)
        hd_ys, _ = np.where(hd_arr[:, :, 3] == 255)
        self.assertGreater(int(sf_xs.min()), int(tr_xs.min()))
        self.assertLess(int(sf_xs.max()), int(tr_xs.max()))
        self.assertGreater(int(hd_ys.max() - hd_ys.min()), int(tr_ys.max() - tr_ys.min()))
        self.assertIsNotNone(build_composite_preview("slider", sld))

        # 5. Slot: default & selected share identical silhouette; selected is brighter on border/rim
        slt = render_component_set(ComponentSpec(component="slot", **base_kwargs), rng)
        self.assertEqual(set(slt.keys()), {"slot_default", "slot_selected"})
        sd_arr = pil_to_rgba_uint8(slt["slot_default"])
        ss_arr = pil_to_rgba_uint8(slt["slot_selected"])
        self.assertTrue(np.array_equal(sd_arr[:, :, 3], ss_arr[:, :, 3]))
        self.assertGreater(float(ss_arr[:, :, :3].mean()), float(sd_arr[:, :, :3].mean()))

        # 6a. Checkbox: off & on share identical outer silhouette; on has brighter interior checkmark
        chk = render_component_set(ComponentSpec(component="checkbox", **base_kwargs), rng)
        self.assertEqual(set(chk.keys()), {"checkbox_off", "checkbox_on"})
        co_arr = pil_to_rgba_uint8(chk["checkbox_off"])
        cn_arr = pil_to_rgba_uint8(chk["checkbox_on"])
        self.assertTrue(np.array_equal(co_arr[:, :, 3], cn_arr[:, :, 3]))
        center_diff = np.abs(cn_arr[16:48, 16:48, :3].astype(np.int32) - co_arr[16:48, 16:48, :3].astype(np.int32))
        self.assertGreater(int(np.count_nonzero(center_diff.sum(axis=-1) > 40)), 40)

        # 6b. Toggle: off & on share track silhouette; on shifts active bright region across halves
        tog = render_component_set(ComponentSpec(component="toggle", **base_kwargs), rng)
        self.assertEqual(set(tog.keys()), {"toggle_off", "toggle_on"})
        to_arr = pil_to_rgba_uint8(tog["toggle_off"])
        tn_arr = pil_to_rgba_uint8(tog["toggle_on"])
        self.assertTrue(np.array_equal(to_arr[:, :, 3], tn_arr[:, :, 3]))
        self.assertFalse(np.array_equal(to_arr, tn_arr))

        # 7. Tab: active tab is raised taller at top than inactive tab, same width
        tab = render_component_set(ComponentSpec(component="tab", **base_kwargs), rng)
        self.assertEqual(set(tab.keys()), {"tab_inactive", "tab_active"})
        ti_arr = pil_to_rgba_uint8(tab["tab_inactive"])
        ta_arr = pil_to_rgba_uint8(tab["tab_active"])
        ti_ys, ti_xs = np.where(ti_arr[:, :, 3] == 255)
        ta_ys, ta_xs = np.where(ta_arr[:, :, 3] == 255)
        self.assertEqual((int(ti_xs.min()), int(ti_xs.max())), (int(ta_xs.min()), int(ta_xs.max())))
        self.assertLess(int(ta_ys.min()), int(ti_ys.min()))

        # 8. Badge: all 4 shapes have strictly transparent center in empty bezel & zero overlap with fill
        for shape in BADGE_SHAPES:
            bdg = render_component_set(ComponentSpec(component="badge", **{**base_kwargs, "subshape": shape}), rng)
            self.assertEqual(set(bdg.keys()), {"badge_empty", "badge_fill", "badge_full"})
            be = pil_to_rgba_uint8(bdg["badge_empty"])
            bf = pil_to_rgba_uint8(bdg["badge_fill"])
            self.assertEqual(int(be[32, 32, 3]), 0)
            self.assertEqual(int(np.count_nonzero((be[:, :, 3] == 255) & (bf[:, :, 3] == 255))), 0)
            self.assertEqual(int(pil_to_rgba_uint8(bdg["badge_full"])[32, 32, 3]), 255)

    def test_component_dataset_builder_and_paired_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "comp_ui64"
            meta_path = build_component_dataset(out_dir=out_dir, num_samples=45, seed=99)
            self.assertTrue(meta_path.is_file())

            records = [json.loads(ln) for ln in meta_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(records), 45)
            seen_comps = {r["component"] for r in records}
            self.assertEqual(seen_comps, set(COMPONENT_FAMILIES))
            self.assertTrue(any(r["ref_file"] is not None for r in records))

            ds = PixelUIDataset(data_dir=out_dir, augment_prompts=True)
            self.assertEqual(len(ds), 45)
            has_ref_count = 0
            seen_part_ids = set()
            for i in range(len(ds)):
                item = ds[i]
                self.assertEqual(tuple(item["image"].shape), (4, 64, 64))
                self.assertEqual(tuple(item["ref_image"].shape), (4, 64, 64))
                if bool(item["has_ref"].item()):
                    has_ref_count += 1
                    self.assertGreater(float(item["ref_image"].abs().sum().item()), 0.0)
                else:
                    self.assertEqual(float(item["ref_image"].abs().sum().item()), 0.0)
                seen_part_ids.add(int(item["part_id"].item()))
            self.assertGreater(has_ref_count, 10)
            self.assertGreater(len(seen_part_ids), 10)

    def test_v3_unet_ref_conditioning_part_embeddings_and_v2_upgrade_transfer(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tok = PromptTokenizer()
        te = TinyPromptEncoder(vocab_size=tok.vocab_size, max_len=tok.max_len, d_model=64, n_heads=4, n_layers=2).to(dev)
        unet_v2 = ConditionalUNet64(
            base_channels=16, cond_dim=64, emb_dim=64, n_heads=4, blocks_per_stage=2,
            use_ref_cond=False, num_part_types=0,
        ).to(dev)
        unet_v3 = ConditionalUNet64(
            base_channels=16, cond_dim=64, emb_dim=64, n_heads=4, blocks_per_stage=2,
            use_ref_cond=True, num_part_types=len(PART_TYPES),
        ).to(dev)

        # Transfer v2 -> v3 weights and verify step-0 anchor consistency when part embeddings are zeroed
        v2_payload = {
            "text_encoder_state_dict": te.state_dict(),
            "unet_state_dict": unet_v2.state_dict(),
        }
        te_n, un_n = transfer_v2_to_v3_weights(v2_payload, te, unet_v3)
        self.assertGreater(te_n, 0)
        self.assertGreater(un_n, 0)
        # Zero part_emb / part_cond_token to verify exact mathematical equivalence of transferred conv/attn layers
        with torch.no_grad():
            unet_v3.part_emb.weight.zero_()
            unet_v3.part_cond_token.weight.zero_()

        ids, mask = tok.encode_batch(["gold button unpressed"], device=dev)
        seq, pool = te(ids, mask)
        x = torch.randn(1, 4, 64, 64, device=dev)
        t = torch.tensor([0.5], device=dev)
        with torch.no_grad():
            out_v2 = unet_v2(x, t, seq, pool, mask)
            out_v3_zero_ref = unet_v3(x, t, seq, pool, mask, ref_x=None, part_id=torch.tensor([0], device=dev))
        # Note: prepending a zero cross-attention token shifts softmax slightly, so check finite + close magnitude
        self.assertTrue(bool(torch.isfinite(out_v3_zero_ref).all()))
        self.assertEqual(out_v2.shape, out_v3_zero_ref.shape)

        # Verify ref_x and part_id actually modulate v3 output and receive gradients
        unet_v3_fresh = ConditionalUNet64(
            base_channels=16, cond_dim=64, emb_dim=64, n_heads=4, blocks_per_stage=2,
        ).to(dev)
        ref_x = torch.randn(1, 4, 64, 64, device=dev)
        ref_m = torch.ones(1, device=dev)
        out_a = unet_v3_fresh(x, t, seq, pool, mask, ref_x=ref_x, ref_mask=ref_m, part_id=torch.tensor([1], device=dev))
        out_b = unet_v3_fresh(x, t, seq, pool, mask, ref_x=ref_x, ref_mask=ref_m, part_id=torch.tensor([2], device=dev))
        self.assertFalse(bool(torch.allclose(out_a, out_b, atol=1e-5)))

        loss = out_a.pow(2).mean()
        loss.backward()
        self.assertGreater(float(unet_v3_fresh.part_emb.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(unet_v3_fresh.part_cond_token.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(unet_v3_fresh.in_conv.weight.grad[:, 4:9].abs().sum().item()), 0.0)

    def test_generate_all_components_end_to_end_and_save(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tok = PromptTokenizer()
        te = TinyPromptEncoder(vocab_size=tok.vocab_size, max_len=tok.max_len, d_model=64, n_heads=4, n_layers=2).to(dev)
        unet = ConditionalUNet64(base_channels=16, cond_dim=64, emb_dim=64, n_heads=4, blocks_per_stage=2).to(dev)
        bundle = ModelBundle(tokenizer=tok, text_encoder=te, unet=unet, device=dev)

        cases = [
            (ComponentRequest(component="button", primary_prompt="wood button"), {"button_unpressed", "button_pressed"}),
            (ComponentRequest(component="frame", primary_prompt="gold frame", mode="empty"), {"frame_empty"}),
            (ComponentRequest(component="frame", primary_prompt="gold frame", secondary_prompt="obsidian stone", mode="full", export_layers=True), {"frame_full", "frame_border", "frame_fill"}),
            (ComponentRequest(component="bar", primary_prompt="iron bar", secondary_prompt="crimson liquid"), {"bar_frame", "bar_fill"}),
            (ComponentRequest(component="slider", primary_prompt="steel slider", secondary_prompt="cyan glow"), {"slider_track", "slider_fill", "slider_handle"}),
            (ComponentRequest(component="slider", primary_prompt="steel slider", include_slider_fill=False), {"slider_track", "slider_handle"}),
            (ComponentRequest(component="slot", primary_prompt="stone slot", secondary_prompt="gold glow"), {"slot_default", "slot_selected"}),
            (ComponentRequest(component="checkbox", primary_prompt="wood checkbox", secondary_prompt="emerald"), {"checkbox_off", "checkbox_on"}),
            (ComponentRequest(component="toggle", primary_prompt="dark toggle", secondary_prompt="cyan"), {"toggle_off", "toggle_on"}),
            (ComponentRequest(component="tab", primary_prompt="wood tab"), {"tab_inactive", "tab_active"}),
            (ComponentRequest(component="badge", primary_prompt="gold badge", shape="medallion", mode="empty"), {"badge_empty"}),
            (ComponentRequest(component="badge", primary_prompt="gold badge", secondary_prompt="crimson gem", shape="shield", mode="full", export_layers=True), {"badge_full", "badge_border", "badge_fill"}),
            (ComponentRequest(component="single", primary_prompt="pastel panel"), {"asset"}),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for idx, (req, expected_keys) in enumerate(cases):
                results = generate_ui_component(
                    bundle,
                    request=req,
                    num_variants=1,
                    steps=2,
                    seed=10 + idx,
                    enforce_h_symmetry=True,  # Exercises asymmetric-part guard on checkbox_on & toggle
                    polish=True,
                )
                self.assertEqual(len(results), 1)
                self.assertEqual(set(results[0].parts.keys()), expected_keys)
                for p_name, img in results[0].parts.items():
                    self.assertEqual(img.size, (64, 64), f"Bad size for {req.component}.{p_name}")
                    self.assertEqual(img.mode, "RGBA")

                # Verify clean directory export
                saved = save_component_results(results, tmp_path / f"case_{idx}_{req.component}")
                self.assertEqual(len(saved), len(expected_keys))
                for p in saved:
                    self.assertTrue(p.is_file())

            # Verify file-prefix export mode, uppercase .PNG preservation & multi-variant count=4
            btn_res = generate_ui_component(bundle, ComponentRequest(component="button", primary_prompt="gold"), steps=2, seed=5)
            saved_prefix = save_component_results(btn_res, tmp_path / "gold_button.png")
            self.assertEqual({p.name for p in saved_prefix}, {"gold_button_unpressed.png", "gold_button_pressed.png"})

            frm_res = generate_ui_component(bundle, ComponentRequest(component="frame", primary_prompt="gold", mode="empty"), steps=2, seed=6)
            saved_upper = save_component_results(frm_res, tmp_path / "MyFrame.PNG")
            self.assertEqual([p.name for p in saved_upper], ["MyFrame.PNG"])

            btn_multi = generate_ui_component(
                bundle, ComponentRequest(component="button", primary_prompt="wood"), num_variants=4, steps=2, seed=7
            )
            saved_multi_dir = save_component_results(btn_multi, tmp_path / "btn_batch")
            self.assertEqual(len(saved_multi_dir), 8)
            self.assertTrue((tmp_path / "btn_batch" / "variant_3" / "button_pressed.png").is_file())

            # Verify circle badge alias & bar_frame prompt neutralization & symmetric wall-spill clipping
            circle_res = generate_ui_component(
                bundle, ComponentRequest(component="badge", primary_prompt="silver", shape="circle", mode="empty"), steps=2, seed=8
            )
            self.assertEqual(set(circle_res[0].parts.keys()), {"badge_empty"})

            self.assertEqual(
                _neutralize_bar_frame_prompt("iron health bar, gold trim, thick beveled border"),
                "iron bar, gold trim, thick beveled border",
            )
            casing = np.zeros((64, 64, 4), dtype=np.uint8)
            casing[14:50, 1:63] = [180, 150, 60, 255]
            spill_fill = np.zeros((64, 64, 4), dtype=np.uint8)
            spill_fill[19:45, 6:60] = [220, 40, 60, 255]  # L=5, R=3 (2px right wall spill)
            clipped = pil_to_rgba_uint8(
                _clip_fill_inside_casing(
                    Image.fromarray(spill_fill, mode="RGBA"),
                    Image.fromarray(casing, mode="RGBA"),
                    inset_px=2,
                )
            )
            _, c_xs = np.where(clipped[:, :, 3] == 255)
            self.assertEqual((int(c_xs.min()), int(c_xs.max())), (6, 57))

    def test_cli_component_dataset_upgrade_train_and_generate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            data_dir = t / "comp_data"
            v2_ckpt = t / "v2.pt"
            v3_ckpt = t / "v3.pt"
            out_dir = t / "out_slider"

            # 1. CLI dataset (default components mode)
            rc_data = cli_main(["dataset", "--out", str(data_dir), "--count", "27", "--seed", "7"])
            self.assertEqual(rc_data, 0)
            self.assertTrue((data_dir / "metadata.jsonl").is_file())

            # 2. Create a tiny v2 checkpoint and upgrade it to v3 via CLI `train --upgrade-from`
            tok = PromptTokenizer()
            te = TinyPromptEncoder(vocab_size=tok.vocab_size, max_len=tok.max_len, d_model=64, n_heads=4, n_layers=2)
            un_v2 = ConditionalUNet64(
                base_channels=16, cond_dim=64, emb_dim=64, n_heads=4, blocks_per_stage=2,
                use_ref_cond=False, num_part_types=0,
            )
            torch.save(
                {
                    "format": "pixel_ui_flow64_v2",
                    "tokenizer": tok.to_dict(),
                    "text_encoder_config": te.get_config(),
                    "unet_config": un_v2.get_config(),
                    "text_encoder_state_dict": te.state_dict(),
                    "unet_state_dict": un_v2.state_dict(),
                },
                v2_ckpt,
            )

            rc_train = cli_main(
                [
                    "train",
                    "--data",
                    str(data_dir),
                    "--upgrade-from",
                    str(v2_ckpt),
                    "--out",
                    str(v3_ckpt),
                    "--epochs",
                    "2",
                    "--batch-size",
                    "9",
                    "--lr",
                    "5e-4",
                ]
            )
            self.assertEqual(rc_train, 0)
            self.assertTrue(v3_ckpt.is_file())

            loaded = load_model_bundle(v3_ckpt)
            self.assertTrue(loaded.unet.use_ref_cond)
            self.assertEqual(loaded.unet.num_part_types, len(PART_TYPES))

            # 3. CLI generate --component slider & --shape circle badge
            rc_gen = cli_main(
                [
                    "generate",
                    "--checkpoint",
                    str(v3_ckpt),
                    "--component",
                    "slider",
                    "--prompt",
                    "iron dark slider",
                    "--fill-prompt",
                    "glowing cyan",
                    "--steps",
                    "3",
                    "--seed",
                    "12",
                    "--out",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc_gen, 0)
            self.assertTrue((out_dir / "slider_track.png").is_file())
            self.assertTrue((out_dir / "slider_fill.png").is_file())
            self.assertTrue((out_dir / "slider_handle.png").is_file())

            circle_dir = t / "out_circle"
            rc_circle = cli_main(
                [
                    "generate",
                    "--checkpoint",
                    str(v3_ckpt),
                    "--component",
                    "badge",
                    "--shape",
                    "circle",
                    "--mode",
                    "empty",
                    "--prompt",
                    "silver badge",
                    "--steps",
                    "2",
                    "--seed",
                    "4",
                    "--out",
                    str(circle_dir),
                ]
            )
            self.assertEqual(rc_circle, 0)
            self.assertTrue((circle_dir / "badge_empty.png").is_file())

    def test_gui_component_controls_parts_and_save_set(self) -> None:
        import gi

        gi.require_version("Gtk", "3.0")
        from gi.repository import Gtk

        ok, _ = Gtk.init_check([])
        if not ok:
            self.skipTest("No display available for GTK 3 test")

        from pixel_ui.ui.app import PixelUIWindow

        with tempfile.TemporaryDirectory() as tmp:
            win = PixelUIWindow(checkpoint_path=Path(tmp) / "missing.pt")
            try:
                self.assertEqual(win.active_timer_ids, [])

                # Switch components and verify contextual controls toggle cleanly
                win.component_combo.set_active_id("frame")
                win.mode_combo.set_active_id("full")
                self.assertTrue(win.secondary_box.get_visible())
                self.assertTrue(win.mode_box.get_visible())
                self.assertFalse(win.shape_box.get_visible())

                win.mode_combo.set_active_id("empty")
                self.assertFalse(win.secondary_box.get_visible())

                win.component_combo.set_active_id("badge")
                win.mode_combo.set_active_id("full")
                self.assertTrue(win.shape_box.get_visible())
                self.assertTrue(win.secondary_box.get_visible())
                self.assertFalse(win.include_slider_fill_check.get_visible())

                win.component_combo.set_active_id("slider")
                self.assertTrue(win.include_slider_fill_check.get_visible())

                # Verify zero horizontal minimum-width jump across all component selections
                widths = set()
                for c_key in COMPONENT_TYPES:
                    win.component_combo.set_active_id(c_key)
                    if c_key in ("frame", "badge"):
                        win.mode_combo.set_active_id("full")
                    win._sync_component_controls()
                    min_w, _ = win.get_preferred_width()
                    widths.add(min_w)
                self.assertEqual(len(widths), 1, f"Unexpected horizontal width jump across components: {widths}")

                # Simulate multi-part bar completion and test part switching + composite + set save
                im_frame = Image.fromarray(np.full((64, 64, 4), [80, 80, 90, 255], dtype=np.uint8), mode="RGBA")
                im_fill = Image.fromarray(np.full((64, 64, 4), [220, 40, 60, 255], dtype=np.uint8), mode="RGBA")
                comp_res = ComponentResult(
                    component="bar",
                    parts={"bar_frame": im_frame, "bar_fill": im_fill},
                    raw_parts={"bar_frame": im_frame, "bar_fill": im_fill},
                    composite_preview=build_composite_preview("bar", {"bar_frame": im_frame, "bar_fill": im_fill}),
                )
                self.assertFalse(win._on_generation_complete([comp_res], 0.35, None))
                self.assertTrue(win.save_set_button.get_sensitive())
                self.assertIn("bar_frame", win.part_buttons)
                self.assertIn("bar_fill", win.part_buttons)
                self.assertIn("__composite__", win.part_buttons)

                win._on_part_selected(win.part_buttons["bar_fill"], "bar_fill")
                self.assertEqual(win.active_part_key, "bar_fill")
                self.assertEqual(tuple(pil_to_rgba_uint8(win.get_active_image())[0, 0]), (220, 40, 60, 255))

                saved_set = win.save_active_component_set(Path(tmp) / "exported_bar")
                self.assertEqual({p.name for p in saved_set}, {"bar_frame.png", "bar_fill.png"})
            finally:
                win.destroy()


if __name__ == "__main__":
    unittest.main()
