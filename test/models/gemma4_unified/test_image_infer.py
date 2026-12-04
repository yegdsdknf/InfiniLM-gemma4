"""Image+text encoder-free projection, bidirectional sliding mask, and residency tests."""

from __future__ import annotations

import base64
import io
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from _common import (
    Gemma4UnifiedTestCase,
    detect_test_device,
    device_trace_log_path,
    has_native_infinilm,
    load_checkpoint_generation_ids,
    make_tiny_unified_config,
    run_device_trace_subprocess,
    write_synthetic_checkpoint,
)


class TestGemma4UnifiedImageInfer(Gemma4UnifiedTestCase):
    def test_remote_images_are_rejected_before_open(self):
        from unittest.mock import patch

        from infinilm.multimodal.multimodal import resolve_multimodal_inputs

        with patch("PIL.Image.open") as open_image:
            for item in (
                {"type": "image_url", "image_url": {"url": "http://example.test/img"}},
                {"type": "image", "image": "  HTTPS://example.test/img  "},
            ):
                with self.subTest(item=item):
                    with self.assertRaisesRegex(
                        ValueError, r"Remote HTTP\(S\) media URLs"
                    ):
                        resolve_multimodal_inputs([{"role": "user", "content": [item]}])
            open_image.assert_not_called()

    def test_local_path_image_url_text_first_order(self):
        from infinilm.multimodal.multimodal import (
            has_multimodal_inputs,
            resolve_multimodal_inputs,
        )
        from infinilm.processors.gemma4_unified_processor import (
            normalize_gemma4_chat_messages,
        )
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmpdir:
            jpg_path = Path(tmpdir) / "pikachu.jpg"
            png_path = Path(tmpdir) / "highway.png"
            Image.new("RGB", (720, 720), (240, 200, 20)).save(jpg_path, format="JPEG")
            Image.new("RGB", (1024, 620), (30, 80, 160)).save(png_path, format="PNG")

            for img_path, expected_size, prompt_text in (
                (jpg_path, (720, 720), "请描述这张图片的主体、动作和场景。"),
                (
                    png_path,
                    (1024, 620),
                    "请描述这张图片中的主要物体、道路方向和可见文字。",
                ),
            ):
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt_text},
                            {
                                "type": "image_url",
                                "image_url": {"url": str(img_path.resolve())},
                            },
                        ],
                    }
                ]
                self.assertTrue(has_multimodal_inputs(messages))
                media = resolve_multimodal_inputs(messages)
                self.assertEqual(len(media["images"]), 1)
                self.assertEqual(media["images"][0].mode, "RGB")
                self.assertEqual(media["images"][0].size, expected_size)
                self.assertEqual(media["image_urls"], [str(img_path.resolve())])

                normalized = normalize_gemma4_chat_messages(messages)
                self.assertEqual(
                    normalized[0]["content"],
                    [{"type": "text", "text": prompt_text}, {"type": "image"}],
                )

    def test_patch_compaction_and_multi_image_spans(self):
        from infinilm.processors.gemma4_unified_processor import (
            assemble_multimodal_spans,
            compact_valid_image_patches,
        )

        # Two images with dynamic resolutions padded to max_patches=5:
        # img 0 has 3 valid patches + 2 (-1, -1) padding rows;
        # img 1 has 2 valid patches + 3 (-1, -1) padding rows.
        pv = np.arange(2 * 5 * 108, dtype=np.float32).reshape(2, 5, 108)
        pos = np.array(
            [
                [[0, 0], [1, 0], [0, 1], [-1, -1], [-1, -1]],
                [[0, 0], [1, 0], [-1, -1], [-1, -1], [-1, -1]],
            ],
            dtype=np.int64,
        )
        c_pv, c_pos = compact_valid_image_patches(pv, pos, expected_patch_dim=108)
        self.assertEqual([p.shape for p in c_pv], [(3, 108), (2, 108)])
        self.assertEqual([p.shape for p in c_pos], [(3, 2), (2, 2)])

        # Sequence: [BOS, BOI, IMG, IMG, IMG, EOI, txt, BOI, IMG, IMG, EOI, txt]
        tokens = [2, 238, 240, 240, 240, 242, 10, 238, 240, 240, 242, 11]
        spans = assemble_multimodal_spans(
            tokens,
            image_token_id=240,
            audio_token_id=241,
            pixel_values=pv,
            pixel_position_ids=pos,
            raw_patch_dim=108,
        )
        self.assertEqual(spans["visual_token_ranges"], [2, 5, 8, 10])
        self.assertEqual(spans["image_req_ids"], [0, 0])
        np.testing.assert_array_equal(spans["image_bound"][0], np.array([2, 5]))
        np.testing.assert_array_equal(spans["image_bound"][1], np.array([8, 10]))

        # Placeholder count mismatch must raise explicitly.
        bad_tokens = [2, 238, 240, 240, 242, 10, 238, 240, 240, 242, 11]
        with self.assertRaises(ValueError):
            assemble_multimodal_spans(
                bad_tokens,
                image_token_id=240,
                audio_token_id=241,
                pixel_values=pv,
                pixel_position_ids=pos,
                raw_patch_dim=108,
            )

    def test_prefix_cache_multimodal_span_slicing(self):
        from infinilm.processors.gemma4_unified_processor import (
            assemble_multimodal_spans,
            slice_multimodal_spans_for_prefix,
        )

        pv = np.arange(2 * 3 * 108, dtype=np.float32).reshape(2, 3, 108)
        pos = np.array(
            [
                [[0, 0], [1, 0], [0, 1]],
                [[0, 0], [1, 0], [-1, -1]],
            ],
            dtype=np.int64,
        )
        # img0 at [2, 5), img1 at [8, 10)
        tokens = [2, 238, 240, 240, 240, 242, 10, 238, 240, 240, 242, 11]
        spans = assemble_multimodal_spans(
            tokens,
            image_token_id=240,
            audio_token_id=241,
            pixel_values=pv,
            pixel_position_ids=pos,
            raw_patch_dim=108,
        )
        # Prefix hit of 6 tokens skips img0 [2, 5), shifts img1 [8, 10) -> local [2, 4), keeps global [8, 10)
        sliced = slice_multimodal_spans_for_prefix(
            spans, prefix_hit_len=6, compute_len=len(tokens) - 6
        )
        self.assertEqual(len(sliced["pixel_values"]), 1)
        np.testing.assert_array_equal(sliced["image_bound"][0], np.array([2, 4]))
        self.assertEqual(sliced["visual_token_ranges"], [8, 10])

        # Splitting inside img0 [2, 5) must raise explicitly.
        with self.assertRaises(ValueError):
            slice_multimodal_spans_for_prefix(
                spans, prefix_hit_len=3, compute_len=len(tokens) - 3
            )

    @unittest.skipUnless(
        has_native_infinilm() and detect_test_device() != "cpu",
        "Native gemma4_unified forward requires accelerator Slot 0 providers (e.g. metax)",
    )
    def test_synthetic_encoder_free_image_projection_and_merge(self):
        import infinilm._core as infinicore
        from infinilm.cache import StaticKVCacheConfig
        from infinilm.distributed import DistConfig
        from infinilm.infer_engine import GenerationConfig, InferEngine
        from infinilm.modeling_utils import load_model_state_dict_by_file

        device_type = detect_test_device()
        cfg = make_tiny_unified_config(tie_word_embeddings=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir)
            write_synthetic_checkpoint(model_dir, cfg, sharded=False)
            engine = InferEngine(
                str(model_dir),
                device=infinicore.device(device_type, 0),
                distributed_config=DistConfig(1),
                cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=32),
                attention_backend="default",
            )
            load_model_state_dict_by_file(engine, str(model_dir), dtype=engine.dtype)

            rng = np.random.default_rng(7)
            img0 = rng.standard_normal((3, 108)).astype(np.float32)
            pos0 = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.int64)
            img1 = rng.standard_normal((2, 108)).astype(np.float32)
            pos1 = np.array([[0, 0], [1, 0]], dtype=np.int64)
            tokens = [2, 238, 240, 240, 240, 242, 10, 238, 240, 240, 242, 11]

            out = engine.generate(
                infinicore.from_list([tokens], dtype=infinicore.int64),
                GenerationConfig(
                    max_new_tokens=3,
                    temperature=1.0,
                    top_k=1,
                    top_p=1.0,
                    stop_on_eos=False,
                ),
                pixel_values=[infinicore.from_numpy(img0), infinicore.from_numpy(img1)],
                image_position_ids=[
                    infinicore.from_numpy(pos0),
                    infinicore.from_numpy(pos1),
                ],
                image_bound=[
                    infinicore.from_list([2, 5], dtype=infinicore.int64),
                    infinicore.from_list([8, 10], dtype=infinicore.int64),
                ],
                image_req_ids=[0, 0],
                visual_token_ranges=[2, 5, 8, 10],
            )
            self.assertEqual(len(out), 3)

            # C++ must explicitly reject span length mismatch.
            engine.reset_cache(StaticKVCacheConfig(max_batch_size=1, max_cache_len=32))
            with self.assertRaises(Exception):
                engine.generate(
                    infinicore.from_list([tokens], dtype=infinicore.int64),
                    GenerationConfig(max_new_tokens=1, top_k=1, stop_on_eos=False),
                    pixel_values=[infinicore.from_numpy(img0)],
                    image_position_ids=[infinicore.from_numpy(pos0)],
                    image_bound=[infinicore.from_list([2, 4], dtype=infinicore.int64)],
                    image_req_ids=[0],
                )

    @unittest.skipUnless(
        has_native_infinilm() and detect_test_device() != "cpu",
        "Native gemma4_unified forward requires accelerator Slot 0 providers (e.g. metax)",
    )
    def test_long_visual_block_respects_sliding_window_lower_bound(self):
        """Verify asymmetric vision mask:
        - Sliding layer: bidirectional within the visual block (q=2 sees future k=4),
          while STILL enforcing k > q - sliding_window (q=6 cannot see out-of-window k=1).
        - Full layer: strictly causal even inside the same visual block (q=2 cannot see future k=4).
        """
        import infinilm._core as infinicore
        from infinilm.cache import StaticKVCacheConfig
        from infinilm.distributed import DistConfig
        from infinilm.infer_engine import InferEngine
        from infinilm.modeling_utils import load_model_state_dict_by_file

        device_type = detect_test_device()
        rng = np.random.default_rng(19)
        img_a = rng.standard_normal((6, 108)).astype(np.float32)
        # Use directional (non-constant) perturbations so LayerNorm (patch_ln1)
        # does not cancel the change via shift/scale invariance.
        img_b = img_a.copy()
        img_b[0] = (
            -img_a[0] + rng.standard_normal(108).astype(np.float32) * 3.0
        )  # Perturb k=1 (outside sliding_window=4 of q=6 since 6 - 1 = 5 >= 4)
        img_c = img_a.copy()
        img_c[3] = (
            -img_a[3] + rng.standard_normal(108).astype(np.float32) * 3.0
        )  # Perturb k=4 (future to q=2 inside block; within sliding_window of q=6)
        pos = np.array([[i, 0] for i in range(6)], dtype=np.int64)
        tokens = [2, 240, 240, 240, 240, 240, 240]

        def eval_single_layer(layer_type: str):
            cfg = make_tiny_unified_config(
                num_layers=1,
                sliding_window=4,
                tie_word_embeddings=True,
            )
            cfg["text_config"]["layer_types"] = [layer_type]
            with tempfile.TemporaryDirectory() as tmpdir:
                model_dir = Path(tmpdir)
                write_synthetic_checkpoint(model_dir, cfg, sharded=False, seed=42)
                engine = InferEngine(
                    str(model_dir),
                    device=infinicore.device(device_type, 0),
                    distributed_config=DistConfig(1),
                    cache_config=StaticKVCacheConfig(
                        max_batch_size=1, max_cache_len=32
                    ),
                    attention_backend="default",
                )
                load_model_state_dict_by_file(
                    engine, str(model_dir), dtype=engine.dtype
                )

                def run_all_logits(eng, img_arr):
                    eng.reset_cache(
                        StaticKVCacheConfig(max_batch_size=1, max_cache_len=32)
                    )
                    out = eng.forward_raw(
                        infinicore.from_list([tokens], dtype=infinicore.int64),
                        position_ids=infinicore.from_list(
                            [list(range(len(tokens)))], dtype=infinicore.int64
                        ),
                        past_kv_lengths=infinicore.from_list(
                            [0], dtype=infinicore.int32
                        ),
                        total_kv_lengths=infinicore.from_list(
                            [len(tokens)], dtype=infinicore.int32
                        ),
                        input_offsets=infinicore.from_list(
                            [0, len(tokens)], dtype=infinicore.int32
                        ),
                        cu_seqlens=infinicore.from_list(
                            [0, len(tokens)], dtype=infinicore.int32
                        ),
                        pixel_values=[infinicore.from_numpy(img_arr)],
                        image_position_ids=[infinicore.from_numpy(pos)],
                        image_bound=[
                            infinicore.from_list([1, 7], dtype=infinicore.int64)
                        ],
                        image_req_ids=[0],
                        visual_token_ranges=[1, 7],
                        sample_all_positions=True,
                        top_k=1,
                        top_p=1.0,
                        temperature=1.0,
                    )
                    return out["logits"].to_numpy()

                res = (
                    run_all_logits(engine, img_a),
                    run_all_logits(engine, img_b),
                    run_all_logits(engine, img_c),
                    cfg,
                )
                del engine
                return res

        # 1) Sliding layer: bidirectional within block AND respects sliding lower bound.
        s_a, s_b, s_c, s_cfg = eval_single_layer("sliding_attention")
        suppressed = set(s_cfg["suppress_tokens"])
        vocab_size = s_a.shape[-1]
        valid_mask = np.array(
            [i not in suppressed for i in range(vocab_size)], dtype=bool
        )
        for logits in (s_a, s_b, s_c):
            self.assertEqual(logits.shape[:2], (1, len(tokens)))
            self.assertTrue(np.all(np.isfinite(logits[..., valid_mask])))
            self.assertTrue(np.all(np.isneginf(logits[..., ~valid_mask])))

        # Out-of-window k=1 MUST be masked from q=6 despite sharing the visual block.
        np.testing.assert_allclose(
            s_a[:, 6, valid_mask], s_b[:, 6, valid_mask], rtol=1e-5, atol=1e-5
        )
        # In-window k=4 MUST remain visible from q=6.
        self.assertGreater(
            float(np.max(np.abs(s_a[:, 6, valid_mask] - s_c[:, 6, valid_mask]))),
            1e-4,
        )
        # Future k=4 MUST be visible from earlier q=2 within the same visual block
        # (fails immediately if sliding vision attention degrades to pure causal!).
        self.assertGreater(
            float(np.max(np.abs(s_a[:, 2, valid_mask] - s_c[:, 2, valid_mask]))),
            1e-4,
        )

        # 2) Full layer: strictly causal even inside the same visual block.
        f_a, _, f_c, _ = eval_single_layer("full_attention")
        np.testing.assert_allclose(
            f_a[:, 2, valid_mask], f_c[:, 2, valid_mask], rtol=1e-5, atol=1e-5
        )

    @unittest.skipUnless(
        has_native_infinilm() and detect_test_device() != "cpu",
        "Native gemma4_unified trace check requires accelerator Slot 0 providers (e.g. metax)",
    )
    def test_image_text_trace_zero_cpu_fallback(self):
        device_type = detect_test_device()
        cfg = make_tiny_unified_config(dtype="bfloat16", tie_word_embeddings=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir)
            write_synthetic_checkpoint(model_dir, cfg, sharded=False)
            script = (
                "import os, numpy as np, torch, infinilm._core as c; "
                "from infinilm.cache import StaticKVCacheConfig; "
                "from infinilm.distributed import DistConfig; "
                "from infinilm.infer_engine import GenerationConfig, InferEngine; "
                "from infinilm.modeling_utils import load_model_state_dict_by_file; "
                f"e = InferEngine({str(model_dir)!r}, device=c.device({device_type!r}, 0), "
                "distributed_config=DistConfig(1), "
                "cache_config=StaticKVCacheConfig(1, 32), attention_backend='default'); "
                f"load_model_state_dict_by_file(e, {str(model_dir)!r}, dtype=e.dtype); "
                "img = torch.zeros((2, 108), dtype=torch.bfloat16); "
                "pos = np.array([[0, 0], [1, 0]], dtype=np.int64); "
                "e.generate(c.from_list([[2, 238, 240, 240, 242, 10]], dtype=c.int64), "
                "GenerationConfig(max_new_tokens=2, top_k=1, top_p=1.0, temperature=1.0, stop_on_eos=False), "
                "pixel_values=[c.from_torch(img)], image_position_ids=[c.from_numpy(pos)], "
                "image_bound=[c.from_list([2, 4], dtype=c.int64)], image_req_ids=[0], "
                "visual_token_ranges=[2, 4]); os._exit(0)"
            )
            run_device_trace_subprocess(
                script,
                expected_device=device_type,
                required_ops=(
                    "LayerNorm",
                    "Embedding",
                    "RmsNorm",
                    "FusedAddRmsNorm",
                    "Gemm",
                    "RotaryEmbedding",
                    "Softmax",
                    "Gelu",
                    "Sigmoid",
                    "Argmax",
                ),
            )

    @staticmethod
    def _make_real_test_image_and_uri():
        from PIL import Image, ImageDraw

        im = Image.new("RGB", (384, 256), (20, 60, 220))
        ImageDraw.Draw(im).rectangle([110, 50, 274, 206], fill=(235, 30, 30))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(
            "ascii"
        )
        return im, uri

    @unittest.skipUnless(
        has_native_infinilm() and os.environ.get("GEMMA4_UNIFIED_MODEL_PATH"),
        "Set GEMMA4_UNIFIED_MODEL_PATH to run real 12B image LLM.chat smoke & trace",
    )
    def test_real_12b_image_llm_chat_and_trace(self):
        import gc

        from infinilm.llm import LLM, SamplingParams

        model_path = os.environ["GEMMA4_UNIFIED_MODEL_PATH"]
        device_type = detect_test_device()
        _, img_uri = self._make_real_test_image_and_uri()
        prompt_text = (
            "What colors and shape are in this image? Answer in one short sentence."
        )

        llm = LLM(
            model_path=model_path,
            device=device_type,
            dtype="bfloat16",
            cache_type="static",
            max_cache_len=4096,
            static_cache_capacity=1,
        )
        try:
            out = llm.chat(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": img_uri}},
                            {"type": "text", "text": prompt_text},
                        ],
                    }
                ],
                sampling_params=SamplingParams(
                    max_tokens=16, temperature=1.0, top_k=1, top_p=1.0
                ),
            )
            self.assertGreater(len(out[0].outputs[0].token_ids), 0)
        finally:
            llm.close()
            del llm
            gc.collect()

        if device_type != "cpu":
            script = (
                "import base64, io, os; "
                "from PIL import Image, ImageDraw; "
                "from infinilm.llm import LLM, SamplingParams; "
                "im = Image.new('RGB', (384, 256), (20, 60, 220)); "
                "ImageDraw.Draw(im).rectangle([110, 50, 274, 206], fill=(235, 30, 30)); "
                "buf = io.BytesIO(); im.save(buf, format='PNG'); "
                "uri = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii'); "
                f"llm = LLM(model_path={model_path!r}, device={device_type!r}, dtype='bfloat16', "
                "cache_type='static', max_cache_len=1024, static_cache_capacity=1); "
                "llm.chat([{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': uri}}, "
                "{'type': 'text', 'text': 'Describe colors briefly.'}]}], "
                "sampling_params=SamplingParams(max_tokens=2, temperature=1.0, top_k=1, top_p=1.0)); "
                "os._exit(0)"
            )
            run_device_trace_subprocess(
                script,
                expected_device=device_type,
                save_log_path=device_trace_log_path("image"),
                required_ops=(
                    "LayerNorm",
                    "Embedding",
                    "RmsNorm",
                    "FusedAddRmsNorm",
                    "Gemm",
                    "RotaryEmbedding",
                    "Softmax",
                    "Gelu",
                    "Sigmoid",
                    "Argmax",
                ),
            )

    @unittest.skipUnless(
        has_native_infinilm()
        and os.environ.get("GEMMA4_UNIFIED_MODEL_PATH")
        and os.environ.get("GEMMA4_UNIFIED_COMPARE_HF") == "1",
        "Set GEMMA4_UNIFIED_MODEL_PATH and GEMMA4_UNIFIED_COMPARE_HF=1 to run real 12B HF image alignment",
    )
    def test_real_12b_image_hf_greedy_alignment(self):
        import gc

        import torch
        from infinilm.llm import LLM, SamplingParams
        from transformers import AutoProcessor, Gemma4UnifiedForConditionalGeneration

        model_path = os.environ["GEMMA4_UNIFIED_MODEL_PATH"]
        device_type = detect_test_device()
        im, img_uri = self._make_real_test_image_and_uri()
        prompt_text = (
            "What colors and shape are in this image? Answer in one short sentence."
        )

        llm = LLM(
            model_path=model_path,
            device=device_type,
            dtype="bfloat16",
            cache_type="static",
            max_cache_len=4096,
            static_cache_capacity=1,
        )
        try:
            out = llm.chat(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": img_uri}},
                            {"type": "text", "text": prompt_text},
                        ],
                    }
                ],
                sampling_params=SamplingParams(
                    max_tokens=16, temperature=1.0, top_k=1, top_p=1.0
                ),
            )
            inf_ids = list(out[0].outputs[0].token_ids)
        finally:
            llm.close()
            del llm
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        hf_proc = AutoProcessor.from_pretrained(model_path)
        hf_device = "cuda" if torch.cuda.is_available() else "cpu"
        hf_model = (
            Gemma4UnifiedForConditionalGeneration.from_pretrained(
                model_path, dtype=torch.bfloat16, use_kernels=False
            )
            .to(hf_device)
            .eval()
        )
        try:
            txt = hf_proc.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": prompt_text},
                        ],
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            enc = hf_proc(text=txt, images=[im], return_tensors="pt")
            enc = {
                k: (
                    v.to(hf_device, dtype=torch.bfloat16)
                    if v.is_floating_point()
                    else v.to(hf_device)
                )
                for k, v in enc.items()
            }
            eos_token_id, suppress_tokens = load_checkpoint_generation_ids(model_path)
            with torch.no_grad():
                gen = hf_model.generate(
                    **enc,
                    max_new_tokens=16,
                    do_sample=False,
                    eos_token_id=eos_token_id,
                    suppress_tokens=suppress_tokens,
                )
            hf_ids = gen[0, enc["input_ids"].shape[1] :].tolist()
            self.assertEqual(
                inf_ids,
                hf_ids,
                f"Image greedy mismatch: InfiniLM={inf_ids} vs HF={hf_ids}",
            )
        finally:
            del hf_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
