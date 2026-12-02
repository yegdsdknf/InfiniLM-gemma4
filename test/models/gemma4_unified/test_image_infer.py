"""Image+text encoder-free projection, bidirectional sliding mask, and residency tests."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from _common import (
    assert_device_trace_no_cpu_fallback,
    detect_test_device,
    has_native_infinilm,
    make_tiny_unified_config,
    write_synthetic_checkpoint,
)


class TestGemma4UnifiedImageInfer(unittest.TestCase):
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
        """A visual block longer than sliding_window must still mask k <= q - sliding_window."""
        import infinilm._core as infinicore
        from infinilm.cache import StaticKVCacheConfig
        from infinilm.distributed import DistConfig
        from infinilm.infer_engine import InferEngine
        from infinilm.modeling_utils import load_model_state_dict_by_file

        device_type = detect_test_device()
        # Single sliding layer with sliding_window=4 and a 6-token visual block [1, 7).
        # At the last token q=6 (end of visual block), k=1 and k=2 satisfy k <= q - 4,
        # so perturbing visual patch 0 (at k=1) MUST NOT change logits at q=6!
        cfg = make_tiny_unified_config(
            num_layers=1,
            sliding_window=4,
            tie_word_embeddings=True,
        )
        cfg["text_config"]["layer_types"] = ["sliding_attention"]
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

            rng = np.random.default_rng(19)
            img_a = rng.standard_normal((6, 108)).astype(np.float32)
            # Use directional (non-constant) perturbations so LayerNorm (patch_ln1)
            # does not cancel the change via shift/scale invariance.
            img_b = img_a.copy()
            img_b[0] = (
                -img_a[0] + rng.standard_normal(108).astype(np.float32) * 3.0
            )  # Perturb k=1 (outside window of q=6 since 6 - 1 = 5 >= 4)
            img_c = img_a.copy()
            img_c[3] = (
                -img_a[3] + rng.standard_normal(108).astype(np.float32) * 3.0
            )  # Perturb k=4 (inside window of q=6 since 6 - 4 = 2 < 4)
            pos = np.array([[i, 0] for i in range(6)], dtype=np.int64)
            tokens = [2, 240, 240, 240, 240, 240, 240]

            def run_logits(img_arr):
                engine.reset_cache(
                    StaticKVCacheConfig(max_batch_size=1, max_cache_len=32)
                )
                out = engine.forward_raw(
                    infinicore.from_list([tokens], dtype=infinicore.int64),
                    position_ids=infinicore.from_list(
                        [list(range(len(tokens)))], dtype=infinicore.int64
                    ),
                    past_kv_lengths=infinicore.from_list([0], dtype=infinicore.int32),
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
                    image_bound=[infinicore.from_list([1, 7], dtype=infinicore.int64)],
                    image_req_ids=[0],
                    visual_token_ranges=[1, 7],
                    sample_all_positions=False,
                    top_k=1,
                    top_p=1.0,
                    temperature=1.0,
                )
                return out["logits"].to_numpy()

            logits_a = run_logits(img_a)
            logits_b = run_logits(img_b)
            logits_c = run_logits(img_c)

            suppressed = set(cfg["suppress_tokens"])
            vocab_size = logits_a.shape[-1]
            valid_mask = np.array(
                [i not in suppressed for i in range(vocab_size)], dtype=bool
            )
            for logits in (logits_a, logits_b, logits_c):
                self.assertTrue(np.all(np.isfinite(logits[..., valid_mask])))
                self.assertTrue(np.all(np.isneginf(logits[..., ~valid_mask])))

            # k=1 MUST be masked from q=6 despite sharing the same visual block!
            np.testing.assert_allclose(
                logits_a[..., valid_mask],
                logits_b[..., valid_mask],
                rtol=1e-5,
                atol=1e-5,
            )
            # k=4 MUST remain visible from q=6!
            self.assertGreater(
                float(
                    np.max(
                        np.abs(logits_a[..., valid_mask] - logits_c[..., valid_mask])
                    )
                ),
                1e-4,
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
            env = dict(os.environ)
            env["INFINI_OPS_TRACE_CALLS"] = "1"
            cmd = [
                sys.executable,
                "-c",
                (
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
                ),
            ]
            proc = subprocess.run(
                cmd, env=env, capture_output=True, text=True, check=True
            )
            assert_device_trace_no_cpu_fallback(
                proc.stdout + "\n" + proc.stderr,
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


if __name__ == "__main__":
    unittest.main()
