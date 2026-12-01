"""Image+text encoder-free projection, bidirectional sliding mask, and residency tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from _common import (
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


if __name__ == "__main__":
    unittest.main()
