"""Checkpoint remap, single-file & sharded safetensors, and strict key checks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from _common import (
    Gemma4UnifiedTestCase,
    detect_test_device,
    expected_weight_shapes,
    has_native_infinilm,
    make_tiny_unified_config,
    write_synthetic_checkpoint,
)


class TestGemma4UnifiedCheckpoint(Gemma4UnifiedTestCase):
    def test_remapper_contract_and_guards(self):
        from infinilm.modeling_utils import _WEIGHT_REMAPPER, _remap_gemma4_unified

        self.assertIs(_WEIGHT_REMAPPER["gemma4_unified"], _remap_gemma4_unified)
        cfg = make_tiny_unified_config(tie_word_embeddings=True)

        # 0-D layer_scalar is normalized to [1], and redundant tied lm_head is skipped.
        sd = {
            "model.language_model.layers.0.layer_scalar": np.array(
                1.0, dtype=np.float32
            ),
            "model.language_model.embed_tokens.weight": np.zeros(
                (256, 64), dtype=np.float32
            ),
            "lm_head.weight": np.zeros((256, 64), dtype=np.float32),
        }
        remapped = _remap_gemma4_unified(sd, cfg)
        self.assertEqual(
            remapped["model.language_model.layers.0.layer_scalar"].shape, (1,)
        )
        self.assertNotIn("lm_head.weight", remapped)

        # Full attention layer (index 2 in tiny config) must reject v_proj when attention_k_eq_v=True.
        bad_sd = {
            "model.language_model.layers.2.self_attn.v_proj.weight": np.zeros(
                (32, 64), dtype=np.float32
            )
        }
        with self.assertRaises(ValueError):
            _remap_gemma4_unified(bad_sd, cfg)

        # Sliding attention layer (index 0) accepts v_proj cleanly.
        good_sd = {
            "model.language_model.layers.0.self_attn.v_proj.weight": np.zeros(
                (32, 64), dtype=np.float32
            )
        }
        out = _remap_gemma4_unified(good_sd, cfg)
        self.assertIn("model.language_model.layers.0.self_attn.v_proj.weight", out)

    @unittest.skipUnless(has_native_infinilm(), "_infinilm native module not built")
    def test_single_file_and_sharded_strict_loading(self):
        import infinilm._core as infinicore
        from infinilm.cache import StaticKVCacheConfig
        from infinilm.distributed import DistConfig
        from infinilm.infer_engine import InferEngine
        from infinilm.modeling_utils import load_model_state_dict_by_file

        device_type = detect_test_device()
        cfg = make_tiny_unified_config(tie_word_embeddings=True)
        expected_keys = set(expected_weight_shapes(cfg).keys())

        for sharded in (False, True):
            with self.subTest(sharded=sharded), tempfile.TemporaryDirectory() as tmpdir:
                model_dir = Path(tmpdir)
                write_synthetic_checkpoint(model_dir, cfg, sharded=sharded)
                engine = InferEngine(
                    str(model_dir),
                    device=infinicore.device(device_type, 0),
                    distributed_config=DistConfig(1),
                    cache_config=StaticKVCacheConfig(
                        max_batch_size=1, max_cache_len=32
                    ),
                    attention_backend="default",
                )
                self.assertEqual(set(engine.state_dict_keyname()), expected_keys)
                self.assertNotIn("lm_head.weight", engine.state_dict_keyname())
                load_model_state_dict_by_file(
                    engine, str(model_dir), dtype=engine.dtype
                )

    @unittest.skipUnless(has_native_infinilm(), "_infinilm native module not built")
    def test_missing_and_unexpected_keys_raise_explicitly(self):
        import infinilm._core as infinicore
        from infinilm.cache import StaticKVCacheConfig
        from infinilm.distributed import DistConfig
        from infinilm.infer_engine import InferEngine
        from infinilm.modeling_utils import load_model_state_dict_by_file

        device_type = detect_test_device()
        cfg = make_tiny_unified_config(tie_word_embeddings=True)

        # 1. Missing layer_scalar must fail finalization.
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir)
            write_synthetic_checkpoint(
                model_dir,
                cfg,
                drop_keys=["model.language_model.layers.0.layer_scalar"],
            )
            engine = InferEngine(
                str(model_dir),
                device=infinicore.device(device_type, 0),
                distributed_config=DistConfig(1),
                cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=32),
                attention_backend="default",
            )
            with self.assertRaises(Exception):
                load_model_state_dict_by_file(
                    engine, str(model_dir), dtype=engine.dtype
                )

        # 2. Unexpected key must fail finalization.
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir)
            write_synthetic_checkpoint(
                model_dir,
                cfg,
                extra_tensors={
                    "model.language_model.bogus.weight": np.zeros(
                        (4,), dtype=np.float32
                    )
                },
            )
            engine = InferEngine(
                str(model_dir),
                device=infinicore.device(device_type, 0),
                distributed_config=DistConfig(1),
                cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=32),
                attention_backend="default",
            )
            with self.assertRaises(Exception):
                load_model_state_dict_by_file(
                    engine, str(model_dir), dtype=engine.dtype
                )


if __name__ == "__main__":
    unittest.main()
