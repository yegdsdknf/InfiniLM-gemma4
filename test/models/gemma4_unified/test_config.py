"""Config parsing and model_type isolation tests for gemma4_unified."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from _common import (
    Gemma4UnifiedTestCase,
    assert_bf16_greedy_alignment_or_near_tie,
    assert_device_trace_no_cpu_fallback,
    detect_test_device,
    device_trace_log_path,
    expected_weight_shapes,
    has_native_infinilm,
    load_checkpoint_generation_ids,
    make_official_12b_config,
    make_tiny_unified_config,
    parse_infini_ops_trace_records,
    run_device_trace_subprocess,
)


class TestGemma4UnifiedConfig(Gemma4UnifiedTestCase):
    def test_bf16_greedy_alignment_exact_match_skips_logits(self):
        get_logits = Mock()
        self.assertIs(
            assert_bf16_greedy_alignment_or_near_tie(
                [7, 1], [7, 1], get_hf_logits_at_step=get_logits
            ),
            True,
        )
        get_logits.assert_not_called()

    def test_bf16_greedy_alignment_accepts_top2_near_tie(self):
        for second_logit in (8.0, 7.875):
            with self.subTest(second_logit=second_logit):
                get_logits = Mock(
                    return_value=np.array([0.0, 8.0, second_logit, second_logit, -1.0])
                )
                self.assertIs(
                    assert_bf16_greedy_alignment_or_near_tie(
                        [7, 2, 9], [7, 1, 6], get_hf_logits_at_step=get_logits
                    ),
                    False,
                )
                get_logits.assert_called_once_with(1, [7])

    def test_bf16_greedy_alignment_rejects_top2_margin_above_limit(self):
        get_logits = Mock(return_value=[0.0, 8.0, 7.25, 7.0, 5.0, 1.0])
        with self.assertRaises(AssertionError) as raised:
            assert_bf16_greedy_alignment_or_near_tie(
                [7, 2], [7, 1], get_hf_logits_at_step=get_logits, label="test prompt"
            )
        message = str(raised.exception)
        self.assertIn("test prompt at step 1", message)
        self.assertIn("inf_ids=[7, 2], hf_ids=[7, 1]", message)
        self.assertIn(
            "HF top-5=[(1, 8.0), (2, 7.25), (3, 7.0), (4, 5.0), (5, 1.0)]", message
        )
        self.assertIn("top-2 margin=0.75", message)

    def test_bf16_greedy_alignment_rejects_token_outside_top2(self):
        get_logits = Mock(return_value=[0.0, 8.0, 7.875, 7.875, -1.0])
        with self.assertRaisesRegex(AssertionError, "top-2 margin=0.125"):
            assert_bf16_greedy_alignment_or_near_tie(
                [3], [1], get_hf_logits_at_step=get_logits
            )
        get_logits.assert_called_once_with(0, [])

    def test_bf16_greedy_alignment_rejects_hf_token_outside_top2(self):
        get_logits = Mock(return_value=[8.0, 7.875, -10.0, 0.0, -1.0])
        with self.assertRaisesRegex(AssertionError, "top-2 margin=0.125"):
            assert_bf16_greedy_alignment_or_near_tie(
                [0], [2], get_hf_logits_at_step=get_logits
            )
        get_logits.assert_called_once_with(0, [])

    def test_bf16_greedy_alignment_rejects_length_mismatch_after_matching_prefix(self):
        for inf_ids, hf_ids in (([7], [7, 1]), ([7, 1, 8], [7, 1])):
            with self.subTest(inf_ids=inf_ids, hf_ids=hf_ids):
                get_logits = Mock()
                with self.assertRaisesRegex(AssertionError, "Length mismatch"):
                    assert_bf16_greedy_alignment_or_near_tie(
                        inf_ids, hf_ids, get_hf_logits_at_step=get_logits
                    )
                get_logits.assert_not_called()

    def test_checkpoint_generation_ids(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir)
            (path / "config.json").write_text(
                json.dumps({"eos_token_id": 0, "suppress_tokens": [8]})
            )
            self.assertEqual(load_checkpoint_generation_ids(path), ([0], [8]))
            generation = path / "generation_config.json"
            generation.write_text(json.dumps({"eos_token_id": [3, 4]}))
            self.assertEqual(load_checkpoint_generation_ids(path), ([3, 4], [8]))
            generation.write_text(json.dumps({"suppress_tokens": []}))
            self.assertEqual(load_checkpoint_generation_ids(path), ([0], []))

    def test_processor_derives_multimodal_dimensions(self):
        from infinilm.processors.gemma4_unified_processor import Gemma4UnifiedProcessor

        config = {
            "vision_config": {"patch_size": 8, "pooling_kernel_size": 2},
            "audio_config": {"audio_embed_dim": 320},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "config.json").write_text(json.dumps(config))
            with patch.dict("sys.modules", {"transformers": Mock()}):
                processor = Gemma4UnifiedProcessor(tmpdir)
            self.assertEqual(processor.raw_patch_dim, 768)
            self.assertEqual(processor.audio_frame_dim, 320)

    def test_official_12b_heterogeneous_spec(self):
        cfg = make_official_12b_config()
        self.assertEqual(cfg["model_type"], "gemma4_unified")
        self.assertNotEqual(cfg["model_type"], "gemma4")

        tc = cfg["text_config"]
        self.assertEqual(tc["model_type"], "gemma4_unified_text")
        self.assertEqual(tc["num_hidden_layers"], 48)
        self.assertEqual(tc["hidden_size"], 3840)
        self.assertEqual(tc["intermediate_size"], 15360)
        self.assertEqual(tc["vocab_size"], 262144)
        self.assertEqual(tc["max_position_embeddings"], 262144)
        self.assertEqual(tc["sliding_window"], 1024)
        self.assertEqual(tc["use_bidirectional_attention"], "vision")
        self.assertTrue(tc["attention_k_eq_v"])
        self.assertEqual(tc["num_kv_shared_layers"], 0)

        sliding_layers = [
            i for i, lt in enumerate(tc["layer_types"]) if lt == "sliding_attention"
        ]
        full_layers = [
            i for i, lt in enumerate(tc["layer_types"]) if lt == "full_attention"
        ]
        self.assertEqual(len(sliding_layers), 40)
        self.assertEqual(len(full_layers), 8)
        self.assertEqual(full_layers, [5, 11, 17, 23, 29, 35, 41, 47])

        # Sliding: 16Q / 8KV, d=256; Full: 16Q / 1KV, d=512
        self.assertEqual(tc["num_attention_heads"], 16)
        self.assertEqual(tc["num_key_value_heads"], 8)
        self.assertEqual(tc["head_dim"], 256)
        self.assertEqual(tc["num_global_key_value_heads"], 1)
        self.assertEqual(tc["global_head_dim"], 512)

        # Dual-theta RoPE / proportional RoPE
        rope = tc["rope_parameters"]
        self.assertEqual(rope["sliding_attention"]["rope_theta"], 10000.0)
        self.assertEqual(rope["sliding_attention"]["rope_type"], "default")
        self.assertEqual(rope["full_attention"]["rope_theta"], 1000000.0)
        self.assertEqual(rope["full_attention"]["rope_type"], "proportional")
        self.assertEqual(rope["full_attention"]["partial_rotary_factor"], 0.25)

        # Encoder-free vision & audio configs
        vc = cfg["vision_config"]
        self.assertEqual(vc["model_type"], "gemma4_unified_vision")
        self.assertEqual(vc["model_patch_size"] ** 2 * 3, 6912)
        self.assertEqual(vc["mm_posemb_size"], 1120)
        self.assertEqual(vc["mm_embed_dim"], 3840)
        ac = cfg["audio_config"]
        self.assertEqual(ac["model_type"], "gemma4_unified_audio")
        self.assertEqual(ac["output_proj_dims"], 640)

        # Verify checkpoint shape contract matches heterogeneous layers & encoder-free projections.
        shapes = expected_weight_shapes(cfg)
        self.assertNotIn("lm_head.weight", shapes)
        self.assertEqual(
            shapes["model.language_model.embed_tokens.weight"], (262144, 3840)
        )
        # Sliding layer 0 has v_proj [2048, 3840]
        self.assertEqual(
            shapes["model.language_model.layers.0.self_attn.q_proj.weight"],
            (4096, 3840),
        )
        self.assertEqual(
            shapes["model.language_model.layers.0.self_attn.v_proj.weight"],
            (2048, 3840),
        )
        # Full layer 5 has NO v_proj, q_proj [8192, 3840], k_proj [512, 3840]
        self.assertNotIn(
            "model.language_model.layers.5.self_attn.v_proj.weight", shapes
        )
        self.assertEqual(
            shapes["model.language_model.layers.5.self_attn.q_proj.weight"],
            (8192, 3840),
        )
        self.assertEqual(
            shapes["model.language_model.layers.5.self_attn.k_proj.weight"],
            (512, 3840),
        )

    def test_processor_registry_mapping(self):
        from infinilm.processors.processor import _BUILTIN_PROCESSORS

        self.assertIn("gemma4_unified", _BUILTIN_PROCESSORS)
        self.assertNotIn("gemma4", _BUILTIN_PROCESSORS)
        self.assertEqual(
            _BUILTIN_PROCESSORS["gemma4_unified"],
            ("gemma4_unified_processor", "Gemma4UnifiedProcessor"),
        )

    def test_trace_checker_parses_json_and_rejects_cpu_fallback(self):
        valid_trace = "\n".join(
            [
                '[INFINI_OPS_TRACE_CALLS] {"operator_name": "Embedding", "device_type": "metax", "implementation": 0}',
                '[INFINI_OPS_TRACE_CALLS] {"operator_name": "RmsNorm", "device_type": "metax", "implementation": 0}',
                '[INFINI_OPS_TRACE_CALLS] {"operator_name": "Gemm", "device_type": "metax", "implementation": 0}',
                '[INFINI_OPS_TRACE_CALLS] {"operator_name": "RotaryEmbedding", "device_type": "metax", "implementation": 0}',
                '[INFINI_OPS_TRACE_CALLS] {"operator_name": "Softmax", "device_type": "metax", "implementation": 0}',
            ]
        )
        pairs = assert_device_trace_no_cpu_fallback(
            valid_trace, expected_device="metax"
        )
        self.assertEqual(len(pairs), 5)

        # Empty / missing provider trace must fail.
        with self.assertRaises(AssertionError):
            assert_device_trace_no_cpu_fallback("", expected_device="metax")

        # JSON trace with operator_name BEFORE device_type=="cpu" must fail (all ops, incl. Sigmoid).
        for bad_line in (
            '[INFINI_OPS_TRACE_CALLS] {"operator_name": "Gemm", "device_type": "cpu", "implementation": 0}',
            '[INFINI_OPS_TRACE_CALLS] {"operator_name": "Sigmoid", "device_type": "cpu", "implementation": 0}',
            "Gemm device=cpu",
            "cpu Sigmoid",
        ):
            with self.assertRaises(AssertionError, msg=f"Should reject: {bad_line}"):
                assert_device_trace_no_cpu_fallback(
                    valid_trace + "\n" + bad_line, expected_device="metax"
                )

        for bad_line, error in (
            (
                '[INFINI_OPS_TRACE_CALLS] {"operator_name":"Gemm","device_type":"cpu"} extra',
                "trailing text",
            ),
            (
                '[INFINI_OPS_TRACE_CALLS] {"operator_name":"Gemm","device_type":"nvidia"}',
                "Unexpected operator device",
            ),
            ("[INFINI_OPS_TRACE_CALLS] no object", "missing JSON object"),
            ("[INFINI_OPS_TRACE_CALLS] {", "malformed JSON"),
            (
                '[INFINI_OPS_TRACE_CALLS] {"device_type":"metax"}',
                "missing operator_name",
            ),
            (
                '[INFINI_OPS_TRACE_CALLS] {"operator_name":"Gemm"}',
                "missing device_type",
            ),
        ):
            with self.subTest(bad_line=bad_line):
                with self.assertRaisesRegex(AssertionError, error):
                    assert_device_trace_no_cpu_fallback(
                        valid_trace + "\n" + bad_line, expected_device="metax"
                    )

        # Missing required operator must fail.
        with self.assertRaises(AssertionError):
            assert_device_trace_no_cpu_fallback(
                valid_trace,
                expected_device="metax",
                required_ops=("Embedding", "LayerNorm"),
            )

    def test_detailed_trace_environment_schema_and_log_capture(self):
        basic = (
            '[INFINI_OPS_TRACE_CALLS] {"operator_name":"Gemm",'
            '"device_type":"metax","implementation":0}'
        )
        detailed = (
            '[INFINI_OPS_TRACE_CALLS_DETAILED] {"operator_name":"Gemm","implementation":0,'
            '"tensors":[{"index":0,"device":"metax","dtype":"bf16",'
            '"shape":[640,3840],"strides":[1,640]}]}'
        )
        script = (
            "import os, sys; "
            "assert os.environ['INFINI_OPS_TRACE_CALLS'] == '1'; "
            "assert os.environ['INFINI_OPS_TRACE_CALLS_DETAILED'] == '1'; "
            f"print({basic!r}, file=sys.stderr); print({detailed!r}, file=sys.stderr)"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir) / "archive" / "traces"
            with patch.dict(
                os.environ, {"GEMMA4_UNIFIED_SAVE_TRACE_DIR": str(save_dir)}
            ):
                for modality in ("text", "image", "audio"):
                    self.assertEqual(
                        device_trace_log_path(modality),
                        save_dir / f"gemma4_unified_{modality}_trace.log",
                    )
                log = device_trace_log_path("audio")
            self.assertTrue(save_dir.is_dir())
            records = run_device_trace_subprocess(
                script,
                expected_device="metax",
                required_ops=("Gemm",),
                timeout=10,
                detailed=True,
                save_log_path=log,
            )
            self.assertEqual(records[0]["tensors"][0]["shape"], [640, 3840])
            log_text = log.read_text(encoding="utf-8")
            self.assertIn(basic, log_text)
            self.assertIn(detailed, log_text)
        with self.assertRaisesRegex(AssertionError, "trailing text"):
            parse_infini_ops_trace_records(detailed + " extra", detailed=True)

    def test_trace_log_path_is_optional(self):
        env_var = "GEMMA4_UNIFIED_SAVE_TRACE_DIR"
        with patch.dict(os.environ, {env_var: ""}):
            self.assertIsNone(device_trace_log_path("text"))
            del os.environ[env_var]
            self.assertIsNone(device_trace_log_path("text"))

    @unittest.skipUnless(has_native_infinilm(), "_infinilm native module not built")
    def test_native_cache_length_bounds(self):
        import infinilm._core as infinicore
        from infinilm.cache import StaticKVCacheConfig
        from infinilm.distributed import DistConfig
        from infinilm.infer_engine import InferEngine

        max_pos = 32
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "config.json").write_text(
                json.dumps(make_tiny_unified_config(max_position_embeddings=max_pos))
            )
            engine = InferEngine(
                tmpdir,
                device=infinicore.device(detect_test_device(), 0),
                distributed_config=DistConfig(1),
                cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=8),
                attention_backend="default",
            )
            for length in (0, int(np.iinfo(np.uintp).max), max_pos):
                with self.subTest(length=length):
                    engine.reset_cache(
                        StaticKVCacheConfig(max_batch_size=1, max_cache_len=length)
                    )
                    for layer in engine.get_kv_cache()[0]:
                        self.assertEqual(layer.shape[-2], max_pos)
            with self.assertRaisesRegex(
                ValueError, "max_cache_len must not exceed max_position_embeddings"
            ):
                engine.reset_cache(
                    StaticKVCacheConfig(max_batch_size=1, max_cache_len=max_pos + 1)
                )

    @unittest.skipUnless(has_native_infinilm(), "_infinilm native module not built")
    def test_native_registration_and_256k_config_parse(self):
        import infinilm._core as infinicore
        from infinilm.cache import StaticKVCacheConfig
        from infinilm.distributed import DistConfig
        from infinilm.infer_engine import InferEngine

        device_type = detect_test_device()
        cfg = make_tiny_unified_config(max_position_embeddings=262144)
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(Path(tmpdir) / "config.json", "w") as f:
                json.dump(cfg, f)
            engine = InferEngine(
                tmpdir,
                device=infinicore.device(device_type, 0),
                distributed_config=DistConfig(1),
                cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=64),
                attention_backend="default",
            )
            self.assertEqual(engine.model_type, "gemma4_unified")
            # Run reset_cache once before get_kv_cache so RankWorker marks job_done=true
            # (InferEngine::get_kv_cache waits on worker->wait() after reading kv_cache_vec).
            engine.reset_cache(StaticKVCacheConfig(max_batch_size=1, max_cache_len=64))
            kv_caches = engine.get_kv_cache()[0]
            self.assertEqual(len(kv_caches), 6)
            # Sliding layer 0: [2, 1, 2, 64, 16]; Full layer 2: [2, 1, 1, 64, 32]
            self.assertEqual(tuple(kv_caches[0].shape), (2, 1, 2, 64, 16))
            self.assertEqual(tuple(kv_caches[2].shape), (2, 1, 1, 64, 32))
            del kv_caches
            del engine

    @unittest.skipUnless(has_native_infinilm(), "_infinilm native module not built")
    def test_native_rejects_gemma4_model_type_isolation(self):
        import infinilm._core as infinicore
        from infinilm.cache import StaticKVCacheConfig
        from infinilm.distributed import DistConfig
        from infinilm.infer_engine import InferEngine

        device_type = detect_test_device()
        cfg = make_tiny_unified_config()
        cfg["model_type"] = "gemma4"
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(Path(tmpdir) / "config.json", "w") as f:
                json.dump(cfg, f)
            with self.assertRaises(Exception):
                InferEngine(
                    tmpdir,
                    device=infinicore.device(device_type, 0),
                    distributed_config=DistConfig(1),
                    cache_config=StaticKVCacheConfig(
                        max_batch_size=1, max_cache_len=32
                    ),
                    attention_backend="default",
                )


if __name__ == "__main__":
    unittest.main()
