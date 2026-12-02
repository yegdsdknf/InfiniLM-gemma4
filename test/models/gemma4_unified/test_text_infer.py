"""Text-only inference, >=20 prompt greedy alignment, >1024 window, and C550 residency tests."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from _common import (
    detect_test_device,
    has_native_infinilm,
    make_tiny_unified_config,
    run_device_trace_subprocess,
    write_synthetic_checkpoint,
)

FIXED_TEXT_PROMPTS = [
    "Hello, introduce yourself briefly.",
    "What is 17 * 23? Answer with the number.",
    "List the first five prime numbers.",
    "Explain what a sliding window attention mechanism is in two sentences.",
    "Translate 'Good morning' into French, Spanish, and German.",
    "Write a Python function to compute the nth Fibonacci number iteratively.",
    "What is the capital of Japan?",
    "Summarize the difference between TCP and UDP.",
    "Solve for x: 3x + 7 = 22.",
    "Name three planets in our solar system larger than Earth.",
    "What does HTTP status code 404 mean?",
    "Give an example of a palindrome word.",
    "Convert 100 degrees Celsius to Fahrenheit.",
    "Explain why binary search runs in O(log n) time.",
    "What are the primary colors in the RGB color model?",
    "Write a one-sentence definition of photosynthesis.",
    "Which data structure follows LIFO order?",
    "What is the chemical symbol for gold?",
    "In SQL, what does the GROUP BY clause do?",
    "Count backwards from 5 to 1 separated by commas.",
]


class TestGemma4UnifiedTextInfer(unittest.TestCase):
    def test_fixed_prompt_set_size(self):
        self.assertGreaterEqual(len(FIXED_TEXT_PROMPTS), 20)

    def test_effective_position_ids_with_padding(self):
        from infinilm.processors.gemma4_unified_processor import (
            compute_effective_position_ids,
        )

        # Left-padded sequence: [0, 0, 1, 1, 1] -> [0, 0, 0, 1, 2]
        pos = compute_effective_position_ids(np.array([0, 0, 1, 1, 1], dtype=np.int64))
        np.testing.assert_array_equal(pos, np.array([0, 0, 0, 1, 2], dtype=np.int64))

    def test_padding_compaction_and_all_zero_mask_guard(self):
        from infinilm.processors.gemma4_unified_processor import (
            compact_single_request_padding,
        )

        # Left padding
        left = compact_single_request_padding(
            {
                "input_ids": np.array([[0, 0, 2, 10, 11]], dtype=np.int64),
                "attention_mask": np.array([[0, 0, 1, 1, 1]], dtype=np.int64),
                "mm_token_type_ids": np.array([[0, 0, 0, 1, 0]], dtype=np.int64),
            }
        )
        np.testing.assert_array_equal(left["input_ids"], np.array([[2, 10, 11]]))
        np.testing.assert_array_equal(left["attention_mask"], np.array([[1, 1, 1]]))
        np.testing.assert_array_equal(left["mm_token_type_ids"], np.array([[0, 1, 0]]))

        # Right padding
        right = compact_single_request_padding(
            {
                "input_ids": np.array([[2, 10, 11, 0, 0]], dtype=np.int64),
                "attention_mask": np.array([[1, 1, 1, 0, 0]], dtype=np.int64),
            }
        )
        np.testing.assert_array_equal(right["input_ids"], np.array([[2, 10, 11]]))
        np.testing.assert_array_equal(right["attention_mask"], np.array([[1, 1, 1]]))

        # All-zero attention_mask must raise explicitly
        with self.assertRaises(ValueError):
            compact_single_request_padding(
                {
                    "input_ids": np.array([[0, 0, 0]], dtype=np.int64),
                    "attention_mask": np.array([[0, 0, 0]], dtype=np.int64),
                }
            )

    def test_static_scheduler_build_model_inputs_prefill_decode_and_prefix(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from infinilm.processors.gemma4_unified_processor import (
            Gemma4UnifiedProcessor,
        )

        class _FakeTensor:
            def __init__(self, arr):
                self.arr = np.asarray(arr)
                self.shape = self.arr.shape

        fake_ic = SimpleNamespace(
            int64="int64",
            int32="int32",
            from_list=lambda data, dtype=None: _FakeTensor(data),
            from_numpy=lambda arr: _FakeTensor(arr),
        )

        proc = object.__new__(Gemma4UnifiedProcessor)
        proc.image_token_id = 240
        proc.audio_token_id = 241
        proc.raw_patch_dim = 108
        proc.audio_frame_dim = 16
        proc.model_dtype_name = "float32"

        class _FakeReq:
            def __init__(self, prompt_ids, generated_ids=None, processed_inputs=None):
                self.prompt_token_ids = list(prompt_ids)
                self.generated_token_ids = list(generated_ids or [])
                self.processed_inputs = processed_inputs
                self.num_local_cached_tokens = 0  # StaticScheduler never updates this!

            def get_input_tokens(self):
                return self.prompt_token_ids

            def get_total_length(self):
                return len(self.prompt_token_ids) + len(self.generated_token_ids)

        def _to_list(tensor):
            if hasattr(tensor, "to_numpy"):
                return tensor.to_numpy().tolist()
            return tensor.arr.tolist()

        with patch.dict("sys.modules", {"infinilm._core": fake_ic}):
            # 1) Prefill of 4 tokens
            req = _FakeReq([2, 10, 11, 12])
            so_pre = SimpleNamespace(
                scheduled_requests=[req],
                is_prefill=True,
                prefix_hit_len=0,
                physical_row=0,
                cache_capacity=1,
                cache_row_length=64,
            )
            mi_pre = proc.build_model_inputs(so_pre)
            self.assertEqual(_to_list(mi_pre["past_kv_lengths"]), [0])
            self.assertEqual(_to_list(mi_pre["total_kv_lengths"]), [4])
            self.assertEqual(_to_list(mi_pre["position_ids"]), [[0, 1, 2, 3]])
            self.assertIsNone(mi_pre["block_tables"])

            # 2) Decode step 1 after 1 generated token (total=5): MUST have past=[4], total=[5], pos=[[4]]
            req.generated_token_ids.append(99)
            so_dec1 = SimpleNamespace(
                scheduled_requests=[req],
                is_prefill=False,
                prefix_hit_len=0,
                physical_row=0,
                cache_capacity=1,
                cache_row_length=64,
            )
            mi_dec1 = proc.build_model_inputs(so_dec1)
            self.assertEqual(_to_list(mi_dec1["input_ids"]), [[99]])
            self.assertEqual(_to_list(mi_dec1["position_ids"]), [[4]])
            self.assertEqual(_to_list(mi_dec1["past_kv_lengths"]), [4])
            self.assertEqual(_to_list(mi_dec1["total_kv_lengths"]), [5])

            # 3) Decode step 2 (total=6) on non-zero physical_row with cache_capacity=2
            req.generated_token_ids.append(100)
            so_dec2 = SimpleNamespace(
                scheduled_requests=[req],
                is_prefill=False,
                prefix_hit_len=0,
                physical_row=1,
                cache_capacity=2,
                cache_row_length=64,
            )
            mi_dec2 = proc.build_model_inputs(so_dec2)
            self.assertEqual(_to_list(mi_dec2["past_kv_lengths"]), [5])
            self.assertEqual(_to_list(mi_dec2["total_kv_lengths"]), [6])
            self.assertEqual(_to_list(mi_dec2["block_tables"]), [[1]])
            self.assertEqual(_to_list(mi_dec2["slot_mapping"]), [64 + 5])

            # 4) Prefill with prefix_hit_len=2
            req2 = _FakeReq([2, 10, 13, 14])
            so_hit = SimpleNamespace(
                scheduled_requests=[req2],
                is_prefill=True,
                prefix_hit_len=2,
                physical_row=0,
                cache_capacity=1,
                cache_row_length=64,
            )
            mi_hit = proc.build_model_inputs(so_hit)
            self.assertEqual(_to_list(mi_hit["input_ids"]), [[13, 14]])
            self.assertEqual(_to_list(mi_hit["position_ids"]), [[2, 3]])
            self.assertEqual(_to_list(mi_hit["past_kv_lengths"]), [2])
            self.assertEqual(_to_list(mi_hit["total_kv_lengths"]), [4])

    @unittest.skipUnless(
        has_native_infinilm() and detect_test_device() != "cpu",
        "Native gemma4_unified forward requires accelerator Slot 0 providers (e.g. metax)",
    )
    def test_synthetic_cross_sliding_window_prefill_and_decode(self):
        import infinilm._core as infinicore
        from infinilm.cache import StaticKVCacheConfig
        from infinilm.distributed import DistConfig
        from infinilm.infer_engine import GenerationConfig, InferEngine
        from infinilm.modeling_utils import load_model_state_dict_by_file

        device_type = detect_test_device()
        # sliding_window=8, prompt length=12 (> window) + 4 decode steps -> crosses boundary.
        cfg = make_tiny_unified_config(sliding_window=8, tie_word_embeddings=True)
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

            prompt_ids = infinicore.from_list(
                [[2, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]],
                dtype=infinicore.int64,
            )
            gen_cfg = GenerationConfig(
                max_new_tokens=4,
                temperature=1.0,
                top_k=1,
                top_p=1.0,
                stop_on_eos=False,
            )
            outputs = engine.generate(prompt_ids, gen_cfg)
            self.assertEqual(len(outputs), 4)
            suppressed = set(cfg["suppress_tokens"])
            for tok_tensor in outputs:
                tok = int(tok_tensor.to_numpy()[0])
                self.assertNotIn(tok, suppressed)

    @unittest.skipUnless(
        has_native_infinilm() and detect_test_device() != "cpu",
        "Native gemma4_unified forward requires accelerator Slot 0 providers (e.g. metax)",
    )
    def test_synthetic_padding_equivalence_and_symmetric_bf16_softcap(self):
        import infinilm._core as infinicore
        from infinilm.cache import StaticKVCacheConfig
        from infinilm.distributed import DistConfig
        from infinilm.infer_engine import GenerationConfig, InferEngine
        from infinilm.modeling_utils import load_model_state_dict_by_file
        from infinilm.processors.gemma4_unified_processor import Gemma4UnifiedProcessor

        device_type = detect_test_device()
        cfg = make_tiny_unified_config(dtype="bfloat16", tie_word_embeddings=True)
        prev_mode = os.environ.get("GEMMA4_UNIFIED_BF16_SOFTCAP_MODE")
        os.environ["GEMMA4_UNIFIED_BF16_SOFTCAP_MODE"] = "symmetric"
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                model_dir = Path(tmpdir)
                write_synthetic_checkpoint(model_dir, cfg, sharded=False)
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

                proc = object.__new__(Gemma4UnifiedProcessor)
                proc.image_token_id = cfg["image_token_id"]
                proc.audio_token_id = cfg["audio_token_id"]
                proc.raw_patch_dim = 108
                proc.audio_frame_dim = 16
                proc.model_dtype_name = "bfloat16"

                variants = {
                    "nopad": {
                        "input_ids": np.array([[2, 10, 11, 12, 13]], dtype=np.int64),
                        "attention_mask": np.array([[1, 1, 1, 1, 1]], dtype=np.int64),
                    },
                    "leftpad": {
                        "input_ids": np.array(
                            [[0, 0, 2, 10, 11, 12, 13]], dtype=np.int64
                        ),
                        "attention_mask": np.array(
                            [[0, 0, 1, 1, 1, 1, 1]], dtype=np.int64
                        ),
                    },
                    "rightpad": {
                        "input_ids": np.array(
                            [[2, 10, 11, 12, 13, 0, 0]], dtype=np.int64
                        ),
                        "attention_mask": np.array(
                            [[1, 1, 1, 1, 1, 0, 0]], dtype=np.int64
                        ),
                    },
                }

                gen_cfg = GenerationConfig(
                    max_new_tokens=3,
                    temperature=1.0,
                    top_k=1,
                    top_p=1.0,
                    stop_on_eos=False,
                )
                results = {}
                for name, enc in variants.items():
                    engine.reset_cache(
                        StaticKVCacheConfig(max_batch_size=1, max_cache_len=32)
                    )
                    kw = proc.prepare_infer_inputs(enc, req_id=0)
                    ids = kw.pop("input_ids")
                    kw.pop("position_ids", None)
                    out = engine.generate(ids, gen_cfg, **kw)
                    results[name] = [int(t.to_numpy()[0]) for t in out]

                self.assertEqual(results["leftpad"], results["nopad"])
                self.assertEqual(results["rightpad"], results["nopad"])
        finally:
            if prev_mode is None:
                os.environ.pop("GEMMA4_UNIFIED_BF16_SOFTCAP_MODE", None)
            else:
                os.environ["GEMMA4_UNIFIED_BF16_SOFTCAP_MODE"] = prev_mode

    @unittest.skipUnless(
        has_native_infinilm() and os.environ.get("GEMMA4_UNIFIED_MODEL_PATH"),
        "Set GEMMA4_UNIFIED_MODEL_PATH to run real 12B text smoke & device trace",
    )
    def test_real_12b_text_smoke_and_trace(self):
        import infinilm._core as infinicore
        from infinilm.cache import StaticKVCacheConfig
        from infinilm.distributed import DistConfig
        from infinilm.infer_engine import GenerationConfig, InferEngine
        from infinilm.modeling_utils import load_model_state_dict_by_file
        from transformers import AutoTokenizer

        model_path = os.environ["GEMMA4_UNIFIED_MODEL_PATH"]
        device_type = detect_test_device()
        max_new = int(os.environ.get("GEMMA4_UNIFIED_TEXT_MAX_NEW", "16"))

        tokenizer = AutoTokenizer.from_pretrained(model_path)
        engine = InferEngine(
            model_path,
            device=infinicore.device(device_type, 0),
            distributed_config=DistConfig(1),
            cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=4096),
            attention_backend="default",
        )
        load_model_state_dict_by_file(engine, model_path, dtype=engine.dtype)

        for prompt in FIXED_TEXT_PROMPTS:
            chat_prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            ids = tokenizer.encode(chat_prompt, add_special_tokens=False)
            engine.reset_cache(
                StaticKVCacheConfig(max_batch_size=1, max_cache_len=4096)
            )
            out = engine.generate(
                infinicore.from_list([ids], dtype=infinicore.int64),
                GenerationConfig(
                    max_new_tokens=max_new,
                    temperature=1.0,
                    top_k=1,
                    top_p=1.0,
                    stop_on_eos=True,
                ),
            )
            gen_ids = [int(t.to_numpy()[0]) for t in out]
            self.assertGreater(len(gen_ids), 0)
            for tid in gen_ids:
                self.assertNotIn(tid, {258883, 258882})

        del engine

        # Device residency trace check on non-CPU accelerator (uses checkout PYTHONPATH).
        if device_type != "cpu":
            script = (
                "import os, infinilm._core as c; "
                "from infinilm.cache import StaticKVCacheConfig; "
                "from infinilm.distributed import DistConfig; "
                "from infinilm.infer_engine import GenerationConfig, InferEngine; "
                "from infinilm.modeling_utils import load_model_state_dict_by_file; "
                f"e = InferEngine({model_path!r}, device=c.device({device_type!r}, 0), "
                "distributed_config=DistConfig(1), "
                "cache_config=StaticKVCacheConfig(1, 256), attention_backend='default'); "
                f"load_model_state_dict_by_file(e, {model_path!r}, dtype=e.dtype); "
                "e.generate(c.from_list([[2, 10, 20]], dtype=c.int64), "
                "GenerationConfig(max_new_tokens=2, top_k=1, top_p=1.0, temperature=1.0)); "
                "os._exit(0)"
            )
            run_device_trace_subprocess(
                script,
                expected_device=device_type,
                required_ops=(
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
        "Set GEMMA4_UNIFIED_MODEL_PATH and GEMMA4_UNIFIED_COMPARE_HF=1 to run real 12B HF text alignment",
    )
    def test_real_12b_text_hf_greedy_alignment(self):
        import gc

        import infinilm._core as infinicore
        import torch
        from infinilm.cache import StaticKVCacheConfig
        from infinilm.distributed import DistConfig
        from infinilm.infer_engine import GenerationConfig, InferEngine
        from infinilm.modeling_utils import load_model_state_dict_by_file
        from transformers import AutoTokenizer, Gemma4UnifiedForConditionalGeneration

        model_path = os.environ["GEMMA4_UNIFIED_MODEL_PATH"]
        device_type = detect_test_device()
        max_new = int(os.environ.get("GEMMA4_UNIFIED_TEXT_MAX_NEW", "16"))

        tokenizer = AutoTokenizer.from_pretrained(model_path)
        chat_prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for p in FIXED_TEXT_PROMPTS
        ]
        encoded_prompts = [
            tokenizer.encode(cp, add_special_tokens=False) for cp in chat_prompts
        ]

        engine = InferEngine(
            model_path,
            device=infinicore.device(device_type, 0),
            distributed_config=DistConfig(1),
            cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=4096),
            attention_backend="default",
        )
        load_model_state_dict_by_file(engine, model_path, dtype=engine.dtype)

        infinilm_outputs = []
        for ids in encoded_prompts:
            engine.reset_cache(
                StaticKVCacheConfig(max_batch_size=1, max_cache_len=4096)
            )
            out = engine.generate(
                infinicore.from_list([ids], dtype=infinicore.int64),
                GenerationConfig(
                    max_new_tokens=max_new,
                    temperature=1.0,
                    top_k=1,
                    top_p=1.0,
                    stop_on_eos=True,
                ),
            )
            infinilm_outputs.append([int(t.to_numpy()[0]) for t in out])

        # Release InfiniLM 12B VRAM before loading HF 12B on single-card 64GB devices.
        del engine
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        hf_device = "cuda" if torch.cuda.is_available() else "cpu"
        hf_model = (
            Gemma4UnifiedForConditionalGeneration.from_pretrained(
                model_path, dtype=torch.bfloat16, use_kernels=False
            )
            .to(hf_device)
            .eval()
        )
        for idx, ids in enumerate(encoded_prompts):
            input_ids = torch.tensor([ids], dtype=torch.long, device=hf_device)
            with torch.no_grad():
                gen = hf_model.generate(
                    input_ids=input_ids,
                    max_new_tokens=max_new,
                    do_sample=False,
                    eos_token_id=[1, 106, 50],
                    suppress_tokens=[258883, 258882],
                )
            hf_ids = gen[0, len(ids) :].tolist()
            self.assertEqual(
                infinilm_outputs[idx],
                hf_ids,
                f"Prompt {idx} greedy mismatch: InfiniLM={infinilm_outputs[idx]} vs HF={hf_ids}",
            )


if __name__ == "__main__":
    unittest.main()
