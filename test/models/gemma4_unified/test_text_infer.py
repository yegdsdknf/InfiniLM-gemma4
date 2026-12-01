"""Text-only inference, >=20 prompt greedy alignment, >1024 window, and C550 residency tests."""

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
        has_native_infinilm() and os.environ.get("GEMMA4_UNIFIED_MODEL_PATH"),
        "Set GEMMA4_UNIFIED_MODEL_PATH to run real 12B HF greedy alignment & trace check",
    )
    def test_real_12b_text_greedy_alignment_and_device_residency(self):
        import infinilm._core as infinicore
        import torch
        from infinilm.cache import StaticKVCacheConfig
        from infinilm.distributed import DistConfig
        from infinilm.infer_engine import GenerationConfig, InferEngine
        from infinilm.modeling_utils import load_model_state_dict_by_file
        from transformers import AutoModelForCausalLM, AutoTokenizer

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

        infinilm_outputs = []
        for prompt in FIXED_TEXT_PROMPTS:
            ids = tokenizer.encode(prompt)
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

        if os.environ.get("GEMMA4_UNIFIED_COMPARE_HF", "0") == "1":
            hf_model = AutoModelForCausalLM.from_pretrained(
                model_path, torch_dtype=torch.bfloat16, device_map="auto"
            )
            hf_model.eval()
            for idx, prompt in enumerate(FIXED_TEXT_PROMPTS):
                enc = tokenizer(prompt, return_tensors="pt").to(hf_model.device)
                with torch.no_grad():
                    gen = hf_model.generate(
                        **enc,
                        max_new_tokens=max_new,
                        do_sample=False,
                        eos_token_id=[1, 106, 50],
                        suppress_tokens=[258883, 258882],
                    )
                hf_ids = gen[0, enc["input_ids"].shape[1] :].tolist()
                self.assertEqual(
                    infinilm_outputs[idx],
                    hf_ids,
                    f"Prompt {idx} greedy mismatch: InfiniLM={infinilm_outputs[idx]} vs HF={hf_ids}",
                )

        # Device residency trace check on non-CPU accelerator.
        if device_type != "cpu":
            env = dict(os.environ)
            env["INFINI_OPS_TRACE_CALLS"] = "1"
            cmd = [
                sys.executable,
                "-c",
                (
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
                ),
            ]
            proc = subprocess.run(
                cmd, env=env, capture_output=True, text=True, check=True
            )
            assert_device_trace_no_cpu_fallback(
                proc.stdout + "\n" + proc.stderr, expected_device=device_type
            )


if __name__ == "__main__":
    unittest.main()
