"""Text-only inference, >=20 prompt greedy alignment, >1024 window, and C550 residency tests."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from _common import (
    Gemma4UnifiedTestCase,
    assert_bf16_greedy_alignment_or_near_tie,
    detect_test_device,
    device_trace_log_path,
    has_native_infinilm,
    load_checkpoint_generation_ids,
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

OFFICIAL_TEXT_PROMPTS = [
    ("text-001", "只输出一个数字：3 + 4 = ?", "7"),
    ("text-002", "只输出一个数字：12 - 5 = ?", "7"),
    ("text-003", "只输出一个英文单词：法国的首都是哪个城市？", "Paris"),
    ("text-004", "只输出一个英文单词：日本的首都是哪个城市？", "Tokyo"),
    ("text-005", "只输出一个数字：水的化学式中氢原子个数是多少？", "2"),
    ("text-006", "只输出一个数字：一年有多少个月？", "12"),
    ("text-007", "只输出一个数字：一个正方形有几条边？", "4"),
    ("text-008", "只输出一个英文单词：太阳系中离太阳最近的行星是什么？", "Mercury"),
    ("text-009", "只输出一个数字：2 的 10 次方等于多少？", "1024"),
    ("text-010", "只输出一个数字：一小时有多少分钟？", "60"),
    ("text-011", "只输出一个英文单词：世界上最大的海洋是什么？", "Pacific"),
    ("text-012", "只输出一个数字：一周有多少天？", "7"),
    ("text-013", "只输出一个英文单词：地球上最大的大陆是什么？", "Asia"),
    ("text-014", "只输出一个数字：一天有多少小时？", "24"),
    ("text-015", "只输出一个英文单词：世界上最高的山峰是什么？", "Everest"),
    ("text-016", "只输出一个数字：1 英尺等于多少英寸？", "12"),
    ("text-017", "只输出一个数字：一年有多少个季度？", "4"),
    ("text-018", "只输出一个数字：一个立方体有多少个顶点？", "8"),
    ("text-019", "只输出一个数字：水在标准大气压下的沸点是多少摄氏度？", "100"),
    ("text-020", "只输出一个数字：水在标准大气压下的冰点是多少摄氏度？", "0"),
]


class TestGemma4UnifiedTextInfer(Gemma4UnifiedTestCase):
    def test_fixed_prompt_set_size(self):
        self.assertGreaterEqual(len(FIXED_TEXT_PROMPTS), 20)
        self.assertEqual(len(OFFICIAL_TEXT_PROMPTS), 20)

    def test_text_only_processor_disables_duplicate_bos(self):
        from infinilm.processors.gemma4_unified_processor import (
            Gemma4UnifiedProcessor,
        )

        calls = []

        def fake_tokenizer(prompt, **kwargs):
            calls.append((prompt, dict(kwargs)))
            ids = [2, 10, 11]
            if kwargs.get("add_special_tokens", True):
                ids = [2] + ids
            return {
                "input_ids": np.array([ids], dtype=np.int64),
                "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
            }

        proc = object.__new__(Gemma4UnifiedProcessor)
        proc.tokenizer = fake_tokenizer
        proc.processor = None

        out = proc(
            "<bos><|turn>user\n3 + 4 = ?<turn|>\n<|turn>model\n", return_tensors="np"
        )
        self.assertIs(calls[-1][1]["add_special_tokens"], False)
        np.testing.assert_array_equal(out["input_ids"], np.array([[2, 10, 11]]))

        out_override = proc("raw text", return_tensors="np", add_special_tokens=True)
        self.assertIs(calls[-1][1]["add_special_tokens"], True)
        np.testing.assert_array_equal(
            out_override["input_ids"], np.array([[2, 2, 10, 11]])
        )

    def test_openai_server_official_eval_request_contracts(self):
        try:
            from fastapi import FastAPI
            from fastapi.testclient import TestClient
            from infinilm.llm.request import FinishReason, TokenOutput
            from infinilm.server.inference_server import InferenceServer
        except ImportError as exc:
            self.skipTest(f"InferenceServer HTTP test dependencies unavailable: {exc}")

        recorded = []

        class _FakeReq:
            def __init__(self, request_id, prompt_len, generated_tokens, finish_reason):
                self.request_id = request_id
                self._prompt_len = prompt_len
                self._generated_tokens = generated_tokens
                self.finish_reason = finish_reason
                self._finished = True

            def is_finished(self):
                return self._finished

            def get_prompt_length(self):
                return self._prompt_len

            def get_num_generated_tokens(self):
                return self._generated_tokens

            def get_total_length(self):
                return self._prompt_len + self._generated_tokens

        class _FakeAsyncEngine:
            def add_chat_request(
                self,
                *,
                messages,
                sampling_params,
                request_id,
                request_data,
                add_generation_prompt,
                chat_template_kwargs,
            ):
                recorded.append(
                    {
                        "messages": messages,
                        "sampling_params": sampling_params,
                        "request_data": request_data,
                        "add_generation_prompt": add_generation_prompt,
                        "chat_template_kwargs": chat_template_kwargs,
                    }
                )
                gen_count = (
                    sampling_params.max_tokens if sampling_params.ignore_eos else 1
                )
                reason = (
                    FinishReason.LENGTH
                    if sampling_params.ignore_eos
                    else FinishReason.EOS_TOKEN
                )
                return _FakeReq(request_id, 16, gen_count, reason)

            async def stream_request(self, req, **_kwargs):
                yield TokenOutput(
                    request_id=req.request_id,
                    token_id=7,
                    token_text="7",
                    finished=True,
                    finish_reason=req.finish_reason,
                    generated_text="7",
                )

            def add_aborted_req(self, *_args, **_kwargs):
                pass

        server = InferenceServer(
            model_path="/tmp/google/gemma-4-12B-it",
            device="metax",
            dtype="bfloat16",
            cache_type="static",
            max_cache_len=4096,
        )
        server.engine = _FakeAsyncEngine()
        app = FastAPI()
        server._register_routes(app)
        client = TestClient(app)

        # 1) run_text_correctness.py shape
        resp_text = client.post(
            "/v1/chat/completions",
            json={
                "model": "google/gemma-4-12B-it",
                "messages": [{"role": "user", "content": OFFICIAL_TEXT_PROMPTS[0][1]}],
                "max_tokens": 256,
                "temperature": 0.0,
            },
        )
        self.assertEqual(resp_text.status_code, 200)
        self.assertEqual(resp_text.json()["choices"][0]["message"]["content"], "7")
        self.assertEqual(recorded[-1]["sampling_params"].temperature, 0.0)
        self.assertEqual(recorded[-1]["sampling_params"].max_tokens, 256)
        self.assertFalse(recorded[-1]["sampling_params"].ignore_eos)

        # 2) run_image_inference.py shape (text before image_url, bare absolute path)
        resp_img = client.post(
            "/v1/chat/completions",
            json={
                "model": "google/gemma-4-12B-it",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "请描述这张图片的主体、动作和场景。",
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": "/data/assets/images/pikachu.jpg"},
                            },
                        ],
                    }
                ],
                "max_tokens": 128,
                "temperature": 0.0,
            },
        )
        self.assertEqual(resp_img.status_code, 200)
        self.assertEqual(
            recorded[-1]["messages"][0]["content"][1]["image_url"]["url"],
            "/data/assets/images/pikachu.jpg",
        )

        # 3) run_audio_inference.py shape (text before audio_url, bare absolute MP3 path)
        resp_aud = client.post(
            "/v1/chat/completions",
            json={
                "model": "google/gemma-4-12B-it",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "请转录并总结这段音频。"},
                            {
                                "type": "audio_url",
                                "audio_url": {
                                    "url": "/data/assets/audio/Trump_WEF_2018_10s.mp3"
                                },
                            },
                        ],
                    }
                ],
                "max_tokens": 128,
                "temperature": 0.0,
            },
        )
        self.assertEqual(resp_aud.status_code, 200)
        self.assertEqual(
            recorded[-1]["messages"][0]["content"][1]["audio_url"]["url"],
            "/data/assets/audio/Trump_WEF_2018_10s.mp3",
        )

        # 4) run_benchmark.py shape (extra_body={"ignore_eos": True} merged at top level)
        resp_bench = client.post(
            "/v1/chat/completions",
            json={
                "model": "google/gemma-4-12B-it",
                "messages": [{"role": "user", "content": "The quick brown fox."}],
                "max_tokens": 128,
                "temperature": 0.0,
                "ignore_eos": True,
            },
        )
        self.assertEqual(resp_bench.status_code, 200)
        self.assertTrue(recorded[-1]["sampling_params"].ignore_eos)
        self.assertEqual(resp_bench.json()["usage"]["completion_tokens"], 128)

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

    def test_prefix_caching_requires_causal_text(self):
        from unittest.mock import patch

        from infinilm.config.engine_config import EngineConfig
        from infinilm.llm import llm

        for text_config, top_level, caching, rejected in (
            ({"use_bidirectional_attention": "all"}, "vision", True, True),
            (None, "all", True, True),
            ({"use_bidirectional_attention": "all"}, "vision", False, False),
            ({"use_bidirectional_attention": "vision"}, "all", True, False),
        ):
            with self.subTest(
                text_config=text_config, top_level=top_level, caching=caching
            ):
                config = EngineConfig(
                    model_path=".", cache_type="static", enable_prefix_caching=caching
                )
                hf_config = {
                    "model_type": "gemma4_unified",
                    "text_config": text_config,
                    "use_bidirectional_attention": top_level,
                }
                with (
                    patch.object(llm, "read_hf_config", return_value=hf_config),
                    patch.object(llm, "ModelRunner") as runner,
                    patch.object(llm, "StaticScheduler") as scheduler,
                ):
                    if rejected:
                        with self.assertRaisesRegex(
                            ValueError,
                            "Prefix caching.*use_bidirectional_attention='all'",
                        ):
                            llm.LLMEngine(config)
                        runner.assert_not_called()
                        scheduler.assert_not_called()
                    else:
                        llm.LLMEngine(config)
                        runner.assert_called_once_with(config)
                        scheduler.assert_called_once()

    def test_llm_engine_rejects_static_cache_capacity_two_before_construction(self):
        import json
        from unittest.mock import patch

        from infinilm.config.engine_config import EngineConfig
        from infinilm.llm import llm

        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "config.json").write_text(
                json.dumps({"model_type": "gemma4_unified"}), encoding="utf-8"
            )
            config = EngineConfig(
                model_path=tmpdir, cache_type="static", static_cache_capacity=2
            )
            with (
                patch.object(llm, "ModelRunner") as runner,
                patch.object(llm, "StaticScheduler") as scheduler,
            ):
                with self.assertRaisesRegex(ValueError, "static_cache_capacity == 1"):
                    llm.LLMEngine(config)
                runner.assert_not_called()
                scheduler.assert_not_called()

    def test_llm_engine_rejects_oversized_static_cache_before_construction(self):
        import json
        from unittest.mock import patch

        from infinilm.config.engine_config import EngineConfig
        from infinilm.llm import llm

        for position_config in (
            {
                "text_config": {"max_position_embeddings": 32},
                "max_position_embeddings": 128,
            },
            {"text_config": {}, "max_position_embeddings": 32},
            {"text_config": None, "max_position_embeddings": 32},
            {"max_position_embeddings": 32},
        ):
            with self.subTest(position_config=position_config):
                with tempfile.TemporaryDirectory() as tmpdir:
                    (Path(tmpdir) / "config.json").write_text(
                        json.dumps({"model_type": "gemma4_unified", **position_config}),
                        encoding="utf-8",
                    )
                    config = EngineConfig(
                        model_path=tmpdir, cache_type="static", max_cache_len=64
                    )
                    with (
                        patch.object(llm, "ModelRunner") as runner,
                        patch.object(llm, "StaticScheduler") as scheduler,
                    ):
                        with self.assertRaisesRegex(
                            ValueError,
                            r"max_cache_len \(64\).*max_position_embeddings \(32\)",
                        ):
                            llm.LLMEngine(config)
                        runner.assert_not_called()
                        scheduler.assert_not_called()

    def test_llm_engine_accepts_static_cache_at_position_limit(self):
        import json
        from unittest.mock import patch

        from infinilm.config.engine_config import EngineConfig
        from infinilm.llm import llm

        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "gemma4_unified",
                        "text_config": {"max_position_embeddings": "32"},
                    }
                ),
                encoding="utf-8",
            )
            config = EngineConfig(
                model_path=tmpdir, cache_type="static", max_cache_len=32
            )
            with (
                patch.object(llm, "ModelRunner") as runner,
                patch.object(llm, "StaticScheduler") as scheduler,
            ):
                engine = llm.LLMEngine(config)
                runner.assert_called_once_with(config)
                scheduler.assert_called_once()
                self.assertEqual(scheduler.call_args.kwargs["max_cache_len"], 32)
                self.assertIs(engine.scheduler, scheduler.return_value)

    def test_static_scheduler_build_model_inputs_prefill_decode_and_prefix(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        import infinilm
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

        with (
            patch.dict("sys.modules", {"infinilm._core": fake_ic}),
            patch.object(infinilm, "_core", fake_ic),
        ):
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

            # 3) Decode step 2 stays on row zero (total=6).
            req.generated_token_ids.append(100)
            so_dec2 = SimpleNamespace(
                scheduled_requests=[req],
                is_prefill=False,
                prefix_hit_len=0,
                physical_row=0,
                cache_capacity=1,
                cache_row_length=64,
            )
            mi_dec2 = proc.build_model_inputs(so_dec2)
            self.assertEqual(_to_list(mi_dec2["past_kv_lengths"]), [5])
            self.assertEqual(_to_list(mi_dec2["total_kv_lengths"]), [6])
            self.assertIsNone(mi_dec2["block_tables"])
            self.assertIsNone(mi_dec2["slot_mapping"])

            so_dec2.cache_capacity = 2
            with self.assertRaisesRegex(ValueError, "cache_capacity == 1"):
                proc.build_model_inputs(so_dec2)
            so_dec2.cache_capacity = 1
            so_dec2.scheduled_requests.append(req)
            with self.assertRaisesRegex(ValueError, "exactly one scheduled request"):
                proc.build_model_inputs(so_dec2)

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
        "Native gemma4_unified forward requires accelerator Slot 0 providers",
    )
    def test_native_batch_and_position_guards(self):
        import infinilm._core as core
        from infinilm.cache import StaticKVCacheConfig
        from infinilm.infer_engine import InferEngine
        from infinilm.modeling_utils import load_model_state_dict_by_file

        max_positions = 32
        cfg = make_tiny_unified_config(max_position_embeddings=max_positions)
        cases = (
            (
                [[2, 3], [10, 11]],
                [[0, 1], [0, 1]],
                core.int64,
                "batch_size == 1|ordinary cache bounds",
            ),
            ([[2]], [[-1]], core.int64, "max_position_embeddings"),
            ([[2]], [[max_positions]], core.int64, "max_position_embeddings"),
            ([[2]], [[0]], core.int32, "position_ids must have dtype int64"),
            ([[2]], [[0, 1]], core.int64, "position_ids must have shape"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            write_synthetic_checkpoint(Path(tmpdir), cfg)
            device = core.device(detect_test_device(), 0)
            with self.assertRaisesRegex(ValueError, "static_cache_capacity == 1"):
                InferEngine(
                    tmpdir,
                    device=device,
                    cache_config=StaticKVCacheConfig(
                        max_batch_size=2, max_cache_len=16
                    ),
                    attention_backend="default",
                )
            for ids, positions, dtype, error in cases:
                with self.subTest(ids=ids, positions=positions, dtype=dtype):
                    # A failed native forward retires the worker.
                    engine = InferEngine(
                        tmpdir,
                        device=device,
                        cache_config=StaticKVCacheConfig(
                            max_batch_size=1, max_cache_len=16
                        ),
                        attention_backend="default",
                    )
                    load_model_state_dict_by_file(engine, tmpdir, dtype=engine.dtype)
                    batch = len(ids)
                    seq_len = len(ids[0])
                    offsets = list(range(0, (batch + 1) * seq_len, seq_len))
                    with self.assertRaisesRegex(ValueError, error):
                        engine.forward_raw(
                            core.from_list(ids, dtype=core.int64),
                            position_ids=core.from_list(positions, dtype=dtype),
                            past_kv_lengths=core.from_list(
                                [0] * batch, dtype=core.int32
                            ),
                            total_kv_lengths=core.from_list(
                                [seq_len] * batch, dtype=core.int32
                            ),
                            input_offsets=core.from_list(offsets, dtype=core.int32),
                            cu_seqlens=core.from_list(offsets, dtype=core.int32),
                            top_k=1,
                        )

    @unittest.skipUnless(
        has_native_infinilm() and detect_test_device() != "cpu",
        "Native gemma4_unified forward requires accelerator Slot 0 providers",
    )
    def test_native_last_token_sampling_preserves_full_hidden_states(self):
        import infinilm._core as core
        from infinilm.cache import StaticKVCacheConfig
        from infinilm.infer_engine import InferEngine
        from infinilm.modeling_utils import load_model_state_dict_by_file

        cfg = make_tiny_unified_config()
        cache_config = StaticKVCacheConfig(max_batch_size=1, max_cache_len=16)
        with tempfile.TemporaryDirectory() as tmpdir:
            write_synthetic_checkpoint(Path(tmpdir), cfg)
            engine = InferEngine(
                tmpdir,
                device=core.device(detect_test_device(), 0),
                cache_config=cache_config,
                attention_backend="default",
            )
            load_model_state_dict_by_file(engine, tmpdir, dtype=engine.dtype)

            outputs = {}
            for sample_all, positions in ((False, [0, 1, 2]), (True, [[0, 1, 2]])):
                engine.reset_cache(cache_config)
                outputs[sample_all] = engine.forward_raw(
                    core.from_list([[2, 10, 11]], dtype=core.int64),
                    position_ids=core.from_list(positions, dtype=core.int64),
                    past_kv_lengths=core.from_list([0], dtype=core.int32),
                    total_kv_lengths=core.from_list([3], dtype=core.int32),
                    input_offsets=core.from_list([0, 3], dtype=core.int32),
                    cu_seqlens=core.from_list([0, 3], dtype=core.int32),
                    sample_all_positions=sample_all,
                    top_k=1,
                )
                self.assertEqual(
                    tuple(outputs[sample_all]["hidden_states"].shape),
                    (1, 3, cfg["text_config"]["hidden_size"]),
                )

            cpu = core.device("cpu", 0)
            last_logits = outputs[False]["logits"].to(cpu).to_numpy()
            all_logits = outputs[True]["logits"].to(cpu).to_numpy()
            self.assertEqual(last_logits.shape[1], 1)
            self.assertEqual(all_logits.shape[1], 3)
            np.testing.assert_allclose(
                last_logits, all_logits[:, -1:, :], rtol=1e-5, atol=1e-6
            )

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

        _, suppress_tokens = load_checkpoint_generation_ids(model_path)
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
                self.assertNotIn(tid, suppress_tokens)

        del engine
        import gc

        gc.collect()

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
                save_log_path=device_trace_log_path("text"),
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
        try:
            eos_token_id, suppress_tokens = load_checkpoint_generation_ids(model_path)
            exact_matches = 0
            for idx, ids in enumerate(encoded_prompts):
                input_ids = torch.tensor([ids], dtype=torch.long, device=hf_device)
                with torch.no_grad():
                    gen = hf_model.generate(
                        input_ids=input_ids,
                        max_new_tokens=max_new,
                        do_sample=False,
                        eos_token_id=eos_token_id,
                        suppress_tokens=suppress_tokens,
                        output_scores=True,
                        return_dict_in_generate=True,
                    )
                hf_ids = gen.sequences[0, len(ids) :].tolist()

                def get_hf_logits_at_step(k, _hf_prefix, scores=gen.scores):
                    return scores[k][0]

                with self.subTest(prompt=idx):
                    exact_matches += assert_bf16_greedy_alignment_or_near_tie(
                        infinilm_outputs[idx],
                        hf_ids,
                        get_hf_logits_at_step=get_hf_logits_at_step,
                        max_top2_margin=0.5,
                        label=f"Prompt {idx} ({FIXED_TEXT_PROMPTS[idx]!r})",
                    )

            min_exact_matches = int(len(encoded_prompts) * 0.9)
            self.assertGreaterEqual(
                exact_matches,
                min_exact_matches,
                f"Expected at least {min_exact_matches} exact greedy matches, "
                f"got {exact_matches} of {len(encoded_prompts)}",
            )
        finally:
            get_hf_logits_at_step = None
            gen = None
            hf_model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @unittest.skipUnless(
        has_native_infinilm() and os.environ.get("GEMMA4_UNIFIED_MODEL_PATH"),
        "Set GEMMA4_UNIFIED_MODEL_PATH to run official 20-prompt text correctness via LLM.chat",
    )
    def test_real_12b_official_text_correctness_via_llm_chat(self):
        import gc

        from infinilm.llm import LLM, SamplingParams

        model_path = os.environ["GEMMA4_UNIFIED_MODEL_PATH"]
        device_type = detect_test_device()
        llm = LLM(
            model_path=model_path,
            device=device_type,
            dtype="bfloat16",
            cache_type="static",
            max_cache_len=4096,
            static_cache_capacity=1,
        )
        try:
            for prompt_id, prompt_text, expected in OFFICIAL_TEXT_PROMPTS:
                with self.subTest(prompt_id=prompt_id):
                    out = llm.chat(
                        [{"role": "user", "content": prompt_text}],
                        sampling_params=SamplingParams(
                            max_tokens=256, temperature=0.0, top_k=1, top_p=1.0
                        ),
                        use_tqdm=False,
                    )
                    generated = out[0].outputs[0].text or ""
                    self.assertIn(
                        expected.lower(),
                        generated.lower(),
                        f"{prompt_id} expected substring {expected!r} in {generated!r}",
                    )
        finally:
            llm.close()
            del llm
            gc.collect()


if __name__ == "__main__":
    unittest.main()
