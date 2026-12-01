"""Audio+text framing, mask filtering, mixed image+audio+text merge, and residency tests."""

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


class TestGemma4UnifiedAudioInfer(unittest.TestCase):
    def test_raw_waveform_framing_edge_cases(self):
        from infinilm.processors.gemma4_unified_processor import (
            compact_valid_audio_frames,
            frame_raw_audio_waveform,
        )

        # Sub-frame (< 640 samples): zero-padded to 1 frame.
        f_sub, m_sub = frame_raw_audio_waveform(np.ones(100, dtype=np.float32), 640)
        self.assertEqual(f_sub.shape, (1, 640))
        self.assertTrue(bool(m_sub.all()))
        self.assertEqual(float(f_sub[0, 99]), 1.0)
        self.assertEqual(float(f_sub[0, 100]), 0.0)

        # Exact multiple (1280 samples): 2 frames, no padding.
        f_exact, m_exact = frame_raw_audio_waveform(
            np.arange(1280, dtype=np.float32), 640
        )
        self.assertEqual(f_exact.shape, (2, 640))
        self.assertEqual(m_exact.sum(), 2)

        # Non-multiple (1000 samples): 2 frames with trailing zeros.
        f_non, _ = frame_raw_audio_waveform(np.ones(1000, dtype=np.float32), 640)
        self.assertEqual(f_non.shape, (2, 640))
        self.assertEqual(float(f_non[1, 359]), 1.0)
        self.assertEqual(float(f_non[1, 360]), 0.0)

        # Batch input_features_mask filters variable valid frame counts.
        feats = np.ones((2, 4, 16), dtype=np.float32)
        mask = np.array([[1, 1, 1, 0], [1, 0, 0, 0]], dtype=np.int64)
        compact = compact_valid_audio_frames(feats, mask, expected_frame_dim=16)
        self.assertEqual([c.shape for c in compact], [(3, 16), (1, 16)])

    def test_chat_audio_and_image_message_normalization_and_loader(self):
        import base64
        import io
        import wave

        from infinilm.multimodal.multimodal import (
            has_multimodal_inputs,
            resolve_multimodal_inputs,
        )
        from infinilm.processors.gemma4_unified_processor import (
            normalize_gemma4_chat_messages,
        )

        # Build a valid in-memory 16kHz mono WAV payload.
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(np.zeros(640, dtype=np.int16).tobytes())
        wav_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        data_uri = f"data:audio/wav;base64,{wav_b64}"

        for msg in (
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio_url", "audio_url": {"url": data_uri}},
                        {"type": "text", "text": "Transcribe."},
                    ],
                }
            ],
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio", "audio": data_uri},
                        {"type": "text", "text": "Transcribe."},
                    ],
                }
            ],
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {"data": wav_b64, "format": "wav"},
                        },
                        {"type": "text", "text": "Transcribe."},
                    ],
                }
            ],
        ):
            self.assertTrue(has_multimodal_inputs(msg))
            mm = resolve_multimodal_inputs(msg)
            self.assertEqual(len(mm["audios"]), 1)
            norm = normalize_gemma4_chat_messages(msg)
            self.assertEqual(norm[0]["content"][0]["type"], "audio")
            self.assertEqual(norm[0]["content"][1]["type"], "text")

        # Image URL entries also normalize cleanly to {"type": "image"} for Gemma 4 Jinja.
        img_msg = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "foo.png"}},
                    {"type": "text", "text": "Describe."},
                ],
            }
        ]
        norm_img = normalize_gemma4_chat_messages(img_msg)
        self.assertEqual(norm_img[0]["content"][0], {"type": "image"})

    def test_same_request_image_audio_text_span_assembly(self):
        from infinilm.processors.gemma4_unified_processor import (
            assemble_multimodal_spans,
        )

        # [BOS, BOI, IMG, IMG, EOI, txt, BOA, AUD, AUD, AUD, EOA, txt]
        tokens = [2, 238, 240, 240, 242, 10, 239, 241, 241, 241, 243, 11]
        pv = np.ones((1, 3, 108), dtype=np.float32)
        pos = np.array([[[0, 0], [1, 0], [-1, -1]]], dtype=np.int64)
        af = np.ones((1, 4, 16), dtype=np.float32)
        amask = np.array([[1, 1, 1, 0]], dtype=np.int64)

        spans = assemble_multimodal_spans(
            tokens,
            image_token_id=240,
            audio_token_id=241,
            pixel_values=pv,
            pixel_position_ids=pos,
            input_features=af,
            input_features_mask=amask,
            raw_patch_dim=108,
            audio_frame_dim=16,
        )
        # Visual ranges include ONLY image span [2, 4), never audio span [7, 10)!
        self.assertEqual(spans["visual_token_ranges"], [2, 4])
        np.testing.assert_array_equal(spans["audio_bound"][0], np.array([7, 10]))
        self.assertEqual(spans["audio_features"][0].shape, (3, 16))

        # Audio span length mismatch must raise explicitly.
        with self.assertRaises(ValueError):
            assemble_multimodal_spans(
                tokens,
                image_token_id=240,
                audio_token_id=241,
                pixel_values=pv,
                pixel_position_ids=pos,
                input_features=af,
                input_features_mask=np.array([[1, 1, 0, 0]], dtype=np.int64),
                raw_patch_dim=108,
                audio_frame_dim=16,
            )

    @unittest.skipUnless(
        has_native_infinilm() and detect_test_device() != "cpu",
        "Native gemma4_unified forward requires accelerator Slot 0 providers (e.g. metax)",
    )
    def test_synthetic_audio_and_mixed_image_audio_text_infer(self):
        import infinilm._core as infinicore
        from infinilm.cache import StaticKVCacheConfig
        from infinilm.distributed import DistConfig
        from infinilm.infer_engine import GenerationConfig, InferEngine
        from infinilm.modeling_utils import load_model_state_dict_by_file

        device_type = detect_test_device()
        cfg = make_tiny_unified_config(tie_word_embeddings=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir)
            write_synthetic_checkpoint(model_dir, cfg, sharded=True)
            engine = InferEngine(
                str(model_dir),
                device=infinicore.device(device_type, 0),
                distributed_config=DistConfig(1),
                cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=32),
                attention_backend="default",
            )
            load_model_state_dict_by_file(engine, str(model_dir), dtype=engine.dtype)

            rng = np.random.default_rng(13)
            img = rng.standard_normal((2, 108)).astype(np.float32)
            pos = np.array([[0, 0], [1, 0]], dtype=np.int64)
            aud = rng.standard_normal((3, 16)).astype(np.float32)
            tokens = [2, 238, 240, 240, 242, 10, 239, 241, 241, 241, 243, 11]

            out = engine.generate(
                infinicore.from_list([tokens], dtype=infinicore.int64),
                GenerationConfig(
                    max_new_tokens=3,
                    temperature=1.0,
                    top_k=1,
                    top_p=1.0,
                    stop_on_eos=False,
                ),
                pixel_values=[infinicore.from_numpy(img)],
                image_position_ids=[infinicore.from_numpy(pos)],
                image_bound=[infinicore.from_list([2, 4], dtype=infinicore.int64)],
                image_req_ids=[0],
                visual_token_ranges=[2, 4],
                audio_features=[infinicore.from_numpy(aud)],
                audio_bound=[infinicore.from_list([7, 10], dtype=infinicore.int64)],
                audio_req_ids=[0],
            )
            self.assertEqual(len(out), 3)

            # C++ must explicitly reject audio placeholder span mismatch.
            engine.reset_cache(StaticKVCacheConfig(max_batch_size=1, max_cache_len=32))
            with self.assertRaises(Exception):
                engine.generate(
                    infinicore.from_list([tokens], dtype=infinicore.int64),
                    GenerationConfig(max_new_tokens=1, top_k=1, stop_on_eos=False),
                    audio_features=[infinicore.from_numpy(aud)],
                    audio_bound=[infinicore.from_list([7, 9], dtype=infinicore.int64)],
                    audio_req_ids=[0],
                )

    @unittest.skipUnless(
        has_native_infinilm() and detect_test_device() != "cpu",
        "Native gemma4_unified forward requires accelerator Slot 0 providers (e.g. metax)",
    )
    def test_synthetic_bfloat16_mixed_image_audio_text_infer(self):
        import infinilm._core as infinicore
        import torch
        from infinilm.cache import StaticKVCacheConfig
        from infinilm.distributed import DistConfig
        from infinilm.infer_engine import GenerationConfig, InferEngine
        from infinilm.modeling_utils import load_model_state_dict_by_file

        device_type = detect_test_device()
        cfg = make_tiny_unified_config(dtype="bfloat16")
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir)
            write_synthetic_checkpoint(model_dir, cfg, sharded=True)
            engine = InferEngine(
                str(model_dir),
                device=infinicore.device(device_type, 0),
                distributed_config=DistConfig(1),
                cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=32),
                attention_backend="default",
            )
            load_model_state_dict_by_file(engine, str(model_dir), dtype=engine.dtype)

            rng = np.random.default_rng(123)
            img = torch.from_numpy(rng.standard_normal((2, 108)).astype(np.float32)).to(
                torch.bfloat16
            )
            pos = np.array([[0, 0], [1, 0]], dtype=np.int64)
            aud = torch.from_numpy(rng.standard_normal((3, 16)).astype(np.float32)).to(
                torch.bfloat16
            )
            tokens = [2, 238, 240, 240, 242, 10, 239, 241, 241, 241, 243, 11]

            out = engine.generate(
                infinicore.from_list([tokens], dtype=infinicore.int64),
                GenerationConfig(
                    max_new_tokens=3,
                    temperature=1.0,
                    top_k=1,
                    top_p=1.0,
                    stop_on_eos=False,
                ),
                pixel_values=[infinicore.from_torch(img)],
                image_position_ids=[infinicore.from_numpy(pos)],
                image_bound=[infinicore.from_list([2, 4], dtype=infinicore.int64)],
                image_req_ids=[0],
                visual_token_ranges=[2, 4],
                audio_features=[infinicore.from_torch(aud)],
                audio_bound=[infinicore.from_list([7, 10], dtype=infinicore.int64)],
                audio_req_ids=[0],
            )
            self.assertEqual(len(out), 3)
            suppressed = set(cfg["suppress_tokens"])
            for tok_tensor in out:
                self.assertNotIn(int(tok_tensor.to_numpy()[0]), suppressed)

    @unittest.skipUnless(
        has_native_infinilm() and detect_test_device() != "cpu",
        "Native gemma4_unified trace check requires accelerator Slot 0 providers (e.g. metax)",
    )
    def test_audio_and_mixed_trace_zero_cpu_fallback(self):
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
                    "aud = torch.zeros((3, 16), dtype=torch.bfloat16); "
                    "tokens = [2, 238, 240, 240, 242, 10, 239, 241, 241, 241, 243, 11]; "
                    "e.generate(c.from_list([tokens], dtype=c.int64), "
                    "GenerationConfig(max_new_tokens=2, top_k=1, top_p=1.0, temperature=1.0, stop_on_eos=False), "
                    "pixel_values=[c.from_torch(img)], image_position_ids=[c.from_numpy(pos)], "
                    "image_bound=[c.from_list([2, 4], dtype=c.int64)], image_req_ids=[0], "
                    "visual_token_ranges=[2, 4], audio_features=[c.from_torch(aud)], "
                    "audio_bound=[c.from_list([7, 10], dtype=c.int64)], audio_req_ids=[0]); os._exit(0)"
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
