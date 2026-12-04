"""Audio+text framing, mask filtering, mixed image+audio+text merge, and residency tests."""

from __future__ import annotations

import base64
import io
import os
import tempfile
import unittest
import wave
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


class TestGemma4UnifiedAudioInfer(Gemma4UnifiedTestCase):
    def test_stereo_waveform_downmix_matches_wav(self):
        from infinilm.processors.gemma4_unified_processor import _load_audio_waveform

        stereo = np.tile(np.array([1, -1], dtype=np.float32), (640, 1))
        wav = io.BytesIO()
        with wave.open(wav, "wb") as output:
            output.setparams((2, 2, 16000, 0, "NONE", "not compressed"))
            output.writeframes((stereo * 32767).astype("<i2").tobytes())
        for source in (stereo, stereo.tolist(), (stereo, 16000), wav):
            with self.subTest(source_type=type(source).__name__):
                mono = _load_audio_waveform(source)
                self.assertEqual(mono.dtype, np.float32)
                np.testing.assert_array_equal(mono, np.zeros(640, dtype=np.float32))

    def test_remote_audio_is_rejected(self):
        from infinilm.multimodal.multimodal import resolve_multimodal_inputs
        from infinilm.processors.gemma4_unified_processor import _load_audio_waveform

        http = "http://example.test/audio.wav"
        https = "  HtTpS://example.test/audio.wav  "
        for item in (
            {"type": "audio_url", "audio_url": {"url": http}},
            {"type": "audio", "audio": https},
        ):
            with self.subTest(item=item):
                with self.assertRaisesRegex(ValueError, r"Remote HTTP\(S\) media URLs"):
                    resolve_multimodal_inputs([{"role": "user", "content": [item]}])
        for source in (http, https):
            with self.subTest(source=source):
                with self.assertRaisesRegex(ValueError, r"Remote HTTP\(S\) media URLs"):
                    _load_audio_waveform(source)

    def test_local_path_audio_url_text_first_order_and_24khz_wav(self):
        from infinilm.multimodal.multimodal import (
            has_multimodal_inputs,
            resolve_multimodal_inputs,
        )
        from infinilm.processors.gemma4_unified_processor import (
            _load_audio_waveform,
            normalize_gemma4_chat_messages,
        )

        sr_24k = 24000
        t = np.arange(sr_24k // 2, dtype=np.float32) / sr_24k
        pcm = (0.25 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype("<i2")

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "bajie.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr_24k)
                wf.writeframes(pcm.tobytes())

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "请转录并总结这段音频。"},
                        {
                            "type": "audio_url",
                            "audio_url": {"url": str(wav_path.resolve())},
                        },
                    ],
                }
            ]
            self.assertTrue(has_multimodal_inputs(messages))
            media = resolve_multimodal_inputs(messages)
            self.assertEqual(media["audios"], [str(wav_path.resolve())])
            self.assertEqual(media["audio_urls"], [str(wav_path.resolve())])
            normalized = normalize_gemma4_chat_messages(messages)
            self.assertEqual(
                normalized[0]["content"],
                [{"type": "text", "text": "请转录并总结这段音频。"}, {"type": "audio"}],
            )

            wav_16k = _load_audio_waveform(media["audios"][0], target_sr=16000)
            self.assertEqual(wav_16k.dtype, np.float32)
            self.assertEqual(wav_16k.ndim, 1)
            self.assertAlmostEqual(len(wav_16k), 8000, delta=4)

    def test_mp3_decoder_fallback_chain_and_missing_file_error(self):
        import types
        from unittest.mock import patch

        from infinilm.processors.gemma4_unified_processor import _load_audio_waveform

        # Missing local files must raise FileNotFoundError directly.
        with self.assertRaises(FileNotFoundError):
            _load_audio_waveform("/nonexistent/path/Trump_WEF_2018_10s.mp3")

        with tempfile.TemporaryDirectory() as tmpdir:
            mp3_path = Path(tmpdir) / "Trump_WEF_2018_10s.mp3"
            mp3_path.write_bytes(b"ID3\x04\x00\x00\x00\x00\x00\x00dummy-mp3")

            fake_sf = types.ModuleType("soundfile")

            def _sf_fail(*_args, **_kwargs):
                raise RuntimeError("Format not recognised (MP3 unsupported)")

            fake_sf.read = _sf_fail

            # 1) When librosa is unavailable and soundfile fails on MP3, fall through to torchaudio
            #    with stereo [2, T] -> mono downmix and 44.1 kHz -> 16 kHz resampling.
            class _FakeTensor:
                def __init__(self, arr):
                    self._arr = arr

                def detach(self):
                    return self

                def cpu(self):
                    return self

                def float(self):
                    return self

                def numpy(self):
                    return self._arr

            fake_torchaudio = types.ModuleType("torchaudio")
            stereo_44k = np.vstack(
                [
                    np.full((4410,), 0.5, dtype=np.float32),
                    np.full((4410,), -0.1, dtype=np.float32),
                ]
            )
            fake_torchaudio.load = lambda _src: (_FakeTensor(stereo_44k), 44100)

            with patch.dict(
                "sys.modules",
                {
                    "librosa": None,
                    "soundfile": fake_sf,
                    "torchaudio": fake_torchaudio,
                },
            ):
                mono_16k = _load_audio_waveform(str(mp3_path), target_sr=16000)
                self.assertEqual(mono_16k.dtype, np.float32)
                self.assertEqual(mono_16k.ndim, 1)
                self.assertAlmostEqual(len(mono_16k), 1600, delta=4)
                # Interior samples (away from polyphase boundary transients) equal (0.5 - 0.1)/2 = 0.2.
                np.testing.assert_allclose(mono_16k[100:-100], 0.2, atol=1e-2)

            # 2) When Python audio packages fail/are absent and wave rejects MP3, fall through to ffmpeg.
            expected_pcm = np.linspace(-0.25, 0.25, 1600, dtype="<f4")
            fake_proc = types.SimpleNamespace(stdout=expected_pcm.tobytes())
            with (
                patch.dict(
                    "sys.modules",
                    {
                        "librosa": None,
                        "soundfile": fake_sf,
                        "torchaudio": None,
                        "av": None,
                    },
                ),
                patch("shutil.which", return_value="/usr/bin/ffmpeg"),
                patch("subprocess.run", return_value=fake_proc) as run_mock,
            ):
                decoded = _load_audio_waveform(str(mp3_path), target_sr=16000)
                np.testing.assert_array_equal(decoded, expected_pcm)
                cmd = run_mock.call_args.args[0]
                self.assertEqual(cmd[0], "/usr/bin/ffmpeg")
                self.assertIn(str(mp3_path), cmd)
                self.assertIsNone(run_mock.call_args.kwargs["input"])

                # BytesIO MP3 input pipes bytes over stdin (-i pipe:0).
                buf = io.BytesIO(mp3_path.read_bytes())
                decoded_buf = _load_audio_waveform(buf, target_sr=16000)
                np.testing.assert_array_equal(decoded_buf, expected_pcm)
                self.assertIn("pipe:0", run_mock.call_args.args[0])
                self.assertEqual(
                    run_mock.call_args.kwargs["input"], mp3_path.read_bytes()
                )

            # 3) If every decoder (including ffmpeg) is unavailable, raise a clear RuntimeError.
            with (
                patch.dict(
                    "sys.modules",
                    {
                        "librosa": None,
                        "soundfile": fake_sf,
                        "torchaudio": None,
                        "av": None,
                    },
                ),
                patch("shutil.which", return_value=None),
            ):
                with self.assertRaisesRegex(RuntimeError, "Failed to decode audio"):
                    _load_audio_waveform(str(mp3_path), target_sr=16000)

    def test_multiturn_media_extraction_and_template_normalization(self):
        from infinilm.multimodal.multimodal import resolve_multimodal_inputs
        from infinilm.processors.gemma4_unified_processor import (
            _load_audio_waveform,
            normalize_gemma4_chat_messages,
        )
        from PIL import Image

        image = Image.new("RGB", (3, 2), "red")
        png = io.BytesIO()
        image.save(png, format="PNG")
        image_uri = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()
        waveform, wav_b64 = self._make_real_test_audio_and_wav_b64()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_uri}},
                    {"type": "text", "text": "Describe the image."},
                ],
            },
            {"role": "assistant", "content": "It is red."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Now describe this clip."},
                    {
                        "type": "input_audio",
                        "input_audio": {"data": wav_b64, "format": "wav"},
                    },
                ],
            },
        ]
        media = resolve_multimodal_inputs(messages)
        self.assertEqual([im.size for im in media["images"]], [(3, 2)])
        self.assertEqual(media["images"][0].getpixel((0, 0)), (255, 0, 0))
        self.assertEqual(len(media["audios"]), 1)
        np.testing.assert_array_equal(
            _load_audio_waveform(media["audios"][0]), waveform
        )

        normalized = normalize_gemma4_chat_messages(messages)
        self.assertEqual(normalized[0]["content"][0], {"type": "image"})
        self.assertEqual(normalized[0]["content"][1], messages[0]["content"][1])
        self.assertEqual(normalized[1], messages[1])
        self.assertEqual(normalized[2]["content"][0], messages[2]["content"][0])
        self.assertEqual(normalized[2]["content"][1], {"type": "audio"})
        self.assertEqual(messages[0]["content"][0]["image_url"]["url"], image_uri)
        self.assertEqual(messages[2]["content"][1]["input_audio"]["data"], wav_b64)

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

            # 1) Standalone audio-only trace (no image inputs).
            audio_only_script = (
                "import os, torch, infinilm._core as c; "
                "from infinilm.cache import StaticKVCacheConfig; "
                "from infinilm.distributed import DistConfig; "
                "from infinilm.infer_engine import GenerationConfig, InferEngine; "
                "from infinilm.modeling_utils import load_model_state_dict_by_file; "
                f"e = InferEngine({str(model_dir)!r}, device=c.device({device_type!r}, 0), "
                "distributed_config=DistConfig(1), "
                "cache_config=StaticKVCacheConfig(1, 32), attention_backend='default'); "
                f"load_model_state_dict_by_file(e, {str(model_dir)!r}, dtype=e.dtype); "
                "aud = torch.zeros((3, 16), dtype=torch.bfloat16); "
                "tokens = [2, 239, 241, 241, 241, 243, 11]; "
                "e.generate(c.from_list([tokens], dtype=c.int64), "
                "GenerationConfig(max_new_tokens=2, top_k=1, top_p=1.0, temperature=1.0, stop_on_eos=False), "
                "audio_features=[c.from_torch(aud)], "
                "audio_bound=[c.from_list([2, 5], dtype=c.int64)], audio_req_ids=[0]); os._exit(0)"
            )
            run_device_trace_subprocess(
                audio_only_script,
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

            # 2) Same-request mixed image + audio + text trace.
            mixed_script = (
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
            )
            run_device_trace_subprocess(
                mixed_script,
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
    def _make_real_test_audio_and_wav_b64():
        sr = 16000
        t = np.arange(int(sr * 1.5), dtype=np.float32) / sr
        wav = (0.25 * np.sin(2.0 * np.pi * (220.0 + 300.0 * t) * t)).astype(np.float32)
        pcm = np.clip(np.round(wav * 32767.0), -32768, 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        wav_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        # Return quantized float32 matching the exact WAV PCM payload for HF parity.
        wav_decoded = pcm.astype(np.float32) / 32768.0
        return wav_decoded, wav_b64

    @unittest.skipUnless(
        has_native_infinilm() and os.environ.get("GEMMA4_UNIFIED_MODEL_PATH"),
        "Set GEMMA4_UNIFIED_MODEL_PATH to run real 12B audio LLM.chat smoke & trace",
    )
    def test_real_12b_audio_llm_chat_and_trace(self):
        import gc

        from infinilm.llm import LLM, SamplingParams

        model_path = os.environ["GEMMA4_UNIFIED_MODEL_PATH"]
        device_type = detect_test_device()
        _, wav_b64 = self._make_real_test_audio_and_wav_b64()
        prompt_text = "Is the pitch in this audio steady or changing? Answer briefly."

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
                            {
                                "type": "input_audio",
                                "input_audio": {"data": wav_b64, "format": "wav"},
                            },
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
                "import base64, io, os, wave, numpy as np; "
                "from infinilm.llm import LLM, SamplingParams; "
                "sr = 16000; t = np.arange(sr, dtype=np.float32) / sr; "
                "pcm = (0.25 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16); "
                "buf = io.BytesIO(); wf = wave.open(buf, 'wb'); "
                "wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr); "
                "wf.writeframes(pcm.tobytes()); wf.close(); "
                "b64 = base64.b64encode(buf.getvalue()).decode('ascii'); "
                f"llm = LLM(model_path={model_path!r}, device={device_type!r}, dtype='bfloat16', "
                "cache_type='static', max_cache_len=1024, static_cache_capacity=1); "
                "llm.chat([{'role': 'user', 'content': [{'type': 'input_audio', "
                "'input_audio': {'data': b64, 'format': 'wav'}}, "
                "{'type': 'text', 'text': 'Describe this audio briefly.'}]}], "
                "sampling_params=SamplingParams(max_tokens=2, temperature=1.0, top_k=1, top_p=1.0)); "
                "os._exit(0)"
            )
            records = run_device_trace_subprocess(
                script,
                expected_device=device_type,
                detailed=True,
                save_log_path=device_trace_log_path("audio"),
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
            # Dense projection submits its weight in [input_dim, output_dim] order.
            self.assertTrue(
                any(
                    record["operator_name"] == "Gemm"
                    and any(
                        tensor["shape"] == [640, 3840]
                        and tensor["device"].lower() == device_type.lower()
                        for tensor in record["tensors"]
                    )
                    for record in records
                ),
                "Missing on-device Gemm with the 640 x 3840 audio projection weight",
            )

    @unittest.skipUnless(
        has_native_infinilm()
        and os.environ.get("GEMMA4_UNIFIED_MODEL_PATH")
        and os.environ.get("GEMMA4_UNIFIED_COMPARE_HF") == "1",
        "Set GEMMA4_UNIFIED_MODEL_PATH and GEMMA4_UNIFIED_COMPARE_HF=1 to run real 12B HF audio alignment",
    )
    def test_real_12b_audio_hf_greedy_alignment(self):
        import gc

        import torch
        from infinilm.llm import LLM, SamplingParams
        from transformers import AutoProcessor, Gemma4UnifiedForConditionalGeneration

        model_path = os.environ["GEMMA4_UNIFIED_MODEL_PATH"]
        device_type = detect_test_device()
        wav, wav_b64 = self._make_real_test_audio_and_wav_b64()
        prompt_text = "Is the pitch in this audio steady or changing? Answer briefly."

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
                            {
                                "type": "audio_url",
                                "audio_url": {
                                    "url": f"data:audio/wav;base64,{wav_b64}"
                                },
                            },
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
                            {"type": "audio"},
                            {"type": "text", "text": prompt_text},
                        ],
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            enc = hf_proc(text=txt, audio=[wav], return_tensors="pt")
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
                    output_scores=True,
                    return_dict_in_generate=True,
                )
            hf_ids = gen.sequences[0, enc["input_ids"].shape[1] :].tolist()

            def get_hf_logits_at_step(k, _hf_prefix, scores=gen.scores):
                return scores[k][0]

            assert_bf16_greedy_alignment_or_near_tie(
                inf_ids,
                hf_ids,
                get_hf_logits_at_step=get_hf_logits_at_step,
                max_top2_margin=0.5,
                label="Audio greedy alignment",
            )
        finally:
            get_hf_logits_at_step = None
            gen = None
            hf_model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
