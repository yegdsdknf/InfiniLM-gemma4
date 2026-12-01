from __future__ import annotations

import json
import os
from io import BytesIO
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
from typing_extensions import override

from .processor import InfinilmProcessor


def extract_contiguous_spans(
    token_ids: Sequence[int], target_token_id: int
) -> List[Tuple[int, int]]:
    """Return all contiguous [start, end) spans where token_ids[i] == target_token_id."""
    spans: List[Tuple[int, int]] = []
    start: Optional[int] = None
    for idx, tok in enumerate(token_ids):
        if int(tok) == target_token_id:
            if start is None:
                start = idx
        elif start is not None:
            spans.append((start, idx))
            start = None
    if start is not None:
        spans.append((start, len(token_ids)))
    return spans


def compute_effective_position_ids(attention_mask: np.ndarray) -> np.ndarray:
    """Compute padding-safe 1D position IDs: cumsum(attention_mask) - 1 clamped to >= 0."""
    mask = np.asarray(attention_mask, dtype=np.int64)
    if mask.ndim == 1:
        pos = np.cumsum(mask, axis=0) - 1
        return np.where(mask > 0, np.maximum(pos, 0), 0).astype(np.int64)
    if mask.ndim == 2:
        pos = np.cumsum(mask, axis=1) - 1
        return np.where(mask > 0, np.maximum(pos, 0), 0).astype(np.int64)
    raise ValueError(f"Expected 1D or 2D attention_mask, got shape {mask.shape}")


def frame_raw_audio_waveform(
    waveform: np.ndarray,
    samples_per_token: int = 640,
) -> Tuple[np.ndarray, np.ndarray]:
    """Slice a 1D 16kHz raw audio waveform into [num_frames, samples_per_token] frames.

    Trailing partial frames are zero-padded; an empty waveform produces 0 frames.
    Returns (frames_float32, valid_frame_mask_bool).
    """
    if samples_per_token <= 0:
        raise ValueError("samples_per_token must be positive")
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim == 2:
        # Collapse stereo/multi-channel to mono by channel mean if needed.
        arr = arr.mean(axis=0 if arr.shape[0] <= arr.shape[1] else -1)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D audio waveform, got shape {arr.shape}")
    if arr.size == 0:
        return (
            np.zeros((0, samples_per_token), dtype=np.float32),
            np.zeros((0,), dtype=bool),
        )
    rem = arr.size % samples_per_token
    if rem != 0:
        pad = samples_per_token - rem
        arr = np.pad(arr, (0, pad), mode="constant", constant_values=0.0)
    num_frames = arr.size // samples_per_token
    frames = arr.reshape(num_frames, samples_per_token)
    mask = np.ones((num_frames,), dtype=bool)
    return frames, mask


def compact_valid_image_patches(
    pixel_values: Any,
    pixel_position_ids: Any,
    expected_patch_dim: int = 6912,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Filter (-1, -1) padding slots from per-image patches and 2D coordinates.

    Accepts:
      - pixel_values: [num_images, max_patches, patch_dim] or [num_patches, patch_dim]
      - pixel_position_ids: [num_images, max_patches, 2] or [num_patches, 2]
    Returns per-image lists of contiguous arrays:
      ([N_valid_i, patch_dim], [N_valid_i, 2] int64).
    """
    pv = _to_numpy(pixel_values)
    pos = _to_numpy(pixel_position_ids).astype(np.int64, copy=False)

    if pv.ndim == 2:
        pv = pv[np.newaxis, ...]
    if pos.ndim == 2:
        pos = pos[np.newaxis, ...]

    if pv.ndim != 3 or pv.shape[2] != expected_patch_dim:
        raise ValueError(
            f"gemma4_unified pixel_values must have shape [N, P, {expected_patch_dim}], "
            f"got {pv.shape}"
        )
    if pos.ndim != 3 or pos.shape[:2] != pv.shape[:2] or pos.shape[2] != 2:
        raise ValueError(
            f"gemma4_unified pixel_position_ids shape {pos.shape} incompatible with "
            f"pixel_values shape {pv.shape}"
        )

    compact_pixels: List[np.ndarray] = []
    compact_positions: List[np.ndarray] = []
    for img_idx in range(pv.shape[0]):
        valid = (pos[img_idx, :, 0] >= 0) & (pos[img_idx, :, 1] >= 0)
        compact_pixels.append(np.ascontiguousarray(pv[img_idx][valid]))
        compact_positions.append(
            np.ascontiguousarray(pos[img_idx][valid], dtype=np.int64)
        )
    return compact_pixels, compact_positions


def compact_valid_audio_frames(
    input_features: Any,
    input_features_mask: Optional[Any] = None,
    expected_frame_dim: int = 640,
) -> List[np.ndarray]:
    """Extract valid audio frames per clip using input_features_mask.

    Accepts:
      - input_features: [num_clips, max_frames, frame_dim] or [num_frames, frame_dim]
      - input_features_mask: optional [num_clips, max_frames] or [num_frames]
    Returns per-clip list of contiguous [N_valid_frames_i, frame_dim] arrays.
    """
    feats = _to_numpy(input_features)
    if feats.ndim == 2:
        feats = feats[np.newaxis, ...]
    if feats.ndim != 3 or feats.shape[2] != expected_frame_dim:
        raise ValueError(
            f"gemma4_unified input_features must have shape [N, T, {expected_frame_dim}], "
            f"got {feats.shape}"
        )

    mask_arr = None
    if input_features_mask is not None:
        mask_arr = _to_numpy(input_features_mask)
        if mask_arr.ndim == 1:
            mask_arr = mask_arr[np.newaxis, ...]
        if mask_arr.ndim != 2 or mask_arr.shape != feats.shape[:2]:
            raise ValueError(
                f"gemma4_unified input_features_mask shape {mask_arr.shape} incompatible "
                f"with input_features shape {feats.shape}"
            )

    compact_clips: List[np.ndarray] = []
    for clip_idx in range(feats.shape[0]):
        if mask_arr is not None:
            valid = mask_arr[clip_idx].astype(bool)
            compact_clips.append(np.ascontiguousarray(feats[clip_idx][valid]))
        else:
            compact_clips.append(np.ascontiguousarray(feats[clip_idx]))
    return compact_clips


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        tensor = value.detach().cpu()
        if str(getattr(tensor, "dtype", "")) == "torch.bfloat16":
            tensor = tensor.float()
        return tensor.numpy()
    return np.asarray(value)


def _load_audio_waveform(source: Any, target_sr: int = 16000) -> np.ndarray:
    """Load an audio path / BytesIO / array into a 1D float32 16kHz waveform."""
    if isinstance(source, np.ndarray):
        return np.asarray(source, dtype=np.float32).reshape(-1)
    if isinstance(source, (list, tuple)):
        if len(source) == 2 and isinstance(source[1], (int, float)):
            # (waveform, sample_rate) tuple
            wav, sr = np.asarray(source[0], dtype=np.float32), int(source[1])
            return _resample_mono(wav, sr, target_sr)
        return np.asarray(source, dtype=np.float32).reshape(-1)

    # File path or BytesIO
    try:
        import librosa

        if isinstance(source, BytesIO):
            source.seek(0)
        wav, _ = librosa.load(source, sr=target_sr, mono=True)
        return np.asarray(wav, dtype=np.float32)
    except ImportError:
        pass

    try:
        import soundfile as sf

        if isinstance(source, BytesIO):
            source.seek(0)
        wav, sr = sf.read(source, dtype="float32", always_2d=False)
        return _resample_mono(np.asarray(wav, dtype=np.float32), int(sr), target_sr)
    except ImportError:
        pass

    import wave

    if isinstance(source, BytesIO):
        source.seek(0)
    with wave.open(source, "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sampwidth == 2:
        wav = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        wav = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth}")
    if channels > 1:
        wav = wav.reshape(-1, channels).mean(axis=1)
    return _resample_mono(wav, sr, target_sr)


def _resample_mono(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    wav = np.asarray(wav, dtype=np.float32)
    if orig_sr == target_sr or wav.size == 0:
        return wav
    new_len = max(1, int(round(wav.size * target_sr / orig_sr)))
    old_idx = np.linspace(0.0, wav.size - 1, num=wav.size, dtype=np.float64)
    new_idx = np.linspace(0.0, wav.size - 1, num=new_len, dtype=np.float64)
    return np.interp(new_idx, old_idx, wav).astype(np.float32)


def assemble_multimodal_spans(
    token_ids: Sequence[int],
    *,
    image_token_id: int = 258880,
    audio_token_id: int = 258881,
    pixel_values: Any = None,
    pixel_position_ids: Any = None,
    input_features: Any = None,
    input_features_mask: Optional[Any] = None,
    raw_patch_dim: int = 6912,
    audio_frame_dim: int = 640,
    req_id: int = 0,
) -> dict:
    """Build validated per-media span bindings for single-request text+image+audio.

    Raises ValueError immediately if placeholder span count or token count disagrees
    with valid projected visual patches or valid audio frames.
    """
    result: dict = {}

    image_spans = extract_contiguous_spans(token_ids, image_token_id)
    audio_spans = extract_contiguous_spans(token_ids, audio_token_id)

    if pixel_values is not None:
        if pixel_position_ids is None:
            raise ValueError(
                "gemma4_unified requires pixel_position_ids whenever pixel_values is provided"
            )
        compact_pixels, compact_pos = compact_valid_image_patches(
            pixel_values, pixel_position_ids, expected_patch_dim=raw_patch_dim
        )
        if len(compact_pixels) != len(image_spans):
            raise ValueError(
                f"gemma4_unified image count ({len(compact_pixels)}) does not match "
                f"image placeholder span count ({len(image_spans)})"
            )
        image_bounds: List[np.ndarray] = []
        visual_token_ranges: List[int] = []
        for idx, (patches, (start, end)) in enumerate(zip(compact_pixels, image_spans)):
            if patches.shape[0] != (end - start):
                raise ValueError(
                    f"gemma4_unified image {idx} valid patch count ({patches.shape[0]}) "
                    f"does not match placeholder span [{start}, {end}) length ({end - start})"
                )
            image_bounds.append(np.array([start, end], dtype=np.int64))
            visual_token_ranges.extend([start, end])

        result["pixel_values"] = compact_pixels
        result["image_position_ids"] = compact_pos
        result["image_bound"] = image_bounds
        result["image_req_ids"] = [req_id] * len(compact_pixels)
        result["visual_token_ranges"] = visual_token_ranges
    elif image_spans:
        raise ValueError(
            f"gemma4_unified input_ids contains {len(image_spans)} image placeholder spans "
            "but pixel_values was not provided"
        )

    if input_features is not None:
        compact_audios = compact_valid_audio_frames(
            input_features, input_features_mask, expected_frame_dim=audio_frame_dim
        )
        if len(compact_audios) != len(audio_spans):
            raise ValueError(
                f"gemma4_unified audio clip count ({len(compact_audios)}) does not match "
                f"audio placeholder span count ({len(audio_spans)})"
            )
        audio_bounds: List[np.ndarray] = []
        for idx, (frames, (start, end)) in enumerate(zip(compact_audios, audio_spans)):
            if frames.shape[0] != (end - start):
                raise ValueError(
                    f"gemma4_unified audio {idx} valid frame count ({frames.shape[0]}) "
                    f"does not match placeholder span [{start}, {end}) length ({end - start})"
                )
            audio_bounds.append(np.array([start, end], dtype=np.int64))

        result["audio_features"] = compact_audios
        result["audio_bound"] = audio_bounds
        result["audio_req_ids"] = [req_id] * len(compact_audios)
    elif audio_spans:
        raise ValueError(
            f"gemma4_unified input_ids contains {len(audio_spans)} audio placeholder spans "
            "but input_features was not provided"
        )

    return result


class Gemma4UnifiedProcessor(InfinilmProcessor):
    """Unified encoder-free processor for google/gemma-4-12B-it (gemma4_unified)."""

    def __init__(self, model_dir_path: str):
        config_path = os.path.join(model_dir_path, "config.json")
        with open(config_path, "r") as f:
            self.config = json.load(f)

        self.image_token_id = int(self.config.get("image_token_id", 258880))
        self.audio_token_id = int(self.config.get("audio_token_id", 258881))
        text_cfg = self.config.get("text_config") or {}
        vision_cfg = self.config.get("vision_config") or {}
        audio_cfg = self.config.get("audio_config") or {}
        model_patch_size = int(vision_cfg.get("model_patch_size", 48))
        self.raw_patch_dim = model_patch_size * model_patch_size * 3
        self.audio_frame_dim = int(audio_cfg.get("output_proj_dims", 640))
        self.model_dtype_name = str(
            text_cfg.get("dtype")
            or text_cfg.get("torch_dtype")
            or self.config.get("dtype")
            or self.config.get("torch_dtype")
            or "bfloat16"
        )

        from transformers import AutoProcessor, AutoTokenizer

        try:
            self.processor = AutoProcessor.from_pretrained(model_dir_path)
            self.tokenizer = self.processor.tokenizer
        except Exception:
            self.processor = None
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir_path)

    @override
    def __call__(
        self,
        prompt,
        images=None,
        videos=None,
        audios=None,
        return_tensors: str = "pt",
        **kwargs,
    ) -> dict:
        if videos:
            raise NotImplementedError("gemma4_unified video input is not yet enabled")

        if not images and not audios:
            return self.tokenizer(prompt, return_tensors=return_tensors, **kwargs)

        if self.processor is None:
            raise RuntimeError(
                "gemma4_unified multimodal preprocessing requires transformers with "
                "Gemma4UnifiedProcessor (transformers >= 5.10.0)"
            )

        call_kwargs = dict(kwargs)
        if images is not None:
            call_kwargs["images"] = images
        if audios is not None:
            call_kwargs["audio"] = [
                _load_audio_waveform(a, target_sr=16000) for a in audios
            ]
        return self.processor(
            text=prompt,
            return_tensors=return_tensors or "pt",
            **call_kwargs,
        )

    @override
    def apply_chat_template(
        self,
        conversation,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        **kwargs,
    ):
        target = self.processor if self.processor is not None else self.tokenizer
        return target.apply_chat_template(
            conversation=conversation,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            **kwargs,
        )

    @staticmethod
    def _to_infinicore_float(arr: np.ndarray, dtype_name: str):
        from .. import _core as infinicore

        norm = str(dtype_name).lower().replace("torch.", "")
        arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
        if norm in ("bfloat16", "bf16"):
            import torch

            return infinicore.from_torch(
                torch.from_numpy(arr_f32).to(torch.bfloat16).contiguous()
            )
        if norm in ("float16", "fp16", "half"):
            return infinicore.from_numpy(np.ascontiguousarray(arr_f32, dtype=np.float16))
        return infinicore.from_numpy(arr_f32)

    def prepare_infer_inputs(
        self,
        processed_inputs: dict,
        *,
        req_id: int = 0,
        dtype: Optional[str] = None,
    ) -> dict:
        """Convert HF Gemma4UnifiedProcessor output dict into InferEngine kwargs."""
        from .. import _core as infinicore

        target_dtype = dtype or self.model_dtype_name

        input_ids_np = _to_numpy(processed_inputs["input_ids"]).astype(
            np.int64, copy=False
        )
        if input_ids_np.ndim == 1:
            input_ids_np = input_ids_np[np.newaxis, :]
        if input_ids_np.shape[0] != 1:
            raise ValueError(
                "prepare_infer_inputs currently expects batch_size == 1 per call"
            )

        token_list = input_ids_np[0].tolist()
        if "attention_mask" in processed_inputs:
            pos_np = compute_effective_position_ids(
                _to_numpy(processed_inputs["attention_mask"])
            )
            if pos_np.ndim == 1:
                pos_np = pos_np[np.newaxis, :]
        else:
            pos_np = np.arange(len(token_list), dtype=np.int64)[np.newaxis, :]

        spans = assemble_multimodal_spans(
            token_list,
            image_token_id=self.image_token_id,
            audio_token_id=self.audio_token_id,
            pixel_values=processed_inputs.get("pixel_values"),
            pixel_position_ids=processed_inputs.get(
                "pixel_position_ids", processed_inputs.get("image_position_ids")
            ),
            input_features=processed_inputs.get(
                "input_features", processed_inputs.get("audio_features")
            ),
            input_features_mask=processed_inputs.get("input_features_mask"),
            raw_patch_dim=self.raw_patch_dim,
            audio_frame_dim=self.audio_frame_dim,
            req_id=req_id,
        )

        engine_kwargs: dict = {
            "input_ids": infinicore.from_numpy(np.ascontiguousarray(input_ids_np)),
            "position_ids": infinicore.from_numpy(np.ascontiguousarray(pos_np)),
        }
        if "pixel_values" in spans:
            engine_kwargs["pixel_values"] = [
                self._to_infinicore_float(arr, target_dtype)
                for arr in spans["pixel_values"]
            ]
            engine_kwargs["image_position_ids"] = [
                infinicore.from_numpy(arr) for arr in spans["image_position_ids"]
            ]
            engine_kwargs["image_bound"] = [
                infinicore.from_numpy(arr) for arr in spans["image_bound"]
            ]
            engine_kwargs["image_req_ids"] = spans["image_req_ids"]
            engine_kwargs["visual_token_ranges"] = spans["visual_token_ranges"]
        if "audio_features" in spans:
            engine_kwargs["audio_features"] = [
                self._to_infinicore_float(arr, target_dtype)
                for arr in spans["audio_features"]
            ]
            engine_kwargs["audio_bound"] = [
                infinicore.from_numpy(arr) for arr in spans["audio_bound"]
            ]
            engine_kwargs["audio_req_ids"] = spans["audio_req_ids"]
        return engine_kwargs

    @override
    def build_model_inputs(
        self,
        scheduler_output,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 1,
        **kwargs,
    ) -> dict:
        from .. import _core as infinicore

        if not scheduler_output.scheduled_requests:
            raise RuntimeError(
                "build_model_inputs called with empty scheduled_requests"
            )
        if len(scheduler_output.scheduled_requests) != 1:
            raise NotImplementedError(
                "Gemma4UnifiedProcessor static scheduler path currently supports batch_size == 1"
            )

        req = scheduler_output.scheduled_requests[0]
        num_cached = req.num_local_cached_tokens
        mm_kwargs: dict = {}

        if scheduler_output.is_prefill:
            req_tokens = req.get_input_tokens()
            tokens_to_compute = req_tokens[num_cached:]
            seq_len = len(req_tokens)
            compute_len = len(tokens_to_compute)
            input_ids = infinicore.from_list(
                [tokens_to_compute], dtype=infinicore.int64
            )
            position_ids = infinicore.from_list(
                [list(range(num_cached, num_cached + compute_len))],
                dtype=infinicore.int64,
            )
            if req.processed_inputs is not None and num_cached == 0:
                prepared = self.prepare_infer_inputs(req.processed_inputs, req_id=0)
                for key in (
                    "pixel_values",
                    "image_position_ids",
                    "image_bound",
                    "image_req_ids",
                    "visual_token_ranges",
                    "audio_features",
                    "audio_bound",
                    "audio_req_ids",
                ):
                    if key in prepared:
                        mm_kwargs[key] = prepared[key]
        else:
            seq_len = req.get_total_length()
            compute_len = 1
            last_token = (
                req.generated_token_ids[-1]
                if req.generated_token_ids
                else req.prompt_token_ids[-1]
            )
            input_ids = infinicore.from_list([[last_token]], dtype=infinicore.int64)
            position_ids = infinicore.from_list([[seq_len - 1]], dtype=infinicore.int64)

        return {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "past_kv_lengths": infinicore.from_list(
                [num_cached], dtype=infinicore.int32
            ),
            "total_kv_lengths": infinicore.from_list([seq_len], dtype=infinicore.int32),
            "input_offsets": infinicore.from_list(
                [0, compute_len], dtype=infinicore.int32
            ),
            "cu_seqlens": infinicore.from_list([0, seq_len], dtype=infinicore.int32),
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            **mm_kwargs,
        }

    @override
    def get_tokenizer(self):
        return self.tokenizer

    @override
    def get_mm_token_index_list(
        self, prompt_token_ids, image_ids=None, video_ids=None, audio_ids=None, **kwargs
    ):
        entries = []
        if image_ids:
            spans = extract_contiguous_spans(prompt_token_ids, self.image_token_id)
            for (start, _), identifier in zip(spans, image_ids):
                entries.append({"start_index": start, "identifier": identifier})
        if audio_ids:
            spans = extract_contiguous_spans(prompt_token_ids, self.audio_token_id)
            for (start, _), identifier in zip(spans, audio_ids):
                entries.append({"start_index": start, "identifier": identifier})
        entries.sort(key=lambda item: item["start_index"])
        return entries
