from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from io import BytesIO
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
from typing_extensions import override

from ..multimodal.multimodal import _reject_remote_media_url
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
    max_patches = pv.shape[1]
    for img_idx in range(pv.shape[0]):
        valid = (pos[img_idx, :, 0] >= 0) & (pos[img_idx, :, 1] >= 0)
        n_valid = int(np.count_nonzero(valid))
        if n_valid == max_patches or (n_valid > 0 and bool(np.all(valid[:n_valid]))):
            # Trailing (-1, -1) padding is the standard HF layout: slice zero-copy.
            pv_slice = pv[img_idx, :n_valid]
            pos_slice = pos[img_idx, :n_valid]
        else:
            pv_slice = pv[img_idx][valid]
            pos_slice = pos[img_idx][valid]
        compact_pixels.append(np.ascontiguousarray(pv_slice))
        compact_positions.append(np.ascontiguousarray(pos_slice, dtype=np.int64))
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
    max_frames = feats.shape[1]
    for clip_idx in range(feats.shape[0]):
        if mask_arr is not None:
            valid = mask_arr[clip_idx].astype(bool)
            n_valid = int(np.count_nonzero(valid))
            if n_valid == max_frames or (n_valid > 0 and bool(np.all(valid[:n_valid]))):
                clip_slice = feats[clip_idx, :n_valid]
            else:
                clip_slice = feats[clip_idx][valid]
            compact_clips.append(np.ascontiguousarray(clip_slice))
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


def _is_wav_source(source: Any) -> bool:
    if isinstance(source, str):
        return source.lower().endswith(".wav")
    if isinstance(source, BytesIO):
        pos = source.tell()
        source.seek(0)
        hdr = source.read(12)
        source.seek(pos)
        return len(hdr) == 12 and hdr[:4] == b"RIFF" and hdr[8:12] == b"WAVE"
    return False


def _load_audio_waveform(source: Any, target_sr: int = 16000) -> np.ndarray:
    """Load an audio path / BytesIO / array into a 1D float32 waveform at target_sr.

    2D arrays use [num_samples, num_channels] and downmix via mean(axis=-1).
    Supports WAV, MP3, and other soundfile/wave/torchaudio/librosa/PyAV/ffmpeg formats.
    """
    if target_sr <= 0:
        raise ValueError(f"target_sr must be positive, got {target_sr}")
    if isinstance(source, os.PathLike):
        source = os.fspath(source)
    _reject_remote_media_url(source)
    if isinstance(source, (np.ndarray, list, tuple)):
        sr = target_sr
        if (
            isinstance(source, (list, tuple))
            and len(source) == 2
            and isinstance(source[1], (int, float))
            and not np.isscalar(source[0])
        ):
            source, sr = source
        return _resample_mono(np.asarray(source, dtype=np.float32), int(sr), target_sr)

    if isinstance(source, str) and not os.path.exists(source):
        raise FileNotFoundError(f"Audio file not found: {source}")

    # File path or BytesIO: try fast decoders first (soundfile -> stdlib wave for WAV;
    # soundfile -> torchaudio -> librosa -> av -> wave -> ffmpeg for other formats),
    # falling through format/import errors while preserving OS/path errors.
    errors: List[str] = []

    def _decode_soundfile() -> np.ndarray:
        import soundfile as sf

        if isinstance(source, BytesIO):
            source.seek(0)
        wav, sr = sf.read(source, dtype="float32", always_2d=False)
        return _resample_mono(np.asarray(wav, dtype=np.float32), int(sr), target_sr)

    def _decode_wave() -> np.ndarray:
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

    def _decode_torchaudio() -> np.ndarray:
        import torchaudio

        if isinstance(source, BytesIO):
            source.seek(0)
        wav_t, sr = torchaudio.load(source)
        wav = wav_t.detach().cpu().float().numpy()
        if wav.ndim == 2:
            wav = wav.mean(axis=0)
        return _resample_mono(wav, int(sr), target_sr)

    def _decode_librosa() -> np.ndarray:
        import librosa

        if isinstance(source, BytesIO):
            source.seek(0)
        wav, _ = librosa.load(source, sr=target_sr, mono=True)
        return np.asarray(wav, dtype=np.float32)

    def _decode_av() -> np.ndarray:
        import av

        if isinstance(source, BytesIO):
            source.seek(0)
        with av.open(source) as container:
            resampler = av.audio.resampler.AudioResampler(
                format="flt", layout="mono", rate=target_sr
            )
            chunks = []
            for frame in container.decode(audio=0):
                for resampled in resampler.resample(frame):
                    chunks.append(resampled.to_ndarray().reshape(-1))
            for resampled in resampler.resample(None):
                chunks.append(resampled.to_ndarray().reshape(-1))
        if not chunks:
            return np.zeros((0,), dtype=np.float32)
        return np.concatenate(chunks).astype(np.float32, copy=False)

    def _decode_ffmpeg() -> np.ndarray:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise RuntimeError("executable not found")
        cmd = [ffmpeg_bin, "-v", "error", "-nostdin"]
        stdin_bytes = None
        if isinstance(source, BytesIO):
            source.seek(0)
            cmd.extend(["-i", "pipe:0"])
            stdin_bytes = source.getvalue()
        else:
            cmd.extend(["-i", str(source)])
        cmd.extend(
            [
                "-f",
                "f32le",
                "-acodec",
                "pcm_f32le",
                "-ac",
                "1",
                "-ar",
                str(int(target_sr)),
                "pipe:1",
            ]
        )
        proc = subprocess.run(
            cmd,
            input=stdin_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
            timeout=30,
        )
        return np.frombuffer(proc.stdout, dtype="<f4").copy()

    if _is_wav_source(source):
        decoders = (
            ("soundfile", _decode_soundfile),
            ("wave", _decode_wave),
            ("torchaudio", _decode_torchaudio),
            ("librosa", _decode_librosa),
            ("av", _decode_av),
            ("ffmpeg", _decode_ffmpeg),
        )
    else:
        decoders = (
            ("soundfile", _decode_soundfile),
            ("torchaudio", _decode_torchaudio),
            ("librosa", _decode_librosa),
            ("av", _decode_av),
            ("wave", _decode_wave),
            ("ffmpeg", _decode_ffmpeg),
        )

    for name, decoder in decoders:
        try:
            return decoder()
        except (FileNotFoundError, IsADirectoryError, PermissionError):
            raise
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    raise RuntimeError(
        f"Failed to decode audio source {source!r} at {target_sr} Hz: "
        + "; ".join(errors)
    )


def _resample_mono(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    wav = np.asarray(wav, dtype=np.float32)
    if orig_sr == target_sr or wav.size == 0:
        return wav
    try:
        from scipy.signal import resample_poly

        divisor = math.gcd(int(orig_sr), int(target_sr))
        up = int(target_sr) // divisor
        down = int(orig_sr) // divisor
        return resample_poly(wav, up, down).astype(np.float32, copy=False)
    except ImportError:
        pass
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


def normalize_gemma4_chat_messages(conversation: Any) -> Any:
    """Normalize OpenAI-style multimodal content entries for Gemma 4 Jinja templates.

    Official google/gemma-4-12B-it chat_template.jinja expects `type="image"` and
    `type="audio"` placeholders, while OpenAI / InfiniLM APIs may send `image_url`,
    `audio_url`, or `input_audio`. Returns a non-mutating normalized copy.
    """
    if not isinstance(conversation, list):
        return conversation

    normalized = []
    for msg in conversation:
        if not isinstance(msg, dict):
            normalized.append(msg)
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            normalized.append(msg)
            continue
        new_items = []
        for item in content:
            if not isinstance(item, dict):
                new_items.append(item)
                continue
            item_type = item.get("type")
            if item_type == "image_url":
                new_items.append({"type": "image"})
            elif item_type in ("audio_url", "input_audio"):
                new_items.append({"type": "audio"})
            else:
                new_items.append(item)
        new_msg = dict(msg)
        new_msg["content"] = new_items
        normalized.append(new_msg)
    return normalized


def _slice_sequence_value(value: Any, valid_mask: np.ndarray) -> Any:
    """Slice a 1D or [1, S] sequence tensor/array/list along the token axis."""
    if isinstance(value, np.ndarray):
        if value.ndim == 1:
            return np.ascontiguousarray(value[valid_mask])
        if value.ndim == 2 and value.shape[0] == 1:
            return np.ascontiguousarray(value[:, valid_mask])
        return value
    if hasattr(value, "ndim") and hasattr(value, "device") and hasattr(value, "to"):
        # torch.Tensor
        import torch

        t_mask = torch.as_tensor(valid_mask, dtype=torch.bool, device=value.device)
        if value.ndim == 1:
            return value[t_mask].contiguous()
        if value.ndim == 2 and value.shape[0] == 1:
            return value[:, t_mask].contiguous()
        return value
    if isinstance(value, list):
        if value and isinstance(value[0], list) and len(value) == 1:
            return [[tok for tok, keep in zip(value[0], valid_mask) if keep]]
        return [tok for tok, keep in zip(value, valid_mask) if keep]
    return value


def compact_single_request_padding(processed_inputs: dict) -> dict:
    """Strip left/right PAD tokens from single-request processor outputs via attention_mask.

    Must run before InferenceRequest construction so prompt_length, prefix-cache hashing,
    media placeholder spans, position_ids, and decode total lengths all see only valid tokens.
    Raises ValueError if attention_mask has zero valid tokens.
    """
    if not isinstance(processed_inputs, dict) or "input_ids" not in processed_inputs:
        return processed_inputs
    if (
        "attention_mask" not in processed_inputs
        or processed_inputs["attention_mask"] is None
    ):
        return processed_inputs

    input_ids_np = _to_numpy(processed_inputs["input_ids"])
    mask_np = _to_numpy(processed_inputs["attention_mask"])
    if input_ids_np.ndim == 2 and input_ids_np.shape[0] != 1:
        return processed_inputs
    if mask_np.ndim == 2:
        if mask_np.shape[0] != 1:
            return processed_inputs
        valid_mask = mask_np[0].astype(bool)
    elif mask_np.ndim == 1:
        valid_mask = mask_np.astype(bool)
    else:
        raise ValueError(
            f"gemma4_unified expected 1D or 2D attention_mask, got shape {mask_np.shape}"
        )

    seq_len = input_ids_np.shape[-1]
    if valid_mask.shape[0] != seq_len:
        raise ValueError(
            f"gemma4_unified attention_mask length ({valid_mask.shape[0]}) "
            f"does not match input_ids length ({seq_len})"
        )
    if not np.any(valid_mask):
        raise ValueError("gemma4_unified attention_mask contains zero valid tokens")
    if np.all(valid_mask):
        return processed_inputs

    compacted = dict(processed_inputs)
    for seq_key in ("input_ids", "attention_mask", "mm_token_type_ids"):
        if seq_key in compacted and compacted[seq_key] is not None:
            compacted[seq_key] = _slice_sequence_value(compacted[seq_key], valid_mask)
    return compacted


def slice_multimodal_spans_for_prefix(
    spans: dict,
    *,
    prefix_hit_len: int,
    compute_len: int,
) -> dict:
    """Align assembled multimodal spans to a prefill suffix slice [prefix_hit_len, prefix_hit_len + compute_len).

    - Spans strictly before prefix_hit_len are already resident in KV cache and skipped.
    - Spans strictly at or after prefix_hit_len have their local bounds shifted by -prefix_hit_len,
      while visual_token_ranges stay in global sequence coordinates for sliding attention masks.
    - Spans split across prefix_hit_len raise ValueError explicitly.
    """
    if prefix_hit_len < 0:
        raise ValueError(f"prefix_hit_len must be nonnegative, got {prefix_hit_len}")
    if prefix_hit_len == 0:
        return spans

    sliced: dict = {}
    if "pixel_values" in spans:
        kept_pixels = []
        kept_pos = []
        kept_bounds = []
        kept_req_ids = []
        global_visual_ranges: List[int] = []
        for pv, pos, bound, rid in zip(
            spans["pixel_values"],
            spans["image_position_ids"],
            spans["image_bound"],
            spans["image_req_ids"],
        ):
            start, end = int(bound[0]), int(bound[1])
            if end <= prefix_hit_len:
                continue
            if start < prefix_hit_len < end:
                raise ValueError(
                    f"gemma4_unified prefix_hit_len ({prefix_hit_len}) splits image span [{start}, {end})"
                )
            local_start = start - prefix_hit_len
            local_end = end - prefix_hit_len
            if local_end > compute_len:
                raise ValueError(
                    f"gemma4_unified shifted image span [{local_start}, {local_end}) "
                    f"exceeds compute_len ({compute_len})"
                )
            kept_pixels.append(pv)
            kept_pos.append(pos)
            kept_bounds.append(np.array([local_start, local_end], dtype=np.int64))
            kept_req_ids.append(rid)
            global_visual_ranges.extend([start, end])
        if kept_pixels:
            sliced["pixel_values"] = kept_pixels
            sliced["image_position_ids"] = kept_pos
            sliced["image_bound"] = kept_bounds
            sliced["image_req_ids"] = kept_req_ids
            sliced["visual_token_ranges"] = global_visual_ranges

    if "audio_features" in spans:
        kept_audios = []
        kept_bounds = []
        kept_req_ids = []
        for aud, bound, rid in zip(
            spans["audio_features"],
            spans["audio_bound"],
            spans["audio_req_ids"],
        ):
            start, end = int(bound[0]), int(bound[1])
            if end <= prefix_hit_len:
                continue
            if start < prefix_hit_len < end:
                raise ValueError(
                    f"gemma4_unified prefix_hit_len ({prefix_hit_len}) splits audio span [{start}, {end})"
                )
            local_start = start - prefix_hit_len
            local_end = end - prefix_hit_len
            if local_end > compute_len:
                raise ValueError(
                    f"gemma4_unified shifted audio span [{local_start}, {local_end}) "
                    f"exceeds compute_len ({compute_len})"
                )
            kept_audios.append(aud)
            kept_bounds.append(np.array([local_start, local_end], dtype=np.int64))
            kept_req_ids.append(rid)
        if kept_audios:
            sliced["audio_features"] = kept_audios
            sliced["audio_bound"] = kept_bounds
            sliced["audio_req_ids"] = kept_req_ids

    return sliced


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
        patch_size = int(vision_cfg.get("patch_size", 16))
        pooling_kernel_size = int(vision_cfg.get("pooling_kernel_size", 3))
        model_patch_size = (
            int(vision_cfg["model_patch_size"])
            if vision_cfg.get("model_patch_size") is not None
            else patch_size * pooling_kernel_size
        )
        self.raw_patch_dim = model_patch_size * model_patch_size * 3
        audio_embed_dim = int(audio_cfg.get("audio_embed_dim", 640))
        self.audio_frame_dim = (
            int(audio_cfg["output_proj_dims"])
            if audio_cfg.get("output_proj_dims") is not None
            else audio_embed_dim
        )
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

        call_kwargs = dict(kwargs)
        call_kwargs.pop("chat_messages", None)

        if not images and not audios:
            # Prompt was already rendered by apply_chat_template(tokenize=False)
            # (which emits <bos>), so avoid prepending a duplicate BOS token.
            call_kwargs.setdefault("add_special_tokens", False)
            out = self.tokenizer(prompt, return_tensors=return_tensors, **call_kwargs)
            return compact_single_request_padding(dict(out))

        if self.processor is None:
            raise RuntimeError(
                "gemma4_unified multimodal preprocessing requires transformers with "
                "Gemma4UnifiedProcessor (transformers >= 5.10.0)"
            )

        if images:
            call_kwargs["images"] = images
        if audios:
            call_kwargs["audio"] = [
                _load_audio_waveform(a, target_sr=16000) for a in audios
            ]
        out = self.processor(
            text=prompt,
            return_tensors=return_tensors or "pt",
            **call_kwargs,
        )
        return compact_single_request_padding(dict(out))

    @override
    def apply_chat_template(
        self,
        conversation,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        **kwargs,
    ):
        target = self.processor if self.processor is not None else self.tokenizer
        normalized_conversation = normalize_gemma4_chat_messages(conversation)
        return target.apply_chat_template(
            conversation=normalized_conversation,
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
            return infinicore.from_numpy(
                np.ascontiguousarray(arr_f32, dtype=np.float16)
            )
        return infinicore.from_numpy(arr_f32)

    def prepare_infer_inputs(
        self,
        processed_inputs: dict,
        *,
        req_id: int = 0,
        dtype: Optional[str] = None,
        prefix_hit_len: int = 0,
    ) -> dict:
        """Convert HF Gemma4UnifiedProcessor output dict into InferEngine kwargs."""
        from .. import _core as infinicore

        target_dtype = dtype or self.model_dtype_name
        compacted = compact_single_request_padding(processed_inputs)

        input_ids_np = _to_numpy(compacted["input_ids"]).astype(np.int64, copy=False)
        if input_ids_np.ndim == 1:
            input_ids_np = input_ids_np[np.newaxis, :]
        if input_ids_np.shape[0] != 1:
            raise ValueError(
                "prepare_infer_inputs currently expects batch_size == 1 per call"
            )

        token_list = input_ids_np[0].tolist()
        total_len = len(token_list)
        if prefix_hit_len < 0 or prefix_hit_len >= total_len:
            raise ValueError(
                f"gemma4_unified invalid prefix_hit_len ({prefix_hit_len}) "
                f"for sequence length ({total_len})"
            )
        compute_len = total_len - prefix_hit_len
        sliced_ids_np = np.ascontiguousarray(input_ids_np[:, prefix_hit_len:])
        pos_np = np.arange(prefix_hit_len, total_len, dtype=np.int64)[np.newaxis, :]

        spans = assemble_multimodal_spans(
            token_list,
            image_token_id=self.image_token_id,
            audio_token_id=self.audio_token_id,
            pixel_values=compacted.get("pixel_values"),
            pixel_position_ids=compacted.get(
                "pixel_position_ids", compacted.get("image_position_ids")
            ),
            input_features=compacted.get(
                "input_features", compacted.get("audio_features")
            ),
            input_features_mask=compacted.get("input_features_mask"),
            raw_patch_dim=self.raw_patch_dim,
            audio_frame_dim=self.audio_frame_dim,
            req_id=req_id,
        )
        spans = slice_multimodal_spans_for_prefix(
            spans, prefix_hit_len=prefix_hit_len, compute_len=compute_len
        )

        engine_kwargs: dict = {
            "input_ids": infinicore.from_numpy(sliced_ids_np),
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

        if len(scheduler_output.scheduled_requests) != 1:
            raise ValueError(
                "Gemma4UnifiedProcessor requires exactly one scheduled request (batch_size == 1)"
            )
        if getattr(scheduler_output, "cache_capacity", 1) != 1:
            raise ValueError("Gemma4UnifiedProcessor requires cache_capacity == 1")

        req = scheduler_output.scheduled_requests[0]
        mm_kwargs: dict = {}

        if scheduler_output.is_prefill:
            prefix_hit_len = int(getattr(scheduler_output, "prefix_hit_len", 0))
            past_kv_len = prefix_hit_len
            if req.processed_inputs is not None:
                prepared = self.prepare_infer_inputs(
                    req.processed_inputs,
                    req_id=0,
                    prefix_hit_len=prefix_hit_len,
                )
                input_ids = prepared["input_ids"]
                position_ids = prepared["position_ids"]
                compute_len = int(input_ids.shape[1])
                total_kv_len = past_kv_len + compute_len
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
                req_tokens = req.get_input_tokens()
                tokens_to_compute = req_tokens[prefix_hit_len:]
                total_kv_len = len(req_tokens)
                compute_len = len(tokens_to_compute)
                input_ids = infinicore.from_list(
                    [tokens_to_compute], dtype=infinicore.int64
                )
                position_ids = infinicore.from_list(
                    [list(range(prefix_hit_len, total_kv_len))],
                    dtype=infinicore.int64,
                )
        else:
            total_kv_len = req.get_total_length()
            current_position = total_kv_len - 1
            past_kv_len = current_position
            compute_len = 1
            last_token = (
                req.generated_token_ids[-1]
                if req.generated_token_ids
                else req.prompt_token_ids[-1]
            )
            input_ids = infinicore.from_list([[last_token]], dtype=infinicore.int64)
            position_ids = infinicore.from_list(
                [[current_position]], dtype=infinicore.int64
            )

        row = int(getattr(scheduler_output, "physical_row", 0))
        cache_row_length = int(
            getattr(scheduler_output, "cache_row_length", total_kv_len)
        )
        if (
            row != 0
            or cache_row_length <= 0
            or past_kv_len < 0
            or compute_len <= 0
            or total_kv_len != past_kv_len + compute_len
            or total_kv_len > cache_row_length
        ):
            raise ValueError("static scheduler supplied an invalid cache row")

        return {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "past_kv_lengths": infinicore.from_list(
                [past_kv_len], dtype=infinicore.int32
            ),
            "total_kv_lengths": infinicore.from_list(
                [total_kv_len], dtype=infinicore.int32
            ),
            "input_offsets": infinicore.from_list(
                [0, compute_len], dtype=infinicore.int32
            ),
            "cu_seqlens": infinicore.from_list(
                [0, total_kv_len], dtype=infinicore.int32
            ),
            "block_tables": None,
            "slot_mapping": None,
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
