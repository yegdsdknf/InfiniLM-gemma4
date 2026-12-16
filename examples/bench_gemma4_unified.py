#!/usr/bin/env python3
"""Reproducible 3-scenario benchmark for gemma4_unified (google/gemma-4-12B-it).

Covers:
  1. text_2048_128 : 2048 input tokens, 128 generated tokens
  2. image_text    : dynamic-resolution RGB image + text prompt
  3. audio_text    : 16kHz raw waveform + text prompt

Each scenario executes `--warmup` warmup iterations followed by `--runs` timed runs
(default: 1 warmup + 3 measured runs) with INFINI_OPS_TRACE_CALLS=0, reporting median
TTFT / prefill time / decode tokens/s / end-to-end tokens/s, raw per-run timings, peak
VRAM, git SHA, model config metadata, and whether media preprocessing is included.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def _git_sha(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _query_vram_kb(device: str, device_index: int) -> Optional[int]:
    try:
        if device in ("metax", "mars"):
            smi_bin = "ht-smi" if device == "mars" else "mx-smi"
            out = subprocess.check_output(
                [smi_bin, "--show-memory", "-i", str(device_index)],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2,
            )
            for line in out.splitlines():
                if "vis_vram used" in line.lower():
                    fields = line.split(":", 1)[-1].strip().split()
                    if fields and fields[0].isdigit():
                        unit = fields[1].lower() if len(fields) > 1 else "kb"
                        scale = {"kb": 1, "kib": 1, "mb": 1024, "mib": 1024}.get(unit)
                        return int(fields[0]) * scale if scale is not None else None
        elif device in ("nvidia", "cuda"):
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    str(device_index),
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2,
            ).strip()
            if out.isdigit():
                return int(out) * 1024
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def _make_default_image():
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (384, 256), (20, 60, 220))
    draw = ImageDraw.Draw(im)
    draw.rectangle([110, 50, 274, 206], fill=(235, 30, 30))
    return im


def _make_default_audio(duration_sec: float = 1.0, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(sr * duration_sec), dtype=np.float32) / sr
    return (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


def _resolve_eval_manifest(manifest_path: str) -> Dict[str, Optional[str]]:
    """Resolve the first image and audio asset from an official media_manifest.json."""
    resolved_manifest = Path(manifest_path).resolve()
    manifest = json.loads(resolved_manifest.read_text(encoding="utf-8"))
    package_root = resolved_manifest.parent.parent

    def _pick_first(section: str) -> tuple[Optional[str], Optional[str]]:
        items = manifest.get(section) or []
        if not items:
            return None, None
        first = items[0]
        raw_path = first.get("path")
        resolved_path = (
            str((package_root / raw_path).resolve()) if raw_path is not None else None
        )
        return resolved_path, first.get("prompt")

    image_path, image_prompt = _pick_first("images")
    audio_path, audio_prompt = _pick_first("audios")
    return {
        "image_path": image_path,
        "image_prompt": image_prompt,
        "audio_path": audio_path,
        "audio_prompt": audio_prompt,
    }


def _run_generation(
    engine,
    infinicore,
    *,
    input_ids,
    mm_kwargs: dict,
    max_new_tokens: int,
    cache_config,
    read_vram,
    vram_sample_interval_ms: int,
    clock=time.perf_counter,
) -> Dict[str, Any]:
    def forward(ids, past_len, **media):
        seq_len = int(ids.shape[1])
        total_len = past_len + seq_len
        return engine.forward(
            ids,
            position_ids=infinicore.from_list(
                [list(range(past_len, total_len))], dtype=infinicore.int64
            ),
            past_kv_lengths=infinicore.from_list([past_len], dtype=infinicore.int32),
            total_kv_lengths=infinicore.from_list([total_len], dtype=infinicore.int32),
            input_offsets=infinicore.from_list([0, seq_len], dtype=infinicore.int32),
            cu_seqlens=infinicore.from_list([0, total_len], dtype=infinicore.int32),
            temperature=1.0,
            top_k=1,
            top_p=1.0,
            **media,
        )

    stop_polling = threading.Event()
    sampled_peak_vram_kb = None

    def poll_vram():
        nonlocal sampled_peak_vram_kb
        interval = vram_sample_interval_ms / 1000
        while True:
            sample_start = time.monotonic()
            sample = read_vram()
            if sample is not None:
                sampled_peak_vram_kb = (
                    sample
                    if sampled_peak_vram_kb is None
                    else max(sample, sampled_peak_vram_kb)
                )
            if stop_polling.wait(max(0, interval - (time.monotonic() - sample_start))):
                return

    engine.reset_cache(cache_config)
    poller = threading.Thread(target=poll_vram, name="gemma4-vram-poll")
    poller.start()
    try:
        t_start = clock()
        next_token = forward(input_ids, 0, **mm_kwargs)
        infinicore.sync_device()
        t_first = clock()

        past_len = int(input_ids.shape[1])
        for _ in range(max_new_tokens - 1):
            next_token = forward(next_token.view([1, 1]), past_len)
            past_len += 1
        if max_new_tokens > 1:
            infinicore.sync_device()
            t_last = clock()
        else:
            t_last = t_first
    finally:
        stop_polling.set()
        poller.join()

    ttft = t_first - t_start
    decode = t_last - t_first
    total = t_last - t_start
    return {
        "input_tokens": int(input_ids.shape[1]),
        "generated_tokens": max_new_tokens,
        "ttft_ms": ttft * 1000,
        "prefill_ms": ttft * 1000,
        "decode_ms": decode * 1000,
        "total_ms": total * 1000,
        "decode_tok_s": (max_new_tokens - 1) / decode if max_new_tokens > 1 else None,
        "e2e_tok_s": max_new_tokens / total,
        "sampled_peak_vram_kb": sampled_peak_vram_kb,
    }


def _bench_scenario(
    engine,
    infinicore,
    *,
    name: str,
    input_ids,
    mm_kwargs: dict,
    max_new_tokens: int,
    max_cache_len: int,
    warmup: int,
    runs: int,
    read_vram,
    vram_sample_interval_ms: int,
    preprocess_ms: float,
    media_profile: Optional[dict] = None,
) -> Dict[str, Any]:
    from infinilm.cache import StaticKVCacheConfig

    seq_len = int(input_ids.shape[1])
    cache_config = StaticKVCacheConfig(max_batch_size=1, max_cache_len=max_cache_len)
    token_ids_sha256 = hashlib.sha256(
        np.asarray(input_ids.to_numpy(), dtype="<i8").tobytes()
    ).hexdigest()
    input_profile = {
        "scenario": name,
        "input_tokens": seq_len,
        "input_token_ids_sha256": token_ids_sha256,
        "media": media_profile,
        "max_new_tokens": max_new_tokens,
        "max_cache_len": max_cache_len,
        "temperature": 1.0,
        "top_k": 1,
        "top_p": 1.0,
    }
    input_profile_sha256 = hashlib.sha256(
        json.dumps(input_profile, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    raw_runs: List[Dict[str, Any]] = []

    for idx in range(warmup + runs):
        metrics = _run_generation(
            engine,
            infinicore,
            input_ids=input_ids,
            mm_kwargs=mm_kwargs,
            max_new_tokens=max_new_tokens,
            cache_config=cache_config,
            read_vram=read_vram,
            vram_sample_interval_ms=vram_sample_interval_ms,
        )
        if idx >= warmup:
            raw_runs.append({"run": idx - warmup + 1, **metrics})

    summary = {
        "scenario": name,
        "input_tokens": seq_len,
        "generated_tokens": max_new_tokens,
        "input_profile": input_profile,
        "input_profile_sha256": input_profile_sha256,
        "includes_media_preprocessing": False,
        "media_preprocess_ms": round(preprocess_ms, 2),
        "median_ttft_ms": round(statistics.median(r["ttft_ms"] for r in raw_runs), 2),
        "median_prefill_ms": round(
            statistics.median(r["prefill_ms"] for r in raw_runs), 2
        ),
        "median_decode_ms": round(
            statistics.median(r["decode_ms"] for r in raw_runs), 2
        ),
        "median_decode_tok_s": (
            round(statistics.median(r["decode_tok_s"] for r in raw_runs), 2)
            if max_new_tokens > 1
            else None
        ),
        "median_e2e_tok_s": round(
            statistics.median(r["e2e_tok_s"] for r in raw_runs), 2
        ),
        "sampled_peak_vram_kb": max(
            (
                r["sampled_peak_vram_kb"]
                for r in raw_runs
                if r["sampled_peak_vram_kb"] is not None
            ),
            default=None,
        ),
        "raw_runs": raw_runs,
    }
    vram_gb = (
        f"{summary['sampled_peak_vram_kb'] / (1024 * 1024):.2f} GB"
        if summary["sampled_peak_vram_kb"] is not None
        else "N/A"
    )
    decode_tps = summary["median_decode_tok_s"]
    decode_label = f"{decode_tps:.2f} tok/s" if decode_tps is not None else "N/A"
    print(
        f"[{name}] in={seq_len} out={max_new_tokens} | "
        f"TTFT={summary['median_ttft_ms']:.1f} ms | "
        f"Decode={decode_label} | "
        f"E2E={summary['median_e2e_tok_s']:.2f} tok/s | "
        f"Preproc={summary['media_preprocess_ms']:.1f} ms (excluded) | "
        f"PeakVRAM={vram_gb}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproducible 3-scenario benchmark for gemma4_unified."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("GEMMA4_UNIFIED_MODEL_PATH"),
        help="Path to local google/gemma-4-12B-it checkpoint directory",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="metax",
        help="InfiniCore device type (e.g. metax, nvidia)",
    )
    parser.add_argument("--device-index", type=int, default=0, help="Device index")
    parser.add_argument(
        "--vram-sample-interval-ms", type=int, default=50, help="VRAM polling interval"
    )
    parser.add_argument(
        "--max-cache-len", type=int, default=4096, help="Static KV cache max length"
    )
    parser.add_argument(
        "--text-prompt-len", type=int, default=2048, help="Exact text prompt length"
    )
    parser.add_argument(
        "--text-max-new", type=int, default=128, help="Text generated tokens"
    )
    parser.add_argument(
        "--mm-max-new",
        type=int,
        default=128,
        help="Image/audio scenario generated tokens",
    )
    parser.add_argument("--warmup", type=int, default=1, help="Warmup iterations")
    parser.add_argument("--runs", type=int, default=3, help="Measured iterations")
    parser.add_argument(
        "--eval-manifest",
        type=str,
        default=None,
        help="Optional path to official gemma4_eval_package assets/media_manifest.json",
    )
    parser.add_argument(
        "--image", type=str, default=None, help="Optional image file path"
    )
    parser.add_argument(
        "--audio",
        type=str,
        default=None,
        help="Optional audio file path (WAV/MP3/etc.)",
    )
    parser.add_argument(
        "--ops-config",
        type=str,
        default="docs/infiniops_ops_c500_basic.json",
        help="InfiniOps build ops profile recorded in metadata",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to write full JSON benchmark record",
    )
    parser.add_argument(
        "--enable-graph",
        action="store_true",
        help="Enable static decode device graph capture (StaticBatchingCompiler)",
    )
    args = parser.parse_args()
    if not args.model:
        parser.error("--model (or GEMMA4_UNIFIED_MODEL_PATH) is required")
    if args.device_index < 0 or args.warmup < 0:
        parser.error("device-index and warmup must be nonnegative")
    if (
        min(
            args.text_prompt_len,
            args.text_max_new,
            args.mm_max_new,
            args.runs,
            args.max_cache_len,
            args.vram_sample_interval_ms,
        )
        < 1
    ):
        parser.error(
            "prompt length, generation lengths, runs, cache length, and polling interval must be positive"
        )

    if os.environ.get("INFINI_OPS_TRACE_CALLS", "0") != "0":
        print(
            "WARNING: INFINI_OPS_TRACE_CALLS is non-zero; benchmark numbers will "
            "include trace logging overhead!",
            file=sys.stderr,
            flush=True,
        )

    import infinilm._core as infinicore
    from infinilm.cache import StaticKVCacheConfig
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import InferEngine
    from infinilm.modeling_utils import load_model_state_dict_by_file
    from infinilm.processors.gemma4_unified_processor import (
        Gemma4UnifiedProcessor,
        _load_audio_waveform,
    )
    from PIL import Image
    from transformers import AutoProcessor

    repo_root = Path(__file__).resolve().parent.parent
    hf_proc = AutoProcessor.from_pretrained(args.model)
    proc = Gemma4UnifiedProcessor(args.model)

    device = infinicore.device(args.device, args.device_index)
    infinicore.set_device(device)
    read_vram = partial(_query_vram_kb, args.device.lower(), args.device_index)
    t_load0 = time.perf_counter()
    engine = InferEngine(
        args.model,
        device=device,
        distributed_config=DistConfig(tp_device_ids=[args.device_index]),
        cache_config=StaticKVCacheConfig(
            max_batch_size=1, max_cache_len=args.max_cache_len
        ),
        attention_backend="default",
        enable_graph_compiling=args.enable_graph,
    )
    load_model_state_dict_by_file(engine, args.model, dtype=engine.dtype)
    load_sec = time.perf_counter() - t_load0
    load_vram_kb = read_vram()
    print(
        f"Loaded {args.model} on {args.device} in {load_sec:.2f}s "
        f"(dtype={engine.dtype}, git={_git_sha(repo_root)[:8]})",
        flush=True,
    )

    results = []

    # 1) Text-only exact 2048 / 128
    t_pre0 = time.perf_counter()
    base_ids = hf_proc.tokenizer.encode(
        "The quick brown fox jumps over the lazy dog near the quiet river. ",
        add_special_tokens=False,
    )
    bos_id = hf_proc.tokenizer.bos_token_id
    prompt_ids = ([int(bos_id)] if bos_id is not None else []) + base_ids * (
        args.text_prompt_len // len(base_ids) + 1
    )
    prompt_ids = prompt_ids[: args.text_prompt_len]
    text_in = infinicore.from_list([prompt_ids], dtype=infinicore.int64)
    text_pre_ms = (time.perf_counter() - t_pre0) * 1000.0
    results.append(
        _bench_scenario(
            engine,
            infinicore,
            name=f"text_{args.text_prompt_len}_{args.text_max_new}",
            input_ids=text_in,
            mm_kwargs={},
            max_new_tokens=args.text_max_new,
            max_cache_len=args.max_cache_len,
            warmup=args.warmup,
            runs=args.runs,
            read_vram=read_vram,
            vram_sample_interval_ms=args.vram_sample_interval_ms,
            preprocess_ms=text_pre_ms,
        )
    )

    manifest_media = (
        _resolve_eval_manifest(args.eval_manifest) if args.eval_manifest else {}
    )
    image_path = (
        args.image if args.image is not None else manifest_media.get("image_path")
    )
    image_prompt = (
        manifest_media.get("image_prompt")
        if args.image is None and manifest_media.get("image_prompt")
        else "Describe the colors and shapes in this image concisely."
    )
    audio_path = (
        args.audio if args.audio is not None else manifest_media.get("audio_path")
    )
    audio_prompt = (
        manifest_media.get("audio_prompt")
        if args.audio is None and manifest_media.get("audio_prompt")
        else "Describe what you hear in this audio clip briefly."
    )

    # 2) Image + Text
    t_pre1 = time.perf_counter()
    img = (
        Image.open(image_path).convert("RGB")
        if image_path is not None
        else _make_default_image()
    )
    img_txt = hf_proc.apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": image_prompt},
                    {"type": "image"},
                ],
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    img_enc = hf_proc(text=img_txt, images=[img], return_tensors="pt")
    kw_img = proc.prepare_infer_inputs(img_enc, req_id=0)
    ids_img = kw_img.pop("input_ids")
    kw_img.pop("position_ids", None)
    img_pre_ms = (time.perf_counter() - t_pre1) * 1000.0
    results.append(
        _bench_scenario(
            engine,
            infinicore,
            name=f"image_text_{args.mm_max_new}",
            input_ids=ids_img,
            mm_kwargs=kw_img,
            max_new_tokens=args.mm_max_new,
            max_cache_len=args.max_cache_len,
            warmup=args.warmup,
            runs=args.runs,
            read_vram=read_vram,
            vram_sample_interval_ms=args.vram_sample_interval_ms,
            preprocess_ms=img_pre_ms,
            media_profile={
                "mode": img.mode,
                "size": img.size,
                "sha256": hashlib.sha256(img.tobytes()).hexdigest(),
            },
        )
    )

    # 3) Audio + Text
    t_pre2 = time.perf_counter()
    aud = (
        _load_audio_waveform(audio_path, target_sr=16000)
        if audio_path is not None
        else _make_default_audio()
    )
    aud_txt = hf_proc.apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": audio_prompt},
                    {"type": "audio"},
                ],
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    aud_enc = hf_proc(text=aud_txt, audio=[aud], return_tensors="pt")
    kw_aud = proc.prepare_infer_inputs(aud_enc, req_id=0)
    ids_aud = kw_aud.pop("input_ids")
    kw_aud.pop("position_ids", None)
    aud_pre_ms = (time.perf_counter() - t_pre2) * 1000.0
    results.append(
        _bench_scenario(
            engine,
            infinicore,
            name=f"audio_text_{args.mm_max_new}",
            input_ids=ids_aud,
            mm_kwargs=kw_aud,
            max_new_tokens=args.mm_max_new,
            max_cache_len=args.max_cache_len,
            warmup=args.warmup,
            runs=args.runs,
            read_vram=read_vram,
            vram_sample_interval_ms=args.vram_sample_interval_ms,
            preprocess_ms=aud_pre_ms,
            media_profile={
                "sample_rate": 16000,
                "samples": len(aud),
                "sha256": hashlib.sha256(
                    np.asarray(aud, dtype="<f4").tobytes()
                ).hexdigest(),
            },
        )
    )

    report = {
        "git_sha": _git_sha(repo_root),
        "model_path": args.model,
        "model_dtype": str(engine.dtype),
        "device": args.device,
        "device_index": args.device_index,
        "vram_sample_interval_ms": args.vram_sample_interval_ms,
        "vram_measurement_method": "smi_polling",
        "sampled_peak_vram_kb": max(
            (
                scenario["sampled_peak_vram_kb"]
                for scenario in results
                if scenario["sampled_peak_vram_kb"] is not None
            ),
            default=None,
        ),
        "ops_config": args.ops_config,
        "eval_manifest": args.eval_manifest,
        "infini_ops_trace_calls": os.environ.get("INFINI_OPS_TRACE_CALLS", "0"),
        "bf16_softcap_mode": os.environ.get(
            "GEMMA4_UNIFIED_BF16_SOFTCAP_MODE", "standard"
        ),
        "load_time_s": round(load_sec, 3),
        "load_vram_kb": load_vram_kb,
        "warmup": args.warmup,
        "runs": args.runs,
        "scenarios": results,
    }
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved JSON benchmark report to {out_path}", flush=True)

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
