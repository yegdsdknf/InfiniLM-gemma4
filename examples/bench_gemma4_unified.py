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
import json
import os
import statistics
import subprocess
import sys
import time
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


def _query_vram_kb(device: str) -> Optional[int]:
    if device == "metax":
        try:
            out = subprocess.check_output(
                ["mx-smi", "--show-memory"], text=True, stderr=subprocess.DEVNULL
            )
            for line in out.splitlines():
                if "vis_vram used" in line.lower():
                    parts = line.split(":", 1)[-1].strip().split()
                    if parts and parts[0].isdigit():
                        return int(parts[0])
        except Exception:
            return None
    elif device == "nvidia":
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            first = out.splitlines()[0].strip()
            if first.isdigit():
                return int(first) * 1024
        except Exception:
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
    device: str,
    preprocess_ms: float,
) -> Dict[str, Any]:
    from infinilm.cache import StaticKVCacheConfig
    from infinilm.infer_engine import GenerationConfig

    seq_len = int(input_ids.shape[1])
    raw_runs: List[Dict[str, Any]] = []

    for idx in range(warmup + runs):
        # Measure prefill / TTFT (1 generated token).
        engine.reset_cache(
            StaticKVCacheConfig(max_batch_size=1, max_cache_len=max_cache_len)
        )
        t0 = time.perf_counter()
        engine.generate(
            input_ids,
            GenerationConfig(
                max_new_tokens=1,
                temperature=1.0,
                top_k=1,
                top_p=1.0,
                stop_on_eos=False,
            ),
            **mm_kwargs,
        )
        infinicore.sync_device()
        t_prefill = time.perf_counter() - t0

        # Measure full generation (prefill + max_new_tokens).
        engine.reset_cache(
            StaticKVCacheConfig(max_batch_size=1, max_cache_len=max_cache_len)
        )
        t1 = time.perf_counter()
        out = engine.generate(
            input_ids,
            GenerationConfig(
                max_new_tokens=max_new_tokens,
                temperature=1.0,
                top_k=1,
                top_p=1.0,
                stop_on_eos=False,
            ),
            **mm_kwargs,
        )
        infinicore.sync_device()
        t_total = time.perf_counter() - t1

        gen_count = len(out)
        t_decode = max(t_total - t_prefill, 1e-6)
        dec_tps = max(gen_count - 1, 1) / t_decode
        e2e_tps = gen_count / max(t_total, 1e-6)
        vram_kb = _query_vram_kb(device)

        if idx >= warmup:
            raw_runs.append(
                {
                    "run": idx - warmup + 1,
                    "input_tokens": seq_len,
                    "generated_tokens": gen_count,
                    "ttft_ms": round(t_prefill * 1000.0, 2),
                    "prefill_ms": round(t_prefill * 1000.0, 2),
                    "decode_ms": round(t_decode * 1000.0, 2),
                    "total_ms": round(t_total * 1000.0, 2),
                    "decode_tok_s": round(dec_tps, 2),
                    "e2e_tok_s": round(e2e_tps, 2),
                    "vram_kb": vram_kb,
                }
            )

    summary = {
        "scenario": name,
        "input_tokens": seq_len,
        "generated_tokens": max_new_tokens,
        "includes_media_preprocessing": False,
        "media_preprocess_ms": round(preprocess_ms, 2),
        "median_ttft_ms": round(statistics.median(r["ttft_ms"] for r in raw_runs), 2),
        "median_prefill_ms": round(
            statistics.median(r["prefill_ms"] for r in raw_runs), 2
        ),
        "median_decode_tok_s": round(
            statistics.median(r["decode_tok_s"] for r in raw_runs), 2
        ),
        "median_e2e_tok_s": round(
            statistics.median(r["e2e_tok_s"] for r in raw_runs), 2
        ),
        "peak_vram_kb": max(
            (r["vram_kb"] for r in raw_runs if r["vram_kb"] is not None),
            default=None,
        ),
        "raw_runs": raw_runs,
    }
    vram_gb = (
        f"{summary['peak_vram_kb'] / (1024 * 1024):.2f} GB"
        if summary["peak_vram_kb"] is not None
        else "N/A"
    )
    print(
        f"[{name}] in={seq_len} out={max_new_tokens} | "
        f"TTFT={summary['median_ttft_ms']:.1f} ms | "
        f"Decode={summary['median_decode_tok_s']:.2f} tok/s | "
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
        default="/data/models/gemma-4-12B-it",
        help="Path to local google/gemma-4-12B-it checkpoint directory",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="metax",
        help="InfiniCore device type (e.g. metax, nvidia)",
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
        default=64,
        help="Image/audio scenario generated tokens",
    )
    parser.add_argument("--warmup", type=int, default=1, help="Warmup iterations")
    parser.add_argument("--runs", type=int, default=3, help="Measured iterations")
    parser.add_argument(
        "--image", type=str, default=None, help="Optional image file path"
    )
    parser.add_argument(
        "--audio", type=str, default=None, help="Optional audio WAV file path"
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
    args = parser.parse_args()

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

    t_load0 = time.perf_counter()
    engine = InferEngine(
        args.model,
        device=infinicore.device(args.device, 0),
        distributed_config=DistConfig(1),
        cache_config=StaticKVCacheConfig(
            max_batch_size=1, max_cache_len=args.max_cache_len
        ),
        attention_backend="default",
    )
    load_model_state_dict_by_file(engine, args.model, dtype=engine.dtype)
    load_sec = time.perf_counter() - t_load0
    load_vram_kb = _query_vram_kb(args.device)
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
    prompt_ids = [2] + (base_ids * (args.text_prompt_len // len(base_ids) + 1))[
        : args.text_prompt_len - 1
    ]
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
            device=args.device,
            preprocess_ms=text_pre_ms,
        )
    )

    # 2) Image + Text
    t_pre1 = time.perf_counter()
    img = (
        Image.open(args.image).convert("RGB")
        if args.image is not None
        else _make_default_image()
    )
    img_txt = hf_proc.apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {
                        "type": "text",
                        "text": "Describe the colors and shapes in this image concisely.",
                    },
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
            device=args.device,
            preprocess_ms=img_pre_ms,
        )
    )

    # 3) Audio + Text
    t_pre2 = time.perf_counter()
    aud = (
        _load_audio_waveform(args.audio, target_sr=16000)
        if args.audio is not None
        else _make_default_audio()
    )
    aud_txt = hf_proc.apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {"type": "audio"},
                    {
                        "type": "text",
                        "text": "Describe what you hear in this audio clip briefly.",
                    },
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
            device=args.device,
            preprocess_ms=aud_pre_ms,
        )
    )

    report = {
        "git_sha": _git_sha(repo_root),
        "model_path": args.model,
        "model_dtype": str(engine.dtype),
        "device": args.device,
        "ops_config": args.ops_config,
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
