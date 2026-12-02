"""Host tests for the single-pass Gemma4 benchmark."""

import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.bench_gemma4_unified import _query_vram_kb, _run_generation  # noqa: E402


def test_single_pass_step_timing_and_background_peak():
    events = []
    decode_started = threading.Event()
    peak_sampled = threading.Event()
    sample_count = 0
    clock_ticks = iter((4.0, 4.125, 4.625))
    cache_config = object()
    media = object()

    def clock():
        value = next(clock_ticks)
        events.append(("clock", value))
        return value

    def read_vram():
        nonlocal sample_count
        sample_count += 1
        if sample_count == 1:
            return 125
        if sample_count == 2 and decode_started.wait(timeout=2):
            peak_sampled.set()
            return 800
        return 200

    class Token:
        def __init__(self, token_id):
            self.token_id = token_id

        def view(self, shape):
            assert shape == [1, 1]
            return np.array([[self.token_id]], dtype=np.int64)

    class Engine:
        def reset_cache(self, config):
            assert config is cache_config
            events.append(("reset",))

        def forward(self, ids, **kwargs):
            past = kwargs["past_kv_lengths"].item()
            total = kwargs["total_kv_lengths"].item()
            events.append(("forward", ids.tolist(), past, total))
            assert kwargs["position_ids"].tolist() == [list(range(past, total))]
            assert kwargs["input_offsets"].tolist() == [0, total - past]
            assert kwargs["cu_seqlens"].tolist() == [0, total]
            assert kwargs["top_k"] == 1
            if past == 0:
                assert kwargs["audio_features"] is media
            else:
                assert "audio_features" not in kwargs
                decode_started.set()
                assert peak_sampled.wait(timeout=2)
            return Token(total + 10)

    core = SimpleNamespace(
        from_list=np.asarray,
        int64=np.int64,
        int32=np.int32,
        sync_device=lambda: events.append(("sync",)),
    )
    result = _run_generation(
        Engine(),
        core,
        input_ids=np.array([[2, 6, 9]], dtype=np.int64),
        mm_kwargs={"audio_features": media},
        max_new_tokens=3,
        cache_config=cache_config,
        read_vram=read_vram,
        vram_sample_interval_ms=1,
        clock=clock,
    )
    assert result["ttft_ms"] == 125
    assert result["decode_ms"] == 500
    assert result["total_ms"] == 625
    assert result["decode_tok_s"] == 4
    assert result["e2e_tok_s"] == 4.8
    assert result["generated_tokens"] == 3
    assert result["sampled_peak_vram_kb"] == 800
    assert events == [
        ("reset",),
        ("clock", 4.0),
        ("forward", [[2, 6, 9]], 0, 3),
        ("sync",),
        ("clock", 4.125),
        ("forward", [[13]], 3, 4),
        ("forward", [[14]], 4, 5),
        ("sync",),
        ("clock", 4.625),
    ]


def test_vram_query_selects_requested_device():
    with patch("subprocess.check_output", return_value="VIS_VRAM Used: 4200 kB") as run:
        assert _query_vram_kb("metax", 2) == 4200
        assert run.call_args.args[0] == ["mx-smi", "--show-memory", "-i", "2"]
    with patch("subprocess.check_output", return_value="100\n") as run:
        assert _query_vram_kb("nvidia", 3) == 102400
        assert run.call_args.args[0][:3] == ["nvidia-smi", "-i", "3"]
