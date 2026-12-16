"""Shared fixtures and synthetic safetensors utilities for gemma4_unified tests."""

from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import sys
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
PYTHON_ROOT = REPO_ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))


def load_checkpoint_generation_ids(model_path):
    """Read EOS and suppression IDs, preferring generation settings per field."""
    model_path = Path(model_path)
    config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    generation_path = model_path / "generation_config.json"
    if generation_path.is_file():
        config.update(json.loads(generation_path.read_text(encoding="utf-8")))
    eos = config.get("eos_token_id")
    if isinstance(eos, int):
        eos = [eos]
    return [int(i) for i in eos or []], [
        int(i) for i in config.get("suppress_tokens") or []
    ]


def has_native_infinilm() -> bool:
    try:
        import _infinilm  # noqa: F401

        return True
    except Exception:
        return False


class _HostDType(str):
    pass


class _HostTensor:
    def __init__(self, data, dtype=None):
        # NumPy stores the raw 16-bit representation of BF16 in this stub.
        self._array = np.asarray(data, dtype="uint16" if dtype == "bfloat16" else dtype)
        self.shape = self._array.shape
        self.dtype = dtype if dtype is not None else _HostDType(self._array.dtype.name)
        self._underlying = self

    def to_numpy(self):
        return self._array

    def view(self, shape):
        return _HostTensor(self._array.reshape(shape), self.dtype)


def _host_infinilm_modules():
    package = types.ModuleType("infinilm")
    package.__path__ = [str(PYTHON_ROOT / "infinilm")]
    core = types.ModuleType("infinilm._core")
    core.__path__ = [str(PYTHON_ROOT / "infinilm" / "_core")]
    core.Tensor = _HostTensor
    core.dtype = _HostDType
    for name in (
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "int8",
        "int16",
        "int32",
        "int64",
        "float16",
        "bfloat16",
        "float32",
        "float64",
    ):
        setattr(core, name, _HostDType(name))
    for alias, name in {
        "half": "float16",
        "float": "float32",
        "double": "float64",
        "short": "int16",
        "int": "int32",
        "long": "int64",
    }.items():
        setattr(core, alias, getattr(core, name))
    core.from_list = _HostTensor
    core.from_numpy = _HostTensor
    package._core = core

    # Python wrappers can inherit their native bases during import.
    # No native engine is constructed in host tests.
    lib = types.ModuleType("infinilm.lib")
    native = types.ModuleType("infinilm.lib._infinilm")
    for name in (
        "InferEngine",
        "CacheConfig",
        "StaticKVCacheConfig",
        "PagedKVCacheConfig",
    ):
        setattr(native, name, type(name, (), {}))
    lib._infinilm = native
    return {module.__name__: module for module in (package, core, lib, native)}


@contextmanager
def _scoped_host_infinilm():
    def pop_infinilm_modules():
        return {
            name: sys.modules.pop(name)
            for name in tuple(sys.modules)
            if name == "infinilm" or name.startswith("infinilm.")
        }

    original = pop_infinilm_modules()
    try:
        sys.modules.update(_host_infinilm_modules())
        yield
    finally:
        pop_infinilm_modules()
        sys.modules.update(original)


class Gemma4UnifiedTestCase(unittest.TestCase):
    def setUp(self):
        super().setUp()
        if not has_native_infinilm():
            self.enterContext(_scoped_host_infinilm())


def detect_test_device() -> str:
    env_dev = os.environ.get("GEMMA4_UNIFIED_DEVICE")
    if env_dev:
        # Use the provider names emitted by InfiniRT in operator traces.
        aliases = {
            "cuda": "nvidia",
            "mlu": "cambricon",
            "npu": "ascend",
            "musa": "moore",
        }
        return aliases.get(env_dev.lower(), env_dev.lower())
    if not has_native_infinilm():
        return "cpu"
    import infinilm._core as core

    for candidate in ("metax", "nvidia", "cpu"):
        try:
            if core.get_device_count(candidate) > 0:
                return candidate
        except Exception:
            continue
    return "cpu"


def assert_bf16_greedy_alignment_or_near_tie(
    inf_ids: Sequence[int],
    hf_ids: Sequence[int],
    *,
    get_hf_logits_at_step,
    max_top2_margin: float = 0.5,
    label: str = "",
) -> bool:
    """Return True on an exact match or False if the first divergence is a near-tie.

    The callback receives the diverging step and the matching generated prefix
    and returns one row of HF post-softcap logits.
    """
    inf_ids, hf_ids = list(inf_ids), list(hf_ids)
    if inf_ids == hf_ids:
        return True

    k = next(
        (
            i
            for i, (inf_id, hf_id) in enumerate(zip(inf_ids, hf_ids))
            if inf_id != hf_id
        ),
        min(len(inf_ids), len(hf_ids)),
    )
    context = f"{label or 'BF16 greedy alignment'} at step {k}: inf_ids={inf_ids}, hf_ids={hf_ids}"
    if k >= len(inf_ids) or k >= len(hf_ids):
        raise AssertionError(f"{context}. Length mismatch after matching prefix.")

    logits = get_hf_logits_at_step(k, hf_ids[:k])
    if hasattr(logits, "detach"):
        logits = logits.detach().cpu().double().numpy()
    logits = np.asarray(logits, dtype=float)
    if logits.ndim != 1 or logits.size < 2:
        raise AssertionError(
            f"{context}. Expected a 1D array with at least two HF logits."
        )
    # Rank by descending logit and use the smaller token ID to break ties.
    top_ids = np.lexsort((np.arange(logits.size), -logits))[:5]
    top5 = [(int(token_id), float(logits[token_id])) for token_id in top_ids]
    margin = top5[0][1] - top5[1][1]
    if {inf_ids[k], hf_ids[k]} == {
        int(top_ids[0]),
        int(top_ids[1]),
    } and margin <= max_top2_margin:
        return False
    raise AssertionError(
        f"{context}. HF top-5={top5}, top-2 margin={margin} (limit={max_top2_margin})"
    )


def make_official_12b_config() -> dict:
    """Exact google/gemma-4-12B-it nested configuration."""
    layer_types = []
    for i in range(48):
        layer_types.append(
            "full_attention" if (i + 1) % 6 == 0 else "sliding_attention"
        )
    return {
        "architectures": ["Gemma4UnifiedForConditionalGeneration"],
        "model_type": "gemma4_unified",
        "dtype": "bfloat16",
        "tie_word_embeddings": True,
        "image_token_id": 258880,
        "audio_token_id": 258881,
        "video_token_id": 258884,
        "boi_token_id": 255999,
        "eoi_token_id": 258882,
        "boa_token_id": 256000,
        "eoa_token_index": 258883,
        "eos_token_id": [1, 106],
        "suppress_tokens": [258883, 258882],
        "text_config": {
            "model_type": "gemma4_unified_text",
            "attention_bias": False,
            "attention_dropout": 0.0,
            "attention_k_eq_v": True,
            "bos_token_id": 2,
            "enable_moe_block": False,
            "eos_token_id": 1,
            "final_logit_softcapping": 30.0,
            "global_head_dim": 512,
            "head_dim": 256,
            "hidden_activation": "gelu_pytorch_tanh",
            "hidden_size": 3840,
            "hidden_size_per_layer_input": 0,
            "intermediate_size": 15360,
            "layer_types": layer_types,
            "max_position_embeddings": 262144,
            "num_attention_heads": 16,
            "num_global_key_value_heads": 1,
            "num_hidden_layers": 48,
            "num_key_value_heads": 8,
            "num_kv_shared_layers": 0,
            "pad_token_id": 0,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional",
                },
                "sliding_attention": {
                    "rope_theta": 10000.0,
                    "rope_type": "default",
                },
            },
            "sliding_window": 1024,
            "tie_word_embeddings": True,
            "use_bidirectional_attention": "vision",
            "use_cache": True,
            "use_double_wide_mlp": False,
            "vocab_size": 262144,
        },
        "vision_config": {
            "model_type": "gemma4_unified_vision",
            "mm_embed_dim": 3840,
            "mm_posemb_size": 1120,
            "model_patch_size": 48,
            "num_soft_tokens": 280,
            "output_proj_dims": 3840,
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "rms_norm_eps": 1e-6,
        },
        "audio_config": {
            "model_type": "gemma4_unified_audio",
            "audio_embed_dim": 640,
            "audio_samples_per_token": 640,
            "hidden_size": 640,
            "output_proj_dims": 640,
            "rms_norm_eps": 1e-6,
        },
    }


def make_tiny_unified_config(
    *,
    num_layers: int = 6,
    tie_word_embeddings: bool = True,
    dtype: str = "float32",
    sliding_window: int = 8,
    max_position_embeddings: int = 262144,
) -> dict:
    """Small heterogeneous gemma4_unified config for fast native unit tests."""
    layer_types = [
        "full_attention" if (i + 1) % 3 == 0 else "sliding_attention"
        for i in range(num_layers)
    ]
    return {
        "architectures": ["Gemma4UnifiedForConditionalGeneration"],
        "model_type": "gemma4_unified",
        "dtype": dtype,
        "torch_dtype": dtype,
        "tie_word_embeddings": tie_word_embeddings,
        "image_token_id": 240,
        "audio_token_id": 241,
        "video_token_id": 244,
        "boi_token_id": 238,
        "eoi_token_id": 242,
        "boa_token_id": 239,
        "eoa_token_index": 243,
        "eos_token_id": [1, 106, 50],
        "suppress_tokens": [243, 242],
        "text_config": {
            "model_type": "gemma4_unified_text",
            "attention_bias": False,
            "attention_k_eq_v": True,
            "bos_token_id": 2,
            "enable_moe_block": False,
            "eos_token_id": 1,
            "final_logit_softcapping": 30.0,
            "global_head_dim": 32,
            "head_dim": 16,
            "hidden_activation": "gelu_pytorch_tanh",
            "hidden_size": 64,
            "hidden_size_per_layer_input": 0,
            "intermediate_size": 128,
            "layer_types": layer_types,
            "max_position_embeddings": max_position_embeddings,
            "num_attention_heads": 4,
            "num_global_key_value_heads": 1,
            "num_hidden_layers": num_layers,
            "num_key_value_heads": 2,
            "num_kv_shared_layers": 0,
            "pad_token_id": 0,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional",
                },
                "sliding_attention": {
                    "rope_theta": 10000.0,
                    "rope_type": "default",
                },
            },
            "sliding_window": sliding_window,
            "tie_word_embeddings": tie_word_embeddings,
            "use_bidirectional_attention": "vision",
            "use_cache": True,
            "use_double_wide_mlp": False,
            "vocab_size": 256,
        },
        "vision_config": {
            "model_type": "gemma4_unified_vision",
            "mm_embed_dim": 64,
            "mm_posemb_size": 32,
            "model_patch_size": 6,
            "num_soft_tokens": 16,
            "output_proj_dims": 64,
            "patch_size": 2,
            "pooling_kernel_size": 3,
            "rms_norm_eps": 1e-6,
        },
        "audio_config": {
            "model_type": "gemma4_unified_audio",
            "audio_embed_dim": 16,
            "audio_samples_per_token": 16,
            "hidden_size": 16,
            "output_proj_dims": 16,
            "rms_norm_eps": 1e-6,
        },
    }


def expected_weight_shapes(config: dict) -> Dict[str, Tuple[int, ...]]:
    """Compute canonical HF checkpoint tensor name -> shape mapping for gemma4_unified."""
    tc = config["text_config"]
    hidden = tc["hidden_size"]
    vocab = tc["vocab_size"]
    mid = tc["intermediate_size"]
    n_heads = tc["num_attention_heads"]
    n_kv = tc["num_key_value_heads"]
    n_global_kv = tc.get("num_global_key_value_heads", n_kv)
    head_dim = tc["head_dim"]
    global_head_dim = tc.get("global_head_dim", head_dim)
    k_eq_v = bool(tc.get("attention_k_eq_v", True))
    layer_types = tc["layer_types"]

    shapes: Dict[str, Tuple[int, ...]] = {
        "model.language_model.embed_tokens.weight": (vocab, hidden),
        "model.language_model.norm.weight": (hidden,),
    }
    for idx, ltype in enumerate(layer_types):
        p = f"model.language_model.layers.{idx}."
        is_full = ltype == "full_attention"
        use_k_eq_v = k_eq_v and is_full
        hd = global_head_dim if is_full else head_dim
        kv = n_global_kv if use_k_eq_v else n_kv
        shapes[p + "input_layernorm.weight"] = (hidden,)
        shapes[p + "post_attention_layernorm.weight"] = (hidden,)
        shapes[p + "pre_feedforward_layernorm.weight"] = (hidden,)
        shapes[p + "post_feedforward_layernorm.weight"] = (hidden,)
        shapes[p + "layer_scalar"] = (1,)
        shapes[p + "self_attn.q_proj.weight"] = (n_heads * hd, hidden)
        shapes[p + "self_attn.k_proj.weight"] = (kv * hd, hidden)
        if not use_k_eq_v:
            shapes[p + "self_attn.v_proj.weight"] = (kv * hd, hidden)
        shapes[p + "self_attn.o_proj.weight"] = (hidden, n_heads * hd)
        shapes[p + "self_attn.q_norm.weight"] = (hd,)
        shapes[p + "self_attn.k_norm.weight"] = (hd,)
        shapes[p + "mlp.gate_proj.weight"] = (mid, hidden)
        shapes[p + "mlp.up_proj.weight"] = (mid, hidden)
        shapes[p + "mlp.down_proj.weight"] = (hidden, mid)

    vc = config.get("vision_config")
    if vc:
        patch_dim = vc["model_patch_size"] ** 2 * 3
        mm_dim = vc["mm_embed_dim"]
        shapes["model.vision_embedder.patch_ln1.weight"] = (patch_dim,)
        shapes["model.vision_embedder.patch_ln1.bias"] = (patch_dim,)
        shapes["model.vision_embedder.patch_dense.weight"] = (mm_dim, patch_dim)
        shapes["model.vision_embedder.patch_dense.bias"] = (mm_dim,)
        shapes["model.vision_embedder.patch_ln2.weight"] = (mm_dim,)
        shapes["model.vision_embedder.patch_ln2.bias"] = (mm_dim,)
        shapes["model.vision_embedder.pos_embedding"] = (
            vc["mm_posemb_size"],
            2,
            mm_dim,
        )
        shapes["model.vision_embedder.pos_norm.weight"] = (mm_dim,)
        shapes["model.vision_embedder.pos_norm.bias"] = (mm_dim,)
        shapes["model.embed_vision.embedding_projection.weight"] = (
            hidden,
            vc["output_proj_dims"],
        )

    ac = config.get("audio_config")
    if ac:
        shapes["model.embed_audio.embedding_projection.weight"] = (
            hidden,
            ac["output_proj_dims"],
        )

    if not config.get("tie_word_embeddings", True):
        shapes["lm_head.weight"] = (vocab, hidden)

    return shapes


def write_safetensors_file(
    path: Path,
    tensors: Dict[str, np.ndarray],
    *,
    as_bfloat16: bool = False,
) -> None:
    """Write a valid safetensors archive using pure NumPy + stdlib struct."""
    header: Dict[str, object] = {"__metadata__": {"format": "pt"}}
    offset = 0
    chunks: List[bytes] = []
    dtype_map = {
        np.dtype(np.float32): "F32",
        np.dtype(np.float16): "F16",
        np.dtype(np.int64): "I64",
        np.dtype(np.int32): "I32",
    }
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name])
        if as_bfloat16 and arr.dtype == np.float32:
            # Round-to-nearest-even FP32 -> BF16 in pure NumPy.
            u32 = arr.view(np.uint32)
            rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
            bf16_u16 = ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)
            sf_dtype = "BF16"
            raw = bf16_u16.tobytes()
        else:
            sf_dtype = dtype_map[arr.dtype]
            raw = arr.tobytes()
        header[name] = {
            "dtype": sf_dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad_len = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad_len

    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)


def write_synthetic_checkpoint(
    model_dir: Path,
    config: dict,
    *,
    sharded: bool = False,
    seed: int = 42,
    drop_keys: Optional[Iterable[str]] = None,
    extra_tensors: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    """Create a synthetic gemma4_unified checkpoint dir (single-file or sharded)."""
    model_dir.mkdir(parents=True, exist_ok=True)
    with open(model_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    gen_cfg = {
        "bos_token_id": 2,
        "do_sample": False,
        "eos_token_id": config.get("eos_token_id", [1, 106, 50]),
        "pad_token_id": 0,
        "suppress_tokens": config.get("suppress_tokens", [258883, 258882]),
    }
    with open(model_dir / "generation_config.json", "w") as f:
        json.dump(gen_cfg, f, indent=2)

    rng = np.random.default_rng(seed)
    shapes = expected_weight_shapes(config)
    dropped = set(drop_keys or ())
    tensors: Dict[str, np.ndarray] = {}
    for name, shape in shapes.items():
        if name in dropped:
            continue
        if name.endswith(".layer_scalar"):
            tensors[name] = np.ones(shape, dtype=np.float32)
        elif name.endswith("layernorm.weight") or name.endswith("norm.weight"):
            tensors[name] = np.ones(shape, dtype=np.float32)
        elif name.endswith(".bias"):
            tensors[name] = np.zeros(shape, dtype=np.float32)
        else:
            tensors[name] = (rng.standard_normal(shape) * 0.02).astype(np.float32)

    if extra_tensors:
        tensors.update(extra_tensors)

    target_dtype = str(
        config.get("text_config", {}).get("dtype") or config.get("dtype") or "float32"
    ).lower()
    as_bf16 = target_dtype in ("bfloat16", "bf16")
    if target_dtype in ("float16", "fp16"):
        tensors = {k: v.astype(np.float16) for k, v in tensors.items()}

    if not sharded:
        write_safetensors_file(
            model_dir / "model.safetensors", tensors, as_bfloat16=as_bf16
        )
    else:
        keys = sorted(tensors.keys())
        mid = max(1, len(keys) // 2)
        shard1 = {k: tensors[k] for k in keys[:mid]}
        shard2 = {k: tensors[k] for k in keys[mid:]}
        f1 = "model-00001-of-00002.safetensors"
        f2 = "model-00002-of-00002.safetensors"
        write_safetensors_file(model_dir / f1, shard1, as_bfloat16=as_bf16)
        write_safetensors_file(model_dir / f2, shard2, as_bfloat16=as_bf16)
        weight_map = {k: f1 for k in shard1}
        weight_map.update({k: f2 for k in shard2})
        elem_bytes = 2 if as_bf16 else None
        total_size = sum(
            (t.size * elem_bytes if elem_bytes is not None else t.nbytes)
            for t in tensors.values()
        )
        index = {
            "metadata": {"total_size": total_size},
            "weight_map": weight_map,
        }
        with open(model_dir / "model.safetensors.index.json", "w") as f:
            json.dump(index, f, indent=2)

    return tensors


def parse_infini_ops_trace_records(
    trace_text: str, *, detailed: bool = False
) -> List[Dict[str, object]]:
    marker = (
        "[INFINI_OPS_TRACE_CALLS_DETAILED]" if detailed else "[INFINI_OPS_TRACE_CALLS]"
    )
    decoder = json.JSONDecoder()
    records = []
    for line_number, line in enumerate(trace_text.splitlines(), 1):
        _, found, payload = line.partition(marker)
        if not found:
            continue
        payload = payload.lstrip()
        error = f"Invalid {marker} record on line {line_number}"
        if not payload.startswith("{"):
            raise AssertionError(f"{error}: missing JSON object")
        try:
            obj, end = decoder.raw_decode(payload)
        except json.JSONDecodeError as exc:
            raise AssertionError(f"{error}: malformed JSON") from exc
        if payload[end:].strip():
            raise AssertionError(f"{error}: trailing text after JSON object")
        op_name = obj.get("operator_name")
        if not isinstance(op_name, str) or not op_name.strip():
            raise AssertionError(f"{error}: missing operator_name")
        if detailed:
            # Detailed records carry the device in each tensor entry.
            tensors = obj.get("tensors")
            if (
                not isinstance(tensors, list)
                or not tensors
                or any(
                    not isinstance(tensor, dict)
                    or not isinstance(tensor.get("device"), str)
                    or not tensor["device"].strip()
                    or not isinstance(tensor.get("shape"), list)
                    for tensor in tensors
                )
            ):
                raise AssertionError(f"{error}: missing detailed tensor metadata")
        else:
            device_type = obj.get("device_type")
            if not isinstance(device_type, str) or not device_type.strip():
                raise AssertionError(f"{error}: missing device_type")
        records.append(obj)
    return records


def assert_device_trace_no_cpu_fallback(
    trace_text: str,
    *,
    expected_device: str = "metax",
    required_ops: Sequence[str] = (
        "Embedding",
        "RmsNorm",
        "Gemm",
        "RotaryEmbedding",
        "Softmax",
    ),
) -> List[Tuple[str, str]]:
    """Validate INFINI_OPS_TRACE_CALLS=1 output via structured JSON parsing.

    Enforces:
      1. At least one valid `[INFINI_OPS_TRACE_CALLS]` provider record is present.
      2. Every record executes on the expected accelerator, and no legacy CPU
         fallback lines appear.
      3. Every operator in `required_ops` appears at least once on `expected_device`.

    Returns sorted deduplicated `(operator_name, device_type)` pairs.
    """
    records = parse_infini_ops_trace_records(trace_text)
    if not records:
        raise AssertionError(
            "No valid [INFINI_OPS_TRACE_CALLS] JSON provider records found in trace"
        )

    expected_lower = expected_device.lower()
    seen_pairs: set[Tuple[str, str]] = set()
    ops_on_expected: set[str] = set()

    for rec in records:
        op_name = rec["operator_name"]
        dev_type = rec["device_type"]
        seen_pairs.add((op_name, dev_type))
        if dev_type.lower() == "cpu":
            raise AssertionError(
                f"Forbidden operator-level CPU fallback detected in JSON trace: {rec}"
            )
        if dev_type.lower() != expected_lower:
            raise AssertionError(
                f"Unexpected operator device '{dev_type}' (expected '{expected_device}'): {rec}"
            )
        ops_on_expected.add(op_name.lower())

    # Secondary defense for non-JSON / legacy plain-text operator trace lines.
    legacy_cpu_pat = re.compile(
        r"(device(?:_type)?\s*[:=]\s*['\"]?cpu['\"]?|\bcpu\b.*\b(?:Gemm|RmsNorm|LayerNorm|RotaryEmbedding|Gelu|GeluTanhAndMul|FlashAttnWithKvcache|ReshapeAndCacheFlash|Softmax|Sigmoid|Argmax|Add|Mul|Fill|Triu|Tril|Embedding|FusedAddRmsNorm)\b)",
        re.IGNORECASE,
    )
    for raw_line in trace_text.splitlines():
        line = raw_line.strip()
        if not line or "[INFINI_OPS_TRACE_CALLS" in line:
            continue
        if legacy_cpu_pat.search(line):
            raise AssertionError(
                f"Forbidden operator-level CPU fallback detected in log line: {line}"
            )

    fused_equivalents = {
        "gelu": ("gelu", "gelutanhandmul"),
    }
    for op_name in required_ops:
        candidates = (
            tuple(c.lower() for c in op_name)
            if isinstance(op_name, (tuple, list))
            else fused_equivalents.get(op_name.lower(), (op_name.lower(),))
        )
        if not any(cand in ops_on_expected for cand in candidates):
            raise AssertionError(
                f"Expected operator '{op_name}' on device '{expected_device}' was not found in trace; "
                f"observed ops on '{expected_device}': {sorted(ops_on_expected)}"
            )

    return sorted(seen_pairs)


def device_trace_log_path(modality: str) -> Optional[Path]:
    """Create the configured archive directory and return the modality's log path."""
    save_dir = os.environ.get("GEMMA4_UNIFIED_SAVE_TRACE_DIR")
    if not save_dir:
        return None
    path = Path(save_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path / f"gemma4_unified_{modality}_trace.log"


def run_device_trace_subprocess(
    script: str,
    *,
    expected_device: str,
    required_ops: Sequence[str],
    extra_env: Optional[Dict[str, str]] = None,
    timeout: int = 300,
    detailed: bool = False,
    save_log_path: Optional[Path] = None,
) -> List[Dict[str, object]]:
    """Validate the subprocess trace and return records at the requested detail level."""
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    existing_pp = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join(
        [str(PYTHON_ROOT), existing_pp] if existing_pp else [str(PYTHON_ROOT)]
    )
    env["INFINI_OPS_TRACE_CALLS"] = "1"
    env["INFINI_OPS_TRACE_CALLS_DETAILED"] = "1" if detailed else "0"

    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    trace_text = proc.stdout + "\n" + proc.stderr
    if save_log_path is not None:
        save_log_path.write_text(trace_text, encoding="utf-8")
    proc.check_returncode()
    assert_device_trace_no_cpu_fallback(
        trace_text, expected_device=expected_device, required_ops=required_ops
    )
    records = parse_infini_ops_trace_records(trace_text, detailed=detailed)
    if detailed:
        if not records:
            raise AssertionError("No detailed operator records found in trace")
        for record in records:
            for tensor in record["tensors"]:
                if (
                    tensor["device"].lower() == "cpu"
                    or tensor["device"].lower() != expected_device.lower()
                ):
                    raise AssertionError(
                        f"Unexpected detailed tensor device (expected '{expected_device}'): {record}"
                    )
    return records
