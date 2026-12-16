#include "gemma4_unified_attention.hpp"

#include "../../execution/submit.hpp"
#include "../../utils.hpp"
#include "../models_registry.hpp"
#include "runtime/runtime.hpp"

#include <algorithm>
#include <base/add.h>
#include <base/fill.h>
#include <base/flash_attn_with_kvcache.h>
#include <base/gemm.h>
#include <base/reshape_and_cache_flash.h>
#include <base/rms_norm.h>
#include <base/rotary_embedding.h>
#include <base/softmax.h>
#include <base/tril.h>
#include <base/triu.h>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <vector>

namespace infinilm::models::gemma4_unified {

namespace {

size_t read_first_i32_length(infinilm::runtime::Runtime &runtime,
                             const std::optional<size_t> &snapshot,
                             const std::optional<infinilm::runtime::Tensor> &lengths,
                             const char *name) {
    if (snapshot.has_value()) {
        return *snapshot;
    }
    if (!lengths.has_value() || !*lengths || (*lengths)->numel() == 0) {
        throw std::invalid_argument(std::string("Gemma4UnifiedAttention missing ") + name);
    }
    const auto &tensor = *lengths;
    if (tensor->dtype() != infinilm::runtime::DataType::kInt32) {
        throw std::invalid_argument(std::string("Gemma4UnifiedAttention ") + name + " must be int32");
    }
    int32_t value = 0;
    if (tensor->device().type() == infinilm::runtime::Device::Type::kCpu) {
        std::memcpy(&value, tensor->data(), sizeof(value));
    } else if (tensor->device() == runtime.device()) {
        runtime.memcpyD2H(&value, tensor->data(), sizeof(value));
    } else {
        throw std::invalid_argument(std::string("Gemma4UnifiedAttention ") + name + " belongs to another device");
    }
    if (value < 0) {
        throw std::invalid_argument(std::string("Gemma4UnifiedAttention ") + name + " must be nonnegative");
    }
    return static_cast<size_t>(value);
}

} // namespace

Gemma4UnifiedAttentionInputs prepare_gemma4_unified_attention_inputs(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &position_ids,
    size_t seq_len,
    size_t max_position_embeddings,
    const global_state::AttentionMetadata &attn_meta) {
    using infinilm::runtime::DataType;
    using infinilm::runtime::Device;
    using infinilm::runtime::Tensor;

    if (seq_len == 0) {
        throw std::invalid_argument("Gemma4Unified requires a nonempty sequence");
    }
    if (!position_ids || position_ids->dtype() != DataType::kInt64) {
        throw std::invalid_argument("Gemma4Unified position_ids must have dtype int64");
    }
    const bool flat = position_ids->ndim() == 1 && position_ids->size(0) == seq_len;
    const bool row = position_ids->ndim() == 2 && position_ids->size(0) == 1
                  && position_ids->size(1) == seq_len;
    if (!flat && !row) {
        throw std::invalid_argument("Gemma4Unified position_ids must have shape [seq_len] or [1, seq_len]");
    }
    const bool on_cpu = position_ids->device().type() == Device::Type::kCpu;
    if (!on_cpu && position_ids->device() != runtime.device()) {
        throw std::invalid_argument("Gemma4Unified position_ids belong to another device");
    }

    auto positions = on_cpu && position_ids->device() != runtime.device()
                       ? position_ids->contiguous()
                       : position_ids->contiguous(runtime);
    if (flat) {
        positions = positions->view({1, seq_len});
    }

    int64_t max_pos = 0;
    if (attn_meta.min_position_id.has_value() && attn_meta.max_position_id.has_value()) {
        if (*attn_meta.min_position_id < 0
            || *attn_meta.max_position_id >= static_cast<int64_t>(max_position_embeddings)) {
            throw std::invalid_argument("Gemma4Unified position_ids must be in [0, max_position_embeddings)");
        }
        max_pos = *attn_meta.max_position_id;
    } else if (runtime.isGraphRecording() || attn_meta.static_decode_recordable != nullptr) {
        // Static decode graph warmup/capture uses device-resident position_ids;
        // RoPE tables are already pre-sized to max_cache_len in reset_cache().
        max_pos = 0;
    } else {
        std::vector<int64_t> host_positions(seq_len);
        const size_t bytes = seq_len * sizeof(int64_t);
        if (on_cpu) {
            std::memcpy(host_positions.data(), positions->data(), bytes);
        } else {
            // Runtime::memcpyD2H synchronizes its stream before returning.
            runtime.memcpyD2H(host_positions.data(), positions->data(), bytes);
        }
        for (const int64_t pos : host_positions) {
            if (pos < 0 || pos >= static_cast<int64_t>(max_position_embeddings)) {
                throw std::invalid_argument("Gemma4Unified position_ids must be in [0, max_position_embeddings)");
            }
            max_pos = std::max(max_pos, pos);
        }
    }

    const size_t cache_pos = read_first_i32_length(
        runtime, attn_meta.first_past_sequence_length, attn_meta.past_sequence_lengths, "past_sequence_lengths");
    const size_t total_seq_len = read_first_i32_length(
        runtime, attn_meta.first_total_sequence_length, attn_meta.total_sequence_lengths, "total_sequence_lengths");
    if (total_seq_len < seq_len || total_seq_len - seq_len != cache_pos) {
        throw std::invalid_argument("Gemma4UnifiedAttention total_sequence_lengths != past + seq_len");
    }
    if (positions->device() != runtime.device()) {
        auto device_positions = Tensor::empty(runtime, {1, seq_len}, DataType::kInt64);
        device_positions->copy_from(runtime, positions);
        positions = std::move(device_positions);
    }
    return {positions, cache_pos, total_seq_len, std::max(total_seq_len, static_cast<size_t>(max_pos) + 1)};
}

Gemma4UnifiedRopeTable::Gemma4UnifiedRopeTable(
    infinilm::runtime::Runtime &runtime,
    size_t head_dim,
    size_t max_position_embeddings,
    const Gemma4UnifiedRopeSpec &spec,
    size_t initial_capacity)
    : head_dim_(head_dim),
      max_position_embeddings_(max_position_embeddings),
      spec_(spec) {
    if (head_dim_ == 0 || head_dim_ % 2 != 0 || max_position_embeddings_ == 0) {
        throw std::invalid_argument("Gemma4UnifiedRopeTable requires even positive head_dim and positive max_position_embeddings");
    }
    const size_t cap = std::min(max_position_embeddings_, std::max<size_t>(initial_capacity, 1));
    rebuild_(runtime, cap);
}

void Gemma4UnifiedRopeTable::ensure_capacity(infinilm::runtime::Runtime &runtime, size_t required_length) {
    if (required_length <= capacity_) {
        return;
    }
    if (required_length > max_position_embeddings_) {
        throw std::invalid_argument(
            "Gemma4UnifiedRopeTable position length " + std::to_string(required_length)
            + " exceeds max_position_embeddings " + std::to_string(max_position_embeddings_));
    }
    size_t next_cap = capacity_;
    while (next_cap < required_length) {
        next_cap = std::min(max_position_embeddings_, next_cap * 2);
    }
    rebuild_(runtime, next_cap);
}

void Gemma4UnifiedRopeTable::rebuild_(infinilm::runtime::Runtime &runtime, size_t new_capacity) {
    const size_t half_dim = head_dim_ / 2;
    const size_t rope_angles = static_cast<size_t>(
        std::floor(spec_.partial_rotary_factor * static_cast<double>(half_dim)));
    const double denominator = (spec_.rope_type == "proportional")
                                 ? static_cast<double>(head_dim_)
                                 : static_cast<double>(2 * rope_angles);

    std::vector<double> inv_freq(half_dim, 0.0);
    for (size_t i = 0; i < rope_angles; ++i) {
        inv_freq[i] = 1.0 / std::pow(spec_.rope_theta, static_cast<double>(2 * i) / denominator);
    }

    // Layout expected by InfiniOps RotaryEmbedding (NeoX):
    // [new_capacity, head_dim] in FP32 where [0..half_dim-1] is cos and [half_dim..head_dim-1] is sin.
    std::vector<float> host_table(new_capacity * head_dim_, 0.0f);
    for (size_t pos = 0; pos < new_capacity; ++pos) {
        float *cos_row = host_table.data() + pos * head_dim_;
        float *sin_row = cos_row + half_dim;
        const double p = static_cast<double>(pos);
        for (size_t i = 0; i < half_dim; ++i) {
            if (i < rope_angles) {
                const double angle = p * inv_freq[i];
                cos_row[i] = static_cast<float>(std::cos(angle));
                sin_row[i] = static_cast<float>(std::sin(angle));
            } else {
                cos_row[i] = 1.0f;
                sin_row[i] = 0.0f;
            }
        }
    }

    auto device_table = infinilm::runtime::Tensor::empty(
        runtime, {new_capacity, head_dim_}, infinilm::runtime::DataType::kFloat32);
    runtime.memcpyH2D(device_table->data(), host_table.data(),
                      host_table.size() * sizeof(float), false);
    if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
        runtime.syncStream();
    }
    cos_sin_cache_ = std::move(device_table);
    capacity_ = new_capacity;
}

size_t Gemma4UnifiedQKParallelLinear::kv_replicas_(size_t num_kv_heads, int tp_size) {
    const size_t tp = static_cast<size_t>(tp_size);
    if (num_kv_heads % tp == 0) {
        return 1;
    }
    if (tp % num_kv_heads == 0) {
        return (tp + num_kv_heads - 1) / num_kv_heads;
    }
    throw std::invalid_argument("Gemma4UnifiedQKParallelLinear invalid KV head / tp_size configuration");
}

Gemma4UnifiedQKParallelLinear::Gemma4UnifiedQKParallelLinear(
    infinilm::runtime::Runtime &runtime,
    size_t hidden_size,
    size_t head_dim,
    size_t num_q_heads,
    size_t num_kv_heads,
    const std::string &q_name,
    const std::string &k_name,
    infinilm::layers::linear::RegisterParamFn register_fn,
    std::shared_ptr<infinilm::quantization::BaseQuantization> quantization,
    bool bias,
    const infinilm::runtime::DataType &dtype,
    const engine::distributed::RankInfo &rank_info)
    : infinilm::nn::ColumnParallelLinear(
          runtime,
          hidden_size,
          num_q_heads * head_dim + num_kv_heads * head_dim * kv_replicas_(num_kv_heads, rank_info.tp_size),
          quantization ? quantization : std::make_shared<infinilm::quantization::NoneQuantization>(),
          bias,
          dtype,
          rank_info.tp_rank,
          rank_info.tp_size),
      num_kv_heads_(num_kv_heads),
      q_out_size_(num_q_heads * head_dim / tp_size_),
      k_out_size_(kv_replicas_(num_kv_heads, rank_info.tp_size) * num_kv_heads * head_dim / tp_size_),
      register_fn_(std::move(register_fn)) {
    try {
        split_infos_ = {
            {q_name, 0, q_out_size_, 0},
            {k_name, q_out_size_, k_out_size_, num_kv_heads_},
        };
        auto params = this->split_params(split_infos_, tp_rank_, tp_size_, num_kv_heads_);
        for (auto &sp : params) {
            register_fn_(sp.full_name, std::move(sp.param));
        }
    } catch (...) {
        const auto failure = std::current_exception();
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        std::rethrow_exception(failure);
    }
}

void Gemma4UnifiedQKParallelLinear::process_weights_after_loading(
    infinilm::runtime::Runtime &runtime,
    bool pre_transpose) {
    runtime.assertOwnerThread();
    if (runtime.device() != device_) {
        throw std::invalid_argument("postload Runtime and Linear devices differ");
    }
    if (pre_transpose && runtime.graphCaptureState() != infinilm::execution::graph::GraphManager::CaptureState::kInactive) {
        throw std::logic_error("dense pre_transpose requires inactive graph state");
    }
    auto old_parameters = local_weights_;
    auto old_bound = bound_params_;
    auto old_quant = quantization_;
    std::vector<infinilm::quantization::SplitParam> params;
    try {
        BaseLinear::process_weights_after_loading(runtime, pre_transpose);
        if (register_fn_ && !split_infos_.empty()) {
            params = this->split_params(split_infos_, tp_rank_, tp_size_, num_kv_heads_);
            for (auto &sp : params) {
                register_fn_(sp.full_name, std::move(sp.param));
            }
        }
    } catch (...) {
        const auto failure = std::current_exception();
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        std::rethrow_exception(failure);
    }
}

std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor>
Gemma4UnifiedQKParallelLinear::forward_split(
    infinilm::runtime::Runtime &runtime,
    infinilm::runtime::Tensor &input) {
    auto output = this->forward(runtime, input);
    auto q_out = output->narrow({{2, 0, q_out_size_}});
    auto k_out = output->narrow({{2, q_out_size_, k_out_size_}});
    return std::make_tuple(q_out, k_out);
}

Gemma4UnifiedAttention::Gemma4UnifiedAttention(
    infinilm::runtime::Runtime &runtime,
    const Gemma4UnifiedConfig &config,
    const std::shared_ptr<infinilm::config::ModelConfig> &raw_model_config,
    size_t layer_idx,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    std::shared_ptr<Gemma4UnifiedRopeTable> rope_table)
    : layer_idx_(layer_idx),
      hidden_size_(config.hidden_size),
      head_dim_(config.layer_head_dim(layer_idx)),
      sliding_window_(config.sliding_window),
      max_position_embeddings_(config.max_position_embeddings),
      rms_norm_eps_(config.rms_norm_eps),
      is_sliding_(config.is_sliding_layer(layer_idx)),
      use_k_eq_v_(config.layer_uses_k_eq_v(layer_idx)),
      use_bidirectional_attention_(config.use_bidirectional_attention),
      attention_backend_(attention_backend),
      rope_table_(std::move(rope_table)) {
    models::validate_runtime_construction(raw_model_config, runtime, rank_info);
    if (!rope_table_ || rope_table_->head_dim() != head_dim_) {
        throw std::invalid_argument("Gemma4UnifiedAttention requires a matching RoPE table");
    }

    const int tp_rank = rank_info.tp_rank;
    const int tp_size = rank_info.tp_size;
    const size_t total_num_heads = config.num_attention_heads;
    const size_t total_num_kv_heads = config.layer_num_kv_heads(layer_idx);
    if (total_num_heads % static_cast<size_t>(tp_size) != 0) {
        throw std::invalid_argument("Gemma4UnifiedAttention num_attention_heads must be divisible by tp_size");
    }
    num_attention_heads_ = total_num_heads / static_cast<size_t>(tp_size);
    num_key_value_heads_ = total_num_kv_heads < static_cast<size_t>(tp_size)
                             ? 1
                             : total_num_kv_heads / static_cast<size_t>(tp_size);

    const auto dtype = config.dtype;
    auto quantization = raw_model_config->get_quantization_method();

    try {
        auto register_fn = [this](const std::string &n, infinilm::weights::Weight p) {
            this->bind_weight(n, std::move(p));
        };
        if (use_k_eq_v_) {
            qk_proj_ = std::make_shared<Gemma4UnifiedQKParallelLinear>(
                runtime, hidden_size_, head_dim_, total_num_heads, total_num_kv_heads,
                "q_proj", "k_proj", register_fn, quantization, config.attention_bias, dtype, rank_info);
        } else {
            qkv_proj_ = std::make_shared<infinilm::layers::linear::QKVParallelLinear>(
                runtime, hidden_size_, head_dim_, total_num_heads, total_num_kv_heads,
                "q_proj", "k_proj", "v_proj", register_fn, quantization, config.attention_bias, dtype, rank_info);
        }
        o_proj_ = this->bind_child(
            "o_proj",
            std::make_shared<infinilm::layers::linear::RowParallelLinear>(
                runtime, total_num_heads * head_dim_, hidden_size_,
                quantization, config.attention_bias, dtype, tp_rank, tp_size,
                rank_info.comm));

        q_norm_ = this->bind_child(
            "q_norm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype));
        k_norm_ = this->bind_child(
            "k_norm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype));

        // Unweighted v_norm uses a constant all-ones device vector so it executes
        // directly on InfiniOps Slot 0 RmsNorm without registering a checkpoint key.
        v_norm_ones_ = infinilm::runtime::Tensor::empty(runtime, {head_dim_}, dtype);
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Fill::DefaultConfig(runtime.device().type()),
            v_norm_ones_, 1.0, v_norm_ones_);
        kv_scale_dummy_ = infinilm::runtime::Tensor::empty(runtime, {1}, infinilm::runtime::DataType::kFloat32);
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Fill::DefaultConfig(runtime.device().type()),
            kv_scale_dummy_, 1.0, kv_scale_dummy_);
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
        }
        throw;
    }
}

infinilm::runtime::Tensor Gemma4UnifiedAttention::apply_unweighted_v_norm_(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &v) const {
    auto out = infinilm::runtime::Tensor::empty(runtime, v->shape(), v->dtype());
    infinilm::execution::submit<infini::ops::RmsNorm>(
        runtime,
        infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
        v, v_norm_ones_, static_cast<float>(rms_norm_eps_), out);
    INFINILM_TRACE_OP(RMSNorm, out);
    return out;
}

size_t Gemma4UnifiedAttention::kv_window_start(size_t cache_pos) const {
    if (is_sliding_ && sliding_window_ > 0 && cache_pos + 1 > sliding_window_) {
        return cache_pos + 1 - sliding_window_;
    }
    return 0;
}

infinilm::runtime::Tensor Gemma4UnifiedAttention::build_attention_mask(
    infinilm::runtime::Runtime &runtime,
    size_t seq_len,
    size_t kv_len,
    size_t cache_pos,
    size_t kv_start,
    infinilm::runtime::DataType dtype,
    const global_state::MultiModalMetadata &mm_metadata) const {
    const auto dev = runtime.device().type();
    constexpr auto policy = infinilm::execution::RecordingPolicy::DeviceOnly;
    const double neg_inf = -std::numeric_limits<double>::infinity();
    const int64_t diag_self = static_cast<int64_t>(cache_pos) - static_cast<int64_t>(kv_start);

    // 1. Upper causal exclusion: k_pos > q_pos <=> col - row >= diag_self + 1.
    auto mask = infinilm::runtime::Tensor::empty(runtime, {seq_len, kv_len}, dtype);
    if (use_bidirectional_attention_ == "all") {
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, policy, infini::ops::Fill::DefaultConfig(dev), mask, 0.0, mask);
    } else {
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, policy, infini::ops::Fill::DefaultConfig(dev), mask, neg_inf, mask);
        infinilm::execution::submit<infini::ops::Triu>(
            runtime, policy, infini::ops::Triu::DefaultConfig(dev), mask, diag_self + 1, mask);
    }

    // 2. Asymmetric vision bidirectional blocks (ONLY on sliding layers, never on full layers!).
    // Applied BEFORE the sliding-window lower exclusion so any visual block exceeding
    // sliding_window (e.g. 1120 visual tokens > 1024) still respects k_pos > q_pos - sliding_window,
    // matching HF's `(causal OR same_vision_block) AND (k > q - sliding_window)`.
    if (is_sliding_
        && use_bidirectional_attention_ == "vision"
        && mm_metadata.visual_token_ranges.has_value()
        && !mm_metadata.visual_token_ranges->empty()) {
        const auto &ranges = *mm_metadata.visual_token_ranges;
        if (ranges.size() % 2 != 0) {
            throw std::invalid_argument("Gemma4UnifiedAttention visual_token_ranges must contain [start, end) pairs");
        }
        const size_t q_end_g = cache_pos + seq_len;
        const size_t k_end_g = kv_start + kv_len;
        for (size_t idx = 0; idx + 1 < ranges.size(); idx += 2) {
            const size_t v_start = ranges[idx];
            const size_t v_end = ranges[idx + 1];
            if (v_end <= v_start) {
                continue;
            }
            const size_t q_lo_g = std::max(v_start, cache_pos);
            const size_t q_hi_g = std::min(v_end, q_end_g);
            const size_t k_lo_g = std::max(v_start, kv_start);
            const size_t k_hi_g = std::min(v_end, k_end_g);
            if (q_lo_g < q_hi_g && k_lo_g < k_hi_g) {
                auto block = mask->narrow({
                    {0, q_lo_g - cache_pos, q_hi_g - q_lo_g},
                    {1, k_lo_g - kv_start, k_hi_g - k_lo_g},
                });
                infinilm::execution::submit<infini::ops::Fill>(
                    runtime, policy, infini::ops::Fill::DefaultConfig(dev), block, 0.0, block);
            }
        }
    }

    // 3. Sliding-window lower exclusion (sliding layers only, applied LAST):
    // k_pos <= q_pos - sliding_window <=> col - row <= diag_self - sliding_window.
    if (is_sliding_ && sliding_window_ > 0) {
        const int64_t lower_diag = diag_self - static_cast<int64_t>(sliding_window_);
        if (lower_diag >= -static_cast<int64_t>(seq_len) + 1) {
            auto lower_mask = infinilm::runtime::Tensor::empty(runtime, {seq_len, kv_len}, dtype);
            infinilm::execution::submit<infini::ops::Fill>(
                runtime, policy, infini::ops::Fill::DefaultConfig(dev), lower_mask, neg_inf, lower_mask);
            infinilm::execution::submit<infini::ops::Tril>(
                runtime, policy, infini::ops::Tril::DefaultConfig(dev), lower_mask, lower_diag, lower_mask);
            infinilm::execution::submit<infini::ops::Add>(
                runtime, policy, infini::ops::Add::DefaultConfig(dev), mask, lower_mask, mask);
        }
    }

    return mask;
}

infinilm::runtime::Tensor Gemma4UnifiedAttention::forward(
    const infinilm::runtime::Tensor &position_ids,
    const infinilm::runtime::Tensor &hidden_states,
    global_state::ForwardContext &forward_context) const {
    if (hidden_states->ndim() != 3) {
        throw std::invalid_argument("Gemma4UnifiedAttention expects 3D hidden_states [batch, seq_len, hidden_size]");
    }
    if (hidden_states->size(0) != 1) {
        throw std::invalid_argument("Gemma4UnifiedAttention currently supports batch_size == 1");
    }
    auto &runtime = forward_context.require_runtime();
    const auto inputs = prepare_gemma4_unified_attention_inputs(
        runtime, position_ids, hidden_states->size(1), max_position_embeddings_, forward_context.attn_metadata);
    rope_table_->ensure_capacity(runtime, inputs.required_rope_len);
    return forward_prepared(inputs, hidden_states, forward_context, nullptr);
}

infinilm::runtime::Tensor Gemma4UnifiedAttention::forward_prepared(
    const Gemma4UnifiedAttentionInputs &inputs,
    const infinilm::runtime::Tensor &hidden_states,
    global_state::ForwardContext &forward_context,
    const infinilm::runtime::Tensor *precomputed_mask) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    if (attention_backend_ != backends::AttentionBackend::STATIC_ATTN) {
        throw std::invalid_argument(
            "Gemma4UnifiedAttention currently requires static attention backend (--attn=default)");
    }
    if (layer_idx_ >= forward_context.kv_cache_vec.size() || !forward_context.kv_cache_vec[layer_idx_]) {
        throw std::runtime_error("Gemma4UnifiedAttention KV cache is not initialized for layer " + std::to_string(layer_idx_));
    }

    const size_t seq_len = hidden_states->size(1);
    const auto &pos_ids_2d = inputs.position_ids;
    const size_t cache_pos = inputs.cache_pos;
    const size_t total_seq_len = inputs.total_seq_len;

    // [2, 1, num_kv_heads, cache_len, head_dim]
    const auto &kv_cache = forward_context.kv_cache_vec[layer_idx_];
    if (kv_cache->ndim() != 5 || kv_cache->size(0) != 2
        || kv_cache->size(2) != num_key_value_heads_
        || kv_cache->size(4) != head_dim_) {
        throw std::invalid_argument("Gemma4UnifiedAttention KV cache layout mismatch on layer " + std::to_string(layer_idx_));
    }
    if (kv_cache->size(1) != 1) {
        throw std::invalid_argument("Gemma4UnifiedAttention currently supports cache_capacity == 1");
    }
    const size_t cache_len = kv_cache->size(3);
    if (total_seq_len > cache_len) {
        throw std::invalid_argument(
            "Gemma4UnifiedAttention sequence length " + std::to_string(total_seq_len)
            + " exceeds allocated max_cache_len " + std::to_string(cache_len));
    }

    auto hidden_mutable = hidden_states;
    // 1. Fused QKV (sliding layers) or fused QK (full layers with attention_k_eq_v).
    infinilm::runtime::Tensor q;
    infinilm::runtime::Tensor k_raw;
    infinilm::runtime::Tensor v_raw;
    if (use_k_eq_v_) {
        auto [q_split, k_split] = qk_proj_->forward_split(runtime, hidden_mutable);
        q = std::move(q_split);
        k_raw = std::move(k_split);
        v_raw = k_raw;
    } else {
        auto [q_split, k_split, v_split] = qkv_proj_->forward_split(runtime, hidden_mutable);
        q = std::move(q_split);
        k_raw = std::move(k_split);
        v_raw = std::move(v_split);
    }

    // 2. Apply q_norm, k_norm (weighted) and v_norm (unweighted) on [B*S, heads, head_dim].
    auto q_normed = q_norm_->forward(
        runtime, q->view({seq_len, num_attention_heads_, head_dim_}));
    auto k_normed = k_norm_->forward(
        runtime, k_raw->view({seq_len, num_key_value_heads_, head_dim_}));
    auto v_normed = apply_unweighted_v_norm_(
        runtime, v_raw->view({seq_len, num_key_value_heads_, head_dim_}));

    auto q_4d = q_normed->view({1, seq_len, num_attention_heads_, head_dim_});
    auto k_4d = k_normed->view({1, seq_len, num_key_value_heads_, head_dim_});
    auto v_4d = v_normed->view({1, seq_len, num_key_value_heads_, head_dim_});

    // 3. Apply RoPE to Q and K using the validated positions and prepared table.
    const auto cos_sin_cache = rope_table_->cos_sin_cache();
    infinilm::execution::submit<infini::ops::RotaryEmbedding>(
        runtime,
        infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::RotaryEmbedding::DefaultConfig(runtime.device().type()),
        pos_ids_2d, q_4d, std::optional<infinilm::runtime::Tensor>{k_4d},
        cos_sin_cache, static_cast<int64_t>(head_dim_), true, int64_t{0}, false);
    INFINILM_TRACE_OP(RoPE, q_4d);

    // 4. Decode fast path: ReshapeAndCacheFlash + FlashAttnWithKvcache
    //    (device-resident slot_mapping / total_sequence_lengths -> 100% graph-capturable).
    auto k_cache_all = kv_cache->narrow({{0, 0, 1}})->squeeze(0); // [1, num_kv, cache_len, D]
    auto v_cache_all = kv_cache->narrow({{0, 1, 1}})->squeeze(0);
    const auto &attn_meta = forward_context.attn_metadata;
    const auto dev = runtime.device().type();
    if (seq_len == 1
        && attn_meta.slot_mapping.has_value() && *attn_meta.slot_mapping
        && attn_meta.total_sequence_lengths.has_value() && *attn_meta.total_sequence_lengths) {
        auto k_cache_4d = k_cache_all->permute({0, 2, 1, 3}); // [1, cache_len, num_kv, D]
        auto v_cache_4d = v_cache_all->permute({0, 2, 1, 3});
        auto k_3d = k_4d->view({1, num_key_value_heads_, head_dim_});
        auto v_3d = v_4d->view({1, num_key_value_heads_, head_dim_});
        const std::vector<int64_t> window_size = (is_sliding_ && sliding_window_ > 0)
                                                   ? std::vector<int64_t>{static_cast<int64_t>(sliding_window_ - 1), 0}
                                                   : std::vector<int64_t>{-1, -1};
        const bool use_block_table = attn_meta.block_tables.has_value() && *attn_meta.block_tables && (cache_len % 256 == 0);
        const auto block_table_opt = use_block_table
                                       ? attn_meta.block_tables
                                       : std::optional<infinilm::runtime::Tensor>{};
        auto attn_out_4d = infinilm::runtime::Tensor::empty(
            runtime, {1, 1, num_attention_heads_, head_dim_}, q_4d->dtype());
        infini::ops::FlashAttnWithKvcacheConfig kv_config(0);
        kv_config.set_implementation_index(infini::ops::Config::kAutomaticImplementation);

        if (!fused_decode_checked_
            || fused_decode_cache_len_ != cache_len
            || fused_decode_dtype_ != q_4d->dtype()
            || fused_decode_has_block_table_ != use_block_table) {
            bool can_cache = false;
            if (!infini::ops::ReshapeAndCacheFlash::active_implementation_indices(dev).empty()) {
                const auto cache_cfg = infini::ops::ReshapeAndCacheFlash::DefaultConfig(dev);
                const std::string mode{"auto"};
                can_cache = infini::ops::ReshapeAndCacheFlash::CanMake(
                    cache_cfg,
                    infinilm::execution::detail::view(k_3d),
                    infinilm::execution::detail::view(v_3d),
                    infinilm::execution::detail::view(*attn_meta.slot_mapping),
                    infinilm::execution::detail::view(kv_scale_dummy_),
                    infinilm::execution::detail::view(kv_scale_dummy_),
                    mode,
                    infinilm::execution::detail::view(k_cache_4d),
                    infinilm::execution::detail::view(v_cache_4d));
            }
            bool can_flash = false;
            if (can_cache && !infini::ops::FlashAttnWithKvcache::active_implementation_indices(dev).empty()) {
                const std::optional<infini::ops::Tensor> kv_none;
                const auto bt_view = use_block_table
                                       ? std::optional<infini::ops::Tensor>{infinilm::execution::detail::view(*block_table_opt)}
                                       : kv_none;
                can_flash = infini::ops::FlashAttnWithKvcache::CanMake(
                    kv_config,
                    infinilm::execution::detail::view(q_4d),
                    infinilm::execution::detail::view(k_cache_4d),
                    infinilm::execution::detail::view(v_cache_4d),
                    kv_none, kv_none, kv_none, kv_none,
                    std::optional<infini::ops::Tensor>{infinilm::execution::detail::view(*attn_meta.total_sequence_lengths)},
                    kv_none, kv_none, bt_view, kv_none,
                    std::optional<double>{1.0}, true, window_size, double{0.0}, false,
                    int64_t{0}, false,
                    infinilm::execution::detail::view(attn_out_4d), kv_none);
            }
            fused_decode_checked_ = true;
            fused_decode_supported_ = can_cache && can_flash;
            fused_decode_cache_len_ = cache_len;
            fused_decode_dtype_ = q_4d->dtype();
            fused_decode_has_block_table_ = use_block_table;
        }

        if (fused_decode_supported_) {
            const std::string mode{"auto"};
            infinilm::execution::submit<infini::ops::ReshapeAndCacheFlash>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::ReshapeAndCacheFlash::DefaultConfig(dev),
                k_3d, v_3d, *attn_meta.slot_mapping, kv_scale_dummy_, kv_scale_dummy_,
                mode, k_cache_4d, v_cache_4d);
            INFINILM_TRACE_OP(PagedCaching, k_cache_4d);

            const std::optional<infinilm::runtime::Tensor> kv_none;
            infinilm::execution::submit<infini::ops::FlashAttnWithKvcache>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                kv_config, q_4d, k_cache_4d, v_cache_4d,
                kv_none, kv_none, kv_none, kv_none,
                attn_meta.total_sequence_lengths, kv_none, kv_none,
                block_table_opt, kv_none,
                std::optional<double>{1.0}, true, window_size, double{0.0}, false,
                int64_t{0}, false, attn_out_4d, kv_none);
            INFINILM_TRACE_OP(MhaKVCache, attn_out_4d);

            auto merged = attn_out_4d->view({1, 1, num_attention_heads_ * head_dim_});
            return o_proj_->forward(runtime, merged);
        }
    }
    if (seq_len == 1 && attn_meta.static_decode_recordable != nullptr) {
        *attn_meta.static_decode_recordable = false;
    }

    // 4b. Eager KV write fallback (prefill and unsupported decode dtypes/head_dims).
    if (seq_len == 1) {
        // Fast decode KV write: 1D contiguous copy for Full layers (num_kv == 1),
        // 2D strided copy for Sliding layers (halves IndexToOffset divisions vs 4D).
        auto k_dst = k_cache_all->narrow({{2, cache_pos, 1}});
        auto v_dst = v_cache_all->narrow({{2, cache_pos, 1}});
        if (num_key_value_heads_ == 1) {
            k_dst->squeeze(0)->squeeze(0)->squeeze(0)->copy_from(runtime, k_4d->view({head_dim_}));
            v_dst->squeeze(0)->squeeze(0)->squeeze(0)->copy_from(runtime, v_4d->view({head_dim_}));
        } else {
            k_dst->squeeze(0)->squeeze(1)->copy_from(runtime, k_4d->view({num_key_value_heads_, head_dim_}));
            v_dst->squeeze(0)->squeeze(1)->copy_from(runtime, v_4d->view({num_key_value_heads_, head_dim_}));
        }
    } else {
        auto k_perm = k_4d->permute({0, 2, 1, 3}); // [B, num_kv, S, D]
        auto v_perm = v_4d->permute({0, 2, 1, 3}); // [B, num_kv, S, D]
        k_cache_all->narrow({{2, cache_pos, seq_len}})->copy_from(runtime, k_perm);
        v_cache_all->narrow({{2, cache_pos, seq_len}})->copy_from(runtime, v_perm);
    }

    // 5. Slice active KV window (Sliding layers read only [kv_start, total_seq_len)).
    const size_t kv_start = kv_window_start(cache_pos);
    const size_t kv_len = total_seq_len - kv_start;
    auto k_active = k_cache_all->narrow({{2, kv_start, kv_len}}); // [B, num_kv, kv_len, D]
    auto v_active = v_cache_all->narrow({{2, kv_start, kv_len}}); // [B, num_kv, kv_len, D]

    // 6. GQA Q @ K^T with Gemma 4 scaling = 1.0f.
    // Use strided batched GEMM over the KV cache and a zero-copy Q reshape during decode.
    const size_t ngroup = num_attention_heads_ / num_key_value_heads_;
    infinilm::runtime::Tensor Q = (seq_len == 1)
                                    ? q_4d->view({num_key_value_heads_, ngroup, head_dim_})
                                    : q_4d->permute({0, 2, 1, 3})
                                          ->contiguous(runtime)
                                          ->view({num_key_value_heads_, ngroup * seq_len, head_dim_});

    auto K_t = k_active->squeeze(0)->permute({0, 2, 1}); // [num_kv, D, kv_len]
    auto V = v_active->squeeze(0);                       // [num_kv, kv_len, D]

    auto attn_scores = infinilm::runtime::Tensor::empty(
        runtime, {num_key_value_heads_, ngroup * seq_len, kv_len}, Q->dtype());
    const auto selected_gemm = infini::ops::Gemm::DefaultConfig(dev);
    infini::ops::GemmConfig full_fp32_config{infini::ops::GemmConfig::Fp32Precision::FullFp32};
    full_fp32_config.set_implementation_index(selected_gemm.implementation_index());
    const bool use_full_fp32 = (Q->dtype() == infinilm::runtime::DataType::kFloat32)
                            && infini::ops::Gemm::CanMake(
                                   full_fp32_config,
                                   infinilm::execution::detail::view(Q),
                                   infinilm::execution::detail::view(K_t),
                                   infinilm::execution::detail::view(attn_scores));
    infini::ops::GemmConfig gemm_config{
        use_full_fp32
            ? infini::ops::GemmConfig::Fp32Precision::FullFp32
            : infini::ops::GemmConfig::Fp32Precision::DefaultFast};
    gemm_config.set_implementation_index(selected_gemm.implementation_index());

    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        gemm_config, Q, K_t,
        std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{1.0f},
        std::optional<float>{0.0f}, std::optional<int>{}, std::optional<int>{}, attn_scores);
    INFINILM_TRACE_OP(Gemm, attn_scores);

    auto attn_probs = attn_scores->view({num_attention_heads_, seq_len, kv_len});

    // 7. Apply device-side mask in-place (Prefill seq_len > 1; Decode seq_len == 1 is already exact via kv_start..total_seq_len).
    if (seq_len > 1) {
        auto mask = (precomputed_mask != nullptr && *precomputed_mask)
                      ? *precomputed_mask
                      : build_attention_mask(
                            runtime, seq_len, kv_len, cache_pos, kv_start, attn_probs->dtype(), forward_context.mm_metadata);
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Add::DefaultConfig(dev), attn_probs, mask, attn_probs);
        INFINILM_TRACE_OP(Add, attn_probs);
    }

    // 8. In-place Softmax (aligned with static_attn.cpp) + Attn @ V + o_proj.
    infinilm::execution::submit<infini::ops::Softmax>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Softmax::DefaultConfig(dev),
        attn_probs, int64_t{-1}, std::optional<infini::ops::DataType>{}, attn_probs);
    INFINILM_TRACE_OP(Softmax, attn_probs);
    auto weights = attn_probs->view({num_key_value_heads_, ngroup * seq_len, kv_len});

    auto attn_out = infinilm::runtime::Tensor::empty(
        runtime, {num_key_value_heads_, ngroup * seq_len, head_dim_}, attn_probs->dtype());
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        gemm_config, weights, V,
        std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{1.0f},
        std::optional<float>{0.0f}, std::optional<int>{}, std::optional<int>{}, attn_out);
    INFINILM_TRACE_OP(Gemm, attn_out);

    auto merged = (seq_len == 1)
                    ? attn_out->view({1, 1, num_attention_heads_ * head_dim_})
                    : attn_out->view({1, num_attention_heads_, seq_len, head_dim_})
                          ->permute({0, 2, 1, 3})
                          ->contiguous(runtime)
                          ->view({1, seq_len, num_attention_heads_ * head_dim_});

    return o_proj_->forward(runtime, merged);
}

} // namespace infinilm::models::gemma4_unified
