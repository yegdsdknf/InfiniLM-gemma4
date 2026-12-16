#include "gemma4_unified_for_conditional_generation.hpp"

#include "../../cache/kv_cache.hpp"
#include "../../execution/submit.hpp"
#include "../../layers/linear/dense.hpp"
#include "../models_registry.hpp"
#include "runtime/runtime.hpp"

#include <base/add.h>
#include <base/cast.h>
#include <base/fill.h>
#include <base/mul.h>
#include <base/sigmoid.h>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinilm::models::gemma4_unified {

namespace {

std::vector<int64_t> read_int_metadata(infinilm::runtime::Runtime &runtime,
                                       const infinilm::runtime::Tensor &tensor,
                                       const char *name) {
    if (!tensor || !tensor->is_contiguous()) {
        throw std::invalid_argument(std::string("Gemma4UnifiedModel ") + name + " must be a contiguous tensor");
    }
    const size_t n = tensor->numel();
    std::vector<int64_t> out(n);
    if (n == 0) {
        return out;
    }
    const auto cpu = infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu};
    auto copy_bytes = [&](void *dst) {
        if (tensor->device() == cpu) {
            std::memcpy(dst, tensor->data(), tensor->nbytes());
        } else if (tensor->device() == runtime.device()) {
            // Runtime::memcpyD2H already synchronizes its stream before returning.
            runtime.memcpyD2H(dst, tensor->data(), tensor->nbytes());
        } else {
            throw std::invalid_argument(std::string("Gemma4UnifiedModel ") + name + " belongs to another device");
        }
    };

    if (tensor->dtype() == infinilm::runtime::DataType::kInt64) {
        copy_bytes(out.data());
    } else if (tensor->dtype() == infinilm::runtime::DataType::kInt32) {
        std::vector<int32_t> tmp(n);
        copy_bytes(tmp.data());
        for (size_t i = 0; i < n; ++i) {
            out[i] = static_cast<int64_t>(tmp[i]);
        }
    } else {
        throw std::invalid_argument(std::string("Gemma4UnifiedModel ") + name + " must be int32 or int64");
    }
    return out;
}

} // namespace

Gemma4UnifiedModel::Gemma4UnifiedModel(
    infinilm::runtime::Runtime &runtime,
    const Gemma4UnifiedConfig &config,
    const std::shared_ptr<infinilm::config::ModelConfig> &raw_model_config,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend)
    : config_(config) {
    models::validate_runtime_construction(raw_model_config, runtime, rank_info);
    try {
        language_model_ = this->bind_child(
            "language_model",
            std::make_shared<Gemma4UnifiedTextModel>(
                runtime, config_, raw_model_config, rank_info, attention_backend));

        if (config_.vision.enabled) {
            vision_embedder_ = this->bind_child(
                "vision_embedder",
                std::make_shared<Gemma4UnifiedImageProjection>(runtime, config_));
            embed_vision_ = this->bind_child(
                "embed_vision",
                std::make_shared<Gemma4UnifiedMultimodalEmbedder>(
                    runtime, config_.vision.output_proj_dims, config_.hidden_size,
                    config_.vision.rms_norm_eps, config_.dtype));
        }

        if (config_.audio.enabled) {
            embed_audio_ = this->bind_child(
                "embed_audio",
                std::make_shared<Gemma4UnifiedAudioProjection>(runtime, config_));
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

void Gemma4UnifiedModel::inject_multimodal_embeddings_(
    infinilm::runtime::Tensor &inputs_embeds,
    const infinilm::InfinilmModel::Input &input,
    global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    const bool has_images = input.pixel_values.has_value() && !input.pixel_values->empty();
    const bool has_audios = input.audio_features.has_value() && !input.audio_features->empty();
    if (!has_images && !has_audios) {
        return;
    }

    if (runtime.isGraphRecording()) {
        throw std::invalid_argument("Gemma4UnifiedModel dynamic multimodal prefill is not graph-recording-qualified");
    }
    if (inputs_embeds->ndim() != 3) {
        throw std::invalid_argument("Gemma4UnifiedModel expects 3D inputs_embeds [batch, seq_len, hidden_size]");
    }
    const size_t batch_size = inputs_embeds->size(0);
    const size_t seq_len = inputs_embeds->size(1);

    // 1. Inject encoder-free image projections and populate visual_token_ranges for sliding layers.
    if (has_images) {
        if (!vision_embedder_ || !embed_vision_) {
            throw std::runtime_error("Gemma4UnifiedModel received pixel_values but vision_config is disabled");
        }
        const auto &pixels = *input.pixel_values;
        if (!input.image_position_ids.has_value() || input.image_position_ids->size() != pixels.size()) {
            throw std::invalid_argument("Gemma4UnifiedModel pixel_values requires matching image_position_ids");
        }
        if (!input.image_bound.has_value() || input.image_bound->size() != pixels.size()) {
            throw std::invalid_argument("Gemma4UnifiedModel pixel_values requires matching image_bound");
        }
        const auto &req_ids_opt = forward_context.mm_metadata.image_req_ids;
        if (req_ids_opt.has_value() && req_ids_opt->size() != pixels.size()) {
            throw std::invalid_argument("Gemma4UnifiedModel image_req_ids length mismatch");
        }

        std::vector<size_t> derived_visual_ranges;
        const size_t cache_pos = forward_context.attn_metadata.first_past_sequence_length.value_or(0);
        for (size_t i = 0; i < pixels.size(); ++i) {
            const size_t req_id = req_ids_opt.has_value() ? req_ids_opt->at(i) : 0;
            if (req_id >= batch_size) {
                throw std::invalid_argument("Gemma4UnifiedModel image_req_id out of batch range");
            }
            const auto bound = read_int_metadata(runtime, input.image_bound->at(i), "image_bound");
            if (bound.size() != 2 || bound[0] < 0 || bound[1] < bound[0]) {
                throw std::invalid_argument("Gemma4UnifiedModel image_bound must be a valid [start, end) pair");
            }
            const size_t start = static_cast<size_t>(bound[0]);
            const size_t end = static_cast<size_t>(bound[1]);
            const size_t span_len = end - start;
            if (end > seq_len) {
                throw std::invalid_argument("Gemma4UnifiedModel image_bound exceeds sequence length");
            }

            auto patch_embeds = vision_embedder_->forward(
                runtime, pixels[i], input.image_position_ids->at(i));
            auto vision_embeds = embed_vision_->forward(runtime, patch_embeds);
            if (vision_embeds->size(0) != span_len) {
                throw std::invalid_argument(
                    "Gemma4UnifiedModel image placeholder span length (" + std::to_string(span_len)
                    + ") does not match projected visual token count ("
                    + std::to_string(vision_embeds->size(0)) + ")");
            }

            if (span_len > 0) {
                auto dst = inputs_embeds->narrow({{0, req_id, 1}, {1, start, span_len}})->squeeze(0);
                dst->copy_from(runtime, vision_embeds);
                derived_visual_ranges.push_back(cache_pos + start);
                derived_visual_ranges.push_back(cache_pos + end);
            }
        }

        if (!forward_context.mm_metadata.visual_token_ranges.has_value()
            || forward_context.mm_metadata.visual_token_ranges->empty()) {
            forward_context.mm_metadata.visual_token_ranges = std::move(derived_visual_ranges);
        }
    }

    // 2. Inject encoder-free audio projections (strictly causal; never added to visual_token_ranges).
    if (has_audios) {
        if (!embed_audio_) {
            throw std::runtime_error("Gemma4UnifiedModel received audio_features but audio_config is disabled");
        }
        const auto &audios = *input.audio_features;
        if (!input.audio_bound.has_value() || input.audio_bound->size() != audios.size()) {
            throw std::invalid_argument("Gemma4UnifiedModel audio_features requires matching audio_bound");
        }
        const auto &req_ids_opt = forward_context.mm_metadata.audio_req_ids;
        if (req_ids_opt.has_value() && req_ids_opt->size() != audios.size()) {
            throw std::invalid_argument("Gemma4UnifiedModel audio_req_ids length mismatch");
        }

        for (size_t i = 0; i < audios.size(); ++i) {
            const size_t req_id = req_ids_opt.has_value() ? req_ids_opt->at(i) : 0;
            if (req_id >= batch_size) {
                throw std::invalid_argument("Gemma4UnifiedModel audio_req_id out of batch range");
            }
            const auto bound = read_int_metadata(runtime, input.audio_bound->at(i), "audio_bound");
            if (bound.size() != 2 || bound[0] < 0 || bound[1] < bound[0]) {
                throw std::invalid_argument("Gemma4UnifiedModel audio_bound must be a valid [start, end) pair");
            }
            const size_t start = static_cast<size_t>(bound[0]);
            const size_t end = static_cast<size_t>(bound[1]);
            const size_t span_len = end - start;
            if (end > seq_len) {
                throw std::invalid_argument("Gemma4UnifiedModel audio_bound exceeds sequence length");
            }

            auto audio_embeds = embed_audio_->forward(runtime, audios[i]);
            if (audio_embeds->size(0) != span_len) {
                throw std::invalid_argument(
                    "Gemma4UnifiedModel audio placeholder span length (" + std::to_string(span_len)
                    + ") does not match projected audio frame count ("
                    + std::to_string(audio_embeds->size(0)) + ")");
            }

            if (span_len > 0) {
                auto dst = inputs_embeds->narrow({{0, req_id, 1}, {1, start, span_len}})->squeeze(0);
                dst->copy_from(runtime, audio_embeds);
            }
        }
    }
}

infinilm::runtime::Tensor Gemma4UnifiedModel::forward(
    const infinilm::InfinilmModel::Input &input,
    global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    if (!input.input_ids.has_value() || !*input.input_ids) {
        throw std::invalid_argument("Gemma4UnifiedModel requires input_ids");
    }
    if (!input.position_ids.has_value() || !*input.position_ids) {
        throw std::invalid_argument("Gemma4UnifiedModel requires position_ids");
    }

    const auto &input_ids = *input.input_ids;
    if (input_ids->ndim() == 2 && input_ids->size(0) != 1) {
        throw std::invalid_argument("Gemma4UnifiedModel currently supports batch_size == 1");
    }
    auto inputs_embeds = language_model_->embed_tokens_scaled(runtime, input_ids);
    inject_multimodal_embeddings_(inputs_embeds, input, forward_context);
    return language_model_->forward_embeds(inputs_embeds, *input.position_ids, forward_context);
}

Gemma4UnifiedForConditionalGeneration::Gemma4UnifiedForConditionalGeneration(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    (void)ep_config;
    models::validate_runtime_construction(model_config, runtime, rank_info);
    if (rank_info.pp_size != 1) {
        throw std::invalid_argument("Gemma4UnifiedForConditionalGeneration currently supports pp_size == 1");
    }

    model_config_ = std::move(model_config);
    config_ = parse_gemma4_unified_config(*model_config_);

    try {
        model_ = this->bind_child(
            "model",
            std::make_shared<Gemma4UnifiedModel>(
                runtime, config_, model_config_, rank_info, attention_backend));

        if (!config_.tie_word_embeddings) {
            lm_head_ = this->bind_child(
                "lm_head",
                std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                    runtime, config_.hidden_size, config_.vocab_size, false, config_.dtype));
        }

        has_device_cast_ = !infini::ops::Cast::active_implementation_indices(runtime.device().type()).empty();
        if (const char *softcap_mode = std::getenv("GEMMA4_UNIFIED_BF16_SOFTCAP_MODE")) {
            use_symmetric_bf16_softcap_ = (std::string(softcap_mode) == "symmetric");
        }

        if (config_.final_logit_softcapping.has_value()) {
            const double cap = *config_.final_logit_softcapping;
            const auto dev = runtime.device().type();
            softcap_inv_half_cap_ = infinilm::runtime::Tensor::empty(runtime, {1}, infinilm::runtime::DataType::kFloat32);
            softcap_two_cap_ = infinilm::runtime::Tensor::empty(runtime, {1}, infinilm::runtime::DataType::kFloat32);
            softcap_neg_cap_ = infinilm::runtime::Tensor::empty(runtime, {1}, infinilm::runtime::DataType::kFloat32);
            infinilm::execution::submit<infini::ops::Fill>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Fill::DefaultConfig(dev),
                softcap_inv_half_cap_, 2.0 / cap, softcap_inv_half_cap_);
            infinilm::execution::submit<infini::ops::Fill>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Fill::DefaultConfig(dev),
                softcap_two_cap_, 2.0 * cap, softcap_two_cap_);
            infinilm::execution::submit<infini::ops::Fill>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Fill::DefaultConfig(dev),
                softcap_neg_cap_, -cap, softcap_neg_cap_);

            if (config_.dtype != infinilm::runtime::DataType::kFloat32) {
                softcap_inv_half_cap_model_ = infinilm::runtime::Tensor::empty(runtime, {1}, config_.dtype);
                softcap_two_cap_model_ = infinilm::runtime::Tensor::empty(runtime, {1}, config_.dtype);
                softcap_neg_cap_model_ = infinilm::runtime::Tensor::empty(runtime, {1}, config_.dtype);
                softcap_cap_model_ = infinilm::runtime::Tensor::empty(runtime, {1}, config_.dtype);
                softcap_neg_one_model_ = infinilm::runtime::Tensor::empty(runtime, {1}, config_.dtype);
                infinilm::execution::submit<infini::ops::Fill>(
                    runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                    infini::ops::Fill::DefaultConfig(dev),
                    softcap_inv_half_cap_model_, 2.0 / cap, softcap_inv_half_cap_model_);
                infinilm::execution::submit<infini::ops::Fill>(
                    runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                    infini::ops::Fill::DefaultConfig(dev),
                    softcap_two_cap_model_, 2.0 * cap, softcap_two_cap_model_);
                infinilm::execution::submit<infini::ops::Fill>(
                    runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                    infini::ops::Fill::DefaultConfig(dev),
                    softcap_neg_cap_model_, -cap, softcap_neg_cap_model_);
                infinilm::execution::submit<infini::ops::Fill>(
                    runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                    infini::ops::Fill::DefaultConfig(dev),
                    softcap_cap_model_, cap, softcap_cap_model_);
                infinilm::execution::submit<infini::ops::Fill>(
                    runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                    infini::ops::Fill::DefaultConfig(dev),
                    softcap_neg_one_model_, -1.0, softcap_neg_one_model_);
            }
        }

        validate_model_checkpoint_contract(config_, state_dict_keys(), state_required_keys());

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

infinilm::runtime::Tensor Gemma4UnifiedForConditionalGeneration::apply_softcap_and_suppress_(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &logits) const {
    const auto dev = runtime.device().type();
    constexpr auto policy = infinilm::execution::RecordingPolicy::DeviceOnly;
    infinilm::runtime::Tensor out = logits;

    if (config_.final_logit_softcapping.has_value()) {
        // Exact identity using Slot 0 ops: cap * tanh(x / cap) = 2*cap * sigmoid(2*x / cap) - cap.
        // Prefer FP32 when logits are already FP32 or the device provides native Cast;
        // on devices without Cast (e.g. MetaX BF16), execute directly in model dtype on device
        // (MetaX Mul/Sigmoid/Add kernels compute internally in FP32).
        const bool is_fp32 = (out->dtype() == infinilm::runtime::DataType::kFloat32);
        infinilm::runtime::Tensor work = out;
        infinilm::runtime::Tensor inv_half_cap = softcap_inv_half_cap_;
        infinilm::runtime::Tensor two_cap = softcap_two_cap_;
        infinilm::runtime::Tensor neg_cap = softcap_neg_cap_;
        bool casted_to_fp32 = false;

        if (!is_fp32) {
            if (has_device_cast_) {
                auto cast_cfg = infini::ops::Cast::DefaultConfig(dev);
                auto fp32_buf = infinilm::runtime::Tensor::empty(runtime, out->shape(), infinilm::runtime::DataType::kFloat32);
                if (infini::ops::Cast::CanMake(
                        cast_cfg,
                        infinilm::execution::detail::view(out),
                        infinilm::execution::detail::view(fp32_buf))
                    && infini::ops::Cast::CanMake(
                        cast_cfg,
                        infinilm::execution::detail::view(fp32_buf),
                        infinilm::execution::detail::view(out))) {
                    infinilm::execution::submit<infini::ops::Cast>(
                        runtime, policy, cast_cfg, out, fp32_buf);
                    INFINILM_TRACE_OP(Cast, fp32_buf);
                    work = std::move(fp32_buf);
                    casted_to_fp32 = true;
                }
            }
            if (!casted_to_fp32) {
                inv_half_cap = softcap_inv_half_cap_model_;
                two_cap = softcap_two_cap_model_;
                neg_cap = softcap_neg_cap_model_;
            }
        }

        // Reuse `work` in-place for elementwise Mul/Sigmoid/Add to avoid allocating
        // extra [B, S, 262144] vocab-sized buffers while preserving exact numerical equivalence.
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, policy, infini::ops::Mul::DefaultConfig(dev),
            work, inv_half_cap, work);
        INFINILM_TRACE_OP(Mul, work);
        if (!is_fp32 && !casted_to_fp32 && use_symmetric_bf16_softcap_) {
            // z = (2 / cap) * x (stored in work); out = cap * (sigmoid(z) - sigmoid(-z)).
            auto buf_neg = infinilm::runtime::Tensor::empty(runtime, work->shape(), work->dtype());
            infinilm::execution::submit<infini::ops::Mul>(
                runtime, policy, infini::ops::Mul::DefaultConfig(dev),
                work, softcap_neg_one_model_, buf_neg);
            INFINILM_TRACE_OP(Mul, buf_neg);
            infinilm::execution::submit<infini::ops::Sigmoid>(
                runtime, policy, infini::ops::Sigmoid::DefaultConfig(dev),
                work, work);
            INFINILM_TRACE_OP(Sigmoid, work);
            infinilm::execution::submit<infini::ops::Sigmoid>(
                runtime, policy, infini::ops::Sigmoid::DefaultConfig(dev),
                buf_neg, buf_neg);
            INFINILM_TRACE_OP(Sigmoid, buf_neg);
            infinilm::execution::submit<infini::ops::Add>(
                runtime, policy, infini::ops::Add::DefaultConfig(dev),
                work, buf_neg, -1.0, work);
            INFINILM_TRACE_OP(Add, work);
            infinilm::execution::submit<infini::ops::Mul>(
                runtime, policy, infini::ops::Mul::DefaultConfig(dev),
                work, softcap_cap_model_, work);
            INFINILM_TRACE_OP(Mul, work);
            out = std::move(work);
        } else {
            infinilm::execution::submit<infini::ops::Sigmoid>(
                runtime, policy, infini::ops::Sigmoid::DefaultConfig(dev),
                work, work);
            INFINILM_TRACE_OP(Sigmoid, work);
            infinilm::execution::submit<infini::ops::Mul>(
                runtime, policy, infini::ops::Mul::DefaultConfig(dev),
                work, two_cap, work);
            INFINILM_TRACE_OP(Mul, work);
            infinilm::execution::submit<infini::ops::Add>(
                runtime, policy, infini::ops::Add::DefaultConfig(dev),
                work, neg_cap, work);
            INFINILM_TRACE_OP(Add, work);
            if (casted_to_fp32) {
                infinilm::execution::submit<infini::ops::Cast>(
                    runtime, policy, infini::ops::Cast::DefaultConfig(dev), work, out);
                INFINILM_TRACE_OP(Cast, out);
            } else {
                out = std::move(work);
            }
        }
    }

    if (!config_.suppress_tokens.empty() && out->ndim() == 3) {
        const size_t vocab = out->size(2);
        const double neg_inf = -std::numeric_limits<double>::infinity();
        for (int64_t tid : config_.suppress_tokens) {
            if (tid >= 0 && static_cast<size_t>(tid) < vocab) {
                auto col = out->narrow({{2, static_cast<size_t>(tid), 1}});
                infinilm::execution::submit<infini::ops::Fill>(
                    runtime, policy, infini::ops::Fill::DefaultConfig(dev), col, neg_inf, col);
            }
        }
    }

    return out;
}

InfinilmModel::Output Gemma4UnifiedForConditionalGeneration::forward(
    const Input &input,
    global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    auto hidden_states = model_->forward(input, forward_context);
    auto lm_head_input = hidden_states;
    if (!input.sample_all_positions && hidden_states->ndim() == 3 && hidden_states->size(1) > 1) {
        lm_head_input = hidden_states->narrow({{1, hidden_states->size(1) - 1, 1}});
        if (!lm_head_input->is_contiguous()) {
            lm_head_input = lm_head_input->contiguous(runtime);
        }
    }

    infinilm::runtime::Tensor logits;
    if (config_.tie_word_embeddings) {
        // Physical zero-copy sharing of embed_tokens.weight (~2.0 GiB saved on C550).
        logits = infinilm::layers::linear::dense_projection(
            runtime, lm_head_input, model_->language_model()->embed_tokens_weight(), std::nullopt);
    } else {
        logits = lm_head_->forward(runtime, lm_head_input);
    }

    logits = apply_softcap_and_suppress_(runtime, logits);
    return {logits, hidden_states};
}

void Gemma4UnifiedForConditionalGeneration::reset_cache(
    const cache::CacheConfig *cache_config,
    global_state::ForwardContext &forward_context,
    backends::AttentionBackend attention_backend,
    const engine::distributed::RankInfo &rank) {
    cache::validate_backend_cache_config(cache_config, attention_backend);
    if (cache_config == nullptr) {
        cache_config_.reset();
        forward_context.kv_cache_vec.clear();
        return;
    }

    auto &runtime = forward_context.require_runtime();
    cache::validate_cache_runtime(runtime, rank);
    if (attention_backend != backends::AttentionBackend::STATIC_ATTN) {
        throw std::invalid_argument(
            "Gemma4UnifiedForConditionalGeneration currently supports STATIC_ATTN (--attn=default)");
    }

    const auto *static_cfg = dynamic_cast<const cache::StaticKVCacheConfig *>(cache_config);
    if (static_cfg == nullptr) {
        throw std::invalid_argument("Gemma4UnifiedForConditionalGeneration requires StaticKVCacheConfig");
    }
    if (static_cfg->max_batch_size() != 1) {
        throw std::invalid_argument(
            "Gemma4UnifiedForConditionalGeneration currently supports static_cache_capacity == 1 (max_batch_size == 1)");
    }

    const size_t requested_len = static_cfg->max_cache_len();
    if (requested_len != 0 && requested_len != std::numeric_limits<infinilm::runtime::Size>::max()
        && requested_len > config_.max_position_embeddings) {
        throw std::invalid_argument("Gemma4UnifiedForConditionalGeneration max_cache_len must not exceed max_position_embeddings");
    }
    const size_t effective_cache_len = (requested_len == 0 || requested_len == std::numeric_limits<infinilm::runtime::Size>::max())
                                         ? config_.max_position_embeddings
                                         : requested_len;
    model_->language_model()->ensure_rope_capacity(runtime, effective_cache_len);

    cache_config_ = cache_config->unique_copy();
    auto &kv_cache_vec = forward_context.kv_cache_vec;
    kv_cache_vec.clear();
    kv_cache_vec.resize(config_.num_hidden_layers);

    const auto kv_dtype = model_config_->get_kv_cache_dtype();
    try {
        for (size_t layer_idx = 0; layer_idx < config_.num_hidden_layers; ++layer_idx) {
            const size_t head_dim = config_.layer_head_dim(layer_idx);
            const size_t kv_heads = config_.layer_num_kv_heads(layer_idx);
            kv_cache_vec[layer_idx] = cache::StaticKVCache::create_layer_kv_cache(
                runtime,
                rank,
                head_dim,
                head_dim,
                kv_heads,
                kv_heads,
                config_.max_position_embeddings,
                kv_dtype,
                *static_cfg);
        }
    } catch (...) {
        kv_cache_vec.clear();
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

} // namespace infinilm::models::gemma4_unified

namespace {
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    gemma4_unified,
    infinilm::models::gemma4_unified::Gemma4UnifiedForConditionalGeneration,
    infinilm::models::gemma4_unified::create_gemma4_unified_model_config);
} // namespace
