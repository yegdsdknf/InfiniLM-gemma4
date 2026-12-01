#include "gemma4_unified_text.hpp"

#include "../../execution/submit.hpp"
#include "../models_registry.hpp"
#include "runtime/runtime.hpp"

#include <base/add.h>
#include <base/fill.h>
#include <base/gelu.h>
#include <base/mul.h>
#include <cmath>
#include <stdexcept>
#include <string>

namespace infinilm::models::gemma4_unified {

Gemma4UnifiedMLP::Gemma4UnifiedMLP(
    infinilm::runtime::Runtime &runtime,
    const Gemma4UnifiedConfig &config,
    const std::shared_ptr<infinilm::config::ModelConfig> &raw_model_config,
    const engine::distributed::RankInfo &rank_info)
    : gelu_approximate_(config.hidden_activation == "gelu_pytorch_tanh" ? "tanh" : "none") {
    models::validate_runtime_construction(raw_model_config, runtime, rank_info);
    const auto dtype = config.dtype;
    auto quantization = raw_model_config->get_quantization_method();

    gate_proj_ = this->bind_child(
        "gate_proj",
        std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
            runtime, config.hidden_size, config.intermediate_size,
            quantization, false, dtype, rank_info.tp_rank, rank_info.tp_size));
    up_proj_ = this->bind_child(
        "up_proj",
        std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
            runtime, config.hidden_size, config.intermediate_size,
            quantization, false, dtype, rank_info.tp_rank, rank_info.tp_size));
    down_proj_ = this->bind_child(
        "down_proj",
        std::make_shared<infinilm::layers::linear::RowParallelLinear>(
            runtime, config.intermediate_size, config.hidden_size,
            quantization, false, dtype, rank_info.tp_rank, rank_info.tp_size,
            rank_info.comm));
}

infinilm::runtime::Tensor Gemma4UnifiedMLP::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
    auto x = hidden_states;
    auto gate = gate_proj_->forward(runtime, x);
    auto up = up_proj_->forward(runtime, x);

    const auto dev = runtime.device().type();
    auto activated = infinilm::runtime::Tensor::empty(runtime, gate->shape(), gate->dtype());
    infinilm::execution::submit<infini::ops::Gelu>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Gelu::DefaultConfig(dev),
        gate, gelu_approximate_, activated);
    INFINILM_TRACE_OP(Gelu, activated);

    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Mul::DefaultConfig(dev),
        activated, up, activated);
    INFINILM_TRACE_OP(Mul, activated);

    return down_proj_->forward(runtime, activated);
}

Gemma4UnifiedDecoderLayer::Gemma4UnifiedDecoderLayer(
    infinilm::runtime::Runtime &runtime,
    const Gemma4UnifiedConfig &config,
    const std::shared_ptr<infinilm::config::ModelConfig> &raw_model_config,
    size_t layer_idx,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    std::shared_ptr<Gemma4UnifiedRopeTable> rope_table) {
    models::validate_runtime_construction(raw_model_config, runtime, rank_info);
    const auto dtype = config.dtype;

    input_layernorm_ = this->bind_child(
        "input_layernorm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, config.hidden_size, config.rms_norm_eps, dtype));
    self_attn_ = this->bind_child(
        "self_attn",
        std::make_shared<Gemma4UnifiedAttention>(
            runtime, config, raw_model_config, layer_idx, rank_info, attention_backend, std::move(rope_table)));
    post_attention_layernorm_ = this->bind_child(
        "post_attention_layernorm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, config.hidden_size, config.rms_norm_eps, dtype));
    pre_feedforward_layernorm_ = this->bind_child(
        "pre_feedforward_layernorm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, config.hidden_size, config.rms_norm_eps, dtype));
    mlp_ = this->bind_child(
        "mlp",
        std::make_shared<Gemma4UnifiedMLP>(runtime, config, raw_model_config, rank_info));
    post_feedforward_layernorm_ = this->bind_child(
        "post_feedforward_layernorm",
        std::make_shared<infinilm::layers::RMSNorm>(runtime, config.hidden_size, config.rms_norm_eps, dtype));

    layer_scalar_ = infinilm::weights::Weight(runtime, {1}, dtype);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Fill::DefaultConfig(runtime.device().type()),
        layer_scalar_.tensor(), 1.0, layer_scalar_.tensor());
    this->bind_weight("layer_scalar", layer_scalar_);
}

infinilm::runtime::Tensor Gemma4UnifiedDecoderLayer::forward(
    const infinilm::runtime::Tensor &position_ids,
    const infinilm::runtime::Tensor &hidden_states,
    global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    const auto dev = runtime.device().type();

    // 1. Self-Attention sub-block: residual + post_attention_layernorm(self_attn(input_layernorm(x)))
    auto attn_in = input_layernorm_->forward(runtime, hidden_states);
    auto attn_out = self_attn_->forward(position_ids, attn_in, forward_context);
    attn_out = post_attention_layernorm_->forward(runtime, attn_out);
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(dev), hidden_states, attn_out, attn_out);
    INFINILM_TRACE_OP(Add, attn_out);

    // 2. Feed-Forward sub-block: residual + post_feedforward_layernorm(mlp(pre_feedforward_layernorm(x)))
    auto mlp_in = pre_feedforward_layernorm_->forward(runtime, attn_out);
    auto mlp_out = mlp_->forward(runtime, mlp_in);
    mlp_out = post_feedforward_layernorm_->forward(runtime, mlp_out);
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(dev), attn_out, mlp_out, mlp_out);
    INFINILM_TRACE_OP(Add, mlp_out);

    // 3. Per-layer scalar modulation: hidden_states *= layer_scalar
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Mul::DefaultConfig(dev), mlp_out, layer_scalar_.tensor(), mlp_out);
    INFINILM_TRACE_OP(Mul, mlp_out);

    return mlp_out;
}

Gemma4UnifiedTextModel::Gemma4UnifiedTextModel(
    infinilm::runtime::Runtime &runtime,
    const Gemma4UnifiedConfig &config,
    const std::shared_ptr<infinilm::config::ModelConfig> &raw_model_config,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend) {
    models::validate_runtime_construction(raw_model_config, runtime, rank_info);
    if (rank_info.pp_size != 1) {
        throw std::invalid_argument("Gemma4UnifiedTextModel currently supports pp_size == 1");
    }

    const auto dtype = config.dtype;
    try {
        embed_tokens_ = this->bind_child(
            "embed_tokens",
            std::make_shared<infinilm::layers::Embedding>(
                runtime, config.vocab_size, config.hidden_size, std::nullopt, dtype));

        embed_scale_ = infinilm::runtime::Tensor::empty(runtime, {1}, dtype);
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Fill::DefaultConfig(runtime.device().type()),
            embed_scale_, std::sqrt(static_cast<double>(config.hidden_size)), embed_scale_);

        sliding_rope_table_ = std::make_shared<Gemma4UnifiedRopeTable>(
            runtime, config.head_dim, config.max_position_embeddings, config.sliding_rope);
        full_rope_table_ = std::make_shared<Gemma4UnifiedRopeTable>(
            runtime, config.global_head_dim, config.max_position_embeddings, config.full_rope);

        layers_.reserve(config.num_hidden_layers);
        for (size_t layer_idx = 0; layer_idx < config.num_hidden_layers; ++layer_idx) {
            auto rope_table = config.is_full_layer(layer_idx) ? full_rope_table_ : sliding_rope_table_;
            auto layer = this->bind_child(
                "layers." + std::to_string(layer_idx),
                std::make_shared<Gemma4UnifiedDecoderLayer>(
                    runtime, config, raw_model_config, layer_idx, rank_info,
                    attention_backend, std::move(rope_table)));
            layers_.push_back(std::move(layer));
        }

        norm_ = this->bind_child(
            "norm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, config.hidden_size, config.rms_norm_eps, dtype));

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

infinilm::runtime::Tensor Gemma4UnifiedTextModel::embed_tokens_scaled(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input_ids) const {
    auto embeds = embed_tokens_->forward(runtime, input_ids);
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Mul::DefaultConfig(runtime.device().type()),
        embeds, embed_scale_, embeds);
    INFINILM_TRACE_OP(Mul, embeds);
    return embeds;
}

infinilm::runtime::Tensor Gemma4UnifiedTextModel::forward_embeds(
    const infinilm::runtime::Tensor &inputs_embeds,
    const infinilm::runtime::Tensor &position_ids,
    global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    auto hidden_states = inputs_embeds;
    for (const auto &layer : layers_) {
        hidden_states = layer->forward(position_ids, hidden_states, forward_context);
    }
    return norm_->forward(runtime, hidden_states);
}

} // namespace infinilm::models::gemma4_unified
