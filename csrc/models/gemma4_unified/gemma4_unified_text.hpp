#pragma once

#include "../../backends/attention_backends.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/embedding/embedding.hpp"
#include "../../layers/linear/fused_linear.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_unified_attention.hpp"
#include "gemma4_unified_config.hpp"
#include "runtime/tensor.hpp"

#include <memory>
#include <string>
#include <vector>

namespace infinilm::models::gemma4_unified {

class Gemma4UnifiedMLP : public infinilm::weights::ModelWeights {
public:
    std::vector<std::shared_ptr<infinilm::weights::ModelWeights>> loading_children() const override {
        auto result = ModelWeights::loading_children();
        if (gate_up_proj_) {
            result.push_back(gate_up_proj_);
        }
        return result;
    }

    Gemma4UnifiedMLP(infinilm::runtime::Runtime &runtime,
                     const Gemma4UnifiedConfig &config,
                     const std::shared_ptr<infinilm::config::ModelConfig> &raw_model_config,
                     const engine::distributed::RankInfo &rank_info);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states) const;

private:
    std::string gelu_approximate_{"tanh"};
    std::shared_ptr<infinilm::layers::linear::GateUpParallelLinear> gate_up_proj_;
    std::shared_ptr<infinilm::layers::linear::RowParallelLinear> down_proj_;
};

class Gemma4UnifiedDecoderLayer : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedDecoderLayer(infinilm::runtime::Runtime &runtime,
                              const Gemma4UnifiedConfig &config,
                              const std::shared_ptr<infinilm::config::ModelConfig> &raw_model_config,
                              size_t layer_idx,
                              const engine::distributed::RankInfo &rank_info,
                              backends::AttentionBackend attention_backend,
                              std::shared_ptr<Gemma4UnifiedRopeTable> rope_table);

    infinilm::runtime::Tensor forward(
        const Gemma4UnifiedAttentionInputs &attention_inputs,
        const infinilm::runtime::Tensor &hidden_states,
        global_state::ForwardContext &forward_context,
        const infinilm::runtime::Tensor *precomputed_mask = nullptr) const;

    bool is_sliding() const { return self_attn_->is_sliding(); }
    const std::shared_ptr<Gemma4UnifiedAttention> &self_attn() const { return self_attn_; }

private:
    std::shared_ptr<infinilm::layers::RMSNorm> input_layernorm_;
    std::shared_ptr<Gemma4UnifiedAttention> self_attn_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_attention_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_feedforward_layernorm_;
    std::shared_ptr<Gemma4UnifiedMLP> mlp_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_;
    infinilm::weights::Weight layer_scalar_;
};

class Gemma4UnifiedTextModel : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedTextModel(infinilm::runtime::Runtime &runtime,
                           const Gemma4UnifiedConfig &config,
                           const std::shared_ptr<infinilm::config::ModelConfig> &raw_model_config,
                           const engine::distributed::RankInfo &rank_info,
                           backends::AttentionBackend attention_backend);

    infinilm::runtime::Tensor embed_tokens_scaled(infinilm::runtime::Runtime &runtime,
                                                  const infinilm::runtime::Tensor &input_ids) const;

    infinilm::runtime::Tensor forward_embeds(const infinilm::runtime::Tensor &inputs_embeds,
                                             const infinilm::runtime::Tensor &position_ids,
                                             global_state::ForwardContext &forward_context) const;

    infinilm::runtime::Tensor embed_tokens_weight() const { return embed_tokens_->weight(); }

    void ensure_rope_capacity(infinilm::runtime::Runtime &runtime, size_t required_length) const {
        sliding_rope_table_->ensure_capacity(runtime, required_length);
        full_rope_table_->ensure_capacity(runtime, required_length);
    }

private:
    size_t max_position_embeddings_;
    std::shared_ptr<infinilm::layers::Embedding> embed_tokens_;
    infinilm::runtime::Tensor embed_scale_;
    std::shared_ptr<Gemma4UnifiedRopeTable> sliding_rope_table_;
    std::shared_ptr<Gemma4UnifiedRopeTable> full_rope_table_;
    std::vector<std::shared_ptr<Gemma4UnifiedDecoderLayer>> layers_;
    std::shared_ptr<Gemma4UnifiedDecoderLayer> first_sliding_layer_;
    std::shared_ptr<Gemma4UnifiedDecoderLayer> first_full_layer_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_;
};

} // namespace infinilm::models::gemma4_unified
