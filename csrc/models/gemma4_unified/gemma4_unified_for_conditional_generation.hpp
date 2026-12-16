#pragma once

#include "../../backends/attention_backends.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../../weights/weights.hpp"
#include "../infinilm_model.hpp"
#include "gemma4_unified_audio_projection.hpp"
#include "gemma4_unified_config.hpp"
#include "gemma4_unified_image_projection.hpp"
#include "gemma4_unified_text.hpp"
#include "runtime/tensor.hpp"

#include <memory>

namespace infinilm::models::gemma4_unified {

class Gemma4UnifiedModel : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedModel(infinilm::runtime::Runtime &runtime,
                       const Gemma4UnifiedConfig &config,
                       const std::shared_ptr<infinilm::config::ModelConfig> &raw_model_config,
                       const engine::distributed::RankInfo &rank_info,
                       backends::AttentionBackend attention_backend);

    infinilm::runtime::Tensor forward(const infinilm::InfinilmModel::Input &input,
                                      global_state::ForwardContext &forward_context) const;

    const std::shared_ptr<Gemma4UnifiedTextModel> &language_model() const { return language_model_; }

private:
    void inject_multimodal_embeddings_(infinilm::runtime::Tensor &inputs_embeds,
                                       const infinilm::InfinilmModel::Input &input,
                                       global_state::ForwardContext &forward_context) const;

    Gemma4UnifiedConfig config_;
    std::shared_ptr<Gemma4UnifiedTextModel> language_model_;
    std::shared_ptr<Gemma4UnifiedImageProjection> vision_embedder_;
    std::shared_ptr<Gemma4UnifiedMultimodalEmbedder> embed_vision_;
    std::shared_ptr<Gemma4UnifiedAudioProjection> embed_audio_;
};

class Gemma4UnifiedForConditionalGeneration : public InfinilmModel {
public:
    Gemma4UnifiedForConditionalGeneration(
        infinilm::runtime::Runtime &runtime,
        std::shared_ptr<infinilm::config::ModelConfig> model_config,
        const engine::distributed::RankInfo &rank_info,
        backends::AttentionBackend attention_backend,
        const layers::moe::EPConfig &ep_config);

    Output forward(const Input &input,
                   global_state::ForwardContext &forward_context) const override;

    void reset_cache(const cache::CacheConfig *cache_config,
                     global_state::ForwardContext &forward_context,
                     backends::AttentionBackend attention_backend,
                     const engine::distributed::RankInfo &rank) override;

    bool supports_kv_only_prepare() const override { return true; }

    size_t kv_cache_head_dim(size_t layer_idx) const override {
        return config_.layer_head_dim(layer_idx);
    }

private:
    infinilm::runtime::Tensor apply_softcap_and_suppress_(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &logits) const;

    Gemma4UnifiedConfig config_;
    std::shared_ptr<Gemma4UnifiedModel> model_;
    // Allocated only when tie_word_embeddings == false; otherwise shares embed_tokens storage directly.
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> lm_head_;

    // Device-side constants for final_logit_softcapping:
    // Standard:  cap * tanh(x / cap) = (2 * cap) * sigmoid((2 / cap) * x) - cap
    // Symmetric: cap * tanh(x / cap) = cap * (sigmoid(z) - sigmoid(-z)), z = (2 / cap) * x
    // FP32 constants are used whenever logits are FP32 or device supports Cast;
    // model-dtype constants are used on devices without native Cast (e.g. MetaX BF16).
    bool has_device_cast_{false};
    bool use_symmetric_bf16_softcap_{false};
    infinilm::runtime::Tensor softcap_inv_half_cap_;
    infinilm::runtime::Tensor softcap_two_cap_;
    infinilm::runtime::Tensor softcap_neg_cap_;
    infinilm::runtime::Tensor softcap_inv_half_cap_model_;
    infinilm::runtime::Tensor softcap_two_cap_model_;
    infinilm::runtime::Tensor softcap_neg_cap_model_;
    infinilm::runtime::Tensor softcap_cap_model_;
    infinilm::runtime::Tensor softcap_neg_one_model_;
};

} // namespace infinilm::models::gemma4_unified
