#pragma once

#include "../../backends/attention_backends.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_unified_config.hpp"
#include "runtime/tensor.hpp"

#include <cstddef>
#include <memory>
#include <mutex>

namespace infinilm::models::gemma4_unified {

// FP32 cos/sin cache table supporting both standard RoPE (sliding layers)
// and Gemma 4 proportional RoPE (full layers: inv_freq denominator = head_dim,
// unrotated upper frequencies padded with cos=1, sin=0).
class Gemma4UnifiedRopeTable {
public:
    Gemma4UnifiedRopeTable(infinilm::runtime::Runtime &runtime,
                           size_t head_dim,
                           size_t max_position_embeddings,
                           const Gemma4UnifiedRopeSpec &spec,
                           size_t initial_capacity = 8192);

    void ensure_capacity(infinilm::runtime::Runtime &runtime, size_t required_length);

    infinilm::runtime::Tensor cos_sin_cache() const { return cos_sin_cache_; }
    size_t head_dim() const { return head_dim_; }
    size_t capacity() const { return capacity_; }

private:
    void rebuild_(infinilm::runtime::Runtime &runtime, size_t new_capacity);

    size_t head_dim_{0};
    size_t max_position_embeddings_{0};
    Gemma4UnifiedRopeSpec spec_;
    size_t capacity_{0};
    infinilm::runtime::Tensor cos_sin_cache_;
};

class Gemma4UnifiedAttention : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedAttention(infinilm::runtime::Runtime &runtime,
                           const Gemma4UnifiedConfig &config,
                           const std::shared_ptr<infinilm::config::ModelConfig> &raw_model_config,
                           size_t layer_idx,
                           const engine::distributed::RankInfo &rank_info,
                           backends::AttentionBackend attention_backend,
                           std::shared_ptr<Gemma4UnifiedRopeTable> rope_table);

    infinilm::runtime::Tensor forward(
        const infinilm::runtime::Tensor &position_ids,
        const infinilm::runtime::Tensor &hidden_states,
        global_state::ForwardContext &forward_context) const;

    bool is_sliding() const { return is_sliding_; }
    bool uses_k_eq_v() const { return use_k_eq_v_; }
    size_t head_dim() const { return head_dim_; }
    size_t num_attention_heads() const { return num_attention_heads_; }
    size_t num_key_value_heads() const { return num_key_value_heads_; }

private:
    infinilm::runtime::Tensor apply_unweighted_v_norm_(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &v) const;

    infinilm::runtime::Tensor build_attention_mask_(
        infinilm::runtime::Runtime &runtime,
        size_t seq_len,
        size_t kv_len,
        size_t cache_pos,
        size_t kv_start,
        infinilm::runtime::DataType dtype,
        const global_state::MultiModalMetadata &mm_metadata) const;

    size_t layer_idx_{0};
    size_t hidden_size_{0};
    size_t head_dim_{0};
    size_t num_attention_heads_{0};
    size_t num_key_value_heads_{0};
    size_t sliding_window_{1024};
    double rms_norm_eps_{1e-6};
    bool is_sliding_{true};
    bool use_k_eq_v_{false};
    std::string use_bidirectional_attention_{"vision"};
    backends::AttentionBackend attention_backend_{backends::AttentionBackend::STATIC_ATTN};

    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> q_proj_;
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> k_proj_;
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> v_proj_;
    std::shared_ptr<infinilm::layers::linear::RowParallelLinear> o_proj_;
    std::shared_ptr<infinilm::layers::RMSNorm> q_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> k_norm_;
    infinilm::runtime::Tensor v_norm_ones_;
    std::shared_ptr<Gemma4UnifiedRopeTable> rope_table_;
};

} // namespace infinilm::models::gemma4_unified
