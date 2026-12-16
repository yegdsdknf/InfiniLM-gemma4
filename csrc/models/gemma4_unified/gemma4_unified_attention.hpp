#pragma once

#include "../../backends/attention_backends.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/linear/fused_linear.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_unified_config.hpp"
#include "runtime/tensor.hpp"

#include <cstddef>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

namespace infinilm::models::gemma4_unified {

// Fused Q+K column-parallel linear for Gemma 4 full-attention layers (attention_k_eq_v=true),
// preserving exact HF checkpoint keys ("q_proj.weight", "k_proj.weight") with zero extra VRAM.
class Gemma4UnifiedQKParallelLinear : public infinilm::nn::ColumnParallelLinear {
public:
    Gemma4UnifiedQKParallelLinear(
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
        const engine::distributed::RankInfo &rank_info);

    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

    std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor>
    forward_split(infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor &input);

private:
    static size_t kv_replicas_(size_t num_kv_heads, int tp_size);

    size_t num_kv_heads_{0};
    size_t q_out_size_{0};
    size_t k_out_size_{0};
    infinilm::layers::linear::RegisterParamFn register_fn_;
    std::vector<infinilm::quantization::SplitInfo> split_infos_;
};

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

struct Gemma4UnifiedAttentionInputs {
    infinilm::runtime::Tensor position_ids;
    size_t cache_pos;
    size_t total_seq_len;
    size_t required_rope_len;
};

Gemma4UnifiedAttentionInputs prepare_gemma4_unified_attention_inputs(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &position_ids,
    size_t seq_len,
    size_t max_position_embeddings,
    const global_state::AttentionMetadata &attn_meta);

class Gemma4UnifiedAttention : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedAttention(infinilm::runtime::Runtime &runtime,
                           const Gemma4UnifiedConfig &config,
                           const std::shared_ptr<infinilm::config::ModelConfig> &raw_model_config,
                           size_t layer_idx,
                           const engine::distributed::RankInfo &rank_info,
                           backends::AttentionBackend attention_backend,
                           std::shared_ptr<Gemma4UnifiedRopeTable> rope_table);

    std::vector<std::shared_ptr<infinilm::weights::ModelWeights>> loading_children() const override {
        auto result = ModelWeights::loading_children();
        if (qkv_proj_) {
            result.push_back(qkv_proj_);
        }
        if (qk_proj_) {
            result.push_back(qk_proj_);
        }
        return result;
    }

    infinilm::runtime::Tensor forward(
        const infinilm::runtime::Tensor &position_ids,
        const infinilm::runtime::Tensor &hidden_states,
        global_state::ForwardContext &forward_context) const;

    infinilm::runtime::Tensor build_attention_mask(
        infinilm::runtime::Runtime &runtime,
        size_t seq_len,
        size_t kv_len,
        size_t cache_pos,
        size_t kv_start,
        infinilm::runtime::DataType dtype,
        const global_state::MultiModalMetadata &mm_metadata) const;

    bool is_sliding() const { return is_sliding_; }
    bool uses_k_eq_v() const { return use_k_eq_v_; }
    size_t head_dim() const { return head_dim_; }
    size_t num_attention_heads() const { return num_attention_heads_; }
    size_t num_key_value_heads() const { return num_key_value_heads_; }
    size_t kv_window_start(size_t cache_pos) const;

private:
    friend class Gemma4UnifiedDecoderLayer;

    infinilm::runtime::Tensor forward_prepared(
        const Gemma4UnifiedAttentionInputs &inputs,
        const infinilm::runtime::Tensor &hidden_states,
        global_state::ForwardContext &forward_context,
        const infinilm::runtime::Tensor *precomputed_mask) const;

    infinilm::runtime::Tensor apply_unweighted_v_norm_(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &v) const;

    size_t layer_idx_{0};
    size_t hidden_size_{0};
    size_t head_dim_{0};
    size_t num_attention_heads_{0};
    size_t num_key_value_heads_{0};
    size_t sliding_window_{1024};
    size_t max_position_embeddings_;
    double rms_norm_eps_{1e-6};
    bool is_sliding_{true};
    bool use_k_eq_v_{false};
    std::string use_bidirectional_attention_{"vision"};
    backends::AttentionBackend attention_backend_{backends::AttentionBackend::STATIC_ATTN};

    std::shared_ptr<infinilm::layers::linear::QKVParallelLinear> qkv_proj_;
    std::shared_ptr<Gemma4UnifiedQKParallelLinear> qk_proj_;
    std::shared_ptr<infinilm::layers::linear::RowParallelLinear> o_proj_;
    std::shared_ptr<infinilm::layers::RMSNorm> q_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> k_norm_;
    infinilm::runtime::Tensor v_norm_ones_;
    infinilm::runtime::Tensor kv_scale_dummy_;
    mutable bool fused_decode_checked_{false};
    mutable bool fused_decode_supported_{false};
    mutable size_t fused_decode_cache_len_{0};
    mutable infinilm::runtime::DataType fused_decode_dtype_{infinilm::runtime::DataType::kFloat32};
    mutable bool fused_decode_has_block_table_{false};
    std::shared_ptr<Gemma4UnifiedRopeTable> rope_table_;
};

} // namespace infinilm::models::gemma4_unified
