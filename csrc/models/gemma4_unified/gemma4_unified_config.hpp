#pragma once

#include "../../config/model_config.hpp"
#include "runtime/dtype.hpp"
#include "runtime/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace infinilm::models::gemma4_unified {

struct Gemma4UnifiedRopeSpec {
    double rope_theta{10000.0};
    double partial_rotary_factor{1.0};
    std::string rope_type{"default"};
};

struct Gemma4UnifiedVisionConfig {
    bool enabled{false};
    size_t patch_size{16};
    size_t pooling_kernel_size{3};
    size_t model_patch_size{48};
    size_t mm_embed_dim{3840};
    size_t mm_posemb_size{1120};
    size_t output_proj_dims{3840};
    size_t num_soft_tokens{280};
    double rms_norm_eps{1e-6};
    double layer_norm_eps{1e-5};

    size_t raw_patch_dim() const {
        return model_patch_size * model_patch_size * 3;
    }
};

struct Gemma4UnifiedAudioConfig {
    bool enabled{false};
    size_t audio_embed_dim{640};
    size_t audio_samples_per_token{640};
    size_t output_proj_dims{640};
    double rms_norm_eps{1e-6};
};

struct Gemma4UnifiedConfig {
    // Top-level multimodal token IDs.
    int64_t image_token_id{258880};
    int64_t audio_token_id{258881};
    int64_t video_token_id{258884};
    int64_t boi_token_id{255999};
    int64_t eoi_token_id{258882};
    int64_t boa_token_id{256000};
    int64_t eoa_token_index{258883};
    std::vector<int64_t> suppress_tokens{258883, 258882};

    // Text backbone geometry.
    size_t vocab_size{262144};
    size_t hidden_size{3840};
    size_t intermediate_size{15360};
    size_t num_hidden_layers{48};
    size_t num_attention_heads{16};
    size_t num_key_value_heads{8};
    size_t num_global_key_value_heads{1};
    size_t head_dim{256};
    size_t global_head_dim{512};
    size_t sliding_window{1024};
    size_t max_position_embeddings{262144};
    size_t num_kv_shared_layers{0};
    double rms_norm_eps{1e-6};
    std::optional<double> final_logit_softcapping{30.0};
    bool attention_bias{false};
    bool attention_k_eq_v{true};
    bool tie_word_embeddings{true};
    std::string hidden_activation{"gelu_pytorch_tanh"};
    std::string use_bidirectional_attention{"vision"};
    std::vector<std::string> layer_types;
    Gemma4UnifiedRopeSpec sliding_rope{10000.0, 1.0, "default"};
    Gemma4UnifiedRopeSpec full_rope{1000000.0, 0.25, "proportional"};
    infinilm::runtime::DataType dtype{infinilm::runtime::DataType::kBFloat16};

    // Encoder-free modality projection configs.
    Gemma4UnifiedVisionConfig vision;
    Gemma4UnifiedAudioConfig audio;

    bool is_sliding_layer(size_t layer_idx) const;
    bool is_full_layer(size_t layer_idx) const;
    bool layer_uses_k_eq_v(size_t layer_idx) const;
    size_t layer_head_dim(size_t layer_idx) const;
    size_t layer_num_kv_heads(size_t layer_idx) const;
    const Gemma4UnifiedRopeSpec &layer_rope(size_t layer_idx) const;
};

struct CheckpointTensorSpec {
    infinilm::runtime::Shape shape;
    bool required{true};
};

Gemma4UnifiedConfig parse_gemma4_unified_config(const infinilm::config::ModelConfig &model_config);

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_unified_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config);

std::unordered_map<std::string, CheckpointTensorSpec> expected_checkpoint_specs(
    const Gemma4UnifiedConfig &config);

void validate_model_checkpoint_contract(
    const Gemma4UnifiedConfig &config,
    const std::vector<std::string> &state_dict_keys,
    const std::vector<std::string> &required_keys);

} // namespace infinilm::models::gemma4_unified
