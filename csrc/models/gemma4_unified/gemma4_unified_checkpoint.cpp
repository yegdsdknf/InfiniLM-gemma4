#include "gemma4_unified_config.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace infinilm::models::gemma4_unified {

std::unordered_map<std::string, CheckpointTensorSpec> expected_checkpoint_specs(
    const Gemma4UnifiedConfig &config) {
    std::unordered_map<std::string, CheckpointTensorSpec> specs;

    specs.emplace("model.language_model.embed_tokens.weight",
                  CheckpointTensorSpec{{config.vocab_size, config.hidden_size}, true});
    specs.emplace("model.language_model.norm.weight",
                  CheckpointTensorSpec{{config.hidden_size}, true});

    for (size_t layer_idx = 0; layer_idx < config.num_hidden_layers; ++layer_idx) {
        const std::string prefix = "model.language_model.layers." + std::to_string(layer_idx) + ".";
        const size_t head_dim = config.layer_head_dim(layer_idx);
        const size_t kv_heads = config.layer_num_kv_heads(layer_idx);
        const size_t q_dim = config.num_attention_heads * head_dim;
        const size_t kv_dim = kv_heads * head_dim;
        const bool k_eq_v = config.layer_uses_k_eq_v(layer_idx);

        specs.emplace(prefix + "input_layernorm.weight", CheckpointTensorSpec{{config.hidden_size}, true});
        specs.emplace(prefix + "post_attention_layernorm.weight", CheckpointTensorSpec{{config.hidden_size}, true});
        specs.emplace(prefix + "pre_feedforward_layernorm.weight", CheckpointTensorSpec{{config.hidden_size}, true});
        specs.emplace(prefix + "post_feedforward_layernorm.weight", CheckpointTensorSpec{{config.hidden_size}, true});
        specs.emplace(prefix + "layer_scalar", CheckpointTensorSpec{{1}, true});

        specs.emplace(prefix + "self_attn.q_proj.weight", CheckpointTensorSpec{{q_dim, config.hidden_size}, true});
        specs.emplace(prefix + "self_attn.k_proj.weight", CheckpointTensorSpec{{kv_dim, config.hidden_size}, true});
        if (!k_eq_v) {
            specs.emplace(prefix + "self_attn.v_proj.weight", CheckpointTensorSpec{{kv_dim, config.hidden_size}, true});
        }
        specs.emplace(prefix + "self_attn.o_proj.weight", CheckpointTensorSpec{{config.hidden_size, q_dim}, true});
        if (config.attention_bias) {
            specs.emplace(prefix + "self_attn.q_proj.bias", CheckpointTensorSpec{{q_dim}, true});
            specs.emplace(prefix + "self_attn.k_proj.bias", CheckpointTensorSpec{{kv_dim}, true});
            if (!k_eq_v) {
                specs.emplace(prefix + "self_attn.v_proj.bias", CheckpointTensorSpec{{kv_dim}, true});
            }
            specs.emplace(prefix + "self_attn.o_proj.bias", CheckpointTensorSpec{{config.hidden_size}, true});
        }
        specs.emplace(prefix + "self_attn.q_norm.weight", CheckpointTensorSpec{{head_dim}, true});
        specs.emplace(prefix + "self_attn.k_norm.weight", CheckpointTensorSpec{{head_dim}, true});

        specs.emplace(prefix + "mlp.gate_proj.weight", CheckpointTensorSpec{{config.intermediate_size, config.hidden_size}, true});
        specs.emplace(prefix + "mlp.up_proj.weight", CheckpointTensorSpec{{config.intermediate_size, config.hidden_size}, true});
        specs.emplace(prefix + "mlp.down_proj.weight", CheckpointTensorSpec{{config.hidden_size, config.intermediate_size}, true});
    }

    if (config.vision.enabled) {
        const size_t patch_dim = config.vision.raw_patch_dim();
        const size_t mm_dim = config.vision.mm_embed_dim;
        specs.emplace("model.vision_embedder.patch_ln1.weight", CheckpointTensorSpec{{patch_dim}, true});
        specs.emplace("model.vision_embedder.patch_ln1.bias", CheckpointTensorSpec{{patch_dim}, true});
        specs.emplace("model.vision_embedder.patch_dense.weight", CheckpointTensorSpec{{mm_dim, patch_dim}, true});
        specs.emplace("model.vision_embedder.patch_dense.bias", CheckpointTensorSpec{{mm_dim}, true});
        specs.emplace("model.vision_embedder.patch_ln2.weight", CheckpointTensorSpec{{mm_dim}, true});
        specs.emplace("model.vision_embedder.patch_ln2.bias", CheckpointTensorSpec{{mm_dim}, true});
        specs.emplace("model.vision_embedder.pos_embedding",
                      CheckpointTensorSpec{{config.vision.mm_posemb_size, 2, mm_dim}, true});
        specs.emplace("model.vision_embedder.pos_norm.weight", CheckpointTensorSpec{{mm_dim}, true});
        specs.emplace("model.vision_embedder.pos_norm.bias", CheckpointTensorSpec{{mm_dim}, true});
        specs.emplace("model.embed_vision.embedding_projection.weight",
                      CheckpointTensorSpec{{config.hidden_size, config.vision.output_proj_dims}, true});
    }

    if (config.audio.enabled) {
        specs.emplace("model.embed_audio.embedding_projection.weight",
                      CheckpointTensorSpec{{config.hidden_size, config.audio.output_proj_dims}, true});
    }

    if (!config.tie_word_embeddings) {
        specs.emplace("lm_head.weight", CheckpointTensorSpec{{config.vocab_size, config.hidden_size}, true});
    }

    return specs;
}

void validate_model_checkpoint_contract(
    const Gemma4UnifiedConfig &config,
    const std::vector<std::string> &state_dict_keys,
    const std::vector<std::string> &required_keys) {
    const auto expected = expected_checkpoint_specs(config);
    const std::unordered_set<std::string> actual_set(state_dict_keys.begin(), state_dict_keys.end());
    const std::unordered_set<std::string> required_set(required_keys.begin(), required_keys.end());

    for (const auto &[name, spec] : expected) {
        if (!actual_set.count(name)) {
            throw std::logic_error("gemma4_unified model missing expected parameter binding: " + name);
        }
        if (spec.required && !required_set.count(name)) {
            throw std::logic_error("gemma4_unified parameter binding must be checkpoint-required: " + name);
        }
    }
    for (const auto &name : state_dict_keys) {
        if (!expected.count(name)) {
            throw std::logic_error("gemma4_unified model registered unexpected parameter binding: " + name);
        }
    }
}

} // namespace infinilm::models::gemma4_unified
