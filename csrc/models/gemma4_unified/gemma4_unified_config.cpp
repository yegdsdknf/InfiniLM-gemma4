#include "gemma4_unified_config.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace infinilm::models::gemma4_unified {

namespace {

size_t require_positive_size(const nlohmann::json &obj, const char *key, const char *scope) {
    if (!obj.contains(key) || obj.at(key).is_null()) {
        throw std::invalid_argument(std::string("gemma4_unified ") + scope + " missing required key '" + key + "'");
    }
    const int64_t val = obj.at(key).get<int64_t>();
    if (val <= 0) {
        throw std::invalid_argument(std::string("gemma4_unified ") + scope + " requires positive '" + key + "'");
    }
    return static_cast<size_t>(val);
}

size_t optional_positive_size(const nlohmann::json &obj, const char *key, size_t fallback, const char *scope) {
    if (!obj.contains(key) || obj.at(key).is_null()) {
        return fallback;
    }
    const int64_t val = obj.at(key).get<int64_t>();
    if (val <= 0) {
        throw std::invalid_argument(std::string("gemma4_unified ") + scope + " requires positive '" + key + "'");
    }
    return static_cast<size_t>(val);
}

double optional_positive_double(const nlohmann::json &obj, const char *key, double fallback, const char *scope) {
    if (!obj.contains(key) || obj.at(key).is_null()) {
        return fallback;
    }
    const double val = obj.at(key).get<double>();
    if (!std::isfinite(val) || val <= 0.0) {
        throw std::invalid_argument(std::string("gemma4_unified ") + scope + " requires finite positive '" + key + "'");
    }
    return val;
}

Gemma4UnifiedRopeSpec parse_rope_spec(const nlohmann::json &rope_params,
                                      const char *section_key,
                                      double default_theta,
                                      double default_partial,
                                      const char *default_type) {
    Gemma4UnifiedRopeSpec spec{default_theta, default_partial, default_type};
    if (!rope_params.is_object() || !rope_params.contains(section_key) || !rope_params.at(section_key).is_object()) {
        return spec;
    }
    const auto &sec = rope_params.at(section_key);
    spec.rope_theta = optional_positive_double(sec, "rope_theta", default_theta, section_key);
    if (sec.contains("partial_rotary_factor") && !sec.at("partial_rotary_factor").is_null()) {
        spec.partial_rotary_factor = sec.at("partial_rotary_factor").get<double>();
    }
    if (!std::isfinite(spec.partial_rotary_factor) || spec.partial_rotary_factor <= 0.0 || spec.partial_rotary_factor > 1.0) {
        throw std::invalid_argument(std::string("gemma4_unified ") + section_key + " partial_rotary_factor must be in (0, 1]");
    }
    if (sec.contains("rope_type") && sec.at("rope_type").is_string()) {
        spec.rope_type = sec.at("rope_type").get<std::string>();
    }
    if (spec.rope_type != "default" && spec.rope_type != "proportional") {
        throw std::invalid_argument("gemma4_unified unsupported rope_type: " + spec.rope_type);
    }
    return spec;
}

} // namespace

bool Gemma4UnifiedConfig::is_sliding_layer(size_t layer_idx) const {
    if (layer_idx >= layer_types.size()) {
        throw std::out_of_range("gemma4_unified layer_idx out of range");
    }
    return layer_types[layer_idx] == "sliding_attention";
}

bool Gemma4UnifiedConfig::is_full_layer(size_t layer_idx) const {
    if (layer_idx >= layer_types.size()) {
        throw std::out_of_range("gemma4_unified layer_idx out of range");
    }
    return layer_types[layer_idx] == "full_attention";
}

bool Gemma4UnifiedConfig::layer_uses_k_eq_v(size_t layer_idx) const {
    return attention_k_eq_v && is_full_layer(layer_idx);
}

size_t Gemma4UnifiedConfig::layer_head_dim(size_t layer_idx) const {
    return is_full_layer(layer_idx) ? global_head_dim : head_dim;
}

size_t Gemma4UnifiedConfig::layer_num_kv_heads(size_t layer_idx) const {
    return layer_uses_k_eq_v(layer_idx) ? num_global_key_value_heads : num_key_value_heads;
}

const Gemma4UnifiedRopeSpec &Gemma4UnifiedConfig::layer_rope(size_t layer_idx) const {
    return is_full_layer(layer_idx) ? full_rope : sliding_rope;
}

Gemma4UnifiedConfig parse_gemma4_unified_config(const infinilm::config::ModelConfig &model_config) {
    const auto &root = model_config.get_config_json();
    const std::string model_type = model_config.get<std::string>("model_type");
    if (model_type != "gemma4_unified") {
        throw std::invalid_argument("gemma4_unified config parser rejected model_type '" + model_type + "'");
    }
    if (!root.contains("text_config") || !root.at("text_config").is_object()) {
        throw std::invalid_argument("gemma4_unified requires nested text_config object");
    }

    const auto &text = root.at("text_config");
    if (text.contains("model_type") && text.at("model_type").is_string()) {
        const auto text_type = text.at("model_type").get<std::string>();
        if (text_type != "gemma4_unified_text") {
            throw std::invalid_argument("gemma4_unified requires text_config.model_type == 'gemma4_unified_text', got '" + text_type + "'");
        }
    }

    if (text.value("enable_moe_block", false)) {
        throw std::invalid_argument("gemma4_unified does not support MoE blocks");
    }
    if (text.value("use_double_wide_mlp", false)) {
        throw std::invalid_argument("gemma4_unified does not support use_double_wide_mlp");
    }
    if (text.value("hidden_size_per_layer_input", int64_t{0}) != 0) {
        throw std::invalid_argument("gemma4_unified does not support Per-Layer Embeddings (hidden_size_per_layer_input != 0)");
    }

    Gemma4UnifiedConfig cfg;
    cfg.dtype = model_config.get_dtype();
    if (cfg.dtype != infinilm::runtime::DataType::kFloat32
        && cfg.dtype != infinilm::runtime::DataType::kFloat16
        && cfg.dtype != infinilm::runtime::DataType::kBFloat16) {
        throw std::invalid_argument("gemma4_unified requires floating-point model dtype");
    }

    // Multimodal token IDs.
    cfg.image_token_id = root.value("image_token_id", int64_t{258880});
    cfg.audio_token_id = root.value("audio_token_id", int64_t{258881});
    cfg.video_token_id = root.value("video_token_id", int64_t{258884});
    cfg.boi_token_id = root.value("boi_token_id", int64_t{255999});
    cfg.eoi_token_id = root.value("eoi_token_id", int64_t{258882});
    cfg.boa_token_id = root.value("boa_token_id", int64_t{256000});
    cfg.eoa_token_index = root.value("eoa_token_index", int64_t{258883});

    if (root.contains("suppress_tokens") && root.at("suppress_tokens").is_array()) {
        cfg.suppress_tokens = root.at("suppress_tokens").get<std::vector<int64_t>>();
    } else {
        cfg.suppress_tokens = {cfg.eoa_token_index, cfg.eoi_token_id};
    }

    // Text geometry.
    cfg.vocab_size = require_positive_size(text, "vocab_size", "text_config");
    cfg.hidden_size = require_positive_size(text, "hidden_size", "text_config");
    cfg.intermediate_size = require_positive_size(text, "intermediate_size", "text_config");
    cfg.num_hidden_layers = require_positive_size(text, "num_hidden_layers", "text_config");
    cfg.num_attention_heads = require_positive_size(text, "num_attention_heads", "text_config");
    cfg.num_key_value_heads = require_positive_size(text, "num_key_value_heads", "text_config");
    cfg.head_dim = require_positive_size(text, "head_dim", "text_config");
    cfg.global_head_dim = optional_positive_size(text, "global_head_dim", cfg.head_dim, "text_config");
    cfg.num_global_key_value_heads = optional_positive_size(
        text, "num_global_key_value_heads", cfg.num_key_value_heads, "text_config");
    cfg.sliding_window = optional_positive_size(text, "sliding_window", 1024, "text_config");
    cfg.max_position_embeddings = require_positive_size(text, "max_position_embeddings", "text_config");
    cfg.rms_norm_eps = optional_positive_double(text, "rms_norm_eps", 1e-6, "text_config");

    const int64_t kv_shared = text.value("num_kv_shared_layers", int64_t{0});
    if (kv_shared != 0) {
        throw std::invalid_argument("gemma4_unified currently requires num_kv_shared_layers == 0");
    }
    cfg.num_kv_shared_layers = 0;

    if (cfg.head_dim % 2 != 0 || cfg.global_head_dim % 2 != 0) {
        throw std::invalid_argument("gemma4_unified head_dim and global_head_dim must be even");
    }
    if (cfg.num_attention_heads % cfg.num_key_value_heads != 0
        || cfg.num_attention_heads % cfg.num_global_key_value_heads != 0) {
        throw std::invalid_argument("gemma4_unified num_attention_heads must be divisible by KV head counts");
    }

    if (text.contains("final_logit_softcapping") && !text.at("final_logit_softcapping").is_null()) {
        const double cap = text.at("final_logit_softcapping").get<double>();
        if (!std::isfinite(cap) || cap < 0.0) {
            throw std::invalid_argument("gemma4_unified final_logit_softcapping must be finite and nonnegative");
        }
        if (cap > 0.0) {
            cfg.final_logit_softcapping = cap;
        } else {
            cfg.final_logit_softcapping = std::nullopt;
        }
    } else {
        cfg.final_logit_softcapping = std::nullopt;
    }

    cfg.attention_bias = text.value("attention_bias", false);
    cfg.attention_k_eq_v = text.value("attention_k_eq_v", true);
    if (root.contains("tie_word_embeddings") && root.at("tie_word_embeddings").is_boolean()) {
        cfg.tie_word_embeddings = root.at("tie_word_embeddings").get<bool>();
    } else {
        cfg.tie_word_embeddings = text.value("tie_word_embeddings", true);
    }

    cfg.hidden_activation = text.value("hidden_activation", std::string("gelu_pytorch_tanh"));
    if (cfg.hidden_activation != "gelu_pytorch_tanh" && cfg.hidden_activation != "gelu") {
        throw std::invalid_argument("gemma4_unified unsupported hidden_activation: " + cfg.hidden_activation);
    }

    if (text.contains("use_bidirectional_attention") && text.at("use_bidirectional_attention").is_string()) {
        cfg.use_bidirectional_attention = text.at("use_bidirectional_attention").get<std::string>();
    } else {
        cfg.use_bidirectional_attention = "vision";
    }
    if (cfg.use_bidirectional_attention != "vision"
        && cfg.use_bidirectional_attention != "none"
        && cfg.use_bidirectional_attention != "all") {
        throw std::invalid_argument("gemma4_unified unsupported use_bidirectional_attention: " + cfg.use_bidirectional_attention);
    }

    if (!text.contains("layer_types") || !text.at("layer_types").is_array()) {
        throw std::invalid_argument("gemma4_unified text_config requires layer_types array");
    }
    cfg.layer_types = text.at("layer_types").get<std::vector<std::string>>();
    if (cfg.layer_types.size() != cfg.num_hidden_layers) {
        throw std::invalid_argument("gemma4_unified layer_types length must equal num_hidden_layers");
    }
    for (const auto &lt : cfg.layer_types) {
        if (lt != "sliding_attention" && lt != "full_attention") {
            throw std::invalid_argument("gemma4_unified unsupported layer_type: " + lt);
        }
    }

    const nlohmann::json rope_params = text.contains("rope_parameters") ? text.at("rope_parameters") : nlohmann::json::object();
    cfg.sliding_rope = parse_rope_spec(rope_params, "sliding_attention", 10000.0, 1.0, "default");
    cfg.full_rope = parse_rope_spec(rope_params, "full_attention", 1000000.0, 0.25, "proportional");

    // Validate rotary angle geometry.
    const size_t sliding_angles = static_cast<size_t>(std::floor(cfg.sliding_rope.partial_rotary_factor * static_cast<double>(cfg.head_dim / 2)));
    const size_t full_angles = static_cast<size_t>(std::floor(cfg.full_rope.partial_rotary_factor * static_cast<double>(cfg.global_head_dim / 2)));
    if (sliding_angles == 0 || sliding_angles > cfg.head_dim / 2 || full_angles == 0 || full_angles > cfg.global_head_dim / 2) {
        throw std::invalid_argument("gemma4_unified invalid rotary angle geometry");
    }

    // Vision projection config (encoder-free).
    if (root.contains("vision_config") && !root.at("vision_config").is_null()) {
        if (!root.at("vision_config").is_object()) {
            throw std::invalid_argument("gemma4_unified vision_config must be an object");
        }
        const auto &vc = root.at("vision_config");
        if (vc.contains("model_type") && vc.at("model_type").is_string()) {
            const auto vt = vc.at("model_type").get<std::string>();
            if (vt != "gemma4_unified_vision") {
                throw std::invalid_argument("gemma4_unified vision_config.model_type must be 'gemma4_unified_vision', got '" + vt + "'");
            }
        }
        cfg.vision.enabled = true;
        cfg.vision.patch_size = optional_positive_size(vc, "patch_size", 16, "vision_config");
        cfg.vision.pooling_kernel_size = optional_positive_size(vc, "pooling_kernel_size", 3, "vision_config");
        cfg.vision.model_patch_size = optional_positive_size(
            vc, "model_patch_size", cfg.vision.patch_size * cfg.vision.pooling_kernel_size, "vision_config");
        cfg.vision.mm_embed_dim = optional_positive_size(vc, "mm_embed_dim", cfg.hidden_size, "vision_config");
        cfg.vision.mm_posemb_size = optional_positive_size(vc, "mm_posemb_size", 1120, "vision_config");
        cfg.vision.output_proj_dims = optional_positive_size(vc, "output_proj_dims", cfg.vision.mm_embed_dim, "vision_config");
        cfg.vision.num_soft_tokens = optional_positive_size(vc, "num_soft_tokens", 280, "vision_config");
        cfg.vision.rms_norm_eps = optional_positive_double(vc, "rms_norm_eps", 1e-6, "vision_config");
        cfg.vision.layer_norm_eps = optional_positive_double(vc, "layer_norm_eps", 1e-5, "vision_config");
        if (cfg.vision.mm_embed_dim != cfg.vision.output_proj_dims) {
            throw std::invalid_argument("gemma4_unified vision_config mm_embed_dim must match output_proj_dims");
        }
    }

    // Audio projection config (encoder-free).
    if (root.contains("audio_config") && !root.at("audio_config").is_null()) {
        if (!root.at("audio_config").is_object()) {
            throw std::invalid_argument("gemma4_unified audio_config must be an object");
        }
        const auto &ac = root.at("audio_config");
        if (ac.contains("model_type") && ac.at("model_type").is_string()) {
            const auto at = ac.at("model_type").get<std::string>();
            if (at != "gemma4_unified_audio") {
                throw std::invalid_argument("gemma4_unified audio_config.model_type must be 'gemma4_unified_audio', got '" + at + "'");
            }
        }
        cfg.audio.enabled = true;
        cfg.audio.audio_embed_dim = optional_positive_size(ac, "audio_embed_dim", 640, "audio_config");
        cfg.audio.audio_samples_per_token = optional_positive_size(
            ac, "audio_samples_per_token", cfg.audio.audio_embed_dim, "audio_config");
        cfg.audio.output_proj_dims = optional_positive_size(
            ac, "output_proj_dims", cfg.audio.audio_embed_dim, "audio_config");
        cfg.audio.rms_norm_eps = optional_positive_double(ac, "rms_norm_eps", 1e-6, "audio_config");
    }

    return cfg;
}

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_unified_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    if (!model_config) {
        throw std::invalid_argument("gemma4_unified configuration is required");
    }
    auto &root = model_config->get_config_json();
    if (!root.contains("torch_dtype") || root.at("torch_dtype").is_null()) {
        if (root.contains("dtype") && root.at("dtype").is_string()) {
            root["torch_dtype"] = root.at("dtype");
        } else if (root.contains("text_config") && root.at("text_config").is_object()) {
            const auto &text = root.at("text_config");
            if (text.contains("torch_dtype") && text.at("torch_dtype").is_string()) {
                root["torch_dtype"] = text.at("torch_dtype");
            } else if (text.contains("dtype") && text.at("dtype").is_string()) {
                root["torch_dtype"] = text.at("dtype");
            }
        }
    }

    // Validate the complete nested gemma4_unified configuration eagerly.
    (void)parse_gemma4_unified_config(*model_config);
    return model_config;
}

} // namespace infinilm::models::gemma4_unified
