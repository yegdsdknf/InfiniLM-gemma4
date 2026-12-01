#pragma once

#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/layer_norm.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_unified_config.hpp"
#include "runtime/tensor.hpp"

#include <memory>

namespace infinilm::models::gemma4_unified {

// Shared encoder-free multimodal embedder: unweighted RMSNorm -> bias-free Linear.
class Gemma4UnifiedMultimodalEmbedder : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedMultimodalEmbedder(infinilm::runtime::Runtime &runtime,
                                    size_t input_dim,
                                    size_t text_hidden_size,
                                    double rms_norm_eps,
                                    infinilm::runtime::DataType dtype);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &features) const;

private:
    size_t input_dim_{0};
    double rms_norm_eps_{1e-6};
    infinilm::runtime::DataType dtype_{infinilm::runtime::DataType::kBFloat16};
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> embedding_projection_;
    infinilm::runtime::Tensor pre_norm_ones_;
};

// Encoder-free vision patch embedder (steps 1-5 under model.vision_embedder.*):
// raw_patches [N, 6912] -> patch_ln1 -> patch_dense -> patch_ln2
// -> + factorized 2D pos_embedding(x, y) -> pos_norm -> [N, mm_embed_dim].
// Steps 6-7 (unweighted RMSNorm -> bias-free Linear) live in Gemma4UnifiedMultimodalEmbedder
// bound under model.embed_vision.*.
class Gemma4UnifiedImageProjection : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedImageProjection(infinilm::runtime::Runtime &runtime,
                                 const Gemma4UnifiedConfig &config);

    void process_weights_after_loading(infinilm::runtime::Runtime &runtime,
                                       bool pre_transpose) override;

    // pixel_values: [N_valid, raw_patch_dim] (float/bf16/fp16) on device
    // pixel_position_ids: [N_valid, 2] (int64, non-negative (x, y) patch coordinates) on device
    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &pixel_values,
                                      const infinilm::runtime::Tensor &pixel_position_ids) const;

private:
    void materialize_pos_tables_(infinilm::runtime::Runtime &runtime) const;

    size_t raw_patch_dim_{6912};
    size_t mm_embed_dim_{3840};
    size_t mm_posemb_size_{1120};
    infinilm::runtime::DataType dtype_{infinilm::runtime::DataType::kBFloat16};

    std::shared_ptr<infinilm::layers::LayerNorm> patch_ln1_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> patch_dense_;
    std::shared_ptr<infinilm::layers::LayerNorm> patch_ln2_;
    infinilm::weights::Weight pos_embedding_;
    std::shared_ptr<infinilm::layers::LayerNorm> pos_norm_;

    // Contiguous [mm_posemb_size, mm_embed_dim] tables split along axis 1 for Slot 0 Embedding lookup.
    mutable infinilm::runtime::Tensor pos_x_table_;
    mutable infinilm::runtime::Tensor pos_y_table_;
};

} // namespace infinilm::models::gemma4_unified
