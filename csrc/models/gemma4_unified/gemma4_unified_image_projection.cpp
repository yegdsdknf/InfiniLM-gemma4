#include "gemma4_unified_image_projection.hpp"

#include "../../execution/submit.hpp"
#include "runtime/runtime.hpp"

#include <base/add.h>
#include <base/cast.h>
#include <base/embedding.h>
#include <base/fill.h>
#include <base/rms_norm.h>
#include <stdexcept>

namespace infinilm::models::gemma4_unified {

Gemma4UnifiedMultimodalEmbedder::Gemma4UnifiedMultimodalEmbedder(
    infinilm::runtime::Runtime &runtime,
    size_t input_dim,
    size_t text_hidden_size,
    double rms_norm_eps,
    infinilm::runtime::DataType dtype)
    : input_dim_(input_dim),
      rms_norm_eps_(rms_norm_eps),
      dtype_(dtype) {
    runtime.assertOwnerThread();
    embedding_projection_ = this->bind_child(
        "embedding_projection",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, input_dim_, text_hidden_size, false, dtype_));

    pre_norm_ones_ = infinilm::runtime::Tensor::empty(runtime, {input_dim_}, dtype_);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Fill::DefaultConfig(runtime.device().type()),
        pre_norm_ones_, 1.0, pre_norm_ones_);
}

infinilm::runtime::Tensor Gemma4UnifiedMultimodalEmbedder::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &features) const {
    runtime.assertOwnerThread();
    if (!features || features->ndim() < 2 || features->shape().back() != input_dim_) {
        throw std::invalid_argument("Gemma4UnifiedMultimodalEmbedder feature shape mismatch");
    }
    if (features->size(0) == 0) {
        return infinilm::runtime::Tensor::empty(runtime, {0, embedding_projection_->out_features()}, dtype_);
    }

    infinilm::runtime::Tensor x = features;
    if (x->dtype() != dtype_) {
        const auto dev = runtime.device().type();
        auto casted = infinilm::runtime::Tensor::empty(runtime, x->shape(), dtype_);
        if (infini::ops::Cast::active_implementation_indices(dev).empty()
            || !infini::ops::Cast::CanMake(
                infini::ops::Cast::DefaultConfig(dev),
                infinilm::execution::detail::view(x),
                infinilm::execution::detail::view(casted))) {
            throw std::invalid_argument(
                "Gemma4UnifiedMultimodalEmbedder received feature dtype mismatch on a device "
                "without infini::ops::Cast; convert inputs to the model dtype before forward");
        }
        infinilm::execution::submit<infini::ops::Cast>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Cast::DefaultConfig(dev), x, casted);
        INFINILM_TRACE_OP(Cast, casted);
        x = std::move(casted);
    }

    auto normed = infinilm::runtime::Tensor::empty(runtime, x->shape(), dtype_);
    infinilm::execution::submit<infini::ops::RmsNorm>(
        runtime,
        infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
        x, pre_norm_ones_, static_cast<float>(rms_norm_eps_), normed);
    INFINILM_TRACE_OP(RMSNorm, normed);

    return embedding_projection_->forward(runtime, normed);
}

Gemma4UnifiedImageProjection::Gemma4UnifiedImageProjection(
    infinilm::runtime::Runtime &runtime,
    const Gemma4UnifiedConfig &config)
    : raw_patch_dim_(config.vision.raw_patch_dim()),
      mm_embed_dim_(config.vision.mm_embed_dim),
      mm_posemb_size_(config.vision.mm_posemb_size),
      dtype_(config.dtype) {
    runtime.assertOwnerThread();
    patch_ln1_ = this->bind_child(
        "patch_ln1",
        std::make_shared<infinilm::layers::LayerNorm>(
            runtime, raw_patch_dim_, config.vision.layer_norm_eps, dtype_));
    patch_dense_ = this->bind_child(
        "patch_dense",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, raw_patch_dim_, mm_embed_dim_, true, dtype_));
    patch_ln2_ = this->bind_child(
        "patch_ln2",
        std::make_shared<infinilm::layers::LayerNorm>(
            runtime, mm_embed_dim_, config.vision.layer_norm_eps, dtype_));

    pos_embedding_ = infinilm::weights::Weight(runtime, {mm_posemb_size_, 2, mm_embed_dim_}, dtype_);
    this->bind_weight("pos_embedding", pos_embedding_);

    pos_norm_ = this->bind_child(
        "pos_norm",
        std::make_shared<infinilm::layers::LayerNorm>(
            runtime, mm_embed_dim_, config.vision.layer_norm_eps, dtype_));
}

void Gemma4UnifiedImageProjection::materialize_pos_tables_(infinilm::runtime::Runtime &runtime) const {
    const auto pos = pos_embedding_.tensor();
    pos_x_table_ = pos->narrow({{1, 0, 1}})->squeeze(1)->contiguous(runtime);
    pos_y_table_ = pos->narrow({{1, 1, 1}})->squeeze(1)->contiguous(runtime);
}

void Gemma4UnifiedImageProjection::process_weights_after_loading(
    infinilm::runtime::Runtime &runtime,
    bool pre_transpose) {
    (void)pre_transpose;
    materialize_pos_tables_(runtime);
}

infinilm::runtime::Tensor Gemma4UnifiedImageProjection::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &pixel_values,
    const infinilm::runtime::Tensor &pixel_position_ids) const {
    runtime.assertOwnerThread();
    if (!pixel_values || !pixel_position_ids) {
        throw std::invalid_argument("Gemma4UnifiedImageProjection requires pixel_values and pixel_position_ids");
    }
    if (pixel_values->ndim() != 2 || pixel_values->size(1) != raw_patch_dim_) {
        throw std::invalid_argument(
            "Gemma4UnifiedImageProjection expects pixel_values [N_valid, "
            + std::to_string(raw_patch_dim_) + "]");
    }
    if (pixel_position_ids->ndim() != 2
        || pixel_position_ids->size(0) != pixel_values->size(0)
        || pixel_position_ids->size(1) != 2
        || pixel_position_ids->dtype() != infinilm::runtime::DataType::kInt64) {
        throw std::invalid_argument(
            "Gemma4UnifiedImageProjection expects int64 pixel_position_ids [N_valid, 2]");
    }

    const size_t num_patches = pixel_values->size(0);
    if (num_patches == 0) {
        return infinilm::runtime::Tensor::empty(runtime, {0, mm_embed_dim_}, dtype_);
    }

    if (!pos_x_table_ || !pos_y_table_) {
        materialize_pos_tables_(runtime);
    }

    const auto dev = runtime.device().type();
    infinilm::runtime::Tensor x = pixel_values;
    if (x->dtype() != dtype_) {
        auto casted = infinilm::runtime::Tensor::empty(runtime, x->shape(), dtype_);
        if (infini::ops::Cast::active_implementation_indices(dev).empty()
            || !infini::ops::Cast::CanMake(
                infini::ops::Cast::DefaultConfig(dev),
                infinilm::execution::detail::view(x),
                infinilm::execution::detail::view(casted))) {
            throw std::invalid_argument(
                "Gemma4UnifiedImageProjection received pixel_values dtype mismatch on a device "
                "without infini::ops::Cast; convert pixel_values to the model dtype before forward");
        }
        infinilm::execution::submit<infini::ops::Cast>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Cast::DefaultConfig(dev), x, casted);
        INFINILM_TRACE_OP(Cast, casted);
        x = std::move(casted);
    }

    // Steps 1-3: patch_ln1 -> patch_dense -> patch_ln2
    auto h = patch_ln1_->forward(runtime, x);
    h = patch_dense_->forward(runtime, h);
    h = patch_ln2_->forward(runtime, h);

    // Step 4: + factorized 2D positional embedding (pos_embedding[x, 0] + pos_embedding[y, 1])
    auto x_ids = pixel_position_ids->narrow({{1, 0, 1}})->squeeze(1)->contiguous(runtime);
    auto y_ids = pixel_position_ids->narrow({{1, 1, 1}})->squeeze(1)->contiguous(runtime);

    auto pos_x = infinilm::runtime::Tensor::empty(runtime, {num_patches, mm_embed_dim_}, dtype_);
    auto pos_y = infinilm::runtime::Tensor::empty(runtime, {num_patches, mm_embed_dim_}, dtype_);
    infinilm::execution::submit<infini::ops::Embedding>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Embedding::DefaultConfig(dev), x_ids, pos_x_table_, pos_x);
    INFINILM_TRACE_OP(Embedding, pos_x);
    infinilm::execution::submit<infini::ops::Embedding>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Embedding::DefaultConfig(dev), y_ids, pos_y_table_, pos_y);
    INFINILM_TRACE_OP(Embedding, pos_y);

    // Match HF rounding order: combine (pos_x + pos_y) first, then add to patch hidden states h.
    auto pos_xy = infinilm::runtime::Tensor::empty(runtime, pos_x->shape(), dtype_);
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(dev), pos_x, pos_y, pos_xy);
    INFINILM_TRACE_OP(Add, pos_xy);
    auto h_pos = infinilm::runtime::Tensor::empty(runtime, h->shape(), dtype_);
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(dev), h, pos_xy, h_pos);
    INFINILM_TRACE_OP(Add, h_pos);

    // Step 5: pos_norm (steps 6-7 run in model.embed_vision)
    return pos_norm_->forward(runtime, h_pos);
}

} // namespace infinilm::models::gemma4_unified
