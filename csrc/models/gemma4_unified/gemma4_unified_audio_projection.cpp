#include "gemma4_unified_audio_projection.hpp"

#include "../../execution/submit.hpp"
#include "runtime/runtime.hpp"

#include <base/cast.h>
#include <base/fill.h>
#include <base/rms_norm.h>
#include <stdexcept>

namespace infinilm::models::gemma4_unified {

Gemma4UnifiedAudioProjection::Gemma4UnifiedAudioProjection(
    infinilm::runtime::Runtime &runtime,
    const Gemma4UnifiedConfig &config)
    : input_dim_(config.audio.output_proj_dims),
      rms_norm_eps_(config.audio.rms_norm_eps),
      dtype_(config.dtype) {
    runtime.assertOwnerThread();
    embedding_projection_ = this->bind_child(
        "embedding_projection",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, input_dim_, config.hidden_size, false, dtype_));

    pre_norm_ones_ = infinilm::runtime::Tensor::empty(runtime, {input_dim_}, dtype_);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Fill::DefaultConfig(runtime.device().type()),
        pre_norm_ones_, 1.0, pre_norm_ones_);
}

infinilm::runtime::Tensor Gemma4UnifiedAudioProjection::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &audio_features) const {
    runtime.assertOwnerThread();
    if (!audio_features || audio_features->ndim() != 2 || audio_features->size(1) != input_dim_) {
        throw std::invalid_argument(
            "Gemma4UnifiedAudioProjection expects audio_features [N_valid_frames, "
            + std::to_string(input_dim_) + "]");
    }

    const size_t num_frames = audio_features->size(0);
    if (num_frames == 0) {
        return infinilm::runtime::Tensor::empty(runtime, {0, embedding_projection_->out_features()}, dtype_);
    }

    const auto dev = runtime.device().type();
    infinilm::runtime::Tensor x = audio_features;
    if (x->dtype() != dtype_) {
        auto casted = infinilm::runtime::Tensor::empty(runtime, x->shape(), dtype_);
        if (infini::ops::Cast::active_implementation_indices(dev).empty()
            || !infini::ops::Cast::CanMake(
                infini::ops::Cast::DefaultConfig(dev),
                infinilm::execution::detail::view(x),
                infinilm::execution::detail::view(casted))) {
            throw std::invalid_argument(
                "Gemma4UnifiedAudioProjection received audio_features dtype mismatch on a device "
                "without infini::ops::Cast; convert audio_features to the model dtype before forward");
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
        infini::ops::RmsNorm::DefaultConfig(dev),
        x, pre_norm_ones_, static_cast<float>(rms_norm_eps_), normed);
    INFINILM_TRACE_OP(RMSNorm, normed);

    return embedding_projection_->forward(runtime, normed);
}

} // namespace infinilm::models::gemma4_unified
