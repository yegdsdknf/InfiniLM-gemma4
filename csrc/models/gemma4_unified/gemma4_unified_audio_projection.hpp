#pragma once

#include "../../layers/linear/linear.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_unified_config.hpp"
#include "runtime/tensor.hpp"

#include <memory>

namespace infinilm::models::gemma4_unified {

// Encoder-free audio projection:
// raw audio frames [N_valid_frames, 640] -> unweighted RMSNorm -> bias-free Linear -> [N_valid_frames, 3840].
class Gemma4UnifiedAudioProjection : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedAudioProjection(infinilm::runtime::Runtime &runtime,
                                 const Gemma4UnifiedConfig &config);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &audio_features) const;

private:
    size_t input_dim_{640};
    double rms_norm_eps_{1e-6};
    infinilm::runtime::DataType dtype_{infinilm::runtime::DataType::kBFloat16};
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> embedding_projection_;
    infinilm::runtime::Tensor pre_norm_ones_;
};

} // namespace infinilm::models::gemma4_unified
