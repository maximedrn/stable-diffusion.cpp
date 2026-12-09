#include "dgl/ops/control.h"

#include <cmath>

#include "dgl/models/fwd.h"

namespace sd::dgl::ops {
    static constexpr size_t sd1_control_residual_count = 13;
    static constexpr double prompt_priority_decay = 0.825;

    static float residual_strength(const models::ControlBinding& binding, size_t index) {
        if (!binding.prompt_priority)
            return binding.strength;
        // A1111 soft injection weights the 12 input blocks and then the middle block.
        return float(binding.strength * std::pow(prompt_priority_decay, double(sd1_control_residual_count - 1 - index)));
    }

    models::UNetControls compute_unet_controls(const std::vector<const models::ControlBinding*>& bindings,
                                               const Tensor<float>& input,
                                               const Tensor<float>& timesteps,
                                               const SDCondition& condition) {
        if (bindings.size() == 1 && !bindings.front()->prompt_priority) {
            const auto& binding = *bindings.front();
            return {binding.model->compute_sample_controls(binding, input, timesteps, condition), binding.strength};
        }

        models::UNetControls controls;
        for (const auto* binding : bindings) {
            auto residuals = binding->model->compute_sample_controls(*binding, input, timesteps, condition);
            if (binding->prompt_priority && residuals.size() != sd1_control_residual_count)
                throw std::runtime_error("ControlNet prompt priority requires 13 SD 1.x residuals");
            if (controls.residuals.empty()) {
                controls.residuals = std::move(residuals);
                for (size_t i = 0; i < controls.residuals.size(); ++i)
                    controls.residuals[i] *= residual_strength(*binding, i);
                continue;
            }
            if (controls.residuals.size() != residuals.size())
                throw std::runtime_error("ControlNet residual counts differ");
            for (size_t i = 0; i < controls.residuals.size(); ++i) {
                if (controls.residuals[i].shape() != residuals[i].shape())
                    throw std::runtime_error("ControlNet residual shapes differ");
                controls.residuals[i] += residuals[i] * residual_strength(*binding, i);
            }
        }
        return controls;
    }
}  // namespace sd::dgl::ops
