#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace sd::dgl::ops {
    class InpaintColorGuide {
        static constexpr size_t k_min_context = 8;
        static constexpr float k_max_context_delta = 0.15f;
        static constexpr float k_mean_color_weight = 0.35f;
        static constexpr float k_max_mean_color_delta = 0.14f;
        static constexpr float k_max_spatial_delta = 0.25f;

        const size_t width_;
        const size_t height_;
        const size_t area_;
        const size_t radius_;
        const std::vector<float>& reference_;
        const std::vector<float>& mask_;
        std::vector<size_t> context_;
        float covered_ = 0.f;

        template <class Read>
        void integrate(std::vector<float>& integral, Read read) const {
            const size_t pitch = width_ + 1;
            for (size_t y = 0; y < height_; ++y) {
                float sum = 0.f;
                for (size_t x = 0; x < width_; ++x) {
                    sum += read(y * width_ + x);
                    integral[(y + 1) * pitch + x + 1] = integral[y * pitch + x + 1] + sum;
                }
            }
        }

        float average(const std::vector<float>& integral, size_t x, size_t y) const {
            const size_t left = x > radius_ ? x - radius_ : 0;
            const size_t top = y > radius_ ? y - radius_ : 0;
            const size_t right = std::min(x + radius_ + 1, width_);
            const size_t bottom = std::min(y + radius_ + 1, height_);
            const size_t pitch = width_ + 1;
            const float sum = integral[bottom * pitch + right] - integral[bottom * pitch + left] -
                              integral[top * pitch + right] + integral[top * pitch + left];
            return sum / static_cast<float>((right - left) * (bottom - top));
        }

    public:
        InpaintColorGuide(size_t width, size_t height,
                          const std::vector<float>& reference,
                          const std::vector<float>& mask)
            : width_(width), height_(height), area_(width * height),
              radius_(std::max<size_t>(2, std::min(width, height) / 10)),
              reference_(reference), mask_(mask) {
            std::vector<float> integral((width_ + 1) * (height_ + 1), 0.f);
            integrate(integral, [&](size_t i) { return mask_[i]; });
            for (size_t y = 0; y < height_; ++y) {
                for (size_t x = 0; x < width_; ++x) {
                    const size_t i = y * width_ + x;
                    covered_ += mask_[i];
                    if (mask_[i] == 0.f && average(integral, x, y) > 0.f)
                        context_.push_back(i);
                }
            }
        }

        void apply(std::vector<float>& predicted, float strength,
                   std::vector<float>* unconditional = nullptr) const {
            if (context_.size() < k_min_context || covered_ == 0.f || strength <= 0.f)
                return;
            std::vector<float> integral((width_ + 1) * (height_ + 1), 0.f);
            std::vector<float> delta(area_);
            for (size_t offset = 0; offset < predicted.size(); offset += area_) {
                const auto difference = [&](size_t i) {
                    return reference_[offset + i] - predicted[offset + i];
                };
                float context_delta = 0.f;
                for (const size_t i : context_)
                    context_delta += difference(i);
                context_delta = std::clamp(context_delta / static_cast<float>(context_.size()),
                                           -k_max_context_delta, k_max_context_delta);

                integrate(integral, difference);
                float masked_mean = 0.f;
                for (size_t y = 0; y < height_; ++y) {
                    for (size_t x = 0; x < width_; ++x) {
                        const size_t i = y * width_ + x;
                        if (mask_[i] > 0.f) {
                            delta[i] = average(integral, x, y);
                            masked_mean += delta[i] * mask_[i];
                        }
                    }
                }
                masked_mean /= covered_;
                // Limit the pull toward the source's dominant color.
                const float mean_color = std::clamp(masked_mean * k_mean_color_weight,
                                                    -k_max_mean_color_delta, k_max_mean_color_delta);
                for (size_t i = 0; i < area_; ++i) {
                    if (mask_[i] == 0.f)
                        continue;
                    const float spatial = std::clamp(delta[i] - masked_mean,
                                                     -k_max_spatial_delta, k_max_spatial_delta);
                    const float adjustment = strength * mask_[i] *
                                             (context_delta + mean_color + spatial);
                    predicted[offset + i] += adjustment;
                    if (unconditional)
                        (*unconditional)[offset + i] += adjustment;
                }
            }
        }
    };
}  // namespace sd::dgl::ops
