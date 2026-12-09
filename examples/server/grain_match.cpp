#include "grain_match.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <random>
#include <vector>

#include "common/resource_owners.hpp"

namespace {

constexpr int k_max_channel_value       = 255;
constexpr int k_min_reference_samples   = 64;
constexpr int k_max_local_gradient      = 40;
constexpr int k_unmasked_cutoff         = 5;
constexpr int k_full_mask_cutoff        = 250;
constexpr size_t k_grain_cell_size     = 96;
constexpr size_t k_fine_radius          = 1;
constexpr size_t k_medium_radius        = 4;
constexpr float k_mad_to_sigma          = 1.4826f;
constexpr float k_residual_for_white    = 1.118034f;
constexpr float k_white_variance_ratio  = 0.4f;
// Response of the three-tap binomial filter to medium correlated noise.
constexpr float k_medium_filter_response = 0.3118744f;
constexpr float k_medium_variance_blend = 0.5f;
constexpr float k_max_medium_gain       = 16.f;
constexpr float k_max_residual_sigma    = 18.f;
constexpr float k_min_residual_mismatch = 0.6f;
constexpr float k_min_medium_mismatch   = 0.25f;
constexpr float k_detail_sigma_limit    = 3.f;

struct SampleRegion {
    size_t left;
    size_t top;
    size_t right;
    size_t bottom;
};

bool same_grid(const SDImage& left, const SDImage& right) {
    return left.width == right.width && left.height == right.height;
}

std::vector<uint8_t> luminance(const SDImage& image) {
    std::vector<uint8_t> plane(static_cast<size_t>(image.width) * image.height);
    for (size_t i = 0; i < plane.size(); ++i) {
        const uint8_t* rgb = image.data + i * image.channel;
        plane[i]           = static_cast<uint8_t>((77 * rgb[0] + 150 * rgb[1] +
                                         29 * rgb[2] + 128) / 256);
    }
    return plane;
}

bool flat_neighborhood(const std::vector<uint8_t>& plane,
                       size_t i, size_t width, size_t radius) {
    const size_t vertical = width * radius;
    return std::abs(plane[i - radius] - plane[i + radius]) <= k_max_local_gradient &&
           std::abs(plane[i - vertical] - plane[i + vertical]) <= k_max_local_gradient;
}

int cross_sum(const std::vector<uint8_t>& plane,
              size_t i, size_t width, size_t radius) {
    const size_t vertical = width * radius;
    return plane[i - radius] + plane[i + radius] +
           plane[i - vertical] + plane[i + vertical];
}

int residual_quarters(const std::vector<uint8_t>& plane,
                      size_t i, size_t width, size_t radius) {
    const int nearest = cross_sum(plane, i, width, k_fine_radius);
    return radius == k_fine_radius ? 4 * plane[i] - nearest
                                  : nearest - cross_sum(plane, i, width, radius);
}

bool in_sample_region(const SDImage& mask, size_t i, bool inside, size_t radius) {
    const size_t vertical = mask.width * radius;
    const std::initializer_list<uint8_t> alpha = {
        mask.data[i], mask.data[i - radius], mask.data[i + radius],
        mask.data[i - vertical], mask.data[i + vertical],
    };
    return inside
               ? std::min(alpha) >= k_full_mask_cutoff
               : std::max(alpha) <= k_unmasked_cutoff;
}

float estimate_sigma(const std::vector<uint8_t>& plane,
                     const SDImage& mask,
                     bool inside,
                     const SampleRegion& region,
                     size_t radius = k_fine_radius) {
    // Measure the median absolute residual to suppress outliers.
    std::array<size_t, 4 * k_max_channel_value + 1> histogram{};
    size_t count         = 0;
    const size_t width   = mask.width;
    const size_t height  = mask.height;
    const size_t stride  = std::max<size_t>(2, std::max(width, height) / 256);
    for (size_t y = std::max(radius, region.top);
         y < region.bottom && y + radius < height; y += stride) {
        for (size_t x = std::max(radius, region.left);
             x < region.right && x + radius < width; x += stride) {
            const size_t i = y * width + x;
            if (in_sample_region(mask, i, inside, radius) &&
                (radius == k_fine_radius ||
                 in_sample_region(mask, i, inside, k_fine_radius)) &&
                flat_neighborhood(plane, i, width, radius)) {
                ++histogram[std::abs(residual_quarters(plane, i, width, radius))];
                ++count;
            }
        }
    }
    if (count < k_min_reference_samples)
        return -1.f;
    size_t accum = 0;
    for (size_t bucket = 0; bucket < histogram.size(); ++bucket) {
        accum += histogram[bucket];
        if (accum > count / 2)
            return std::min(k_max_residual_sigma, bucket * 0.25f * k_mad_to_sigma);
    }
    return -1.f;
}

float medium_gain(float reference_fine, float reference_medium,
                  float generated_fine, float generated_medium) {
    if (reference_medium < 0.f || generated_medium < 0.f)
        return 0.f;
    // Remove the contribution of white noise from both medium measurements.
    const float reference = std::max(0.f, reference_medium * reference_medium -
                                              k_white_variance_ratio * reference_fine * reference_fine);
    const float generated = std::max(0.f, generated_medium * generated_medium -
                                              k_white_variance_ratio * generated_fine * generated_fine);
    if (std::sqrt(reference) - std::sqrt(generated) < k_min_medium_mismatch)
        return 0.f;
    return std::min(k_max_medium_gain,
                    std::sqrt((reference - generated) * k_medium_variance_blend) /
                        k_medium_filter_response);
}

float correlated_noise(const std::vector<float>& white,
                       size_t width, size_t height, size_t x, size_t y) {
    const size_t left = x > 0 ? x - 1 : x;
    const size_t right = std::min(x + 1, width - 1);
    const size_t top = y > 0 ? (y - 1) * width : y * width;
    const size_t bottom = std::min(y + 1, height - 1) * width;
    const auto row = [&](size_t offset) {
        return white[offset + left] + 2.f * white[offset + x] + white[offset + right];
    };
    return (row(top) + 2.f * row(y * width) + row(bottom)) / 16.f;
}

float interpolate_sigma(const std::vector<float>& grid,
                        size_t columns,
                        size_t rows,
                        size_t x,
                        size_t y) {
    const float cell_size = static_cast<float>(k_grain_cell_size);
    const float column = std::clamp(static_cast<float>(x) / cell_size - 0.5f,
                                    0.f, static_cast<float>(columns - 1));
    const float row    = std::clamp(static_cast<float>(y) / cell_size - 0.5f,
                                    0.f, static_cast<float>(rows - 1));
    const size_t left  = static_cast<size_t>(column);
    const size_t top   = static_cast<size_t>(row);
    const size_t right = std::min(left + 1, columns - 1);
    const size_t bottom = std::min(top + 1, rows - 1);
    const float dx = column - static_cast<float>(left);
    const float dy = row - static_cast<float>(top);
    const float upper = grid[top * columns + left] * (1.f - dx) +
                        grid[top * columns + right] * dx;
    const float lower = grid[bottom * columns + left] * (1.f - dx) +
                        grid[bottom * columns + right] * dx;
    return upper * (1.f - dy) + lower * dy;
}

void shift_luminance(uint8_t* rgb, float delta) {
    // Use one shift for all channels, including near clipping.
    const int room = std::min<int>(std::min({rgb[0], rgb[1], rgb[2]}),
                                  k_max_channel_value - std::max({rgb[0], rgb[1], rgb[2]}));
    const int amount = std::clamp(static_cast<int>(std::round(delta)), -room, room);
    for (int channel = 0; channel < 3; ++channel)
        rgb[channel] = static_cast<uint8_t>(rgb[channel] + amount);
}

}  // namespace

void match_image_grain(const SDImage& source,
                       const SDImage& mask,
                       SDImage& generated,
                       uint32_t seed) {
    if (!source.data || !mask.data || !generated.data || mask.channel != 1 ||
        source.channel < 3 || generated.channel < 3 ||
        !same_grid(source, mask) || !same_grid(mask, generated)) {
        return;
    }

    const size_t width = mask.width;
    const size_t height = mask.height;
    const SampleRegion image_region{0, 0, width, height};
    const std::vector<uint8_t> source_plane = luminance(source);
    const float reference = estimate_sigma(source_plane, mask, false, image_region);
    if (reference < 0.f)
        return;
    const std::vector<uint8_t> plane = luminance(generated);
    const float global = estimate_sigma(plane, mask, true, image_region);
    if (global < 0.f)
        return;
    const float medium = medium_gain(
        reference, estimate_sigma(source_plane, mask, false, image_region, k_medium_radius),
        global, estimate_sigma(plane, mask, true, image_region, k_medium_radius));

    const size_t columns = (width + k_grain_cell_size - 1) / k_grain_cell_size;
    const size_t rows    = (height + k_grain_cell_size - 1) / k_grain_cell_size;
    std::vector<float> grid(columns * rows, global);
    for (size_t row = 0; row < rows; ++row) {
        for (size_t column = 0; column < columns; ++column) {
            const size_t left = column * k_grain_cell_size;
            const size_t top  = row * k_grain_cell_size;
            const SampleRegion cell{left, top, left + k_grain_cell_size,
                                    top + k_grain_cell_size};
            const float local = estimate_sigma(plane, mask, true, cell);
            if (local >= 0.f)
                grid[row * columns + column] = local;
        }
    }

    std::mt19937 random(seed);
    std::normal_distribution<float> gaussian(0.f, 1.f);
    std::vector<float> white;
    if (medium > 0.f) {
        white.resize(plane.size());
        std::generate(white.begin(), white.end(), [&] { return gaussian(random); });
    }
    for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < width; ++x) {
            const size_t i = y * width + x;
            if (mask.data[i] == 0)
                continue;
            const float existing = interpolate_sigma(grid, columns, rows, x, y);
            float delta = medium > 0.f
                              ? medium * correlated_noise(white, width, height, x, y)
                              : 0.f;
            if (reference - existing >= k_min_residual_mismatch) {
                const float added_sigma = std::sqrt(reference * reference -
                                                    existing * existing) /
                                          k_residual_for_white;
                delta += added_sigma * gaussian(random);
            } else if (existing - reference >= k_min_residual_mismatch &&
                       x > 0 && x + 1 < width && y > 0 && y + 1 < height &&
                       flat_neighborhood(plane, i, width, k_fine_radius)) {
                const float residual = residual_quarters(plane, i, width, k_fine_radius) * 0.25f;
                const float attenuation = 1.f - reference / existing;
                const float confidence = std::clamp(
                    k_detail_sigma_limit - std::abs(residual) / existing, 0.f, 1.f);
                delta -= residual * attenuation * confidence;
            }
            const float opacity = mask.data[i] / static_cast<float>(k_max_channel_value);
            shift_luminance(generated.data + i * generated.channel, delta * opacity);
        }
    }
}
