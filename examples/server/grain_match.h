#pragma once

#include <cstdint>

struct SDImage;

void match_image_grain(const SDImage& source,
                       const SDImage& mask,
                       SDImage& generated,
                       uint32_t seed);
