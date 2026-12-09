#ifndef __SD_EXAMPLES_SERVER_GUIDE_ANNOTATOR_H__
#define __SD_EXAMPLES_SERVER_GUIDE_ANNOTATOR_H__

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

struct SDImage;

enum class GuideSelection {
    POSE,
    ALL,
};

struct GuideMaps {
    std::vector<uint8_t> pose;
    std::vector<uint8_t> softedge;
    std::vector<uint8_t> depth;
};

class GuideAnnotator {
    struct Models;
    std::unique_ptr<Models> models_;

public:
    explicit GuideAnnotator(const std::filesystem::path& directory);
    ~GuideAnnotator();

    // All rasters share the source pixel grid. An empty pose means no usable limbs.
    GuideMaps annotate(const SDImage& source, GuideSelection selection);
};

#endif
