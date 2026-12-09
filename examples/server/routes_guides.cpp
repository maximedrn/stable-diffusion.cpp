#include "routes_guides.h"

#include "server_access.h"

#include <chrono>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

#include "common/media_io.h"
#include "guide_annotator.h"
#include "runtime.h"

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "stb_image.h"

#ifdef SD_GUIDE_USE_WEBP
#include <webp/decode.h>
#endif

static constexpr size_t k_max_guide_body   = 16 * 1024 * 1024;
static constexpr size_t k_max_guide_pixels = 4 * 1024 * 1024;
static constexpr int k_max_guide_side      = 8192;
static constexpr std::chrono::seconds k_guide_upload_timeout{30};

struct GuideEndpoint {
    GuideAnnotator annotator;
    std::mutex slot;

    explicit GuideEndpoint(const std::filesystem::path& directory) : annotator(directory) {}
};

static void guide_error(httplib::Response& response, int status, const char* message) {
    response.status = status;
    response.set_content(json{{"error", message}}.dump(), "application/json");
}

static void reject_guide_upload(httplib::Response& response, int status, const char* message) {
    SDHttpServer::close_after_response();
    guide_error(response, status, message);
}

static std::string encode_guide(const std::vector<uint8_t>& map, int width, int height, int channels) {
    const std::vector<uint8_t> png = encode_image_to_vector(EncodedImageFormat::PNG, map.data(), width, height, channels);
    if (png.empty()) {
        throw std::runtime_error("could not encode guide");
    }
    return base64_encode(png);
}

static bool probe_image_dimensions(const std::string& bytes, int& width, int& height) {
    const uint8_t* data = reinterpret_cast<const uint8_t*>(bytes.data());
#ifdef SD_GUIDE_USE_WEBP
    if (WebPGetInfo(data, bytes.size(), &width, &height)) {
        return true;
    }
#endif
    return stbi_info_from_memory(data, static_cast<int>(bytes.size()), &width, &height, nullptr) != 0;
}

static void annotate_guide_body(GuideEndpoint& endpoint, const std::string& bytes, GuideSelection selection, httplib::Response& response) {
    int width        = 0;
    int height       = 0;
    if (bytes.empty() || !probe_image_dimensions(bytes, width, height) || width <= 0 || height <= 0) {
        guide_error(response, 400, "Invalid image");
        return;
    }
    if (width > k_max_guide_side || height > k_max_guide_side ||
        static_cast<size_t>(width) * static_cast<size_t>(height) > k_max_guide_pixels) {
        guide_error(response, 413, "Image exceeds the input limit");
        return;
    }
    int decoded_width  = 0;
    int decoded_height = 0;
    int channels       = 0;
    const FreeUniquePtr<uint8_t> source(load_image_from_memory(bytes.data(), bytes.size(), decoded_width, decoded_height, channels));
    if (!source || decoded_width != width || decoded_height != height || channels != 3) {
        guide_error(response, 400, "Invalid image");
        return;
    }
    try {
        const SDImage image{static_cast<uint32_t>(width), static_cast<uint32_t>(height), 3, source.get()};
        const GuideMaps maps = endpoint.annotator.annotate(image, selection);
        json result{{"pose", nullptr}};
        if (!maps.pose.empty()) {
            result["pose"] = encode_guide(maps.pose, width, height, 3);
        }
        if (selection == GuideSelection::ALL) {
            result["softedge"] = encode_guide(maps.softedge, width, height, 1);
            result["depth"]    = encode_guide(maps.depth, width, height, 1);
        }
        response.set_content(result.dump(), "application/json");
    } catch (const std::exception& error) {
        LOG_WARN("Image guide inference failed: %s", error.what());
        guide_error(response, 503, "Guide inference unavailable");
    }
}

static void read_and_annotate(GuideEndpoint& endpoint, const httplib::Request& request, httplib::Response& response, const httplib::ContentReader& reader) {
    const std::string mode = request.has_param("guides") ? request.get_param_value("guides") : "all";
    if ((mode != "all" && mode != "pose") || request.get_param_value_count("guides") > 1) {
        reject_guide_upload(response, 400, "guides must be all or pose");
        return;
    }
    if (request.get_header_value_u64("Content-Length") > k_max_guide_body) {
        reject_guide_upload(response, 413, "Image exceeds the input limit");
        return;
    }
    // Reserve the slot before reading, so concurrent uploads cannot queue large images in RAM.
    const std::unique_lock<std::mutex> lock(endpoint.slot, std::try_to_lock);
    if (!lock.owns_lock()) {
        response.set_header("Retry-After", "1");
        reject_guide_upload(response, 503, "Annotation service busy");
        return;
    }
    std::string bytes;
    bool oversized                                       = false;
    const std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::now() + k_guide_upload_timeout;
    if (!reader([&](const char* chunk, size_t count) -> bool {
            oversized = count > k_max_guide_body - bytes.size();
            if (oversized || std::chrono::steady_clock::now() > deadline) {
                return false;
            }
            bytes.append(chunk, count);
            return true;
        })) {
        if (oversized) {
            reject_guide_upload(response, 413, "Image exceeds the input limit");
        } else {
            reject_guide_upload(response, 400, "Invalid image");
        }
        return;
    }
    annotate_guide_body(endpoint, bytes, mode == "pose" ? GuideSelection::POSE : GuideSelection::ALL, response);
}

void register_image_guide_endpoint(SDHttpServer& server, const SDSvrParams& params) {
    if (params.guide_model_dir.empty()) {
        return;
    }
    const std::shared_ptr<GuideEndpoint> endpoint =
        std::make_shared<GuideEndpoint>(std::filesystem::u8path(params.guide_model_dir));
    server.Post(k_image_guides_path, [endpoint](const httplib::Request& request, httplib::Response& response,
                                                const httplib::ContentReader& reader) {
        read_and_annotate(*endpoint, request, response, reader);
    });
    server.Post(k_image_guides_path, [](const httplib::Request&, httplib::Response& response) {
        guide_error(response, 400, "Invalid image");
    });
}
