#include "guide_annotator.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

#include <onnxruntime_cxx_api.h>

#include "common/media_io.h"

namespace sd::guides {

    struct Size {
        int width;
        int height;

        size_t area() const {
            return static_cast<size_t>(width) * static_cast<size_t>(height);
        }
    };

    struct Point {
        int x;
        int y;
    };

    using RGB    = std::array<uint8_t, 3>;
    using Inputs = std::vector<float>;
    using Joint  = std::optional<Point>;

    static constexpr int k_pose_long_edge   = 896;
    static constexpr int k_pose_joints      = 17;
    static constexpr int k_pose_people      = 5;
    static constexpr int k_hed_long_edge    = 768;
    static constexpr int k_hed_minimum_side = 16;
    static constexpr int k_depth_long_edge  = 518;
    static constexpr int k_depth_patch      = 14;
    static constexpr std::array<int, k_pose_joints> k_coco_to_openpose{
        0,
        15,
        14,
        17,
        16,
        5,
        2,
        6,
        3,
        7,
        4,
        11,
        8,
        12,
        9,
        13,
        10,
    };
    static constexpr std::array<Point, 17> k_limbs{{
        {1, 2},
        {1, 5},
        {2, 3},
        {3, 4},
        {5, 6},
        {6, 7},
        {1, 8},
        {8, 9},
        {9, 10},
        {1, 11},
        {11, 12},
        {12, 13},
        {1, 0},
        {0, 14},
        {14, 16},
        {0, 15},
        {15, 17},
    }};
    static constexpr std::array<RGB, 18> k_colors{{
        {255, 0, 0},
        {255, 85, 0},
        {255, 170, 0},
        {255, 255, 0},
        {170, 255, 0},
        {85, 255, 0},
        {0, 255, 0},
        {0, 255, 85},
        {0, 255, 170},
        {0, 255, 255},
        {0, 170, 255},
        {0, 85, 255},
        {0, 0, 255},
        {85, 0, 255},
        {170, 0, 255},
        {255, 0, 255},
        {255, 0, 170},
        {255, 0, 85},
    }};

    static Size image_size(const SDImage& image) {
        return {static_cast<int>(image.width), static_cast<int>(image.height)};
    }

    static Size fit_long_edge(Size source, int long_edge, int multiple = 1) {
        const double scale = static_cast<double>(long_edge) / std::max(source.width, source.height);
        return {
            std::max(1, static_cast<int>(std::lround(source.width * scale / multiple))) * multiple,
            std::max(1, static_cast<int>(std::lround(source.height * scale / multiple))) * multiple,
        };
    }

    static Inputs prepare_image(const SDImage& source, Size resized, Size canvas, const std::array<float, 3>& bias, const std::array<float, 3>& scale) {
        std::vector<uint8_t> rgb(resized.area() * 3);
        if (!resize_rgb_image(source, rgb.data(), resized.width, resized.height)) {
            throw std::runtime_error("could not resize guide input");
        }
        Inputs input(canvas.area() * 3, 0.0f);
        for (int y = 0; y < canvas.height; ++y) {
            const size_t source_row = static_cast<size_t>(std::min(y, resized.height - 1)) * resized.width;
            const size_t output_row = static_cast<size_t>(y) * canvas.width;
            for (int x = 0; x < canvas.width; ++x) {
                const size_t source_pixel = source_row + std::min(x, resized.width - 1);
                for (size_t channel = 0; channel < 3; ++channel) {
                    input[channel * canvas.area() + output_row + x] = rgb[source_pixel * 3 + channel] * scale[channel] + bias[channel];
                }
            }
        }
        return input;
    }

    static std::vector<Ort::Value> run_model(Ort::Session& session, Inputs& input, Size canvas, const char* const* outputs, size_t output_count) {
        const std::array<int64_t, 4> shape{1, 3, canvas.height, canvas.width};
        const Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const Ort::Value tensor      = Ort::Value::CreateTensor<float>(memory, input.data(), input.size(),
                                                                       shape.data(), shape.size());
        const char* const input_name = "image";
        return session.Run(Ort::RunOptions{}, &input_name, &tensor, 1, outputs, output_count);
    }

    static std::vector<int64_t> float_shape(const Ort::Value& value) {
        if (!value.IsTensor()) {
            throw std::runtime_error("guide model output is not a tensor");
        }
        const Ort::TensorTypeAndShapeInfo info = value.GetTensorTypeAndShapeInfo();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            throw std::runtime_error("guide model output is not float32");
        }
        return info.GetShape();
    }

    static std::vector<uint8_t> render_plane(const Ort::Value& output, Size canvas, Size crop, Size source, bool relative_depth) {
        const std::vector<int64_t> expected = relative_depth
                                                  ? std::vector<int64_t>{1, canvas.height, canvas.width}
                                                  : std::vector<int64_t>{1, 1, canvas.height, canvas.width};
        if (float_shape(output) != expected) {
            throw std::runtime_error("unexpected guide model output dimensions");
        }
        std::vector<float> resized(source.area());
        if (!resize_guide_plane(output.GetTensorData<float>(), crop.width, crop.height, canvas.width,
                                resized.data(), source.width, source.height, relative_depth) ||
            !std::all_of(resized.begin(), resized.end(), [](float value) { return std::isfinite(value); })) {
            throw std::runtime_error("invalid guide map");
        }
        float lower = 0.0f;
        float range = 1.0f;
        if (relative_depth) {
            const std::pair<std::vector<float>::const_iterator, std::vector<float>::const_iterator> bounds =
                std::minmax_element(resized.cbegin(), resized.cend());
            lower = *bounds.first;
            range = *bounds.second - lower;
        }
        std::vector<uint8_t> pixels(source.area(), 0);
        if (range > 0.0f) {
            std::transform(resized.cbegin(), resized.cend(), pixels.begin(), [lower, range](float value) -> uint8_t {
                return static_cast<uint8_t>(255.0f * std::clamp((value - lower) / range, 0.0f, 1.0f));
            });
        }
        return pixels;
    }

    static void paint_disk(std::vector<uint8_t>& raster, Size size, Point center, int radius, const RGB& color) {
        for (int y = std::max(0, center.y - radius); y <= std::min(size.height - 1, center.y + radius); ++y) {
            const int dy = y - center.y;
            for (int x = std::max(0, center.x - radius); x <= std::min(size.width - 1, center.x + radius); ++x) {
                const int dx = x - center.x;
                if (dx * dx + dy * dy <= radius * radius) {
                    const size_t offset = (static_cast<size_t>(y) * size.width + x) * 3;
                    std::copy(color.begin(), color.end(), raster.data() + offset);
                }
            }
        }
    }

    static void paint_limb(std::vector<uint8_t>& raster, Size size, Point start, Point end, int radius, RGB color) {
        for (uint8_t& component : color) {
            component = static_cast<uint8_t>(static_cast<float>(component) * 0.6f);
        }
        const int steps = std::max(std::abs(end.x - start.x), std::abs(end.y - start.y));
        if (steps == 0) {
            paint_disk(raster, size, start, radius, color);
            return;
        }
        // Sample one center per pixel along the dominant axis for continuous thick limbs.
        for (int step = 0; step <= steps; ++step) {
            const double t = static_cast<double>(step) / steps;
            const Point point{
                start.x + static_cast<int>(std::lround(t * (end.x - start.x))),
                start.y + static_cast<int>(std::lround(t * (end.y - start.y))),
            };
            paint_disk(raster, size, point, radius, color);
        }
    }

    static Joint project_joint(float x, float y, Size source, Size resized) {
        const double width  = resized.width;
        const double height = resized.height;
        if (!std::isfinite(x) || !std::isfinite(y) || x < 0.0f || x >= width || y < 0.0f || y >= height) {
            return std::nullopt;
        }
        return Point{
            std::min(source.width - 1, static_cast<int>(std::lround(static_cast<double>(x) * source.width / width))),
            std::min(source.height - 1, static_cast<int>(std::lround(static_cast<double>(y) * source.height / height))),
        };
    }

    static std::vector<uint8_t> render_pose(const std::vector<Ort::Value>& result, Size size, Size resized) {
        const std::vector<int64_t> people = float_shape(result[0]);
        if (people.size() != 1 || people[0] < 0 || people[0] > k_pose_people ||
            float_shape(result[1]) != std::vector<int64_t>{people[0], k_pose_joints, 3} ||
            float_shape(result[2]) != std::vector<int64_t>{people[0], k_pose_joints}) {
            throw std::runtime_error("unexpected pose model output dimensions");
        }
        const float* confidence = result[0].GetTensorData<float>();
        const float* keypoints  = result[1].GetTensorData<float>();
        const float* scores     = result[2].GetTensorData<float>();
        const int radius        = std::max(1, static_cast<int>(std::lround(std::min(size.width, size.height) / 128.0)));
        std::vector<uint8_t> raster;
        for (int64_t person = 0; person < people[0]; ++person) {
            if (!(confidence[person] >= 0.7f)) {
                continue;
            }
            std::array<Joint, 18> joints{};
            for (size_t index = 0; index < k_coco_to_openpose.size(); ++index) {
                const size_t joint = static_cast<size_t>(person) * k_pose_joints + index;
                if (scores[joint] > 0.0f) {
                    joints[k_coco_to_openpose[index]] =
                        project_joint(keypoints[joint * 3], keypoints[joint * 3 + 1], size, resized);
                }
            }
            // COCO provides shoulder joints, while the OpenPose palette also expects a neck.
            if (joints[2] && joints[5]) {
                joints[1] = Point{(joints[2]->x + joints[5]->x) / 2, (joints[2]->y + joints[5]->y) / 2};
            }
            bool drawn = false;
            for (size_t index = 0; index < k_limbs.size(); ++index) {
                const Point limb = k_limbs[index];
                if (joints[limb.x] && joints[limb.y]) {
                    if (raster.empty()) {
                        raster.resize(size.area() * 3, 0);
                    }
                    paint_limb(raster, size, *joints[limb.x], *joints[limb.y], radius, k_colors[index]);
                    drawn = true;
                }
            }
            if (drawn) {
                for (size_t joint = 0; joint < joints.size(); ++joint) {
                    if (joints[joint]) {
                        paint_disk(raster, size, *joints[joint], radius, k_colors[joint]);
                    }
                }
            }
        }
        return raster;
    }

}  // namespace sd::guides

struct GuideAnnotator::Models {
    std::filesystem::path directory;
    Ort::Env environment{ORT_LOGGING_LEVEL_ERROR, "sd-guides"};
    Ort::SessionOptions options;
    std::unique_ptr<Ort::Session> pose;
    std::unique_ptr<Ort::Session> softedge;
    std::unique_ptr<Ort::Session> depth;

    explicit Models(const std::filesystem::path& model_directory) : directory(model_directory) {
        options.SetIntraOpNumThreads(static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 4u)));
    }

    Ort::Session& session(std::unique_ptr<Ort::Session>& cached, const char* filename) {
        if (!cached) {
            const std::filesystem::path path = directory / filename;
            cached                           = std::make_unique<Ort::Session>(environment, path.c_str(), options);
        }
        return *cached;
    }
};

GuideAnnotator::GuideAnnotator(const std::filesystem::path& directory)
    : models_(std::make_unique<Models>(directory)) {}

GuideAnnotator::~GuideAnnotator() = default;

GuideMaps GuideAnnotator::annotate(const SDImage& source, GuideSelection selection) {
    using namespace sd::guides;
    const Size size      = image_size(source);
    const int long_edge  = std::max(size.width, size.height);
    const Size pose_size = fit_long_edge(size, std::min(k_pose_long_edge, long_edge));
    const std::array<float, 3> zero{0.0f, 0.0f, 0.0f};
    constexpr float unit = 1.0f / 255.0f;
    Inputs pose_input    = prepare_image(source, pose_size, pose_size, zero, {unit, unit, unit});
    const std::array<const char*, 3> pose_outputs{"scores", "keypoints", "keypoint_scores"};
    const std::vector<Ort::Value> pose = run_model(models_->session(models_->pose, "pose.onnx"),
                                                   pose_input, pose_size, pose_outputs.data(), pose_outputs.size());
    GuideMaps maps;
    maps.pose = render_pose(pose, size, pose_size);
    if (selection == GuideSelection::POSE) {
        return maps;
    }

    const Size hed_size = fit_long_edge(size, std::min(k_hed_long_edge, long_edge));
    const Size hed_canvas{std::max(k_hed_minimum_side, hed_size.width), std::max(k_hed_minimum_side, hed_size.height)};
    Inputs hed_input                  = prepare_image(source, hed_size, hed_canvas, zero, {1.0f, 1.0f, 1.0f});
    const char* const hed_output      = "softedge";
    const std::vector<Ort::Value> hed = run_model(models_->session(models_->softedge, "softedge.onnx"),
                                                  hed_input, hed_canvas, &hed_output, 1);
    maps.softedge                     = render_plane(hed.front(), hed_canvas, hed_size, size, false);

    const Size depth_size = fit_long_edge(size, k_depth_long_edge, k_depth_patch);
    // Depth Anything V2 takes patch-aligned RGB with the ImageNet normalization.
    Inputs depth_input                  = prepare_image(source, depth_size, depth_size,
                                                        {-0.485f / 0.229f, -0.456f / 0.224f, -0.406f / 0.225f},
                                                        {unit / 0.229f, unit / 0.224f, unit / 0.225f});
    const char* const depth_output      = "depth";
    const std::vector<Ort::Value> depth = run_model(models_->session(models_->depth, "depth.onnx"),
                                                    depth_input, depth_size, &depth_output, 1);
    maps.depth                          = render_plane(depth.front(), depth_size, depth_size, size, true);
    return maps;
}
