#include "detector.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numeric>

static const std::vector<std::string> COCO_CLASSES = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
};

YoloDetector::YoloDetector(const std::string& model_path,
                           int input_size,
                           float conf_threshold,
                           float iou_threshold,
                           int num_threads)
    : input_size_(input_size),
      conf_threshold_(conf_threshold),
      iou_threshold_(iou_threshold),
      env_(ORT_LOGGING_LEVEL_WARNING, "YoloEdgeInference"),
      memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {

    session_options_.SetIntraOpNumThreads(num_threads);
    session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

#ifdef _WIN32
    std::wstring wide_path(model_path.begin(), model_path.end());
    session_ = Ort::Session(env_, wide_path.c_str(), session_options_);
#else
    session_ = Ort::Session(env_, model_path.c_str(), session_options_);
#endif

    Ort::AllocatorWithDefaultOptions allocator;
    input_name_ = session_.GetInputNameAllocated(0, allocator).get();
    output_name_ = session_.GetOutputNameAllocated(0, allocator).get();
}

cv::Mat YoloDetector::letterbox(const cv::Mat& src, float& scale, int& pad_x, int& pad_y) const {
    int w = src.cols;
    int h = src.rows;
    scale = std::min(static_cast<float>(input_size_) / w,
                     static_cast<float>(input_size_) / h);

    int new_w = static_cast<int>(std::round(w * scale));
    int new_h = static_cast<int>(std::round(h * scale));

    cv::Mat resized;
    cv::resize(src, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

    int dw = input_size_ - new_w;
    int dh = input_size_ - new_h;
    pad_x = dw / 2;
    pad_y = dh / 2;

    cv::Mat padded;
    cv::copyMakeBorder(resized, padded,
                       pad_y, dh - pad_y,
                       pad_x, dw - pad_x,
                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
    return padded;
}

void YoloDetector::preprocess(const cv::Mat& img, std::vector<float>& input_tensor,
                              float& scale, int& pad_x, int& pad_y) const {
    cv::Mat padded = letterbox(img, scale, pad_x, pad_y);
    cv::Mat rgb;
    cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);

    int area = input_size_ * input_size_;
    input_tensor.resize(3 * area);

    // Chuyển đổi HWC (uint8) -> CHW (float32 chuẩn hóa [0, 1])
    for (int y = 0; y < input_size_; ++y) {
        const cv::Vec3b* row = rgb.ptr<cv::Vec3b>(y);
        for (int x = 0; x < input_size_; ++x) {
            int idx = y * input_size_ + x;
            input_tensor[idx]            = row[x][0] / 255.0f;
            input_tensor[area + idx]     = row[x][1] / 255.0f;
            input_tensor[2 * area + idx] = row[x][2] / 255.0f;
        }
    }
}

std::vector<Detection> YoloDetector::postprocess(const float* output_data,
                                                 const std::vector<int64_t>& output_shape,
                                                 float scale, int pad_x, int pad_y,
                                                 const cv::Size& orig_size) const {
    // YOLO11 output shape: [1, 84, 8400] -> channels = 84 (4 box + 80 classes), anchors = 8400
    int num_channels = static_cast<int>(output_shape[1]);
    int num_anchors  = static_cast<int>(output_shape[2]);
    int num_classes  = num_channels - 4;

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> class_ids;

    for (int i = 0; i < num_anchors; ++i) {
        float max_score = 0.0f;
        int best_class = -1;

        for (int c = 0; c < num_classes; ++c) {
            float score = output_data[(4 + c) * num_anchors + i];
            if (score > max_score) {
                max_score = score;
                best_class = c;
            }
        }

        if (max_score < conf_threshold_) continue;

        float cx = output_data[0 * num_anchors + i];
        float cy = output_data[1 * num_anchors + i];
        float bw = output_data[2 * num_anchors + i];
        float bh = output_data[3 * num_anchors + i];

        // Quy đổi tọa độ từ ảnh letterbox về ảnh gốc
        float x0 = (cx - bw * 0.5f - pad_x) / scale;
        float y0 = (cy - bh * 0.5f - pad_y) / scale;
        float x1 = (cx + bw * 0.5f - pad_x) / scale;
        float y1 = (cy + bh * 0.5f - pad_y) / scale;

        int left   = std::clamp(static_cast<int>(std::round(x0)), 0, orig_size.width - 1);
        int top    = std::clamp(static_cast<int>(std::round(y0)), 0, orig_size.height - 1);
        int right  = std::clamp(static_cast<int>(std::round(x1)), 0, orig_size.width - 1);
        int bottom = std::clamp(static_cast<int>(std::round(y1)), 0, orig_size.height - 1);

        boxes.emplace_back(left, top, right - left, bottom - top);
        scores.push_back(max_score);
        class_ids.push_back(best_class);
    }

    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, scores, conf_threshold_, iou_threshold_, indices);

    std::vector<Detection> results;
    results.reserve(indices.size());
    for (int idx : indices) {
        results.push_back({boxes[idx], scores[idx], class_ids[idx]});
    }
    return results;
}

std::vector<Detection> YoloDetector::detect(const cv::Mat& image) {
    std::vector<float> input_tensor;
    float scale = 1.0f;
    int pad_x = 0, pad_y = 0;
    preprocess(image, input_tensor, scale, pad_x, pad_y);

    std::vector<int64_t> input_shape = {1, 3, input_size_, input_size_};
    Ort::Value input_ort = Ort::Value::CreateTensor<float>(
        memory_info_, input_tensor.data(), input_tensor.size(),
        input_shape.data(), input_shape.size());

    const char* input_names[]  = {input_name_.c_str()};
    const char* output_names[] = {output_name_.c_str()};

    auto output_tensors = session_.Run(
        Ort::RunOptions{nullptr}, input_names, &input_ort, 1, output_names, 1);

    auto shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();
    const float* out_ptr = output_tensors[0].GetTensorData<float>();

    return postprocess(out_ptr, shape, scale, pad_x, pad_y, image.size());
}

BenchmarkStats YoloDetector::benchmark(const cv::Mat& image, int warmup_runs, int test_runs) {
    std::vector<float> input_tensor;
    float scale = 1.0f;
    int pad_x = 0, pad_y = 0;
    preprocess(image, input_tensor, scale, pad_x, pad_y);

    std::vector<int64_t> input_shape = {1, 3, input_size_, input_size_};
    Ort::Value input_ort = Ort::Value::CreateTensor<float>(
        memory_info_, input_tensor.data(), input_tensor.size(),
        input_shape.data(), input_shape.size());

    const char* input_names[]  = {input_name_.c_str()};
    const char* output_names[] = {output_name_.c_str()};

    // Khởi động (Warm-up) để ổn định CPU cache
    for (int i = 0; i < warmup_runs; ++i) {
        session_.Run(Ort::RunOptions{nullptr}, input_names, &input_ort, 1, output_names, 1);
    }

    std::vector<double> latencies;
    latencies.reserve(test_runs);

    for (int i = 0; i < test_runs; ++i) {
        auto t0 = std::chrono::high_resolution_clock::now();
        session_.Run(Ort::RunOptions{nullptr}, input_names, &input_ort, 1, output_names, 1);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        latencies.push_back(ms);
    }

    std::sort(latencies.begin(), latencies.end());
    double sum = std::accumulate(latencies.begin(), latencies.end(), 0.0);
    double mean_ms = sum / latencies.size();
    double p95_ms  = latencies[static_cast<size_t>(0.95 * latencies.size())];
    double p99_ms  = latencies[static_cast<size_t>(0.99 * latencies.size())];

    return {mean_ms, p95_ms, p99_ms, 1000.0 / mean_ms};
}

void YoloDetector::draw_detections(cv::Mat& image, const std::vector<Detection>& detections) {
    for (const auto& det : detections) {
        cv::rectangle(image, det.box, cv::Scalar(0, 255, 0), 2);
        std::string label = (det.class_id >= 0 && det.class_id < static_cast<int>(COCO_CLASSES.size()))
                                ? COCO_CLASSES[det.class_id]
                                : std::to_string(det.class_id);
        label += " " + cv::format("%.2f", det.confidence);

        int baseline = 0;
        cv::Size text_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        int top = std::max(det.box.y, text_size.height + 4);
        cv::rectangle(image,
                      cv::Point(det.box.x, top - text_size.height - 4),
                      cv::Point(det.box.x + text_size.width + 4, top),
                      cv::Scalar(0, 255, 0), cv::FILLED);
        cv::putText(image, label, cv::Point(det.box.x + 2, top - 2),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
    }
}