#pragma once

#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

struct Detection {
    cv::Rect box;
    float confidence;
    int class_id;
};

struct BenchmarkStats {
    double mean_ms;
    double p95_ms;
    double p99_ms;
    double fps;
};

class YoloDetector {
public:
    YoloDetector(const std::string& model_path,
                 int input_size = 640,
                 float conf_threshold = 0.25f,
                 float iou_threshold = 0.45f,
                 int num_threads = 4);

    std::vector<Detection> detect(const cv::Mat& image);
    BenchmarkStats benchmark(const cv::Mat& image, int warmup_runs = 20, int test_runs = 100);
    static void draw_detections(cv::Mat& image, const std::vector<Detection>& detections);

private:
    cv::Mat letterbox(const cv::Mat& src, float& scale, int& pad_x, int& pad_y) const;
    void preprocess(const cv::Mat& img, std::vector<float>& input_tensor,
                    float& scale, int& pad_x, int& pad_y) const;
    std::vector<Detection> postprocess(const float* output_data,
                                       const std::vector<int64_t>& output_shape,
                                       float scale, int pad_x, int pad_y,
                                       const cv::Size& orig_size) const;

    int input_size_;
    float conf_threshold_;
    float iou_threshold_;

    Ort::Env env_;
    Ort::SessionOptions session_options_;
    Ort::Session session_{nullptr};
    Ort::MemoryInfo memory_info_;

    std::string input_name_;
    std::string output_name_;
};