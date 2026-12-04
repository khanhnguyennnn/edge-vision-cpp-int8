#include "detector.hpp"
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cout << "Usage: edge_vision <model.onnx> <image.jpg> [output.jpg]\n";
        return 1;
    }

    std::string model_path  = argv[1];
    std::string image_path  = argv[2];
    std::string output_path = (argc >= 4) ? argv[3] : "output.jpg";

    cv::Mat image = cv::imread(image_path);
    if (image.empty()) {
        std::cerr << "[ERROR] Cannot read image: " << image_path << "\n";
        return 1;
    }

    std::cout << "[INFO] Loading model: " << model_path << "\n";
    YoloDetector detector(model_path, 640, 0.25f, 0.45f, 4);

    // 1. Chạy nhận diện và lưu ảnh kết quả
    auto detections = detector.detect(image);
    std::cout << "[INFO] Detected " << detections.size() << " objects.\n";

    cv::Mat vis = image.clone();
    YoloDetector::draw_detections(vis, detections);
    cv::imwrite(output_path, vis);
    std::cout << "[INFO] Saved visualized output to: " << output_path << "\n";

    // 2. Chạy Benchmark (20 warmup + 100 test runs)
    std::cout << "[INFO] Running benchmark (20 warmup + 100 runs)...\n";
    auto stats = detector.benchmark(image, 20, 100);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "\n========== C++ BENCHMARK RESULT ==========\n"
              << "Model       : " << model_path << "\n"
              << "Mean Latency: " << stats.mean_ms << " ms\n"
              << "P95 Latency : " << stats.p95_ms  << " ms\n"
              << "P99 Latency : " << stats.p99_ms  << " ms\n"
              << "Throughput  : " << stats.fps     << " FPS\n"
              << "==========================================\n";
    return 0;
}