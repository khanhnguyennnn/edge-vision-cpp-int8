#include "detector.hpp"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace fs = std::filesystem;

static bool is_video_source(const std::string& src) {
    if (src == "webcam" || src == "0" || src == "1" || src == "2") return true;
    std::string ext = fs::path(src).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return (ext == ".mp4" || ext == ".avi" || ext == ".mov" || ext == ".mkv");
}

static void draw_hud(cv::Mat& frame, const std::string& model_name,
                     double infer_ms, double fps, size_t obj_count) {
    cv::Mat overlay = frame.clone();
    cv::rectangle(overlay, cv::Point(10, 10), cv::Point(330, 96), cv::Scalar(20, 20, 20), cv::FILLED);
    cv::addWeighted(overlay, 0.65, frame, 0.35, 0, frame);

    std::ostringstream l1, l2, l3;
    l1 << "Model : " << model_name;
    l2 << std::fixed << std::setprecision(1) << "Infer : " << infer_ms << " ms | " << fps << " FPS";
    l3 << "Objects: " << obj_count;

    cv::putText(frame, l1.str(), cv::Point(20, 34), cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    cv::putText(frame, l2.str(), cv::Point(20, 60), cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 128), 2, cv::LINE_AA);
    cv::putText(frame, l3.str(), cv::Point(20, 84), cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(220, 220, 220), 1, cv::LINE_AA);
}

static int run_video_mode(YoloDetector& detector, const std::string& model_path,
                          const std::string& source, const std::string& output_path) {
    cv::VideoCapture cap;
    bool is_cam = (source == "webcam" || source == "0" || source == "1" || source == "2");
    if (is_cam) {
        int cam_idx = (source == "webcam") ? 0 : std::stoi(source);
        std::cout << "[INFO] Opening camera index " << cam_idx << "..." << std::endl;
        cap.open(cam_idx);
        if (!cap.isOpened()) {
            std::cout << "[WARN] Default backend failed, trying DirectShow..." << std::endl;
            cap.open(cam_idx, cv::CAP_DSHOW);
        }
    } else {
        cap.open(source);
    }

    if (!cap.isOpened()) {
        std::cerr << "[ERROR] Cannot open video source: " << source << std::endl;
        return 1;
    }

    int width  = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    double src_fps = cap.get(cv::CAP_PROP_FPS);
    if (src_fps <= 1.0 || src_fps > 120.0) src_fps = 25.0;
    std::cout << "[INFO] Source opened: " << width << "x" << height << " @ " << src_fps << " FPS" << std::endl;

    cv::VideoWriter writer;
    if (!output_path.empty()) {
        int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
        writer.open(output_path, fourcc, src_fps, cv::Size(width, height));
        if (writer.isOpened()) {
            std::cout << "[INFO] Recording output video to: " << output_path << std::endl;
        }
    }

    std::string model_name = fs::path(model_path).filename().string();
    std::cout << "[INFO] Running real-time detection. Press 'q' or 'ESC' to quit." << std::endl;

    cv::Mat frame;
    double smooth_ms = 0.0;
    int frame_count = 0;

    while (cap.read(frame)) {
        if (frame.empty()) {
            std::cerr << "[WARN] Received empty frame, stopping." << std::endl;
            break;
        }
        frame_count++;

        auto t0 = std::chrono::high_resolution_clock::now();
        auto detections = detector.detect(frame);
        auto t1 = std::chrono::high_resolution_clock::now();

        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        smooth_ms = (smooth_ms == 0.0) ? ms : (0.85 * smooth_ms + 0.15 * ms);
        double fps = 1000.0 / smooth_ms;

        YoloDetector::draw_detections(frame, detections);
        draw_hud(frame, model_name, smooth_ms, fps, detections.size());

        if (writer.isOpened()) writer.write(frame);

        cv::imshow("Edge Vision C++ (INT8 Real-Time)", frame);
        int key = cv::waitKey(1);
        if (key == 'q' || key == 'Q' || key == 27) break;
    }

    if (frame_count == 0) {
        std::cerr << "[ERROR] Camera opened but returned 0 frames." << std::endl;
    }

    cap.release();
    if (writer.isOpened()) writer.release();
    cv::destroyAllWindows();
    std::cout << "[INFO] Finished (" << frame_count << " frames processed)." << std::endl;
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cout << "Usage:\n"
                  << "  Image  : edge_vision <model.onnx> <image.jpg> [output.jpg]\n"
                  << "  Webcam : edge_vision <model.onnx> webcam [output.mp4]\n"
                  << "  Video  : edge_vision <model.onnx> <input.mp4> [output.mp4]\n";
        return 1;
    }

    std::string model_path  = argv[1];
    std::string source_path = argv[2];
    std::string output_path = (argc >= 4) ? argv[3] : "";

    std::cout << "[INFO] Loading model: " << model_path << std::endl;
    YoloDetector detector(model_path, 640, 0.25f, 0.45f, 4);

    if (is_video_source(source_path)) {
        return run_video_mode(detector, model_path, source_path, output_path);
    }

    cv::Mat image = cv::imread(source_path);
    if (image.empty()) {
        std::cerr << "[ERROR] Cannot read image: " << source_path << std::endl;
        return 1;
    }

    if (output_path.empty()) output_path = "output.jpg";

    auto detections = detector.detect(image);
    std::cout << "[INFO] Detected " << detections.size() << " objects." << std::endl;

    cv::Mat vis = image.clone();
    YoloDetector::draw_detections(vis, detections);
    cv::imwrite(output_path, vis);
    std::cout << "[INFO] Saved visualized output to: " << output_path << std::endl;

    std::cout << "[INFO] Running benchmark (20 warmup + 100 runs)..." << std::endl;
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