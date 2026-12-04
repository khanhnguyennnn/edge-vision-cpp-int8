# Edge Vision Pipeline: YOLO11n INT8 Quantization & C++ Real-Time Inference

An end-to-end Edge AI object detection pipeline demonstrating ONNX export, Static INT8 Post-Training Quantization (PTQ) with layer sensitivity analysis, and a standalone C++17 real-time inference engine powered by **ONNX Runtime** and **OpenCV**.

## Live Demo (C++ CPU INT8 Real-Time)

![Real-Time INT8 Demo](assets/demo.gif)

## Pipeline Architecture

```text
PyTorch (YOLO11n FP32)
   │  [scripts/export_and_verify.py] -> Static Shape (1×3×640×640), Opset 17, Numerical Verification
   ▼
ONNX FP32 (10.24 MB)
   │  [scripts/quantize_int8.py]     -> Static QDQ INT8, Per-Channel Weights, Entropy Calibration
   │                                    + Mixed-Precision (Detect Head kept in FP32)
   ▼
ONNX INT8 Mixed Opt (~4.30 MB)
   │  [cpp_inference/]               -> Standalone C++17 Engine (Letterbox -> ORT CPU -> NMS)
   │                                    Supports Image Benchmark, Live Webcam & Video Recording
   ▼
Real-Time CPU Detection (37.63 FPS / 26.58 ms)
```

## Benchmark Results

Accuracy evaluated on `coco128` (`640×640`). Latency benchmarked in C++ (`Release` build, 4 intra-op threads, 20 warmup runs + 100 timed runs on CPU):

| Model Variant | Quantization Config | Size (MB) | mAP@0.5 | mAP@0.5:0.95 | Mean Latency | P95 / P99 Latency | Throughput |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP32 Baseline** | Float32 | 10.24 | 0.6774 | 0.5083 | 36.24 ms | 43.68 / 60.04 ms | 27.59 FPS |
| **INT8 Full** | Static QDQ (MinMax) | 2.98 | 0.0000 | 0.0000 | — | — | — |
| **INT8 Mixed** | Static QDQ (MinMax, FP32 Head) | 4.30 | 0.6118 | 0.4378 | — | — | — |
| **INT8 Mixed Opt** | Static QDQ (Per-Channel, Entropy, FP32 Head) | ~4.30 | **0.6534** | **0.4866** | **26.58 ms** | **38.49 / 51.05 ms** | **37.63 FPS** |

### Key Engineering Findings
* **Why Full INT8 collapsed to `0.0000` mAP:** YOLO11's final Detect Head concatenates bounding box coordinates (pixel scale `0–640`) and class probabilities (`0–1`) into a single output tensor (`output0`). Uniform 8-bit quantization across both scales crushes class probabilities to zero.
* **Mixed-Precision Recovery:** Programmatically isolating and excluding the final Detect module (`/model.23/`) from quantization restores detection accuracy to `0.6118` mAP@0.5 while reducing model size by **58%**.
* **Per-Channel + Entropy Calibration:** Switching from per-tensor `MinMax` to `per_channel=True` with `Entropy` (KL-divergence) calibration mitigates SiLU activation outliers, recovering **+0.0416 mAP@0.5** (`0.6118` → `0.6534`) and **+0.0488 mAP@0.5:0.95** (`0.4378` → `0.4866`), keeping total drop within ~2.4 points of FP32.
* **C++ CPU Deployment Gains:** Deploying the optimized INT8 model in C++ delivers a **1.36× speedup** (**26.7% lower mean latency**, **15.0% lower P99 latency**), crossing the 30 FPS real-time threshold on CPU.

## Visual Comparison (FP32 vs. INT8 Mixed Opt)

| FP32 Baseline (`36.24 ms` / `27.59 FPS`) | INT8 Mixed Opt (`26.58 ms` / `37.63 FPS`) |
| :---: | :---: |
| ![FP32 Output](assets/out_fp32.jpg) | ![INT8 Output](assets/out_int8.jpg) |

## Repository Structure

```text
edge-vision-cpp-int8/
├── assets/                     # Demo GIF, test input, and FP32 vs. INT8 comparison images
│   ├── demo.gif
│   ├── test.jpg
│   ├── out_fp32.jpg
│   └── out_int8.jpg
├── cpp_inference/              # Standalone C++17 inference & real-time video engine
│   ├── include/detector.hpp
│   ├── src/detector.cpp
│   ├── src/main.cpp
│   └── CMakeLists.txt
├── scripts/                    # Python export, verification, PTQ, and mAP evaluation
│   ├── export_and_verify.py
│   ├── quantize_int8.py
│   └── eval_models.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Export, Quantize & Evaluate (Python)
```bash
pip install -r requirements.txt

# 1. Export YOLO11n to static FP32 ONNX and verify numerical equivalence
python scripts/export_and_verify.py

# 2. Run Static INT8 PTQ (Full, Mixed, and Per-Channel Entropy Mixed)
python scripts/quantize_int8.py

# 3. Evaluate mAP@0.5 and mAP@0.5:0.95 across all variants
python scripts/eval_models.py
```

### 2. Build & Run C++ Inference Engine
**Prerequisites:** CMake (≥ 3.16), Ninja, OpenCV 4, and ONNX Runtime C++ (tested on Windows MSYS2 UCRT64 with `g++ 15.2.0`).

```bash
cd cpp_inference
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_DIR="D:/libs/onnxruntime"
cmake --build build

# Image detection + latency benchmark (20 warmup + 100 timed runs)
./build/edge_vision.exe ../models/yolo11n_fp32.onnx ../assets/test.jpg ../assets/out_fp32.jpg
./build/edge_vision.exe ../models/yolo11n_int8_opt.onnx ../assets/test.jpg ../assets/out_int8.jpg

# Real-time webcam detection (press 'q' or 'ESC' to quit; optional output video recording)
./build/edge_vision.exe ../models/yolo11n_int8_opt.onnx webcam ../assets/demo.mp4

# Video file inference
./build/edge_vision.exe ../models/yolo11n_int8_opt.onnx ../assets/input.mp4 ../assets/demo.mp4
```