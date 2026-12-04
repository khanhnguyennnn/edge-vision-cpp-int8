import os
from ultralytics import YOLO

MODELS = {
    "FP32": "models/yolo11n_fp32.onnx",
    "INT8_Full": "models/yolo11n_int8_full.onnx",
    "INT8_Mixed": "models/yolo11n_int8_mixed.onnx",
}

results_summary = []

for name, path in MODELS.items():
    print(f"\n========== Evaluating {name} ==========")
    model = YOLO(path, task="detect")
    metrics = model.val(data="coco128.yaml", imgsz=640, verbose=False, plots=False)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    results_summary.append({
        "name": name,
        "size_mb": size_mb,
        "map50": metrics.box.map50,
        "map50_95": metrics.box.map,
    })

print("\n================ BENCHMARK SUMMARY ================")
print(f"{'Model':<12} | {'Size (MB)':<10} | {'mAP@0.5':<10} | {'mAP@0.5:0.95':<12}")
print("-" * 52)
for r in results_summary:
    print(f"{r['name']:<12} | {r['size_mb']:<10.2f} | {r['map50']:<10.4f} | {r['map50_95']:<12.4f}")