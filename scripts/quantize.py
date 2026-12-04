import os
import re
import glob
import cv2
import onnx
import numpy as np
from onnxruntime.quantization import (
    quantize_static,
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    CalibrationMethod,
)
from onnxruntime.quantization.shape_inference import quant_pre_process


def letterbox(img: np.ndarray, new_shape: int = 640) -> np.ndarray:
    """Resize giữ nguyên tỷ lệ khung hình + thêm viền xám (114) giống hệt lúc inference."""
    h, w = img.shape[:2]
    scale = min(new_shape / h, new_shape / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))

    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w = (new_shape - nw) / 2
    pad_h = (new_shape - nh) / 2

    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return padded


class YoloCalibrationDataReader(CalibrationDataReader):
    def __init__(self, image_dir: str, input_name: str = "images", imgsz: int = 640, max_images: int = 100):
        self.input_name = input_name
        self.imgsz = imgsz
        self.image_paths = sorted(glob.glob(os.path.join(image_dir, "*.jpg")))[:max_images]
        assert len(self.image_paths) > 0, f"Không tìm thấy ảnh trong {image_dir}"
        self.iterator = iter(self.image_paths)
        print(f"      Loaded {len(self.image_paths)} calibration images from {image_dir}")

    def get_next(self):
        img_path = next(self.iterator, None)
        if img_path is None:
            return None

        img = cv2.imread(img_path)
        img = letterbox(img, self.imgsz)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
        img = np.expand_dims(img, axis=0)   # CHW -> NCHW
        return {self.input_name: img}

    def rewind(self):
        self.iterator = iter(self.image_paths)


def find_detect_head_nodes(onnx_path: str) -> list:
    """Tự động tìm các node thuộc khối Detect cuối cùng (nhạy cảm nhất với INT8)."""
    model = onnx.load(onnx_path)
    indices = []
    for node in model.graph.node:
        match = re.search(r"/model\.(\d+)/", node.name)
        if match:
            indices.append(int(match.group(1)))

    if not indices:
        return []

    head_idx = max(indices)
    head_prefix = f"/model.{head_idx}/"
    exclude_nodes = [node.name for node in model.graph.node if head_prefix in node.name]
    print(f"      Detected final head module: '{head_prefix}' ({len(exclude_nodes)} nodes)")
    return exclude_nodes


def run_quantization(
    fp32_path: str = "models/yolo11n_fp32.onnx",
    calib_dir: str = "datasets/coco128/images/train2017",
):
    prep_path = "models/yolo11n_prep.onnx"
    int8_full_path = "models/yolo11n_int8_full.onnx"
    int8_mixed_path = "models/yolo11n_int8_mixed.onnx"

    print("[1/3] Running ONNX Runtime quantization pre-processing...")
    quant_pre_process(
        input_model_path=fp32_path,
        output_model_path=prep_path,
        skip_symbolic_shape=True,
    )

    print("[2/3] Quantizing Full INT8 (Static QDQ - MinMax)...")
    reader_full = YoloCalibrationDataReader(calib_dir, max_images=100)
    quantize_static(
        model_input=prep_path,
        model_output=int8_full_path,
        calibration_data_reader=reader_full,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
    )

    print("[3/3] Quantizing Mixed Precision INT8 (Excluding Detect Head)...")
    exclude_nodes = find_detect_head_nodes(prep_path)
    reader_mixed = YoloCalibrationDataReader(calib_dir, max_images=100)
    quantize_static(
        model_input=prep_path,
        model_output=int8_mixed_path,
        calibration_data_reader=reader_mixed,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        nodes_to_exclude=exclude_nodes,
    )

    print("\n--- Model Size Summary ---")
    for label, path in [("FP32", fp32_path), ("INT8 Full", int8_full_path), ("INT8 Mixed", int8_mixed_path)]:
        size_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"  {label:<12}: {size_mb:.2f} MB  ({path})")


if __name__ == "__main__":
    run_quantization()