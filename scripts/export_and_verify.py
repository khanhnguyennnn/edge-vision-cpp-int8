import os
import time
import numpy as np
import torch
import onnx
import onnxruntime as ort
from ultralytics import YOLO


def export_and_verify(
    model_name: str = "yolo11n.pt",
    imgsz: int = 640,
    opset: int = 17,
    output_dir: str = "models",
):
    os.makedirs(output_dir, exist_ok=True)
    print(f"[1/4] Loading PyTorch model: {model_name}")
    model = YOLO(model_name)

    # 1. Export sang ONNX với kích thước cố định (Static Shape) và rút gọn đồ thị
    print(f"[2/4] Exporting to ONNX (imgsz={imgsz}, opset={opset}, simplify=True)...")
    exported_path = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=opset,
        simplify=True,
        dynamic=False,  # Bắt buộc False để tối ưu cho thiết bị biên & INT8
    )

    final_onnx_path = os.path.join(output_dir, model_name.replace(".pt", "_fp32.onnx"))
    os.replace(exported_path, final_onnx_path)
    file_size_mb = os.path.getsize(final_onnx_path) / (1024 * 1024)
    print(f"      Saved clean ONNX model to: {final_onnx_path} ({file_size_mb:.2f} MB)")

    # 2. Kiểm tra tính hợp lệ của đồ thị ONNX
    print("[3/4] Checking ONNX graph integrity...")
    onnx_model = onnx.load(final_onnx_path)
    onnx.checker.check_model(onnx_model)
    print(f"      Graph valid! Total nodes: {len(onnx_model.graph.node)}")

    for inp in onnx_model.graph.input:
        shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
        print(f"      Input  -> name: '{inp.name}', shape: {shape}")
    for out in onnx_model.graph.output:
        shape = [d.dim_value for d in out.type.tensor_type.shape.dim]
        print(f"      Output -> name: '{out.name}', shape: {shape}")

    # 3. So sánh sai số đầu ra giữa PyTorch và ONNX Runtime
    print("[4/4] Verifying numerical equivalence (PyTorch vs ONNX Runtime)...")
    np.random.seed(42)
    dummy_np = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)
    dummy_torch = torch.from_numpy(dummy_np)

    # Chạy PyTorch (lấy raw network ở chế độ eval)
    pt_net = model.model.eval()
    with torch.no_grad():
        pt_out = pt_net(dummy_torch)
        if isinstance(pt_out, (tuple, list)):
            pt_out = pt_out[0]
        pt_out_np = pt_out.cpu().numpy()

    # Chạy ONNX Runtime
    ort_session = ort.InferenceSession(
        final_onnx_path, providers=["CPUExecutionProvider"]
    )
    input_name = ort_session.get_inputs()[0].name
    ort_out_np = ort_session.run(None, {input_name: dummy_np})[0]

    # Tính toán sai số tuyệt đối
    abs_diff = np.abs(pt_out_np - ort_out_np)
    box_diff = float(np.max(np.abs(pt_out_np[:, :4, :] - ort_out_np[:, :4, :])))
    cls_diff = float(np.max(np.abs(pt_out_np[:, 4:, :] - ort_out_np[:, 4:, :])))

    print(f"      Output shape match  : {pt_out_np.shape == ort_out_np.shape} ({ort_out_np.shape})")
    print(f"      Max box diff (px)   : {box_diff:.6e}")
    print(f"      Max class prob diff : {cls_diff:.6e}")

    assert box_diff < 1e-2, f"Sai số tọa độ box quá lớn: {box_diff}"
    assert cls_diff < 1e-4, f"Sai số xác suất lớp quá lớn: {cls_diff}"
    print("\n[PASS] ONNX model matches PyTorch output within acceptable tolerance!")
    print("\n[PASS] ONNX model matches PyTorch output within acceptable tolerance!")


if __name__ == "__main__":
    export_and_verify()