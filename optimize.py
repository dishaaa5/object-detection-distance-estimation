import time
import argparse
import numpy as np
import torch
from ultralytics import YOLO
from config import FINE_TUNED_MODEL, PRETRAINED_MODEL, IMAGE_WIDTH, IMAGE_HEIGHT


def benchmark_fps(weights, device="cpu", n_frames=100):
    """
    Measure how many frames per second the model can process.
    Run on both CPU and GPU to compare.
    """
    model  = YOLO(weights)
    dummy  = [
        np.random.randint(0, 255, (IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)
        for _ in range(n_frames)
    ]

    print(f"\nBenchmarking on {device.upper()} ({n_frames} frames)...")
    start = time.time()

    for frame in dummy:
        model.predict(frame, device=device, verbose=False)

    elapsed = time.time() - start
    fps     = n_frames / elapsed

    print(f"  Time  : {elapsed:.2f}s")
    print(f"  FPS   : {fps:.2f}")
    return fps


def export_onnx(weights, output="models/model.onnx"):
    """
    Export model to ONNX format.
    ONNX runs faster on CPU and works on edge devices like Raspberry Pi.
    """
    model = YOLO(weights)
    model.export(format="onnx", dynamic=True, simplify=True)
    print(f"ONNX model exported → {output}")


def export_int8(weights):
    """
    INT8 Quantization — reduces model size and speeds up inference.
    Normal model uses 32-bit floats. INT8 uses 8-bit integers.
    Result: ~4x smaller, ~2x faster, tiny accuracy drop.
    """
    model = YOLO(weights)
    model.export(format="onnx", int8=True)
    print("INT8 quantized model exported!")


def compare_before_after(original_weights, quantized_weights, n_frames=50):
    """
    Compare FPS before and after quantization.
    This is the 'before vs after' result the assignment asks for.
    """
    print("\n" + "="*50)
    print("  BEFORE vs AFTER Optimization")
    print("="*50)

    fps_before = benchmark_fps(original_weights,  device="cpu", n_frames=n_frames)
    fps_after  = benchmark_fps(quantized_weights, device="cpu", n_frames=n_frames)

    speedup = fps_after / fps_before if fps_before > 0 else 0

    print("\n── Summary ──────────────────────────")
    print(f"  FPS before : {fps_before:.2f}")
    print(f"  FPS after  : {fps_after:.2f}")
    print(f"  Speedup    : {speedup:.2f}x")
    print("─────────────────────────────────────")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights",   default=PRETRAINED_MODEL)
    parser.add_argument("--benchmark", action="store_true",
                        help="Run FPS benchmark")
    parser.add_argument("--export",    action="store_true",
                        help="Export to ONNX")
    parser.add_argument("--quantize",  action="store_true",
                        help="Export INT8 quantized model")
    args = parser.parse_args()

    if args.benchmark:
        benchmark_fps(args.weights, device="cpu")

    if args.export:
        export_onnx(args.weights)

    if args.quantize:
        export_int8(args.weights)