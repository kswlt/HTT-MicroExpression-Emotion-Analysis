#!/usr/bin/env python3
"""Compare CPU/CUDA HSE outputs on actual, previously tracked target-face crops."""
import argparse
import json
import time
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from behavior_engine.stage1.macro.hsemotion_b2 import MacroExpressionPerceiver, _crop
from behavior_engine.v3.store import lines, measured, sha


def rows(root):
    return [r for r in lines(Path(root) / "face/observations.jsonl") if measured(r)]


def load_tiles(video, root, count):
    records = rows(root)
    if len(records) < count:
        raise ValueError(f"requested {count} crops but only {len(records)} valid face observations exist")
    indices = np.linspace(0, len(records) - 1, count, dtype=int)
    chosen = [records[i] for i in indices]
    points = np.load(Path(root) / "face/points.npy", mmap_mode="r")
    cap = cv.VideoCapture(str(video))
    tiles = []
    try:
        for record in chosen:
            cap.set(cv.CAP_PROP_POS_FRAMES, record["frame"])
            ok, image = cap.read()
            if not ok:
                raise IOError(f"failed to read source frame {record['frame']}")
            tiles.append(_crop(image, points[record["landmark_index"]], 260))
    finally:
        cap.release()
    return chosen, tiles


def model(checkpoint, provider):
    result = MacroExpressionPerceiver({"macro_expression": {
        "model_path": str(checkpoint), "intra_op_threads": 3, "provider": provider,
    }})
    if not result.available:
        raise RuntimeError(f"HSE {provider} initialization failed: {result.reason}")
    return result


def infer(instance, tiles):
    values = []
    for tile in tiles:
        left = instance._infer_tile(tile)
        right = instance._infer_tile(cv.flip(tile, 1))
        values.append((left + right) / 2)
    return np.asarray(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("v37_root", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/enet_b2_7.onnx"))
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path("outputs/ort_cuda_probe.json"))
    args = parser.parse_args()
    chosen, tiles = load_tiles(args.source, args.v37_root, args.samples)
    cpu = model(args.model, "cpu")
    gpu = model(args.model, "cuda")
    # Warm up kernels and allocation before timing the matched paired sample.
    cpu._infer_tile(tiles[0]); gpu._infer_tile(tiles[0])
    t = time.perf_counter(); a = infer(cpu, tiles); cpu_seconds = time.perf_counter() - t
    t = time.perf_counter(); b = infer(gpu, tiles); gpu_seconds = time.perf_counter() - t
    delta = np.abs(a - b)
    result = {
        "scope": "runtime parity probe only; not expression accuracy validation",
        "source_sha256": sha(args.source), "model_sha256": sha(args.model),
        "samples": len(tiles), "frames": [r["frame"] for r in chosen],
        "cpu_providers": cpu.providers, "cuda_providers": gpu.providers,
        "cpu_seconds": cpu_seconds, "cuda_seconds": gpu_seconds,
        "max_absolute_probability_delta": float(delta.max()),
        "mean_absolute_probability_delta": float(delta.mean()),
        "cuda_result_finite": bool(np.isfinite(b).all()),
        "cuda_probability_sums_max_error": float(np.abs(b.sum(axis=1) - 1).max()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not gpu.providers or gpu.providers[0] != "CUDAExecutionProvider" or not result["cuda_result_finite"]:
        raise SystemExit("CUDA provider did not produce a valid inference result")


if __name__ == "__main__":
    main()
