#!/usr/bin/env python3
"""Report local video/GPU Python readiness without printing secrets."""
import importlib.metadata as metadata
import argparse
import shutil
import subprocess
import sys


PACKAGES = ("numpy", "scipy", "opencv-contrib-python", "mediapipe", "PyYAML", "Pillow")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-cuda", action="store_true", help="fail unless CUDAExecutionProvider loads")
    args = parser.parse_args()
    print("python:", sys.version.split()[0], sys.executable)
    missing = []
    for package in PACKAGES:
        try:
            print(f"{package}: {metadata.version(package)}")
        except metadata.PackageNotFoundError:
            print(f"{package}: MISSING")
            missing.append(package)
    ort_dist = None
    for candidate in ("onnxruntime-gpu", "onnxruntime"):
        try:
            ort_dist = f"{candidate} {metadata.version(candidate)}"
            break
        except metadata.PackageNotFoundError:
            pass
    print("onnxruntime_package:", ort_dist or "MISSING")
    if ort_dist is None:
        missing.append("onnxruntime or onnxruntime-gpu")
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
        print("onnxruntime_providers:", ",".join(providers))
    except ImportError:
        providers = []
    for name in ("ffmpeg", "ffprobe", "nvidia-smi"):
        print(f"{name}:", shutil.which(name) or "MISSING")
    smi = shutil.which("nvidia-smi")
    if smi:
        result = subprocess.run([smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, check=False)
        print("gpu:", result.stdout.strip() if result.returncode == 0 else "QUERY_FAILED")
        if result.returncode:
            print("gpu_query_error:", result.stderr[-500:])
    if args.require_cuda and "CUDAExecutionProvider" not in providers:
        print("required provider missing: CUDAExecutionProvider")
        return 1
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
