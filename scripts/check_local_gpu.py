#!/usr/bin/env python3
"""Report local video/GPU Python readiness without printing secrets."""
import importlib.metadata as metadata
import shutil
import subprocess
import sys


PACKAGES = ("numpy", "scipy", "opencv-contrib-python", "mediapipe", "onnxruntime", "PyYAML", "Pillow")


def main():
    print("python:", sys.version.split()[0], sys.executable)
    missing = []
    for package in PACKAGES:
        try:
            print(f"{package}: {metadata.version(package)}")
        except metadata.PackageNotFoundError:
            print(f"{package}: MISSING")
            missing.append(package)
    try:
        import onnxruntime as ort
        print("onnxruntime_providers:", ",".join(ort.get_available_providers()))
    except ImportError:
        pass
    for name in ("ffmpeg", "ffprobe", "nvidia-smi"):
        print(f"{name}:", shutil.which(name) or "MISSING")
    smi = shutil.which("nvidia-smi")
    if smi:
        result = subprocess.run([smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, check=False)
        print("gpu:", result.stdout.strip() if result.returncode == 0 else "QUERY_FAILED")
        if result.returncode:
            print("gpu_query_error:", result.stderr[-500:])
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
