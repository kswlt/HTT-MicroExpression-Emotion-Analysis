#!/usr/bin/env python3
"""Fetch pinned V3 model assets without overwriting mismatched local files."""
import argparse
import hashlib
import os
from pathlib import Path
import urllib.request


MODELS = {
    "face_landmarker": {
        "file": "face_landmarker.task",
        "url": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "size": 3_758_596,
        "sha256": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    },
    "fer_v3": {
        "file": "fer_v3.onnx",
        "url": "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/facial_expression_recognition/facial_expression_recognition_mobilefacenet_2022july.onnx",
        "size": 4_791_892,
        "sha256": "4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9",
    },
    "enet_b2_7": {
        "file": "enet_b2_7.onnx",
        "url": "https://github.com/HSE-asavchenko/face-emotion-recognition/raw/refs/heads/main/models/affectnet_emotions/onnx/enet_b2_7.onnx",
        "size": 30_774_088,
        "sha256": "7863032d8c0c0bc259aa0dd7b8ebf6b607af454e7a0ea82be2b37767914ecd0f",
    },
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(path, spec):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    size = path.stat().st_size
    digest = sha256(path)
    if size != spec["size"] or digest != spec["sha256"]:
        raise ValueError(f"asset verification failed for {path}: size={size}, sha256={digest}")
    return {"path": str(path.resolve()), "bytes": size, "sha256": digest, "verified": True}


def fetch(path, spec):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return verify(path, spec)
    part = path.with_name(path.name + ".download-part")
    try:
        request = urllib.request.Request(spec["url"], headers={"User-Agent": "Kahuang-local-model-bootstrap/1"})
        with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as out:
            while data := response.read(1 << 20):
                out.write(data)
        record = verify(part, spec)
        os.replace(part, path)
        record["path"] = str(path.resolve())
        return record
    finally:
        part.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--only", choices=(*MODELS, "all"), default="all")
    parser.add_argument("--check", action="store_true", help="verify existing files only; never download")
    args = parser.parse_args()
    names = list(MODELS) if args.only == "all" else [args.only]
    for name in names:
        spec = MODELS[name]
        path = args.models_dir / spec["file"]
        record = verify(path, spec) if args.check else fetch(path, spec)
        print(f"{name}: verified {record['bytes']} bytes sha256={record['sha256']} path={record['path']}")


if __name__ == "__main__":
    main()
