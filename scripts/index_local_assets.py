#!/usr/bin/env python3
"""Write a local-only SHA manifest for source, models, ASR snapshot and V3.7 outputs."""
import argparse
import hashlib
import json
from pathlib import Path


def record(path, label):
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return {"id": label, "bytes": path.stat().st_size, "sha256": h.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--asr-model", type=Path, required=True)
    parser.add_argument("--v37-root", type=Path, default=Path("outputs/huang_v37"))
    parser.add_argument("--publish-dir", type=Path, default=Path("publish/Huang_V37_WarmWhite"))
    parser.add_argument("--out", type=Path, default=Path("docs/HANDOVER_ASSETS.local.json"))
    args = parser.parse_args()
    models = [Path("models/face_landmarker.task"), Path("models/fer_v3.onnx"), Path("models/enet_b2_7.onnx")]
    videos = [
        "short_landscape_1320_1338.mp4", "short_portrait_1320_1338.mp4",
        "full_landscape_1250_tail.mp4", "full_portrait_1250_tail.mp4",
    ]
    outputs = [record(args.v37_root / "stage4/V3.mp4", "stage4/V3.mp4"),
               record(args.v37_root / "audio/transcript.jsonl", "audio/transcript.jsonl")]
    outputs.extend(record(args.publish_dir / name, "publish/" + name) for name in videos)
    asr = []
    for path in sorted(args.asr_model.rglob("*")):
        if path.is_file():
            asr.append(record(path, str(path.relative_to(args.asr_model))))
    result = {
        "note": "Local-only SHA index. Never commit/upload source media, model weights, ASR snapshots or generated videos.",
        "source": record(args.source, "user_supplied_video.mp4"),
        "source_clock": {"analysis_start_seconds": 770.0, "analysis_end_seconds": 878.68},
        "models": [record(path, path.name) for path in models],
        "asr_model_files": asr,
        "outputs": outputs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote local index: {args.out} ({len(asr)} ASR model files)")


if __name__ == "__main__":
    main()
