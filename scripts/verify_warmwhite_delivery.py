"""Verify warm-white Huang sample/full exports against the source media clock."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np


FILES = {
    "v33": {
        "short_landscape_1250_1308_r2.mp4": (1920, 1080, 18.0, 770.0, [0.0, 9.0, 16.0]),
        "short_portrait_1250_1308_r2.mp4": (1080, 1920, 18.0, 770.0, [0.0, 9.0, 16.0]),
        "full_landscape_1250_tail.mp4": (1920, 1080, 108.68, 770.0, [0.0, 54.0, 104.68]),
        "full_portrait_1250_tail.mp4": (1080, 1920, 108.68, 770.0, [0.0, 54.0, 104.68]),
    },
    "v34_samples": {
        "short_landscape_1250_1308_r2.mp4": (1920, 1080, 18.0, 770.0, [0.0, 9.0, 16.0]),
        "short_portrait_1250_1308_r2.mp4": (1080, 1920, 18.0, 770.0, [0.0, 9.0, 16.0]),
        "short_landscape_1320_1338.mp4": (1920, 1080, 18.0, 800.0, [0.0, 9.0, 16.0]),
        "short_portrait_1320_1338.mp4": (1080, 1920, 18.0, 800.0, [0.0, 9.0, 16.0]),
    },
    "v34_full": {
        "full_landscape_1250_tail.mp4": (1920, 1080, 108.68, 770.0, [0.0, 54.0, 104.68]),
        "full_portrait_1250_tail.mp4": (1080, 1920, 108.68, 770.0, [0.0, 54.0, 104.68]),
    },
    "v35_samples": {
        "short_landscape_1250_1308.mp4": (1920, 1080, 18.0, 770.0, [0.0, 9.0, 16.0]),
        "short_portrait_1250_1308.mp4": (1080, 1920, 18.0, 770.0, [0.0, 9.0, 16.0]),
        "short_landscape_1320_1338.mp4": (1920, 1080, 18.0, 800.0, [0.0, 9.0, 16.0]),
        "short_portrait_1320_1338.mp4": (1080, 1920, 18.0, 800.0, [0.0, 9.0, 16.0]),
    },
    "v35_full": {
        "full_landscape_1250_tail.mp4": (1920, 1080, 108.68, 770.0, [0.0, 54.0, 104.68]),
        "full_portrait_1250_tail.mp4": (1080, 1920, 108.68, 770.0, [0.0, 54.0, 104.68]),
    },
    "v37_samples": {
        "short_landscape_1320_1338.mp4": (1920, 1080, 18.0, 800.0, [0.0, 9.0, 16.0]),
        "short_portrait_1320_1338.mp4": (1080, 1920, 18.0, 800.0, [0.0, 9.0, 16.0]),
    },
    "v37_full": {
        "full_landscape_1250_tail.mp4": (1920, 1080, 108.68, 770.0, [0.0, 54.0, 104.68]),
        "full_portrait_1250_tail.mp4": (1080, 1920, 108.68, 770.0, [0.0, 54.0, 104.68]),
    },
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def probe(path):
    return json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration,size:stream=codec_name,codec_type,width,height,r_frame_rate,sample_rate,channels",
        "-of", "json", str(path),
    ]))


def decode(path):
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"], check=True)


def audio(path, start, duration):
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-ss", str(start), "-i", str(path), "-t", str(duration),
        "-vn", "-ac", "1", "-ar", "8000", "-f", "f32le", "-",
    ])
    signal = np.frombuffer(raw, dtype="<f4").copy()
    signal -= signal.mean()
    return signal


def compare_audio(source, output, source_start, output_start, duration):
    a = audio(source, source_start, duration)
    b = audio(output, output_start, duration)
    corr = np.correlate(a, b, "full")
    lags = np.arange(-len(b) + 1, len(a))
    allowed = np.abs(lags) <= 4000
    lag = int(lags[allowed][np.argmax(corr[allowed])])
    if lag >= 0:
        x, y = a[lag:lag + len(b) - lag], b[:len(b) - lag]
    else:
        x, y = a[:len(a) + lag], b[-lag:]
    similarity = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
    result = {"source_time_seconds": source_start, "output_time_seconds": output_start,
              "offset_seconds": lag / 8000, "normalized_correlation": similarity}
    if abs(result["offset_seconds"]) > 0.02 or similarity < 0.95:
        raise ValueError(f"audio alignment failed: {output} at {source_start}: {result}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--profile", choices=FILES, default="v33")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {"source": str(args.source.resolve()), "source_sha256": sha256(args.source),
              "source_offset_seconds": 770.0, "files": {}}
    for name, (width, height, duration, source_start, offsets) in FILES[args.profile].items():
        path = args.directory / name
        info = probe(path)
        streams = info["streams"]
        video = next(s for s in streams if s["codec_type"] == "video")
        sound = next(s for s in streams if s["codec_type"] == "audio")
        if (video["codec_name"] != "h264" or sound["codec_name"] != "aac"
                or video["width"] != width or video["height"] != height
                or video["r_frame_rate"] != "25/1"
                or abs(float(info["format"]["duration"]) - duration) > .04):
            raise ValueError(f"media properties differ from expected H.264/AAC export: {path}")
        decode(path)
        sync = []
        for rel in offsets:
            clip_len = 1.5 if name.startswith("short_") else 3.0
            sync.append(compare_audio(args.source, path, source_start + rel, rel, clip_len))
        result["files"][name] = {
            "sha256": sha256(path), "bytes": int(info["format"]["size"]),
            "duration_seconds": float(info["format"]["duration"]),
            "width": width, "height": height, "fps": 25,
            "video_codec": video["codec_name"], "audio_codec": sound["codec_name"],
            "audio_sample_rate": int(sound["sample_rate"]),
            "full_decode": "passed", "audio_sync": sync,
        }
    output = args.output or args.directory / f"verification_{args.profile}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(output.resolve())


if __name__ == "__main__":
    main()
