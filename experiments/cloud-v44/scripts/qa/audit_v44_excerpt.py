"""Check exported excerpts against the exact analysis input, without using a network."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def probe(path, *details):
    return json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", *details, "-of", "json", str(path)]))


def audio16(path, at, length):
    stream = subprocess.check_output(["ffmpeg", "-v", "error", "-ss", str(at), "-i",
                                      str(path), "-t", str(length), "-map", "0:a:0",
                                      "-ac", "1", "-ar", "16000", "-f", "s16le", "-"])
    return np.frombuffer(stream, dtype="<i2").astype(float)


def audit(source, out):
    manifest = json.loads((out/"render_manifest.json").read_text())
    assert digest(source) == manifest["source_sha256"], "Source does not match analysis manifest"
    start, end = (manifest[x] for x in ("start_source_s", "end_source_s"))
    fps = float(Fraction(manifest["rate"]))
    n = manifest["frame_count"]
    assert n > 0 and abs((end-start)*fps-n) < .01
    raw_source = audio16(source, start, end-start)
    qc={}
    for form, record in manifest["formats"].items():
        path=out/(form+".mp4")
        assert digest(path) == record["sha256"]
        info=probe(path, "-show_entries", "stream=codec_type,codec_name,width,height,nb_frames")
        v=next(x for x in info["streams"] if x["codec_type"]=="video")
        assert [v["width"],v["height"]] == record["video"]
        points=probe(path,"-select_streams","v:0","-show_packets","-show_entries","packet=pts_time")
        pts=np.array(sorted(float(p["pts_time"]) for p in points["packets"]))
        assert len(pts) == n == int(v["nb_frames"])
        error=float(np.max(np.abs(pts-np.arange(n)/fps)))
        assert error<.0005, error
        output=audio16(path, 0, end-start)
        k=min(len(raw_source),len(output))
        assert k>=int(16000*(end-start-.05)), "Truncated output waveform"
        if np.std(raw_source[:k]) < 1 or np.std(output[:k]) < 1:
            raise ValueError("Audio correlation is indeterminate for near-silence")
        corr=float(np.corrcoef(raw_source[:k],output[:k])[0,1])
        assert corr>.985, corr
        subprocess.run(["ffmpeg","-v","error","-xerror","-i",str(path),"-f","null","-"],check=True)
        qc[form]={"dimensions":record["video"],"frames":n,"max_pts_error_s":error,
                  "source_audio_zero_lag_correlation":corr,"sha256":record["sha256"]}
    return {"range_archive_s":[start,end],"source_sha256":manifest["source_sha256"],"video_qc":qc}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source",type=Path)
    ap.add_argument("render_dir",type=Path)
    ns=ap.parse_args()
    print(json.dumps(audit(ns.source,ns.render_dir),indent=2))


if __name__=="__main__":
    main()
