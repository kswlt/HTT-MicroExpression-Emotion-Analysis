"""Create a source-matched ROI from an already rendered archival clip."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def _hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--roi", nargs=4, type=int, required=True, metavar=("X","Y","WIDTH","HEIGHT"))
    args = p.parse_args(argv)
    src, out = args.input.resolve(), args.output.absolute()
    if out.exists() or out.with_suffix(".source.json").exists():
        raise FileExistsError(out)
    m = json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
                                           "-show_entries","stream=width,height","-of","json",str(src)]))
    w0,h0 = m["streams"][0]["width"],m["streams"][0]["height"]
    x,y,w,h = args.roi
    if any(z % 2 for z in args.roi) or min(x,y)<0 or min(w,h)<16 or x+w>w0 or y+h>h0:
        raise ValueError("ROI must have even coordinates and dimensions inside the source")
    out.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(["ffmpeg","-nostdin","-v","error","-n","-i",str(src),"-map","0:v:0","-map","0:a:0?",
                    "-vf",f"crop={w}:{h}:{x}:{y}","-c:v","libx264","-preset","veryfast","-crf","17",
                    "-fps_mode","passthrough","-c:a","copy","-movflags","+faststart",str(out)],check=True)
    with out.with_suffix(".source.json").open("x",encoding="utf-8") as f:
        json.dump({"input_sha256":_hash(src),"derived_sha256":_hash(out),"roi_xywh":args.roi,
                   "clock":"archive playback PTS; not original program clock",
                   "method":"crop only and re-encode video; preserve audio and frame cadence",
                   "limitations":"Processed source may contain edits, slow motion or baked text inside the ROI."},f,indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
