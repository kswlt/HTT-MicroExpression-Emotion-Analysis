"""Audit reproducibility and UI artifacts of a completed V4 run."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import re


def _read(d,name):
    with (d/name).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def audit(root, decode=False):
    root=Path(root).resolve()
    m=json.loads((root/"manifest.json").read_text())
    events=_read(root,"observations.jsonl")
    links=_read(root,"interaction_timing.jsonl")
    ids={e["event_id"] for e in events}
    if len(ids)!=len(events) or len(events)!=m["events"] or len(links)!=m["links"]:
        raise ValueError("manifest count mismatch")
    if any(not set(e["related_event_ids"]) <= ids or e["status"]!="temporal_association_only" for e in links):
        raise ValueError("unresolved or overclaiming interaction relation")
    result={"event_classes":dict(Counter(e["kind"] for e in events)),
            "tracks_with_events":len(set(e["actor_id"] for e in events)),
            "evidence_links_verified":0,"decoded":False}
    if (root/"review.html").is_file():
        hrefs=re.findall(r'(?:src|href)="([^"]+)"',(root/"review.html").read_text())
        for href in hrefs:
            target=(root/href).resolve()
            if not target.is_relative_to(root) or not target.is_file() or target.stat().st_size<=0:
                raise ValueError(f"broken review artifact: {href}")
        result["evidence_links_verified"]=len(hrefs)
    if decode:
        f=root/"review_16x9.mp4"
        info=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_entries",
            "stream=codec_type,width,height,nb_frames,duration","-of","json",str(f)]))
        v=next(s for s in info["streams"] if s["codec_type"]=="video")
        a=next((s for s in info["streams"] if s["codec_type"]=="audio"),None)
        if v["width"]*9 != v["height"]*16:
            raise ValueError("not a 16:9 output")
        if a and abs(float(a["duration"])-float(v["duration"]))>.10:
            raise ValueError("audio/video duration mismatch")
        subprocess.run(["ffmpeg","-nostdin","-v","error","-xerror","-i",str(f),"-f","null","-"],check=True)
        result.update(decoded=True,video=v,audio=a,bytes=f.stat().st_size)
    return result


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument("directory")
    p.add_argument("--decode",action="store_true")
    a=p.parse_args(argv)
    print(json.dumps(audit(a.directory,a.decode),indent=2,ensure_ascii=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
