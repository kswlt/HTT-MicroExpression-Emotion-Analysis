"""Run the existing offline MediaPipe hand detector on exact frames of a scoped stage."""
from __future__ import annotations
import argparse
from dataclasses import asdict
from hashlib import file_digest
import json
from pathlib import Path

import cv2 as cv

from behavior_engine.stage1.hands.hands_backend import HandsPerceiver


def digest(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("video",type=Path)
    p.add_argument("stage",type=Path)
    p.add_argument("--start",type=float,required=True)
    p.add_argument("--end",type=float,required=True)
    ns=p.parse_args()
    m=json.loads((ns.stage/"manifest.json").read_text())
    assert m["data_version"]["source_sha256"]==digest(ns.video)
    shots=json.loads((ns.stage/"shots.json").read_text())
    shot=next(s["shot_id"] for s in shots
              if s["time_range"]["start_sec"]<=ns.start<ns.end<=s["time_range"]["end_sec"])
    clock={}
    for line in (ns.stage/"requested_frames.jsonl").read_text().splitlines():
        r=json.loads(line)
        t=r["pts_sec"]
        if ns.start<=t<ns.end:
            clock[r["source_frame"]]=t
    assert sorted(clock)==list(range(min(clock),max(clock)+1))
    cap=cv.VideoCapture(str(ns.video))
    cv.setNumThreads(1)
    ptr=min(clock)
    assert cap.set(cv.CAP_PROP_POS_FRAMES,ptr)
    h=HandsPerceiver({"hands":{"enabled":True}})
    if not h.backend:
        raise RuntimeError(h.info())
    observations=[]
    counts={}
    try:
        for i,t in sorted(clock.items()):
            assert int(cap.get(cv.CAP_PROP_POS_FRAMES))==i
            ok,frame=cap.read()
            if not ok:
                raise RuntimeError(f"Cannot decode frame {i}")
            # Run with no face boxes to keep hand observations anonymous.
            rows=h.process(frame,i,t,[],[],shot)
            counts[i]=len(rows)
            observations.extend(asdict(x) for x in rows)
    finally:
        cap.release()
        h.close()
    path=ns.stage/"hand_observations.jsonl"
    tmp=path.with_suffix(".tmp")
    with tmp.open("x") as f:
        for r in observations:
            f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n")
    tmp.rename(path)
    print(json.dumps({"source_sha256":m["data_version"]["source_sha256"],"start_s":ns.start,
                      "end_s":ns.end,"frames":len(counts),"frames_with_at_least_one_hand":sum(bool(v) for v in counts.values()),
                      "observations":len(observations),"observation_sha256":digest(path),
                      "identity":"unassigned", "confidence":"presence of landmarks, not calibrated probability"},indent=2))


if __name__=="__main__":
    main()
