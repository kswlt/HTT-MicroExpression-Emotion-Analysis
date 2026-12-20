"""Experimental consumers of the immutable V3 store. Run from repository root."""
import hashlib
import json
from pathlib import Path
import sys
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/cloud-v44/behavior_engine"))
from v4 import au

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(path):
    with path.open() as f:
        return list(map(json.loads, f))

def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)

def inputs():
    video, root, out = map(Path, sys.argv[1:4])
    source = json.loads((root / "source.json").read_text())
    if sha(video) != source["sha256"] or source["fps"] != 25 or len(source["windows"]) != 1:
        raise ValueError("source mismatch or unsupported clock")
    for stage in ("face", "stage1", "stage2", "body", "audio", "motion"):
        d = root / stage
        m = json.loads((d/"manifest.json").read_text())
        src = json.dumps(source,sort_keys=True,ensure_ascii=False,separators=(",",":"))
        if m["inputs"]["source"] != hashlib.sha256(src.encode()).hexdigest():
            raise ValueError(stage)
        for file, expected in m["outputs"].items():
            if sha(d/file) != expected:
                raise ValueError(file)
    rows = read(root/"stage1/features.jsonl")
    lo, hi = source["windows"][0]
    for i,r in zip(range(lo,hi),rows,strict=True):
        if r["frame"] != i or r["person_id"] != source["person_id"] or abs(r["pts"]-i/25)>.0001:
            raise ValueError(i)
    return video, root, out, rows, np.load(root/"face/points.npy", mmap_mode="r")

def frames(video, rows):
    cap = cv.VideoCapture(str(video))
    try:
        cap.set(cv.CAP_PROP_POS_FRAMES,rows[0]["frame"])
        for row in rows:
            ok, img = cap.read()
            if not ok or round(cap.get(cv.CAP_PROP_POS_FRAMES)) != row["frame"]+1:
                raise IOError(row["frame"])
            yield row, img
    finally:
        cap.release()

def gate(r):
    if not r["valid"] or r["state"] not in ("detected","redetected"):
        return "invalid"
    if abs(r["yaw"])>25:
        return "profile"
    if r["quality"]<.6:
        return "quality"
    return "eligible"

def align(img, lm, rigid):
    xy = lm[:,:2].astype(float)
    p = np.array([xy[[33,133]].mean(0),xy[[362,263]].mean(0),xy[1],xy[61],xy[291]])
    target = np.array([[38.3,51.7],[73.5,51.5],[56,71.7],[41.5,92.4],[70.7,92.2]])*(256/112)
    if not np.isfinite(xy).all() or np.linalg.norm(p[0]-p[1])<18 or (p<0).any() or (p>=img.shape[1::-1]).any():
        return None
    if rigid:
        # Least squares similarity in the complex plane, no expressive mouth anchors.
        n=5 if rigid=="ls5" else 3
        x,y = (a[:n,0]+1j*a[:n,1] for a in (p,target))
        z = np.vdot(x-x.mean(), y-y.mean()) / np.vdot(x-x.mean(), x-x.mean())
        b = y.mean()-z*x.mean()
        m = np.array([[z.real,-z.imag,b.real],[z.imag,z.real,b.imag]])
    else:
        m,_ = cv.estimateAffinePartial2D(p.astype('f'),target.astype('f'),method=cv.LMEDS)
    if m is None:
        return None
    err = float(np.linalg.norm(p@m[:,:2].T+m[:,2]-target,axis=1).max())
    if err>27:
        return None
    m[:,2]-=16
    patch=cv.warpAffine(img,m,(224,224),borderMode=cv.BORDER_REPLICATE)
    return cv.cvtColor(patch,cv.COLOR_BGR2RGB),m,err
