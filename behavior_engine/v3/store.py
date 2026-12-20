"""Content-addressed immutable stage outputs. Manifests commit last."""
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

PID = "target_focus"
ROOT = Path(__file__).resolve().parents[2]
STATES = {"detected", "redetected", "predicted", "interpolated", "held", "invalid", "missing"}


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def digest(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for data in iter(lambda: file.read(1048576), b""):
            h.update(data)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    with Path(path).open() as file:
        for line in file:
            yield json.loads(line)


def write(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(encode(obj) + "\n")
    os.replace(tmp, path)


def dump(path, rows):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as stream:
        for row in rows:
            stream.write(encode(row) + "\n")
    os.replace(tmp, path)


def measured(row):
    return row["state"] in ("detected", "redetected") and row["quality_ok"]


def check_links(rows, events):
    index = {r["frame"]: r for r in rows}
    if len(index) != len(rows):
        raise ValueError("duplicate observation")
    for e in events:
        if not e["onset"] <= e["apex"] <= e["offset"]:
            raise ValueError("unordered boundaries")
        for key in ("onset", "apex", "offset"):
            r = index[e[key]]
            if (r["version"] != e["version"] or r["window"] != e["window"]
                    or e["person_id"] not in (r["person_id"], "global_audio")
                    or r["pts"] != e[key + "_sec"]):
                raise ValueError("source mismatch")
        if (e["person_id"] == "global_audio") != (e["modality"] == "audio"):
            raise ValueError("wrong lane")


class FeatureStore:
    def __init__(self, root, video, windows=None, *, person_id=PID):
        self.video = Path(video).resolve()
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        if self.root.name == "v2" or (self.root/"stage1/manifest.json").exists() and not (self.root/"source.json").exists():
            raise ValueError("use a dedicated V3 directory")
        probe = json.loads(subprocess.check_output([
            "ffprobe","-v","error","-select_streams","v:0","-show_entries",
            "stream=width,height,avg_frame_rate:packet=pts_time","-of","json",str(self.video)]))
        meta = probe["streams"][0]
        self.w, self.h = meta["width"], meta["height"]
        a,b = map(int,meta["avg_frame_rate"].split("/"))
        self.fps = a/b
        self.pts = sorted(float(p["pts_time"]) for p in probe["packets"])
        if any(abs(i/self.fps-t)>1e-5 for i,t in enumerate(self.pts)):
            raise ValueError("V3 requires zero-based CFR input")
        self.windows = windows or [[0,len(self.pts)]]
        end = 0
        for lo,hi in self.windows:
            if not end<=lo<hi<=len(self.pts):
                raise ValueError("overlap or invalid bounds")
            end = hi
        self.source = dict(schema=3,sha256=sha(video),fps=self.fps,frames=len(self.pts),
                           windows=self.windows,width=self.w,height=self.h,person_id=person_id)
        f = self.root/"source.json"
        if f.exists() and read(f)!=self.source:
            raise ValueError("immutable run, select a new output directory")
        write(f,self.source)
        self.ids = {}

    def stage(self, name, deps, params, modules, run):
        d = self.root/name
        d.mkdir(parents=True,exist_ok=True)
        manifest = d/"manifest.json"
        inputs = dict(source=digest(self.source),parents={k:self.ids[k] for k in deps},
                      params=params,code={str(p):sha(ROOT/p) for p in modules+["behavior_engine/v3/store.py"]})
        version = digest(inputs)
        if manifest.exists():
            old = read(manifest)
            if old["version"]!=version or old["inputs"]!=inputs:
                raise ValueError(f"{name}: upstream or code changed, start a new run")
            if any(not (d/k).is_file() or sha(d/k)!=v for k,v in old["outputs"].items()):
                raise ValueError(f"{name}: corrupt artifact")
            print("verified",name,flush=True)
        else:
            tic=time.monotonic()
            print("running",name,version[:10],flush=True)
            run(d,version)
            files={str(p.relative_to(d)):sha(p) for p in sorted(d.rglob("*")) if p.is_file() and p.suffix!=".tmp"}
            if not files:
                raise ValueError("empty stage")
            old=dict(version=version,inputs=inputs,outputs=files,elapsed=round(time.monotonic()-tic,3))
            write(manifest,old)
            print(name,old["elapsed"],flush=True)
        self.ids[name]=digest([version,old["outputs"]])
        return d

    def frames(self, stride=1):
        import cv2 as cv
        cap=cv.VideoCapture(str(self.video))
        try:
            for win,(lo,hi) in enumerate(self.windows):
                if lo:
                    cap.set(cv.CAP_PROP_POS_FRAMES,lo)
                for i in range(lo,hi):
                    if not cap.grab():
                        raise IOError(i)
                    if (i-lo)%stride==0:
                        ok,img=cap.retrieve()
                        if not ok:
                            raise IOError(i)
                        yield win,i,img
        finally:
            cap.release()
