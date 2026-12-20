"""Exact HUANG archive AU sample look-up; explicit nulls, no smoothing or face inference."""
import argparse
import hashlib
import json
import math
import subprocess
import zipfile
from pathlib import Path

# Reviewed single-subject archive takes; multi-panel shots 6, 10, 12 and 19 excluded.
LEGACY_SHOTS = {0, 7, 13, 17, 21, 23}
DENSE_ACTOR = "scoped_p_s002_mp001"

def load_bundle(path):
    z=zipfile.ZipFile(path)
    index={f.removeprefix("./"):d for d,f in (line.split(maxsplit=1) for line in
                                           z.read("SHA256SUMS.txt").decode().splitlines())}
    def read(name, lines=False):
        raw=z.read(name)
        if hashlib.sha256(raw).hexdigest()!=index.get(name):
            raise ValueError("unverified archive member: "+name)
        return [json.loads(x) for x in raw.splitlines() if x] if lines else json.loads(raw)
    return z,read

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("old",type=Path)
    p.add_argument("dense",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    with args.source.open("rb") as f:
        source_hash=hashlib.file_digest(f,"sha256").hexdigest()
    v2,old=load_bundle(args.old)
    v4,new=load_bundle(args.dense)
    with v2,v4:
        old_src=old("evidence/clip1/source.source.json")
        new_src=new("qc/source.source.json")
        if old_src!=new_src or old_src["input_sha256"]!=source_hash:
            raise ValueError("AU release or archive source mismatch")
        src=old_src["derived_sha256"]
        dense_meta=new("aus/manifest.json")["face_au"]
        old_stage=old("evidence/clip1/stage1-manifest.json")["data_version"]
        if src!=dense_meta["source_sha256"] or src!=old_stage["source_sha256"]:
            raise ValueError("inference source digests disagree")
        legacy=old("evidence/clip1/face_au.jsonl",True)
        dense=new("aus/face_au.jsonl",True)
        availability=new("aus/face_au_availability.jsonl",True)
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_frames",
          "-show_entries","frame=best_effort_timestamp_time","-of","json",str(args.source)]))
    clock=[float(r["best_effort_timestamp_time"]) for r in info["frames"]]
    if len(clock)!=2867 or any(a>=b for a,b in zip(clock,clock[1:])):
        raise ValueError("unexpected archive PTS grid")
    def verify(row):
        n=row["source_frame"]
        if type(n) is not int or not 0<=n<len(clock) or abs(clock[n]-row["pts_sec"])>2e-6:
            raise ValueError("measurement does not match source presentation time")
        values=row.get("intensity_0_to_5")
        if values is not None and any(not math.isfinite(v) or not 0<=v<=5 for v in values.values()):
            raise ValueError("invalid AU measurement")
        return n
    def sample(n,scope,status="no_au_observation",au=None,verified=False):
        return {"source_frame":n,"pts_sec":clock[n],"subject_verified":verified,
                "au_status":status,"au":au,"eye":None,"mouth":None,"scope":scope}

    out={n:sample(n,"identity_not_verified") for n in range(len(clock))}
    candidates={}
    for row in legacy:
        n=verify(row)
        if row["shot_id"] in LEGACY_SHOTS and not 57<=clock[n]<63.3:
            candidates.setdefault(n,[]).append(row)
    for n, rows in candidates.items():
        if len(rows)==1:
            row=rows[0]
            out[n]=sample(n,"v4.2_single_subject_archive_take","measured",row["intensity_0_to_5"],True)
    dense_by={}
    for row in dense:
        n=verify(row)
        if row["actor_id"]==DENSE_ACTOR and 57<=clock[n]<63.3:
            if n in dense_by:
                raise ValueError("duplicate dense sample")
            dense_by[n]=row
    assigned=set()
    for audit in availability:
        n=verify(audit)
        if audit["actor_id"]!=DENSE_ACTOR or not 57<=clock[n]<63.3:
            continue
        status=audit["status"]
        if n in assigned or (status=="measured")!=(n in dense_by):
            raise ValueError("dense model availability disagrees with observed row")
        assigned.add(n)
        measured=dense_by[n]["intensity_0_to_5"] if n in dense_by else None
        out[n]=sample(n,"v4.4_same_track_57_to_63.3",status,measured,True)
    if len(assigned)!=189 or len(dense_by)!=106:
        raise ValueError("incomplete approved dense window")
    args.out.write_text(json.dumps(out,allow_nan=False,ensure_ascii=False,separators=(",",":"))+"\n")
    print(json.dumps({"source_frames":len(out),"au_measured":sum(r["au"] is not None for r in out.values()),
                      "dense_measured":len(dense_by),"dense_explicitly_missing":len(assigned)-len(dense_by),
                      "non_dense_measured":sum(r["au"] is not None and n not in assigned for n,r in out.items()),
                      "derived_roi":old_src["roi_xywh"]}))

if __name__=="__main__":
    main()
