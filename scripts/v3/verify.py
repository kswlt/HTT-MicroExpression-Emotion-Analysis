"""Validate the published interval against original frames, PCM and stage manifests."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from collections import Counter
import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from behavior_engine.v3.store import check_links,sha,read,lines,digest
from behavior_engine.v3.events import value


def pcm(path,skip,duration):
    data=subprocess.check_output(["ffmpeg","-loglevel","error","-ss",str(skip),"-i",str(path),
             "-vn","-t",str(duration),"-ar","16000","-ac","1","-f","s16le","-"])
    return np.frombuffer(data,dtype="<i2").astype(float)


def probe(path):
    return json.loads(subprocess.check_output(["ffprobe","-v","error","-show_entries",
        "stream=codec_name,duration,nb_frames,start_time,width,height,avg_frame_rate","-of","json",str(path)]))["streams"]


def validate(root,source,baseline):
    meta=read(root/"source.json")
    assert sha(source)==meta["sha256"]
    lo,hi=meta["windows"][0]
    fps=meta["fps"]
    start,duration=lo/fps,(hi-lo)/fps
    clip=root/"stage4/V3.mp4"
    video,audio=probe(clip)
    assert int(video["nb_frames"])==hi-lo and video["width"]==1920 and video["height"]==1080
    assert all(abs(float(stream["duration"])-duration)<.001 and float(stream["start_time"])==0 for stream in (video,audio))
    stages={}
    versions={}
    for name in ("face","body","macro","motion","peers","audio","stage1","stage2","stage3","stage4"):
        m=read(root/name/"manifest.json")
        assert m["version"]==digest(m["inputs"])
        assert all(versions[k]==v for k,v in m["inputs"]["parents"].items())
        assert all(sha(root/name/k)==v for k,v in m["outputs"].items())
        versions[name]=digest([m["version"],m["outputs"]])
        stages[name]=m["elapsed"]
    rows=list(lines(root/"stage1/features.jsonl"))
    assert [r["frame"] for r in rows]==list(range(lo,hi))
    assert all(abs(r["pts"]-r["frame"]/fps)<1e-6 and (r["valid"] or not r["actions"]) for r in rows)
    idx={r["frame"]:r for r in rows}
    atoms=list(lines(root/"stage2/atomic_events.jsonl"))
    check_links(rows,atoms)
    groups=list(lines(root/"stage2/clusters.jsonl"))
    assert Counter(k for g in groups for k in g["atoms"])==Counter(a["id"] for a in atoms)
    refs={}
    for atom,result in zip(atoms,lines(root/"stage3/assessments.jsonl"),strict=True):
        assert result["id"]==atom["id"] and atom["version"]==idx[atom["apex"]]["version"]
        assert atom["peak"]==value(idx[atom["apex"]],atom["metric"])
        for k in ("onset","apex","offset"):
            ref=result["evidence"][k]
            assert ref["frame"]==atom[k] and ref["pts"]==atom[k+"_sec"]
        for ref in result["evidence"].values():
            refs[ref["frame"]]=ref
    old=list(lines(baseline/"stage1/target_focus.jsonl"))
    outside=sum(r["valid"] and not old[r["frame"]]["bbox_x0"]<=(r["box"][0]+r["box"][2])/2<=old[r["frame"]]["bbox_x1"] for r in rows)
    a,b=pcm(source,start,duration),pcm(clip,0,duration)
    n=min(len(a),len(b))
    corr=float(np.corrcoef(a[:n],b[:n])[0,1])
    assert corr>.95
    cap=cv.VideoCapture(str(source))
    cap.set(cv.CAP_PROP_POS_FRAMES,lo)
    test=cv.VideoCapture(str(clip))
    errors=[]
    for i in range(lo,hi):
        ok,x=cap.read()
        ret,y=test.read()
        assert ok and ret
        if i in refs:
            good,data=cv.imencode(".jpg",x,[cv.IMWRITE_JPEG_QUALITY,91])
            import hashlib
            assert good and hashlib.sha256(data).hexdigest()==refs[i]["sha256"]
        # Exclude clock. Detect gross image/time substitutions.
        x=cv.resize(x,(1392,783))[85:,:,:]
        y=y[18+85:801,510:1902]
        errors.append(float(cv.mean(cv.absdiff(x,y))[1]))
    assert max(errors)<10
    return dict(start=start,duration=duration,video=video,audio=audio,pcm_correlation=corr,
                image_mae_green_max=max(errors),evidence_verified=len(refs),horizontal_mismatches=outside,
                stages=stages,sha256=sha(clip),asr=len(list(lines(root/"audio/transcript.jsonl"))),
                **read(root/"stage1/summary.json"),**read(root/"stage2/summary.json"),**read(root/"stage3/summary.json"))


if __name__=="__main__":
    cv.setNumThreads(1)
    p=argparse.ArgumentParser()
    for name in ("root","source","baseline"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    print(json.dumps(validate(**vars(args)),indent=2))
