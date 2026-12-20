"""Isolated S2D checkpoint smoke test, not a production expression channel.

Run with the pinned S2D source and a separate compatible timm path. No outputs
enter the primary dashboard or claim true emotions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2 as cv
import numpy as np
from .au import aligned_face


def candidates(rows, lm, fps, windows=(.5,1.,2.,4.), per_scale=2):
    from collections import defaultdict
    groups = defaultdict(list)
    for r in rows:
        n=r["frame_index"]
        key=f"{r['person_id']}__{n}"
        if key in lm and r.get("raw_face_valid")==1 and (r.get("raw_face_quality_score") or 0)>=.60:
            groups[r["person_id"],r["shot_id"]].append(n)
    out=[]
    for window in windows:
        step=max(1, round(window*fps/15))
        found=0
        for (pid,shot),valid in sorted(groups.items(),key=lambda item:len(item[1]),reverse=True):
            seq=sorted(set(valid))
            pool=set(seq)
            last=-1
            for start in seq:
                if start<=last:
                    continue
                indices=[start+i*step for i in range(16)]
                if all(n in pool for n in indices):
                    out.append((pid,shot,window,indices))
                    last=indices[-1]
                    found+=1
                    if found>=per_scale:
                        break
            if found>=per_scale:
                break
    return out


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main(argv=None):
    p=argparse.ArgumentParser()
    for key in ("video","features","upstream","weights","out"):
        p.add_argument(key,type=Path)
    p.add_argument("--span",nargs=2,type=float,action="append",metavar=("START","END"),
                   help="pre-reviewed contiguous archive range, exclude embedded replay/comparisons")
    p.add_argument("--per-scale",type=int,default=2)
    args=p.parse_args(argv)
    if args.per_scale<1 or any(a<0 or b<=a for a,b in args.span or ()):
        p.error("require positive per-scale and nonempty nonnegative spans")
    for key in ("video","features","upstream","weights","out"):
        setattr(args,key,getattr(args,key).resolve())
    if sha(args.weights) != "88c970a773f7dcc76f0f3fdeaf5b4fd93394851dcda7bcefc043408293ef4fa9":
        raise ValueError("not the tested upstream S2D DFEW split 01 checkpoint")
    if sha(args.upstream/"landmark/mobilefacenet_model_best.pth.tar") != "b994af026bfddbafc507a6f1c8737a9896bab20ed2b0cfb6ae90b81736970313":
        raise ValueError("not the tested upstream MobileFaceNet landmark checkpoint")
    m=json.loads(args.features.with_name("manifest.json").read_text())
    if sha(args.video)!=m["data_version"]["source_sha256"]:
        raise ValueError("source mismatch")
    rows=[json.loads(line) for line in args.features.read_text().splitlines() if line.strip()]
    if args.span:
        rows=[r for r in rows if any(a<=r["pts_sec"]<=b for a,b in args.span)]
    sys.path.insert(0,str(args.upstream))
    import torch
    torch.set_num_threads(3)
    import model_finetuning
    from landmark import Landmark
    with torch.serialization.safe_globals([argparse.Namespace, np.core.multiarray.scalar,
                                           np.dtype, type(np.dtype("float64")), type(np.dtype("float32")),
                                           type(np.dtype("int64"))]):
        checkpoint=torch.load(args.weights,weights_only=True,map_location="cpu")
    state=checkpoint["model"]
    if not all(isinstance(x,torch.Tensor) for x in state.values()):
        raise ValueError("checkpoint model is not a tensor state dict")
    args_saved=checkpoint.get("args")
    model=model_finetuning.s2d_base_patch16_224(pretrained=False,num_classes=7,num_frames=16,
          in_chans_l=128,adapter_scale=getattr(args_saved,"scale_factor",.25))
    model.load_state_dict(state,strict=True)
    model.eval().to("cpu")
    with torch.serialization.safe_globals([argparse.Namespace, np.core.multiarray.scalar,
                                           np.dtype, type(np.dtype("float64")), type(np.dtype("float32")),
                                           type(np.dtype("int64"))]):
        landmark=Landmark("MobileFaceNet").eval().to("cpu")
    fps=float(m["metadata"]["fps_nominal"])
    cap=cv.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise OSError("failed to open source video")
    crops={}
    try:
        with np.load(args.features.with_name("face_landmarks.npz"),allow_pickle=False) as lm:
            windows=candidates(rows,set(lm.files),fps,per_scale=args.per_scale)
            needed={}
            for pid,_,_, ns in windows:
                for n in ns:
                    needed.setdefault(n,set()).add(pid)
            for n in range(max(needed,default=-1)+1):
                ok,frame=cap.read()
                if not ok:
                    break
                for pid in needed.get(n,()):
                    warp=aligned_face(frame,lm[f"{pid}__{n}"])
                    if warp is not None:
                        crops[n,pid]=warp
    finally:
        cap.release()
    stats=[]
    for pid,shot,w,indices in windows:
        if any((n,pid) not in crops for n in indices):
            continue
        x=torch.from_numpy(np.stack([crops[n,pid] for n in indices])).permute(3,0,1,2).unsqueeze(0).float()/255
        x=(x-torch.tensor([.485,.456,.406]).view(1,3,1,1,1))/torch.tensor([.229,.224,.225]).view(1,3,1,1,1)
        st=time.monotonic()
        with torch.inference_mode():
            y,_=model(x,landmark(x))
            scores=y.softmax(dim=-1).reshape(-1).tolist()
        if len(scores)!=7 or not np.isfinite(scores).all():
            raise ValueError("invalid official checkpoint output")
        stats.append({"actor_id":pid,"shot_id":shot,"requested_window_s":w,
                      "observed_frame_indices":indices,"actual_span_s":(indices[-1]-indices[0])/fps,
                      "class_index_scores":scores,"elapsed_s":round(time.monotonic()-st,3)})
    with args.out.open("x") as f:
        json.dump({"windows":stats,"checkpoint_sha256":sha(args.weights),
                   "landmark_checkpoint_sha256":sha(args.upstream/"landmark/mobilefacenet_model_best.pth.tar"),
                   "tested":"strict pretrained CPU forward, no ground truth","input_spans":args.span,
                   "note":"Approximate local alignment, no label mapping claimed, never an inner-state estimate."},f,indent=2)
    print(f"S2D windows completed: {len(stats)}")
    return int(not stats)


if __name__=="__main__":
    raise SystemExit(main())
