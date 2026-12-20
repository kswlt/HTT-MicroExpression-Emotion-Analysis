"""Official S2D / DFER-CLIP split-1 inference on explicitly reviewed, source-bound windows.

The report is research evidence, not a renderer input. Single-face tracking in
this probe is intentionally not joined to Stage 1 actor IDs or speech.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import cv2 as cv
import numpy as np

from .au import aligned_face

S2D_SHA = "88c970a773f7dcc76f0f3fdeaf5b4fd93394851dcda7bcefc043408293ef4fa9"
DFERCLIP_SHA = "f8107cc439e5e924ea566f92905dd5ba05a0eaefdb449ae8f9dadd1eb519a385"
MODEL_REVISIONS = {"s2d":"e1b5e5dfb57ab15f70103c933b346bfa62943159",
                   "dfer-clip":"d10d5a4310a60c477778a086a292b591ee50e2ce"}
MOBILE_SHA = "b994af026bfddbafc507a6f1c8737a9896bab20ed2b0cfb6ae90b81736970313"
# DFEW paper: label IDs 1–7 in this order. Split-1 CSV used by the official
# training script is already zero-based and is passed directly to CE.
LABELS = ("happy", "sad", "neutral", "angry", "surprise", "disgust", "fear")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source_clock(video):
    probe = json.loads(subprocess.check_output([
        "ffprobe","-v","error","-select_streams","v:0","-show_frames",
        "-show_entries","frame=best_effort_timestamp_time","-of","json",str(video)],
        text=True))
    out = [float(f["best_effort_timestamp_time"]) for f in probe["frames"]]
    if not out or any(not math.isfinite(v) for v in out) or any(a>=b for a,b in zip(out,out[1:])):
        raise ValueError("invalid presentation timestamps")
    return out


def indexes(clock, start, stop):
    local = np.flatnonzero((np.asarray(clock) >= start) & (np.asarray(clock) < stop))
    if len(local) < 16:
        raise ValueError("window has fewer than 16 decoded frames")
    return local.tolist()


def match_observed(clock, candidates, retained, *, slop=.044):
    # Nominal slots are fixed before detection. Relocate a missed slot to an
    # actual immediately adjacent source frame, without repeating any frame.
    targets=np.linspace(clock[candidates[0]],clock[candidates[-1]],16)
    qualified=[n for n in candidates if n in retained]
    chosen=[]
    for target in targets:
        choices=[n for n in qualified if (not chosen or n>chosen[-1]) and abs(clock[n]-target)<=slop]
        if not choices:
            return []
        chosen.append(min(choices,key=lambda n:(abs(clock[n]-target),n)))
    if max(clock[b]-clock[a] for a,b in zip(chosen,chosen[1:]))>.117:
        return []
    return chosen


def load_model(upstream, weights, threads):
    if sha(weights)!=S2D_SHA or sha(upstream/"landmark/mobilefacenet_model_best.pth.tar")!=MOBILE_SHA:
        raise ValueError("checkpoint does not match the pinned S2D split 1 / MobileFaceNet")
    sys.path.insert(0,str(upstream))
    import torch
    from landmark import Landmark
    from model_finetuning import s2d_base_patch16_224

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    with torch.serialization.safe_globals([argparse.Namespace, np.core.multiarray.scalar,
                                           np.dtype, type(np.dtype("float64")),
                                           type(np.dtype("float32")), type(np.dtype("int64"))]):
        checkpoint=torch.load(weights,weights_only=True,map_location="cpu")
    state=checkpoint["model"]
    if not all(isinstance(x,torch.Tensor) for x in state.values()):
        raise ValueError("model state contains unexpected non-tensors")
    model=s2d_base_patch16_224(pretrained=False,num_classes=7,num_frames=16,in_chans_l=128,
                               adapter_scale=getattr(checkpoint.get("args"),"scale_factor",.25))
    model.load_state_dict(state,strict=True)
    return torch, model.eval(), Landmark("MobileFaceNet").eval()


def load_dferclip(upstream, weights, threads):
    from types import SimpleNamespace
    if sha(weights)!=DFERCLIP_SHA:
        raise ValueError("checkpoint does not match the pinned DFER-CLIP fold 1")
    sys.path[:0]=[str(upstream),str(upstream/"models")]
    import torch
    from clip.model import build_model
    from models.Generate_Model import GenerateModel
    from models.Text import class_descriptor_7
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    with torch.serialization.safe_globals([argparse.Namespace, np.core.multiarray.scalar,
                                           np.dtype, type(np.dtype("float64")),
                                           type(np.dtype("float32")), type(np.dtype("int64"))]):
        checkpoint=torch.load(weights,weights_only=True,map_location="cpu")
    state={k.removeprefix("module."):v for k,v in checkpoint.get("state_dict",checkpoint).items()}
    if not all(isinstance(x,torch.Tensor) for x in state.values()):
        raise ValueError("model state contains unexpected non-tensors")
    prefix="clip_model_."
    clip_state={k.removeprefix(prefix):v for k,v in state.items() if k.startswith(prefix)}
    if not clip_state:
        raise ValueError("official fold did not embed the expected CLIP backbone")
    backbone=build_model(clip_state).float()
    # Official train_DFEW.sh sets all four text/temporal options below.
    args=SimpleNamespace(contexts_number=8,class_token_position="end",
                         class_specific_contexts="True",temporal_layers=1,
                         load_and_tune_prompt_learner="False")
    model=GenerateModel(class_descriptor_7,backbone,args)
    model.load_state_dict(state,strict=True)
    return torch,model.eval(),None


def extract(video, wanted):
    # Only analyze user-specified archive windows previously reviewed for cuts.
    # Sequential decode preserves archive frame indices. Independent
    # detections are associated only by continuity within each short window.
    import mediapipe as mp
    cap=cv.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError("cannot open reviewed archive")
    out={}
    try:
        with mp.solutions.face_mesh.FaceMesh(static_image_mode=True,max_num_faces=2,
                                             min_detection_confidence=.65) as mesh:
            for n in range(max(wanted)+1):
                ok,frm=cap.read()
                if not ok:
                    raise ValueError(f"source decode stopped at {n}")
                if n not in wanted:
                    continue
                h,w=frm.shape[:2]
                rgb=cv.cvtColor(frm,cv.COLOR_BGR2RGB)
                result=mesh.process(rgb)
                if len(result.multi_face_landmarks or ())!=1:
                    continue
                face=result.multi_face_landmarks[0].landmark
                lm=np.asarray([(p.x*w,p.y*h) for p in face], dtype=np.float32)
                warp=aligned_face(frm,lm)
                if warp is not None:
                    out[n]=(warp,lm.min(axis=0),lm.max(axis=0))
    finally:
        cap.release()
    return out


def continuity(items):
    for (_,a,b),(_,c,d) in zip(items,items[1:]):
        inter=np.prod(np.maximum(0,np.minimum(b,d)-np.maximum(a,c)))
        union=np.prod(b-a)+np.prod(d-c)-inter
        if union<=0 or inter/union<.40:
            return False
    return True


def variants(seq):
    return {"live":seq, "frozen_midpoint":np.repeat(seq[8:9],16,axis=0),
            "reverse":seq[::-1].copy()}


def forward(torch, model, landmark, seq, *, device="cpu"):
    x=torch.from_numpy(seq).to(device=device,dtype=torch.float32)/255.0
    start=time.monotonic()
    with torch.inference_mode():
        if landmark is None:
            # DFER-CLIP test_data_loader uses Resize/Stack/ToTorchFormatTensor
            # without ImageNet/CLIP mean/std normalization.
            logits=model(x.permute(0,3,1,2).unsqueeze(0))
        else:
            x=x.permute(3,0,1,2).unsqueeze(0)
            x=(x-torch.tensor([.485,.456,.406]).view(1,3,1,1,1))/torch.tensor([.229,.224,.225]).view(1,3,1,1,1)
            logits,_=model(x,landmark(x))
        p=logits.softmax(dim=-1).reshape(-1).tolist()
    if len(p)!=len(LABELS) or not all(math.isfinite(x) for x in p) or abs(sum(p)-1)>1e-5:
        raise ValueError("invalid checkpoint output")
    return {"top_class": LABELS[int(np.argmax(p))], "scores":dict(zip(LABELS,p)),
            "cpu_elapsed_s":round(time.monotonic()-start,3) if device=="cpu" else None,
            "elapsed_s":round(time.monotonic()-start,3)}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("video","upstream","weights","output"):
        p.add_argument(k,type=lambda s: Path(s).resolve())
    p.add_argument("--window",nargs=2,type=float,action="append",required=True)
    p.add_argument("--source-sha256",required=True)
    p.add_argument("--model",choices=tuple(MODEL_REVISIONS),default="s2d")
    p.add_argument("--threads",type=int,choices=(1,2,3,4),default=2)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=p.parse_args(argv)
    if args.device=="cuda":
        import torch
        if args.model!="dfer-clip":
            p.error("Only DFER-CLIP is adapted for CUDA; S2D probe remains CPU")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested for DFER-CLIP but is unavailable; no CPU fallback")
        torch.cuda.reset_peak_memory_stats()
    if any(not (0<=a<b) for a,b in args.window):
        p.error("invalid window")
    if sha(args.video)!=args.source_sha256:
        raise ValueError("archive SHA256 does not match the reviewed source")
    cv.setNumThreads(1)
    clock=source_clock(args.video)
    selected=[indexes(clock,a,b) for a,b in args.window]
    retained=extract(args.video,{n for ns in selected for n in ns})
    # Extract before loading the heavy checkpoint, and run only valid windows.
    runtime=None
    windows=[]
    for wh, candidates in zip(args.window,selected):
        ns=match_observed(clock,candidates,retained)
        row={"requested_archive_seconds":wh,"decoded_frame_indices":ns,
             "decoded_pts_s":[clock[n] for n in ns],
             "qualified_candidate_frames":sum(n in retained for n in candidates),
             "candidate_frames":len(candidates)}
        good=[retained[n] for n in ns]
        if not ns or not continuity(good):
            row.update(status="rejected",reason="missing_or_discontinuous_single_face",
                       rejected_frame_indices=[n for n in candidates if n not in retained])
            windows.append(row)
            print(row,flush=True)
            continue
        if runtime is None:
            loader=load_model if args.model=="s2d" else load_dferclip
            runtime=loader(args.upstream,args.weights,args.threads)
            if args.device=="cuda":
                mod,model,landmark=runtime
                runtime=(mod,model.to("cuda"),landmark)
        seq=np.stack([s[0] for s in good])
        row.update(status=args.device+"_forward_completed",
                   mean_aligned_pixel_delta=round(float(np.abs(np.diff(seq.astype(np.float32),axis=0)).mean())/255,6),
                   predictions={name:forward(*runtime,v,device=args.device) for name,v in variants(seq).items()})
        live=row["predictions"]["live"]["scores"]
        row["total_variation_from_live"]={name:round(sum(abs(live[k]-r["scores"][k]) for k in LABELS)/2,6)
                                         for name,r in row["predictions"].items() if name!="live"}
        windows.append(row)
        print(row,flush=True)
    report={"source_sha256":args.source_sha256,"clock":"archive frame presentation timestamp, not program offset",
            "model":args.model,"checkpoint_sha256":S2D_SHA if args.model=="s2d" else DFERCLIP_SHA,
            "upstream_revision":MODEL_REVISIONS[args.model],
            "landmark_checkpoint_sha256":MOBILE_SHA if args.model=="s2d" else None,
            "crop":"MediaPipe single unassigned face, same archive, local similarity warp with quality+continuity checks; not original DFEW crops",
            "label_order":LABELS,"device":args.device.upper(),"threads":args.threads,
            "cuda_peak_allocated_bytes":torch.cuda.max_memory_allocated() if args.device=="cuda" else None,
            "status":"validation_only_no_independent_expression_ground_truth",
            "approved_for_rendering":False,"windows":windows}
    with args.output.open("x") as f:
        json.dump(report,f,ensure_ascii=False,indent=2)
    return int(runtime is None)


if __name__=="__main__":
    raise SystemExit(main())
