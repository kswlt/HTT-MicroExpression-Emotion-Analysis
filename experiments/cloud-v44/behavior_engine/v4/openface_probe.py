"""Internal research only: compare raw OpenFace 3 scores on source-bound AU samples."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from .au import aligned_face


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main(argv=None):
    p=argparse.ArgumentParser()
    for name in ("video","features","libreface_export","checkpoint","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--span",nargs=2,type=float,default=(0.,12.))
    a=p.parse_args(argv)
    import torch
    from torchvision import transforms
    from openface.model.MTL import MTL
    torch.set_num_threads(3)
    m=json.loads(a.features.with_name("manifest.json").read_text())
    if digest(a.video)!=m["data_version"]["source_sha256"]:
        raise ValueError("OpenFace probe source mismatch")
    # User-provided, official local checkpoint only; strict load, no external inference.
    model=MTL().eval()
    model.load_state_dict(torch.load(a.checkpoint,map_location="cpu",weights_only=True),strict=True)
    transform=transforms.Compose([transforms.ToTensor(),transforms.Resize((224,224)),
                     transforms.Normalize(mean=[.485,.456,.406],std=[.229,.224,.225])])
    selection={}
    for line in a.libreface_export.read_text().splitlines():
        q=json.loads(line)
        if a.span[0]<=q["pts_sec"]<=a.span[1]:
            selection.setdefault(q["source_frame"],[]).append(q)
    cap=cv2.VideoCapture(str(a.video))
    results=[]
    t0=time.monotonic()
    try:
        with np.load(a.features.with_name("face_landmarks.npz"),allow_pickle=False) as lm:
            keys=set(lm.files)
            for n in range(max(selection,default=-1)+1):
                ok,frame=cap.read()
                if not ok:
                    break
                for r in selection.get(n,()):
                    k=f"{r['actor_id']}__{n}"
                    crop=aligned_face(frame,lm[k]) if k in keys else None
                    if crop is None:
                        continue
                    with torch.inference_mode():
                        _,_,au=model(transform(crop).unsqueeze(0))
                    if not torch.isfinite(au).all():
                        raise ValueError("non-finite OpenFace output")
                    results.append({"source_frame":n,"archive_s":r["pts_sec"],"actor_id":r["actor_id"],
                                    "openface_raw_au_head":au.flatten().tolist(),
                                    "libreface_intensities_0_5":r["intensity_0_to_5"]})
    finally:
        cap.release()
    with a.output.open("x",encoding="utf-8") as f:
        json.dump({"checkpoint_sha256":digest(a.checkpoint),"device":"cpu","elapsed_s":time.monotonic()-t0,
            "status":"internal_research_not_integrated","shared_crops":len(results),
            "note":"Raw AU outputs, not converted to 0–5 or ranked against incompatible scores. No pretrained assets redistributed.", "records":results},f,indent=2,allow_nan=False)
    return int(not results)

if __name__=="__main__":
    raise SystemExit(main())
