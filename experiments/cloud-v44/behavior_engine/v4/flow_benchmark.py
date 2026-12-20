"""Compare flow on known perturbations of real face crops; not an accuracy benchmark on a corpus."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2 as cv
import numpy as np
from .au import aligned_face
from .flow import estimate_similarity


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("video", type=Path)
    p.add_argument("features", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args(argv)
    import torch
    from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
    torch.set_num_threads(3)
    with args.checkpoint.open("rb") as f:
        weight_hash = hashlib.file_digest(f, "sha256").hexdigest()
    if not weight_hash.startswith("01064c6d"):
        raise ValueError("not the expected TorchVision C_T_V2 checkpoint")
    manifest = json.loads(args.features.with_name("manifest.json").read_text())
    with args.video.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != manifest["data_version"]["source_sha256"]:
            raise ValueError("source mismatch")
    model = raft_small(weights=None)
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cpu"), strict=True)
    model.eval()
    preprocess = Raft_Small_Weights.C_T_V2.transforms()
    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    tvl1 = cv.optflow.DualTVL1OpticalFlow_create() if hasattr(cv, "optflow") else None

    def raft(a, b):
        def batch(x):
            return torch.from_numpy(x.copy()).permute(2,0,1).unsqueeze(0)
        ia, ib = preprocess(batch(a), batch(b))
        with torch.inference_mode():
            return model(ia, ib, num_flow_updates=12)[-1][0].permute(1,2,0).numpy()

    by_frame = {}
    for line in args.features.read_text().splitlines():
        r = json.loads(line)
        if r.get("raw_face_valid") == 1 and r["frame_index"] not in by_frame:
            by_frame[r["frame_index"]] = r
    frames = sorted(by_frame)
    wanted = set(frames[int(i)] for i in np.linspace(0,len(frames)-1,min(4,len(frames)))) if frames else set()
    evidence = []
    cap = cv.VideoCapture(str(args.video))
    try:
        with np.load(args.features.with_name("face_landmarks.npz"), allow_pickle=False) as lm:
            for n in range(max(wanted, default=-1)+1):
                ok, image = cap.read()
                if not ok:
                    break
                if n not in wanted:
                    continue
                r = by_frame[n]
                key = f"{r['person_id']}__{n}"
                crop = aligned_face(image,lm[key]) if key in lm.files else None
                if crop is None:
                    continue
                crop = cv.resize(crop,(160,160),interpolation=cv.INTER_AREA)
                gray = cv.cvtColor(crop,cv.COLOR_RGB2GRAY)
                for angle, dx, dy in ((0,3,-2), (9,5,3)):
                    M = cv.getRotationMatrix2D((80,80),angle,1.02 if angle else 1)
                    M[:,2] += [dx,dy]
                    moved = cv.warpAffine(crop,M,(160,160),borderMode=cv.BORDER_REFLECT_101)
                    mgray = cv.cvtColor(moved,cv.COLOR_RGB2GRAY)
                    y,x = np.mgrid[0:160,0:160]
                    xy = np.stack([x,y],axis=-1)
                    gt = xy @ M[:,:2].T + M[:,2] - xy
                    aligned = cv.warpAffine(mgray, M, (160,160), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                                            borderMode=cv.BORDER_REFLECT_101)
                    start = time.monotonic()
                    f0 = dis.calc(gray,mgray,None)
                    dt = time.monotonic()-start
                    result = {"frame":n, "actor_id":r["person_id"], "angle_deg":angle,
                              "DIS_epe_px":float(np.linalg.norm(f0-gt,axis=2)[18:-18,18:-18].mean()), "DIS_s":dt,
                              "DIS_residual_after_known_inverse_px":float(np.linalg.norm(dis.calc(gray,aligned,None),axis=2)[18:-18,18:-18].mean())}
                    corners = cv.goodFeaturesToTrack(gray, maxCorners=28, qualityLevel=.04, minDistance=10)
                    if corners is not None:
                        tracked, good, _ = cv.calcOpticalFlowPyrLK(gray,mgray,corners,None)
                        if tracked is not None and good is not None:
                            k = good.ravel().astype(bool)
                            estimated, _ = estimate_similarity(corners.reshape(-1,2)[k],tracked.reshape(-1,2)[k])
                            if estimated is not None:
                                est = cv.warpAffine(mgray,estimated,(160,160),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP,
                                                     borderMode=cv.BORDER_REFLECT_101)
                                result["DIS_residual_after_estimated_alignment_px"] = float(
                                    np.linalg.norm(dis.calc(gray,est,None),axis=2)[18:-18,18:-18].mean())
                    if tvl1 is not None:
                        st = time.monotonic()
                        flow = tvl1.calc(gray,mgray,None)
                        result.update(TVL1_epe_px=float(np.linalg.norm(flow-gt,axis=2)[18:-18,18:-18].mean()),
                                      TVL1_s=time.monotonic()-st)
                    st = time.monotonic()
                    flow = raft(crop,moved)
                    result.update(RAFT_small_epe_px=float(np.linalg.norm(flow-gt,axis=2)[18:-18,18:-18].mean()),
                                  RAFT_small_s=time.monotonic()-st)
                    evidence.append(result)
    finally:
        cap.release()
    result = {"test":"known_global_warp_on_real_archived_face_crops",
              "not_validation_of":"true micro-expressions or registration estimation on unseen videos",
              "RAFT_checkpoint_sha256":weight_hash,"pairs":evidence}
    with args.o.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))
    return int(not evidence)


if __name__ == "__main__":
    raise SystemExit(main())
