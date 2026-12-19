"""Sparse, unmodified HSE-B2 predictions. No gap filling or UI calibration."""
import cv2 as cv
import numpy as np
from ..stage1.macro.hsemotion_b2 import MacroExpressionPerceiver, _crop
from .store import ROOT, sha, lines, dump, measured


def macro(store):
    path=(ROOT/"../Kahuang-V54/models/enet_b2_7.onnx").resolve()
    stride=max(1,round(store.fps/5))
    def run(d,version):
        model=MacroExpressionPerceiver({"macro_expression":{"model_path":str(path),"intra_op_threads":3}})
        if not model.available:
            raise RuntimeError(model.reason)
        points=np.load(store.root/"face/points.npy",mmap_mode="r")
        rows={r["frame"]:r for r in lines(store.root/"face/observations.jsonl")}
        def predict():
            for _,i,img in store.frames(stride):
                f=rows[i]
                if not measured(f):
                    continue
                tile=_crop(img,points[f["landmark_index"]],model.size)
                raw=model._infer_tile(tile)
                mirror=model._infer_tile(cv.flip(tile,1))
                yield dict(frame=i,pts=f["pts"],person_id=f["person_id"],version=version,
                           raw=raw.tolist(),mirror=mirror.tolist(),classes=model.classes,
                           probabilities=dict(zip(model.classes,((raw+mirror)/2).tolist())))
        dump(d/"predictions.jsonl",predict())
    return store.stage("macro",["face"],dict(sha=sha(path),stride=stride),
             ["behavior_engine/v3/macro.py","behavior_engine/stage1/macro/hsemotion_b2.py"],run)
