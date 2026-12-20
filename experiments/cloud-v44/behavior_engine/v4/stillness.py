"""Detect sustained near-identical main picture runs, not emotional stillness or edits."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def intervals(samples, *, threshold=.52, min_seconds=.65):
    result=[]
    start=None
    prev=None
    for t,difference in samples:
        if prev is not None and t-prev>.25:
            if start is not None and prev-start>=min_seconds:
                result.append({"start_s":start,"end_s":prev,"kind":"near_static_picture"})
            start=None
        if difference is not None and difference<=threshold:
            if start is None:
                start=prev if prev is not None else t
        else:
            if start is not None and prev is not None and prev-start>=min_seconds:
                result.append({"start_s":start,"end_s":prev,"kind":"near_static_picture"})
            start=None
        prev=t
    if start is not None and prev is not None and prev-start>=min_seconds:
        result.append({"start_s":start,"end_s":prev,"kind":"near_static_picture"})
    return result


def scan(source):
    cap=cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError("cannot open video")
    old=None
    data=[]
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        n=0
        while True:
            ok,frame=cap.read()
            if not ok:
                break
            if n%3==0:
                h,w=frame.shape[:2]
                crop=frame[h//7:6*h//7,w//10:9*w//10]
                g=cv2.resize(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),(120,68),interpolation=cv2.INTER_AREA)
                d=None if old is None else float(cv2.absdiff(g,old).mean())
                data.append((n/fps,d))
                old=g
            n+=1
    finally:
        cap.release()
    return intervals(data)


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument("video",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args(argv)
    result=scan(a.video)
    with a.output.open("x") as f:
        json.dump(result,f,indent=2)
    return 0

if __name__=="__main__":
    raise SystemExit(main())
