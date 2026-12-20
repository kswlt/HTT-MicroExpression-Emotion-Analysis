from pathlib import Path
import cv2 as cv
from ..v3.store import FeatureStore
from ..v3.face import extract
from ..v3.motion import motion
from ..v3.body import body
from ..v3.audio import audio

WINDOWS=[[18250,18750],[19250,21967]]
ROLES={"huang":([.08,.1,.44,.85],[.13,.394]),"li":([.375,.075,.695,.69],[.414,.618]),
       "right":([.623,.1,.988,.75],[.624,.934])}
PEOPLE=("huang","li")

def store(video,out,pid):
    s=FeatureStore(Path(out)/pid,video,WINDOWS,person_id=pid)
    if (s.fps,s.w,s.h,len(s.pts),s.source["sha256"])!=(25,1280,720,21967,"82fc46e274fef2cf590fbe34210bbe1571601ca872212d6d7bac43c8c572da8e"):
        raise ValueError("use a reviewed camera profile and source")
    return s

def run(video,out,pid,until="all"):
    cv.setNumThreads(1)
    s=store(video,out,pid)
    if pid=="global_audio":
        audio(s,"~/luyin/.venv/bin/python","~/luyin/models/large-v3-turbo")
        return
    roi,seat=ROLES[pid]
    extract(s,roi,seat=seat)
    if pid in PEOPLE and until!="face":
        motion(s)
        body(s)

if __name__=="__main__":
    import sys
    run(*sys.argv[1:])
