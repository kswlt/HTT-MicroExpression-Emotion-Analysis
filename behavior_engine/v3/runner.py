import argparse
from pathlib import Path
import cv2 as cv
from .store import FeatureStore,read
from .face import extract


def main(argv):
    p=argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("output",type=Path)
    p.add_argument("--windows",type=Path)
    p.add_argument("--roi",nargs=4,type=float,default=[.08,.1,.44,.85])
    p.add_argument("--until",default="face")
    args=p.parse_args(argv)
    cv.setNumThreads(1)
    store=FeatureStore(args.output,args.video,read(args.windows) if args.windows else None)
    extract(store,args.roi)
    return 0
