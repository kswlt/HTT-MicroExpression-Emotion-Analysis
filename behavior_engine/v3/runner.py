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
    import fcntl
    args.output.mkdir(exist_ok=True, parents=True)
    lock=(args.output/".run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cv.setNumThreads(1)
    store=FeatureStore(args.output,args.video,read(args.windows) if args.windows else None)
    extract(store,args.roi)
    if args.until=="face": return 0
    from .body import body
    body(store)
    if args.until=="body": return 0
    from .macro import macro
    macro(store)
    if args.until=="macro": return 0
    from .motion import motion
    motion(store)
    if args.until=="motion": return 0
    from .peers import peers
    peers(store)
    if args.until=="peers": return 0
    return 0
