import argparse
import os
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
    p.add_argument("--until",default="stage4",choices="face body macro motion peers audio stage1 stage2 stage3 stage4".split())
    p.add_argument("--asr-python",default="~/luyin/.venv/bin/python")
    p.add_argument("--asr-model",default="~/luyin/models/large-v3-turbo")
    p.add_argument("--macro-model",default=os.getenv("KAHUANG_MACRO_MODEL","../Kahuang-V54/models/enet_b2_7.onnx"),
                   help="Local HSEmotion ONNX checkpoint; relative paths resolve from the repository root")
    p.add_argument("--encoder",choices=["h264_nvenc","libx264"],default="h264_nvenc")
    p.add_argument("--ort-provider",choices=["auto","cpu","cuda"],default="auto",
                   help="HSEmotion inference provider selection (auto prefers CUDA when available)")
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
    macro(store,args.macro_model,args.ort_provider)
    if args.until=="macro": return 0
    from .motion import motion
    motion(store)
    if args.until=="motion": return 0
    from .peers import peers
    peers(store)
    if args.until=="peers": return 0
    from .audio import audio
    audio(store,args.asr_python,args.asr_model)
    if args.until=="audio": return 0
    from .features import features
    features(store)
    if args.until=="stage1": return 0
    from .events import stage2
    stage2(store)
    if args.until=="stage2": return 0
    from .review import stage3
    stage3(store)
    if args.until=="stage3": return 0
    from .render import stage4
    stage4(store,args.encoder)
    return 0
