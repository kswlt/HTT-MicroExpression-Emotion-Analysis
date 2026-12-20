"""Run the reviewed KH camera profile through the four dual-person stages."""
import argparse,fcntl,os,sys,subprocess
from pathlib import Path
from ..v3.store import ROOT
from .acquire import ROLES,PEOPLE,run
from .models import ASSETS
from .deep import deep
from .posture import posture
from .context import context
from .graph import graph
from .reason import reason
from .film import render
from .holdout import check
from .verify import verify
from .deliver import deliver

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("video",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--until",choices=["perception","graph","reason","film"],default="film")
    p.add_argument("--external",type=Path,help="Independent Intel two-seat video")
    args=p.parse_args()
    video,out=args.video.resolve(),args.out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    with (out/".duo.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.external:
            target=out/"holdout_intel.mp4"
            if not target.exists():target.symlink_to(args.external.resolve(strict=True))
        for pid in ROLES:run(video,out,pid)
        run(video,out,"global_audio")
        subprocess.run([str(ASSETS/"env/bin/python"),"-m","behavior_engine.duo.models",video,out],check=True,cwd=ROOT)
        for pid in PEOPLE:
            subprocess.run([sys.executable,"-m","behavior_engine.duo.deep",video,out,pid],check=True,cwd=ROOT)
            posture(video,out,pid)
        context(video,out,"right")
        if args.until=="perception":return
        if args.until=="graph":graph(video,out);return
        if args.until=="reason":reason(video,out);return
        for aspect in ("landscape","portrait"):
            s=render(video,out,aspect)
        external=check(out) if (out/"holdout_intel.mp4").is_file() else {}
        deliver(s,out,external,verify(video,out))

if __name__=="__main__":
    main()
