"""Keep global activity separate from identity. PTS in the source clock."""
import os
import subprocess
import wave
from pathlib import Path
import numpy as np
from .store import dump, lines, write, sha, PID


def timestamp(t):
    ms=round(t*1000)
    return f"{ms//3600000:02}:{ms//60000%60:02}:{ms//1000%60:02},{ms%1000:03}"


def speech_frames(store,wav,vad,transcript):
    with wave.open(str(wav)) as w:
        x=np.frombuffer(w.readframes(w.getnframes()),"<i2").astype(float)/32768
    vi=ti=0
    for win,(lo,hi) in enumerate(store.windows):
        for i in range(lo,hi):
            t=store.pts[i]
            while vi<len(vad) and vad[vi]["end"]<=t:
                vi+=1
            while ti<len(transcript) and transcript[ti]["end"]<=t:
                ti+=1
            active=vi<len(vad) and vad[vi]["start"]<=t
            segment=ti if ti<len(transcript) and transcript[ti]["start"]<=t else None
            sample=x[round(t*16000):round((i+1)/store.fps*16000)]
            rms=round(float(10*np.log10(max(1e-10,np.mean(sample**2)))),3) if sample.size else None
            yield dict(frame=i,pts=t,window=win,global_voice=active if sample.size else None,
                       rms_db=rms,segment=segment,speaker="unknown",person_id=getattr(store,"source",{}).get("person_id",PID),
                       person_speech="unknown" if active or not sample.size else "no_global_voice")


def audio(store,python,model):
    python,model=Path(python).expanduser(),Path(model).expanduser().resolve()
    weights={f.name:sha(f) for f in model.iterdir() if f.suffix in (".bin",".json")}
    worker=Path(__file__).with_name("asr_worker.py")
    def run(d,version):
        wav=d/"mono.wav"
        subprocess.run(["ffmpeg","-y","-loglevel","error","-i",str(store.video),"-vn","-map","0:a:0",
                        "-ar","16000","-ac","1",str(wav)],check=True)
        libs=sorted(python.parent.parent.glob("lib/python*/site-packages/nvidia/*/lib"))
        env=dict(os.environ,HF_HUB_OFFLINE="1",LD_LIBRARY_PATH=":".join(map(str,libs+([os.environ["LD_LIBRARY_PATH"]] if os.getenv("LD_LIBRARY_PATH") else []))))
        attempts=[]
        for device in ("cuda","cpu"):
            temp=d/"asr.tmp"
            with temp.open("w") as f:
                ret=subprocess.run([str(python),str(worker),str(wav),str(model),device,str(store.root/"source.json")],
                                   env=env,stdout=f,stderr=subprocess.PIPE,text=True)
            attempts.append(dict(device=device,code=ret.returncode,log=ret.stderr[-2000:]))
            write(d/"attempts.json",attempts)
            if ret.returncode==0:
                break
        else:
            raise RuntimeError(attempts)
        records=list(lines(temp))
        transcript=[r for r in records if r["kind"]=="asr"]
        vad=[r for r in records if r["kind"]=="speech"]
        if vad and not transcript:
            raise ValueError("ASR yielded no segments despite voice detection")
        for j,t in enumerate(transcript):
            t.update(id=j,version=version)
        dump(d/"transcript.jsonl",transcript)
        dump(d/"speech_intervals.jsonl",vad)
        dump(d/"frames.jsonl",speech_frames(store,wav,vad,transcript))
        (d/"zh.srt").write_text("".join(f"{j+1}\n{timestamp(t['start'])} --> {timestamp(t['end'])}\n{t['text']}\n\n"
                                        for j,t in enumerate(transcript)))
        temp.unlink()
    packages=subprocess.check_output([str(python),"-c","import faster_whisper,ctranslate2;print(faster_whisper.__version__,ctranslate2.__version__)"],text=True)
    return store.stage("audio",[],dict(weights=weights,packages=packages),
                       ["behavior_engine/v3/audio.py","behavior_engine/v3/asr_worker.py"],run)
