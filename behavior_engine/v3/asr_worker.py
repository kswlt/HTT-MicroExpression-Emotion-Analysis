"""External process owns all CTranslate2 resources. No network or implicit model fetches."""
import json
import sys
import wave

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.vad import get_speech_timestamps, VadOptions


def run(wav,model_path,device,meta):
    model=WhisperModel(model_path,device=device,compute_type="float16" if device=="cuda" else "int8",
                       local_files_only=True,cpu_threads=6)
    with wave.open(wav) as w:
        assert (w.getframerate(),w.getsampwidth(),w.getnchannels())==(16000,2,1)
        for window,(first,end) in enumerate(meta["windows"]):
            start=round(first/meta["fps"]*16000)
            finish=round(end/meta["fps"]*16000)
            w.setpos(min(start,w.getnframes()))
            x=np.frombuffer(w.readframes(finish-start),"<i2").astype(np.float32)/32768
            if len(x)<512:
                continue
            def seconds(k):
                return round((start+min(len(x),max(0,k)))/16000,5)
            spans=get_speech_timestamps(x,VadOptions(min_silence_duration_ms=250,speech_pad_ms=0))
            for span in spans:
                yield dict(kind="speech",window=window,start=seconds(span["start"]),end=seconds(span["end"]),
                           speaker="unknown",method="silero")
            if not spans:
                continue
            segments,_=model.transcribe(x,language="zh",beam_size=3,word_timestamps=True,
                                        condition_on_previous_text=False,vad_filter=False)
            for s in segments:
                a,b=seconds(s.start*16000),seconds(s.end*16000)
                if a>=b or not s.text.strip():
                    continue
                overlap=sum(max(0,min(b,seconds(z["end"]))-max(a,seconds(z["start"]))) for z in spans)
                yield dict(kind="asr",window=window,start=a,end=b,text=s.text.strip(),speaker="unknown",
                           logprob=s.avg_logprob,no_speech=s.no_speech_prob,device=device,
                           vad_fraction=round(overlap/(b-a),4),review="pending",
                           words=[dict(start=seconds(w.start*16000),end=seconds(w.end*16000),
                                       text=w.word,prob=w.probability) for w in s.words or []])


if __name__=="__main__":
    for obj in run(*sys.argv[1:4],json.load(open(sys.argv[4]))):
        print(json.dumps(obj,ensure_ascii=False,allow_nan=False),flush=True)
