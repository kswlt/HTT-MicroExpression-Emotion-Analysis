"""Local-only, sequential faster-whisper probe for a 16 kHz mono PCM16 WAV."""
import argparse
import json
import wave
from pathlib import Path
import numpy as np
from faster_whisper import WhisperModel

p = argparse.ArgumentParser()
p.add_argument('wav')
p.add_argument('model', type=Path)
p.add_argument('--cuda', action='store_true')
p.add_argument('--samples', action='store_true')
args = p.parse_args()
device = 'cuda' if args.cuda else 'cpu'
model = WhisperModel(str(args.model.resolve(strict=True)), device=device, local_files_only=True,
                     compute_type='float16' if args.cuda else 'int8', cpu_threads=6)
windows = [(785,93.68)]
if args.samples:
    windows = [(t-5,10) for t in (22,38,98,112,122,259,295,412,438,520,627,663,809,833)]
with wave.open(args.wav) as w:
    assert (w.getframerate(),w.getnchannels(),w.getsampwidth()) == (16000,1,2)
    for s,length in windows:
        w.setpos(s*16000)
        x = np.frombuffer(w.readframes(round(length*16000)),dtype='<i2').astype('float32')/32768
        for a in model.transcribe(x,language='zh',beam_size=2,condition_on_previous_text=False)[0]:
            print(json.dumps(dict(window=s,start=s+a.start,end=s+a.end,text=a.text,
                                  speaker='unknown',device=device),ensure_ascii=False),flush=True)
