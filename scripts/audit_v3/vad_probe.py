"""Independent offline Silero comparison using faster-whisper's bundled ONNX."""
import csv
import json
import sys
import wave
import numpy as np
from faster_whisper.vad import get_speech_timestamps, VadOptions

with wave.open(sys.argv[1]) as w:
    assert (w.getframerate(),w.getnchannels(),w.getsampwidth()) == (16000,1,2)
    w.setpos(785*16000)
    samples = np.frombuffer(w.readframes(2342*640),dtype='<i2').astype('float32')/32768
mask = np.zeros(len(samples),bool)
for seg in get_speech_timestamps(samples,VadOptions(min_silence_duration_ms=250,speech_pad_ms=0)):
    mask[seg['start']:seg['end']]=True
for r in csv.DictReader(open(sys.argv[2])):
    if r['type']=='speech_pause':
        a,b = (round((float(r[k])-785)*16000) for k in ('start','end'))
        print(json.dumps(dict(start=r['start'],end=r['end'],silero_fraction=round(float(mask[a:b].mean()),3),
                              db=round(float(10*np.log10(np.mean(samples[a:b]**2))),2))))
