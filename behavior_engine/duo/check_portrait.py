"""Check the full portrait export and take stills from the encoded file."""
from .verify import sound,sha,write
from pathlib import Path
import cv2 as cv
import numpy as np
import json,subprocess,sys
from scipy.signal import correlate

def check(src,out):
    folder=out/'portrait_full'
    video=folder/'KH_1250_portrait.mp4'
    streams=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',video]))['streams']
    v,a=streams
    assert (v['width'],v['height'],v['codec_name'],a['codec_name'],int(v['nb_frames']),v['r_frame_rate'])==(1080,1920,'h264','aac',2717,'25/1')
    assert all(abs(float(s['duration'])-108.68)<.04 for s in streams)
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',video,'-f','null','-'],check=True)
    lags=[]
    for t in (1,35,60,105):
        x=sound(src,770+t)[:32000]
        y=sound(video,t)[:32000]
        lags.append(int(correlate(y,x,method='fft').argmax()-len(x)+1))
    assert max(map(abs,lags))<640
    caps=[cv.VideoCapture(str(p)) for p in (src,video)]
    errors={}
    for i in [0,340,885,970,1040,1990,2650,2716]:
        for c,pos in zip(caps,[19250+i,i]):
            c.set(1,pos)
        ref,img=[c.read()[1] for c in caps]
        errors[i]=float(cv.absdiff(cv.resize(ref,(1080,608)),img[:608]).mean())
        assert errors[i]<8
        cv.imwrite(str(folder/f'frame_{i}.jpg'),cv.resize(img,(540,960),interpolation=cv.INTER_AREA))
    report=dict(frames=v['nb_frames'],duration=v['duration'],audio=a['duration'],bytes=video.stat().st_size,
                sha256=sha(video),lags_16k=lags,picture_mae=errors)
    print(report)
    write(folder/'checks.json',report)
if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
