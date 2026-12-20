"""Decode both deliverables, compare source picture regions and actual PCM alignment."""
from pathlib import Path
import json,sys,subprocess
import numpy as np
import cv2 as cv
from scipy.signal import correlate
from ..v3.store import sha,write
from .editorial import START,END

def sound(path,t):
    cmd=["ffmpeg","-v","error","-ss",str(t),"-i",str(path),"-vn","-t","30","-ar","16000","-ac","1","-f","f32le","-"]
    return np.frombuffer(subprocess.check_output(cmd),np.float32)

def verify(video,out):
    cv.setNumThreads(1)
    out=Path(out)
    ref=sound(video,START)
    report={}
    for label,w,h in [("landscape",1920,1080),("portrait",1080,1920)]:
        path=out/"pair"/("sample_"+label)/("KH_"+label+".mp4")
        args=["ffprobe","-v","error","-show_streams","-of","json",str(path)]
        v,a=json.loads(subprocess.check_output(args))["streams"]
        assert (v["codec_name"],a["codec_name"],v["width"],v["height"],int(v["nb_frames"]),v["r_frame_rate"])==("h264","aac",w,h,750,"25/1")
        assert max(abs(float(m["duration"])-30) for m in (v,a))<=.025
        pts=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v","-show_entries","packet=pts_time","-of","json",str(path)]))["packets"]
        assert np.max(abs(np.sort([float(p["pts_time"]) for p in pts])-np.arange(750)/25))<.00001
        subprocess.run(["ffmpeg","-v","error","-xerror","-i",str(path),"-f","null","-"],check=True)
        signal=sound(path,0)
        assert len(signal)>=len(ref)-32
        offsets=[]
        for t in [1,10,20,27]:
            sl=slice(t*16000,(t+2)*16000)
            lag=int(np.argmax(correlate(signal[sl],ref[sl],method="fft"))-(len(ref[sl])-1))
            offsets.append(lag)
        assert max(map(abs,offsets))<640
        corr=float(np.corrcoef(ref[:len(signal)],signal[:len(ref)])[0,1])
        assert corr>.94
        src=cv.VideoCapture(str(video))
        src.set(1,START*25)
        new=cv.VideoCapture(str(path))
        scores=[]
        crops=[]
        for i in range(750):
            if not (src.grab() and new.grab()):raise IOError(i)
            if i in [35,125,260,305,345,385,415,490,725]:
                img=src.retrieve()[1]
                frame=new.retrieve()[1]
                aoi=frame[:756,:1344] if w>h else frame[:608,:1080]
                scores.append(float(np.mean(cv.absdiff(cv.resize(img,(320,180)),cv.resize(aoi,(320,180))))))
                if i in [260,385,490]:
                    crops.append(cv.resize(frame,(640,360) if w>h else (360,640),interpolation=cv.INTER_AREA))
        src.release()
        new.release()
        assert max(scores)<9
        cv.imwrite(str(out/(label+"_preview.jpg")),np.vstack(crops) if w>h else np.hstack(crops),[cv.IMWRITE_JPEG_QUALITY,93])
        report[label]=dict(file=str(path.relative_to(out)),sha256=sha(path),bytes=path.stat().st_size,width=w,height=h,frames=750,fps=25,
            start=START,end=END,decode="ok",audio_duration=float(a["duration"]),video_duration=float(v["duration"]),
            waveform_r=corr,lag_samples_at_16k=offsets,picture_mae=scores)
        print(label,corr,offsets,max(scores))
    write(out/"validation.json",report)
    return report

if __name__=="__main__":
    verify(*sys.argv[1:])
