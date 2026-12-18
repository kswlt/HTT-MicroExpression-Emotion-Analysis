"""Validate the encoded edit and match its saved decisions against the current code."""
from .cut51 import config,prepare,measure,out_dir,compile_edit
from .config import pub_dir
import json,subprocess
def verify_edit(require_video=True):
    c=config()
    d,b=prepare(c)
    r=measure(d,b,c)
    t=compile_edit(c,d,r)
    for name,obj in [('events',r),('timeline',t)]:
        path=out_dir(c)/(name+'.json')
        if json.loads(path.read_text(encoding="utf8"))!=obj:
            raise ValueError(f"stale output {name}")
    from .hse54 import BLOB
    import numpy as np
    import hashlib
    from .config import ROOT
    model=(ROOT/"models/enet_b2_7.onnx").read_bytes()
    comparison=json.loads((out_dir(c)/"comparison.json").read_text(encoding="utf8"))
    assert hashlib.sha1(f"blob {len(model)}\0".encode()+model).hexdigest()==BLOB
    assert comparison["sha256"]==hashlib.sha256(model).hexdigest()
    assert c["analysis"]["fer_csv"]==c["portrait"]["output"]+"/hse.csv"
    for block in t["blocks"]:
        if block["kind"]=="compare": frames=block["right_frames"]+[block["left"]]
        elif block["kind"]=="freeze": frames=[block["still"]]
        else: frames=list(range(*block["source"][:2]))
        ix=[i for i in frames if d.qok[i]]
        for values in (d.fer_raw,d.fer_display):
            assert np.isfinite(values[ix]).all() and np.allclose(values[ix].sum(axis=1),1,atol=.00001)
    for frame,row in comparison["samples"].items():
        assert abs(100*d.fer_display[int(frame),3]-row[1])<=.0051
    if not require_video:return
    video=pub_dir(c)/c['rendering']['video_name']
    streams=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(video)]))['streams']
    vid=next(x for x in streams if x['codec_type']=='video')
    aud=next(x for x in streams if x['codec_type']=='audio')
    assert (vid['width'],vid['height'],vid['codec_name'],aud['codec_name'])==(1920,1080,'h264','aac')
    assert int(vid['nb_frames'])==t['total_frames']
    assert max(abs(float(x['duration'])-t['duration_s']) for x in (vid,aud))<=1/t['fps']
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(video),'-f','null','-'],check=True)
    print('Decoded',vid['nb_frames'],'frames, audio/video seconds',aud['duration'],vid['duration'])
if __name__=='__main__':verify_edit()
