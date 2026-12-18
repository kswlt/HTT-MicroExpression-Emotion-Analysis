"""Recompute tracked frame scores and test their specificity for smile motion."""
from .portrait import config,prepare,out_dir
from scripts.focus.measure_li import align,infer
from scipy.ndimage import gaussian_filter1d
import numpy as np,cv2 as cv,json

def run():
    c=config();c["analysis"].pop("fer_csv",None);d,b=prepare(c)
    mask=np.zeros(d.n,bool)
    for row in c['portrait']['edit']:
        if len(row)==4:mask[row[1]:row[2]]=True
    ix=np.flatnonzero(mask & d.qok)
    valid=np.flatnonzero(d.a['valid']==1)
    cap=cv.VideoCapture(str(d.data_dir/'source.mp4'))
    raw=np.full_like(d.fer_raw,np.nan);sm=raw.copy()
    for run in np.split(valid,np.where((np.diff(valid)>1)|(np.diff(d.shot[valid])!=0))[0]+1):
        if not (mask[run]&d.qok[run]).any():continue
        cap.set(cv.CAP_PROP_POS_FRAMES,int(run[0]))
        for i in run:
            ok,im=cap.read()
            assert ok
            tile=align(im,d.xyz[i])
            raw[i]=(infer(tile)+infer(cv.flip(tile,1)))/2
        sm[run]=gaussian_filter1d(raw[run],1.65,axis=0,radius=4,mode='nearest')
    cap.release()
    diff=float(np.max(abs(sm[ix]-d.fer_display[ix])))
    assert diff<1e-5 and np.allclose(raw[ix],d.fer_raw[ix],atol=1e-5)
    low=ix[d.a['smile'][ix]<.05]
    report=dict(frames=len(ix),max_diff=diff,low_lift=len(low),low_lift_high_happy=int(np.sum(sm[low,3]>.90)),
        sample=[dict(i=i,happy_pct=round(sm[i,3]*100,2),lift=float(d.a['smile'][i]),press=float(d.a['press'][i])) for i in (1270,1295,1309,1315,1330,1354,2368)])
    (out_dir(c)/'fer_check.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':run()
