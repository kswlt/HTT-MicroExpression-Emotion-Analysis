"""AffectNet seven-class local ONNX inference for the edit. No remapping or clipping."""
import csv,json,hashlib,sys
from pathlib import Path
import cv2 as cv
import numpy as np
from scipy.special import softmax
from scipy.ndimage import gaussian_filter1d
from .config import ROOT,out_dir
from .data import V5Data
from .portrait import config

BLOB="cdd6a6070b72ed2e59e15e810ae0ecdbcb0f7626"
def load_net():
    path=ROOT/'models/enet_b2_7.onnx'
    content=path.read_bytes()
    if hashlib.sha1(f"blob {len(content)}\0".encode()+content).hexdigest()!=BLOB:
        raise ValueError("Unexpected ONNX file")
    sys.path.insert(0,str(ROOT/'.venv/ort54'))
    import onnxruntime as rt
    opt=rt.SessionOptions()
    opt.intra_op_num_threads=4
    opt.inter_op_num_threads=1
    net=rt.InferenceSession(content,opt,providers=['CPUExecutionProvider'])
    return net,hashlib.sha256(content).hexdigest()

def crop(im,p,scale=1.08):
    xy=p[:468,:2]
    a,b=xy.min(0),xy.max(0)
    center=(a+b)/2
    side=max(b-a)*scale
    m=np.column_stack((np.eye(2)*side/260,center-side/2))
    return cv.warpAffine(im,m,(260,260),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP,borderMode=cv.BORDER_REPLICATE)

def infer(net,tile):
    im=(tile[:,:,::-1].astype('float32')/255.-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    inp=np.ascontiguousarray(im.transpose(2,0,1)[None])
    result=net.run(None,{net.get_inputs()[0].name:inp})[0].reshape(-1)
    if result.shape!=(7,) or not np.isfinite(result).all():raise ValueError('invalid output')
    return softmax(result)

def stats(a,ix,d):
    low=ix[d.a['smile'][ix]<.05]
    opened=ix[(d.a['smile'][ix]>.65)&(d.a['lipGap'][ix]>.10)]
    out={}
    for label,ii in [('all',ix),('low_lift',low),('open_smile',opened),('pre_lift',np.arange(1285,1306)),('late_closed',np.arange(1340,1355))]:
        h=a[ii,3]
        out[label]=dict(n=len(ii),above90=int(sum(h>.9)),at99=int(sum(h>=.99)),median=round(float(np.median(h)*100),3),top=int(sum(a[ii].argmax(1)==3)))
    return out

def run():
    c=config();folder=out_dir(c);folder.mkdir(parents=True,exist_ok=True)
    c['analysis'].pop('fer_csv',None)
    d=V5Data(c)
    keep=np.zeros(d.n,bool)
    for row in c['portrait']['edit']:
        if len(row)==4:keep[row[1]:row[2]]=True
    ix=np.flatnonzero(keep & d.qok & np.isfinite(d.xyz).all(axis=(1,2)))
    # Comparison can start before the live shot. Infer its same-shot padding too.
    reach=max(row[1] for row in c['portrait']['edit'] if row[0]=='compare')//c['portrait']['comparison_rate']+1
    shown=ix.copy()
    for row in c['portrait']['edit']:
        if row[0]=='contrast':
            keep[row[1]-reach:row[2]+reach]=True
    ix=np.flatnonzero(keep & d.qok & np.isfinite(d.xyz).all(axis=(1,2)))
    net,sha=load_net()
    print(len(ix),sha,net.get_inputs()[0].shape,flush=True)
    cap=cv.VideoCapture(str(d.data_dir/'source.mp4'))
    raw=np.full((d.n,7),np.nan);display=raw.copy()
    examples=[];cv.setNumThreads(2)
    for ids in np.split(ix,np.where((np.diff(ix)!=1)|(np.diff(d.shot[ix])!=0))[0]+1):
        cap.set(cv.CAP_PROP_POS_FRAMES,int(ids[0]))
        for i in ids:
            ok,im=cap.read()
            if not ok: raise IOError(i)
            tile=crop(im,d.xyz[i])
            raw[i]=(infer(net,tile)+infer(net,cv.flip(tile,1)))/2
            if i in (1024,1215,1270,1295,1309,1315,1330,1354,1465,1500,2368,2384):
                examples.append(cv.resize(tile,(150,150)))
        display[ids]=gaussian_filter1d(raw[ids],1.65,axis=0,radius=4,mode='nearest')
    cap.release()
    if examples and len(examples)%4==0:
        cv.imencode('.jpg',np.vstack([np.hstack(examples[i:i+4]) for i in range(0,len(examples),4)]))[1].tofile(str(folder/'crops.jpg'))
    assert np.allclose(display[ix].sum(1),1)
    with (folder/'hse.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f);w.writerow(['source_frame','time_s','shot']+[prefix+'_'+k+'_%' for prefix in ('raw','display') for k in d.fer_names])
        for i in ix:w.writerow([i,i/d.fps,d.shot[i],*(np.r_[raw[i],display[i]]*100)])
    ix=shown
    report=dict(sha256=sha,old=stats(d.fer_display,ix,d),new=stats(display,ix,d),raw_new=stats(raw,ix,d),samples={})
    for i in [1024,1215,1270,1295,1309,1315,1330,1354,1465,1500,2368,2384]:
        report['samples'][i]=[round(float(d.fer_display[i,3]*100),2),round(float(display[i,3]*100),2),d.fer_names[display[i].argmax()],round(float(display[i].max()*100),2)]
    (folder/'comparison.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(report)
if __name__=='__main__':run()
