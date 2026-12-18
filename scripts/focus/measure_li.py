"""Measure an appearance distribution on actual tracked frames. No upload or label inference from speech."""
from pathlib import Path
import cv2 as cv, numpy as np, csv, hashlib
from scipy.special import softmax
from scipy.ndimage import gaussian_filter1d
cv.setNumThreads(3)
D=Path('output/20261216_142907_li90c')
A=np.genfromtxt(D/'metrics.csv',names=True,delimiter=',')
landmarks=np.fromfile(D/'xyz.bin','<f4').reshape(-1,478,3)
names=['anger','disgust','fear','happiness','neutral','sadness','surprise']
expected='4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9'
models=[p for p in (Path('models/fer.onnx'),Path('tmp/fer-alt.onnx'),Path('models/fer_v3.onnx')) if p.exists() and p.stat().st_size==4791892 and hashlib.sha256(p.read_bytes()).hexdigest()==expected]
assert models,'Check FER model hash'
model=Path('models/fer_v3.onnx')
if model not in models:model.write_bytes(models[0].read_bytes())
net=cv.dnn.readNetFromONNX(str(model))
ref=np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],[41.5493,92.3655],[70.7299,92.2041]])
def align(im,p):
 points=np.array([p[[33,133,159,145]].mean(axis=0),p[[263,362,386,374]].mean(axis=0),p[1],p[61],p[291]])[:,:2]
 # Least squares fit from reference 5 landmarks to camera; sample camera at each reference point.
 dx=ref-ref.mean(0);dy=points-points.mean(0);u,s,v=np.linalg.svd(dx.T@dy)
 Q=(u@v)*(s.sum()/np.sum(dx**2))
 M=np.column_stack((Q.T,points.mean(0)-ref.mean(0)@Q))
 return cv.warpAffine(im,M,(112,112),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
def infer(im):
 net.setInput(cv.dnn.blobFromImage(im,scalefactor=1/127.5,mean=(127.5,)*3,swapRB=True))
 pred=net.forward().ravel()
 return softmax(pred) if not (abs(pred.sum()-1)<1e-4 and pred.min()>=0) else pred
def main():
    video=cv.VideoCapture(str(D/'source.mp4'))
    raw=np.full((len(A),7),np.nan)
    samples=[]
    for i in range(len(A)):
     ok,frame=video.read();assert ok
     if not A['valid'][i]:continue
     tile=align(frame,landmarks[i])
     raw[i]=(infer(tile)+infer(cv.flip(tile,1)))/2
     if i in (670,892,1000,1130,1226,1288,1300,1327,1450,1510,1610,2000,2368,2433,2550,2650):
      print(i,np.round(100*raw[i],1),flush=True);samples.append(tile)
    video.release()
    cv.imwrite('tmp/lifaces.jpg',np.vstack([np.hstack(samples[i:i+4]) for i in range(0,16,4)]))
    sm=raw.copy()
    indices=np.where(A['valid']==1)[0]
    for run in np.split(indices,np.where((np.diff(indices)>1)|(np.diff(A['shot'][indices])!=0))[0]+1):
     sm[run]=gaussian_filter1d(raw[run],1.65,axis=0,radius=4,mode='nearest')
    sm/=sm.sum(1,keepdims=True)
    assert np.allclose(sm[indices].sum(1),1)
    np.save('publish/Li90Plus/scores.npy',sm)
    with open('publish/Li90Plus/逐帧表情分布.csv','w',encoding='utf-8-sig',newline='') as f:
     w=csv.writer(f);w.writerow(['source_frame','time_s','valid','shot','yaw_deg']+['raw_'+k+'_%' for k in names]+['display_'+k+'_%' for k in names])
     for i,r in enumerate(A):
      vals=np.r_[r['yaw'],raw[i]*100,sm[i]*100]
      w.writerow([i,r['time'],int(r['valid']),int(r['shot'])]+[f'{v:.5f}' if np.isfinite(v) else '' for v in vals])
    print('top classes',np.bincount(sm[indices].argmax(axis=1),minlength=7))
    print('dominant',np.nanpercentile(np.max(sm,axis=1),[25,50,75,90]))



if __name__=="__main__":
    main()
