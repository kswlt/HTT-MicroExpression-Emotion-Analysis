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

v=cv.VideoCapture(str(D/'source.mp4'))
def score(img):return float((infer(img)+infer(cv.flip(img,1)))[3]*50)
def blur_region(img,y):
 mask=np.zeros((112,112),'float32')
 mask[y-8:y+8,28:84]=1
 mask=cv.GaussianBlur(mask,(13,13),3)[:,:,None]
 blur=cv.GaussianBlur(img,(23,23),5)
 return np.rint(img*(1-mask)+blur*mask).astype('uint8')
if __name__=='__main__':
 tiles=[];rows=[]
 for i in [1215,1226,1270,1282,1295,1305,1309,1312,1315,2356,2368,2412]:
  v.set(1,i);ok,im=v.read();tile=align(im,landmarks[i]);tiles.append(tile)
  row=[i,score(tile),*[score(blur_region(tile,y)) for y in [29,52,72,92]]];print(np.round(row,3));rows.append(row)
 cv.imwrite('tmp/ftilesSmall.jpg',cv.resize(np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,12,4)]),(896,672)))
 np.savetxt('publish/LiAsk/局部复测.csv',rows,delimiter=',',header='frame,baseline,blur_y29,blur_y52,blur_y72,blur_y92',comments='',fmt='%.5f')
 
 
