"""DIS sensitivity on a frozen real crop and adjacent frames. No production changes."""
import json
import sys
from pathlib import Path
import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from behavior_engine.stage1.optical_flow.local_flow import _aligned_crop

cv.setNumThreads(1)
cv.setRNGSeed(0)
s = Path(sys.argv[1])/'stage1'
cap = cv.VideoCapture(json.loads((s/'target_focus_manifest.json').read_text())['source_path'])
rows = list(map(json.loads,(s/'target_focus.jsonl').open()))
dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)


def read(i, size=128):
    cap.set(cv.CAP_PROP_POS_FRAMES,i)
    ok,img = cap.read()
    assert ok
    box = [rows[i][k] for k in ('bbox_x0','bbox_y0','bbox_x1','bbox_y1')]
    return _aligned_crop(img,box,size)


def measure(x,y):
    flow = dis.calc(x,y,None)
    residual = flow - np.median(flow.reshape(-1,2),axis=0)
    return round(float(np.linalg.norm(residual,axis=2).mean()),4)


def compare(label,x,y):
    p = cv.goodFeaturesToTrack(x,100,.01,4)
    q,ok,_ = cv.calcOpticalFlowPyrLK(x,y,p,None)
    use = ok.ravel()>0
    m,inliers = cv.estimateAffinePartial2D(q[use],p[use],ransacReprojThreshold=1.5)
    aligned = cv.warpAffine(y,m,x.shape[::-1],borderMode=cv.BORDER_REFLECT)
    print(label,measure(x,y),measure(x,aligned),int(inliers.sum()))


x = read(785*25)
compare('static',x,x)
for label,angle,scale in [('rotate',5,1),('zoom',0,1.05)]:
    y = cv.warpAffine(x,cv.getRotationMatrix2D((64,64),angle,scale),x.shape,borderMode=cv.BORDER_REFLECT)
    compare(label,x,y)
compare('brightness',x,cv.add(x,20))
compare('jpeg',x,cv.imdecode(cv.imencode('.jpg',x,[cv.IMWRITE_JPEG_QUALITY,40])[1],0))
for t in (787.72,792.16,807.76,810.4,813.72,830.88,849.36,850.44):
    i = round(t*25)
    compare(t,read(i-1),read(i))
    print('stored',rows[i]['flow_mean'],'size_192',measure(read(i-1,192),read(i,192)))
