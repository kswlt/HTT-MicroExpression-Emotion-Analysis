"""Local CFR single-subject measurement. ROI and shot ranges are reviewed separately."""
import sys,json,shutil,hashlib,subprocess,csv
from pathlib import Path
from datetime import datetime
import cv2 as cv,numpy as np,mediapipe as mp
from scipy.spatial.transform import Rotation
from mediapipe.tasks.python import vision
from mediapipe.tasks import python
cv.setNumThreads(2)
def save(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=1),encoding='utf8')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def aligned(im,p):
    a,b=p[33],p[263]
    mid=(a+b)*.5
    mat=cv.getRotationMatrix2D(tuple(mid),np.degrees(np.arctan2(*(b-a)[::-1])).item(),92/np.linalg.norm(a-b))
    mat[:,2]+=np.array([96,72])-mid
    return cv.warpAffine(cv.cvtColor(im,cv.COLOR_BGR2GRAY),mat,(192,192)),cv.transform(p[None],mat)[0]
def metrics(bs,p,R,im,prev,fps):
    def avg(k):return (bs[k+'Left']+bs[k+'Right'])/2
    dist=lambda i,j:float(np.linalg.norm(p[i]-p[j]))
    earR=(dist(159,145)+dist(158,153))/(2*dist(33,133))
    earL=(dist(386,374)+dist(385,380))/(2*dist(362,263))
    gray,q=aligned(im,p)
    pitch,yaw,roll=Rotation.from_matrix(R).as_euler('xyz',degrees=True)
    d=dict(earL=earL,earR=earR,ear=(earR+earL)/2,blink=avg('eyeBlink'),squint=avg('eyeSquint'),
           cheek=avg('cheekSquint'),wide=avg('eyeWide'),browUp=(avg('browOuterUp')+bs['browInnerUp'])/2,
           browDown=avg('browDown'),browGap=dist(107,336)/dist(33,263),smile=avg('mouthSmile'),
           asym=bs['mouthSmileLeft']-bs['mouthSmileRight'],frown=avg('mouthFrown'),
           press=avg('mouthPress'),stretch=avg('mouthStretch'),jaw=bs['jawOpen'],
           lipGap=dist(13,14)/dist(61,291),width=dist(61,291)/dist(33,263),
           yaw=yaw,pitch=pitch,roll=roll,facePx=dist(33,263))
    if prev is not None:
        old,z,A=prev
        f=cv.calcOpticalFlowFarneback(old,gray,None,.5,3,15,3,5,1.2,0)
        mag=np.linalg.norm(f,axis=-1)
        for label,ids in [('Brow',[70,107,336,300,105,334]),('Eye',[33,263,145,374,159,386]),('Mouth',[61,291,0,17])]:
            x,y,w,h=cv.boundingRect(q[ids].astype('float32'))
            area=mag[max(0,y-7):min(192,y+h+7),max(0,x-7):min(192,x+w+7)]
            if area.size:d['flow'+label]=float(area.mean())
        d.update(flow=np.mean([v for k,v in d.items() if k.startswith('flow')]),
                 speed=np.median(np.linalg.norm(q-z,axis=1))*fps,
                 angular=Rotation.from_matrix(R@A.T).magnitude()*180/np.pi*fps)
    return d,(gray,q,R)
def run(src,plan=None):
    source=Path(src)
    out=Path('output')/(datetime.now().strftime('%Y%m%d_%H%M%S_')+source.stem)
    cfg=read(Path(plan)) if plan else {}
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=best_effort_timestamp_time:stream=width,height,r_frame_rate','-of','json',src]))
    pts=np.array([float(i['best_effort_timestamp_time']) for i in info['frames']])
    n=len(pts);s=info['streams'][0];W,H=s['width'],s['height']
    a,b=map(int,s['r_frame_rate'].split('/'));fps=a/b
    if np.max(np.abs(pts-np.arange(n)/fps))>.2/fps:raise ValueError('请先转为从零开始的恒定帧率副本，并校对时间映射')
    shots=cfg.get('shots',[[0,n,0,0,W,H,'主画面']])
    out.mkdir(parents=True)
    shutil.copyfile(source,out/'source.mp4')
    model=Path('models/face_landmarker.task').read_bytes()
    meta=dict(file=source.name,sha256=hashlib.file_digest(source.open('rb'),'sha256').hexdigest(),model=hashlib.sha256(model).hexdigest(),fps=fps,n=n,W=W,H=H,shots=shots)
    save(out/'meta.json',meta)
    print(out,flush=True)
    opt=vision.FaceLandmarkerOptions(base_options=python.BaseOptions(model_asset_buffer=model),num_faces=1,
        min_face_detection_confidence=.35,min_face_presence_confidence=.4,
        output_face_blendshapes=True,output_facial_transformation_matrixes=True)
    lm=np.full((n,478,3),np.nan,'<f4')
    rot=np.full((n,3,3),np.nan,'<f4')
    rows=[];prev=None;last=-1
    cap=cv.VideoCapture(str(out/'source.mp4'))
    with vision.FaceLandmarker.create_from_options(opt) as detector:
        for i,t in enumerate(pts):
            ok,im=cap.read()
            if not ok:raise IOError(i)
            shot=next((j for j,k in enumerate(shots) if k[0]<=i<k[1]),-1)
            d=dict(frame=i,time=t,shot=shot,valid=0)
            rows.append(d)
            if shot!=last:prev=None
            last=shot
            if shot<0:continue
            _,_,x,y,w,h,_=shots[shot]
            crop=im[y:y+h,x:x+w]
            r=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv.cvtColor(crop,cv.COLOR_BGR2RGB)))
            if not r.face_landmarks:prev=None;continue
            l=r.face_landmarks[0]
            lm[i]=[(x+v.x*w,y+v.y*h,v.z*w) for v in l]
            rot[i]=r.facial_transformation_matrixes[0][:3,:3]
            bs={k.category_name:k.score for k in r.face_blendshapes[0]}
            assert len(bs)==52
            vals,prev=metrics(bs,lm[i,:,:2],rot[i].astype(float),im,prev,fps)
            d.update(valid=1,**vals,**bs)
            if i%300==0:print(i,flush=True)
    cap.release()
    lm.tofile(out/'xyz.bin'); rot.tofile(out/'rotation.bin')
    save(out/'mesh.json',sorted([list(x) for x in mp.solutions.face_mesh.FACEMESH_TESSELATION]))
    with (out/'metrics.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        for r in rows:writer.writerow({k:round(float(v),7) if k not in ['frame','shot','valid'] else v for k,v in r.items()})
    print('valid',sum(r['valid'] for r in rows))
    return out
if __name__=='__main__':run(*sys.argv[1:])
