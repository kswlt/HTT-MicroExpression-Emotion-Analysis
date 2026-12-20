import cv2 as cv, numpy as np,sys,json
from pathlib import Path
from scipy.signal import find_peaks
d=Path(sys.argv[1])
m=json.loads((d/'meta.json').read_text(encoding='utf8'))
a=np.genfromtxt(d/'metrics.csv',delimiter=',',names=True)
lm=np.fromfile(d/'xyz.bin','<f4').reshape(-1,478,3)
if len(sys.argv)==2:
    for j,(s,e,*_) in enumerate(m['shots']):
        r=a[s:e]
        print(s,e,'miss',np.flatnonzero(~r['valid'].astype(bool))+s)
        for k in 'smile blink browUp browDown press jaw roll pitch yaw flow'.split():
            v=r[k]
            print(k,*(f'{s+f}={v[f]:.2f}' for f in [np.nanargmin(v),np.nanargmax(v)]),end=' | ')
        print()
    for key in ['blink','flow','smile','browUp','press','browDown']:
        v=a[key]
        p=find_peaks(v,distance=10,prominence=np.nanstd(v)*1.2,height=np.nanquantile(v,.93))[0]
        print(key,[(int(f),round(v[f],2)) for f in p])
    sys.exit()
if sys.argv[2]=='table':
    keys='blink ear smile jaw press browUp browDown pitch yaw roll flow'.split()
    print('frame',*keys)
    for seq in sys.argv[3:]:
        for f in range(*map(int,seq.split(':'))):print(f,*[round(a[k][f],2) for k in keys])
    sys.exit()
v=cv.VideoCapture(str(d/'source.mp4'))
for j,seq in enumerate(sys.argv[2:]):
    frames=list(range(*map(int,seq.split(':'))))
    w=135 if len(frames)>55 else 175
    cols=10 if w==135 else 8
    arr=np.zeros((((len(frames)+cols-1)//cols)*w,cols*w,3),np.uint8)
    v.set(1,frames[0])
    for i in range(frames[0],frames[-1]+1):
        _,im=v.read()
        if i not in frames:continue
        if np.isfinite(lm[i,1,0]):
            x,y=lm[i,1,:2].astype(int);r=int(a['facePx'][i]*1.05)
            im=im[max(y-r,0):y+r,max(x-r,0):x+r]
        im=cv.resize(im,(w,w),interpolation=cv.INTER_AREA)
        cv.putText(im,str(i),(3,w-5),0,.45,(0,255,255),1,cv.LINE_AA)
        row,col=divmod(frames.index(i),cols)
        arr[row*w:(row+1)*w,col*w:(col+1)*w]=im
    cv.imwrite(f'tmp/seq{j}.jpg',arr)

