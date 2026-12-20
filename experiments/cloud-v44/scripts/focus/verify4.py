from pathlib import Path
import subprocess as sp, numpy as np,cv2 as cv,json,csv
p=Path('publish/Li4')
f=next(p.glob('*.mp4'))
prev=Path('publish/Li90Plus/李艺彤_心动的一周_逐帧分析.mp4')
def info(file):
 return json.loads(sp.check_output(['ffprobe','-v','error','-show_entries','stream=duration,codec_name,nb_frames,width,height,r_frame_rate','-of','json',str(file)]))['streams']
def hashes(file):
 return sp.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','packet=data_hash','-show_data_hash','sha256','-of','csv=p=0',str(file)]).splitlines()
v,a=info(f)
print(v,a,flush=True)
assert int(v['nb_frames'])==7200 and abs(float(a['duration'])-240)<.025
h0=hashes(prev);h=hashes(f);print('same video packet hashes',sum(a==b for a,b in zip(h0,h)),len(h0))
cap=cv.VideoCapture(str(f));old=cv.VideoCapture(str(prev));tiles=[]
for i in [0,1005,2720,2728,2745,3091,3864,4655,5551,5806,6078,6990,7147]:
 cap.set(1,i);yes,im=cap.read();assert yes
 if i<2728:
  old.set(1,i);ok,x=old.read();assert ok;print(i,np.mean(cv.absdiff(im,x)))
 if i in (1005,3091,3864,4655,5806,6990):tiles.append(cv.resize(im,(576,324),interpolation=cv.INTER_AREA))
 if i==3091:(p/'握手片段预览.jpg').write_bytes(cv.imencode('.jpg',cv.resize(im,(1280,720)),[1,95])[1].tobytes())
cv.imwrite('tmp/verified4.jpg',np.vstack([np.hstack(tiles[k:k+2]) for k in range(0,6,2)]))
old.release();cap.release()
sp.run(['ffmpeg','-v','error','-xerror','-i',str(f),'-f','null','-'],check=True)
rows=list(csv.reader((p/'续段帧表.csv').open(encoding='utf-8-sig')))
assert len(rows)==4473
print('n scored',sum(int(x[5]) for x in rows[1:]))
for t,name,d in [(87,'Four1',10),(233,'Four2',7)]:
 sp.run(['ffmpeg','-v','error','-y','-ss',str(t),'-i',str(f),'-t',str(d),'-ac','1','-ar','24000','tmp/audio'+name+'.mp3'],check=True)

