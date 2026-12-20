"""Simple source-frame EDL. One caption OR one feature, no always-on panels."""
from pathlib import Path
import cv2 as cv,numpy as np,json,sys,subprocess as sp,bisect,functools
from PIL import Image,ImageDraw,ImageFont
from scipy.io import wavfile
cv.setNumThreads(3)
cfg=json.loads(Path(sys.argv[1]).read_text('utf-8-sig'))
D=Path(cfg['data']);out=Path(cfg['out']);out.mkdir(exist_ok=True,parents=True)
src=D/'source.mp4';cap=cv.VideoCapture(str(src))
A=np.genfromtxt(D/'metrics.csv',names=True,delimiter=',')
fps=round(cap.get(5));W,H=1920,1080
T=cfg['theme'];paper,ink,red,purple=[T[k] for k in ('paper','ink','accent','secondary')]
F=T['footer'];L=T['focusWidth'];M=T['margin']
cues=cfg['cues'];keys=[x[0] for x in cues]
def sheet(w,h):
 p=Image.new('RGB',(w,h),paper);return p,ImageDraw.Draw(p)
def arr(p):return cv.cvtColor(np.asarray(p),cv.COLOR_RGB2BGR)
@functools.lru_cache(None)
def font(z,w,ser):
 f=ImageFont.truetype('C:/Windows/Fonts/Noto'+('Serif' if ser else 'Sans')+'SC-VF.ttf',z);f.set_variation_by_axes([w]);return f
def txt(d,x,y,s,z,col,w=630,ser=False,mx=1700):
 while font(z,w,ser).getlength(s)>mx:z-=1
 d.text((x,y),s,font=font(z,w,ser),fill=col,anchor='lm')
@functools.lru_cache(None)
def footer(k):
 p,d=sheet(W,F)
 if k<0 or not cues[k][2]:return arr(p)
 _,tag,body=cues[k]
 color=purple if tag in ('解读','听感','剪辑') else red
 d.rounded_rectangle((M,F//2-38,M+150,F//2+38),radius=38,fill=color)
 txt(d,M+30,F//2-4,tag,45,paper,680)
 txt(d,M+192,F//2-4,body,T['body'],ink,610,mx=W-2*M-192)
 return arr(p)
def normal(im,i):
 k=bisect.bisect_right(keys,i)-1
 if k<0 or not cues[k][2]:return im
 v=np.empty_like(im);w=T['frameWidth'];x=(W-w)//2
 v[:-F]=cv.resize(cv.GaussianBlur(cv.resize(im,(48,27)),(11,11),4),(W,H-F))
 v[:-F,x:x+w]=cv.resize(im,(w,H-F))
 v[-F:]=footer(k)
 a=min(1,(i-keys[k]+1)/T['transition'])
 if a<1:v[-F:]=cv.addWeighted(footer(-1),1-a,v[-F:],a,0)
 return v
def panel(b):
 a,e,r,mode,crop,title,head,body,*args=b
 p,d=sheet(W-L,H);maxw=W-L-M*2
 txt(d,M,130,title,41,red,720)
 d.line((M,193,W-L-M,193),fill='#d3c4bf',width=2)
 lines=head.split('\n')
 for n,line in enumerate(lines):txt(d,M,343+n*133,line,T['display'],ink,840,True,maxw)
 txt(d,M,602 if len(lines)>1 else 495,body,50,ink,540,mx=maxw)
 if mode=='eye':
  x,y=args[0]
  txt(d,M,667,f'{y-x} 帧   /   {(y-x)/fps:.2f} 秒',63,red,760)
  txt(d,M,775,'眼睛开合幅度',35,ink,520)
 if mode=='smile':txt(d,M,764,'嘴角上提幅度',35,ink,520)
 txt(d,M,995,f'原片   {a/fps:05.2f} – {(e-1)/fps:05.2f} 秒     /     1/{r} 速',33,'#74646a',520)
 return arr(p)
def feature(im,i,b,card):
 a,e,r,mode,(cx,cy,h),*_=b
 w=round(h*L/H);x=max(0,min(cx,1920-w))
 tile=cv.resize(im[cy:cy+h,x:x+w],(L,H),interpolation=cv.INTER_CUBIC)
 v=np.hstack([tile,card])
 if mode in ('eye','smile'):
  s=A['ear' if mode=='eye' else 'smile'][a:e]
  assert np.isfinite(s).all()
  pts=np.column_stack([np.linspace(L+M,W-M,e-a),901-s/(.46 if mode=='eye' else 1.)*93]).round().astype('int32')
  cv.polylines(v,[pts],False,(213,199,217),5,cv.LINE_AA)
  cv.polylines(v,[pts[:i-a+1]],False,(80,40,172),6,cv.LINE_AA)
  cv.circle(v,pts[i-a],12,(80,40,172),-1,cv.LINE_AA)
 return v
def audio():
 sr=48000;d=sr//fps
 wav=np.frombuffer(sp.check_output(['ffmpeg','-v','error','-i',str(src),'-ar',str(sr),'-ac','2','-f','f32le','-']),'<f4').reshape(-1,2)
 track=[];log=[];n=0
 for j,b in enumerate(cfg['blocks']):
  a,e,r=b[:3];cnt=(e-a)*r*d
  log.append([n//d,a,e,r,b[3] if len(b)>3 else 'source'])
  if r==1:
   x=wav[a*d:e*d].copy()
  else:
   t=np.arange(cnt)/sr;z=np.zeros(cnt)
   for m,note in enumerate([[62,69,74,76],[59,66,71],[57,64,69],[55,62,71]][j%4]):
    u=np.maximum(t-.44*m,0);q=u*440*2*np.pi*2**((note-69)/12)
    z+=.059*(np.sin(q)+.2*np.sin(2.003*q))*np.exp(-1.7*u)*(1-np.exp(-42*u))
   x=np.repeat(z[:,None],2,axis=1)
  fade=int(sr*(.012 if r==1 else .18))
  x[:fade]*=np.linspace(0,1,fade)[:,None];x[-fade:]*=np.linspace(1,0,fade)[:,None]
  track.append(x);n+=cnt
 wavfile.write('tmp/li_mix.wav',sr,np.int16(np.clip(np.vstack(track),-1,1)*32767))
 (out/'timeline.json').write_text(json.dumps(log,indent=1))
 print(log,n/sr,flush=True)
def main():
 preview=len(sys.argv)>2
 if not preview:
  audio()
  proc=sp.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-s','1920x1080','-pix_fmt','bgr24','-framerate',str(fps),'-i','-','-i','tmp/li_mix.wav','-vf','scale=out_color_matrix=bt709,format=yuv420p','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709','-c:v','libx264','-crf','16','-preset','veryfast','-threads','7','-c:a','aac','-b:a','192k','-movflags','+faststart',str(out/'李艺彤_心动的一周.mp4')],stdin=sp.PIPE)
 for j,b in enumerate(cfg['blocks']):
  a,e,r=b[:3];card=panel(b) if r>1 else None
  cap.set(1,a)
  for i in range(a,e):
   ok,im=cap.read();assert ok
   if preview and i not in [(a+e)//2,1498,2624,1352,2380]:continue
   v=feature(im,i,b,card) if r>1 else normal(im,i)
   if preview:cv.imwrite(f'tmp/F{j}_{i}.jpg',cv.resize(v,(800,450)));continue
   raw=v.tobytes()
   for q in range(r):proc.stdin.write(raw)
 if not preview:proc.stdin.close();assert proc.wait()==0
if __name__=='__main__':main()


