import sys,bisect,subprocess
from pathlib import Path
from story import beats,readings
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'second_cut'))
import render as r
from render import src,A,xyz,valid,cv,np,Image,ImageDraw,cache,font,clock,bgr,compose,arr,plate,text,smooth,faceparts,V,view,label,still,frames,N
from scipy.io import wavfile
import math
P=Path('publish/V3')
ink='#281b36'; muted='#756d82'; wine='#a11852';white='#ffffff';line='#e7e1eb'
paper='#f8f5f5'
pink='#e3356b'; lilac='#7054db'
src.gold='#ffd5e1';src.white=white;r.gold='#ffc8db';r.mint='#ddd5ff';r.white=white;r.cardbg='#331f3b'
scores=np.load('tmp/scores.npy')
lowq=valid & ((A['facePx']<60)|(np.abs(A['yaw'])>40))
starts={(j,i):n for n,(i,j,rep,q) in enumerate(frames) if not q}
B=sorted((starts[j,i],c,word,tell) for j,items in beats.items() for i,c,word,tell in items)
C=[(starts[j,i],head,x,y) for j,i,head,x,y in readings]
bk=[b[0] for b in B];ck=[b[0] for b in C]
sr,wave=wavfile.read('tmp/voice.wav')
amp=np.sqrt(np.mean((wave[:len(scores)*1600].astype(float).reshape(-1,800)/32768)**2,axis=1))
amp=np.minimum(1,amp/.35)**.77
colors=['#de5151','#a56436','#9265c2','#e93069','#7560c9','#497adc','#159282']
names=['愤怒','厌恶','恐惧','喜悦','中性','悲伤','惊讶']
order=[4,3,6,5,0,2,1]
def val(i):
 a=1000*scores[i]; v=a.astype(int)
 v[np.argsort(v-a)[:1000-v.sum()]]+=1
 return v
@cache(None)
def template():
 p,d=plate(1920,1080,paper)
 d.rounded_rectangle((24,24,479,1055),radius=26,fill=white)
 text(d,55,376,'表情分布',36,ink,775)
 d.line((56,418,448,418),line,2)
 for row,t in enumerate(order):
  y=465+62*row
  text(d,55,y-1,names[t],31,ink,580)
  d.rounded_rectangle((140,y-8,315,y+8),radius=8,fill='#efebf2')
 d.line((56,885,448,885),line,2)
 text(d,54,928,'抬眉',27,lilac,710)
 text(d,54,978,'黄婷婷｜百分比仅为表情分类得分',25,muted,510)
 text(d,54,1015,'情绪为解读，无法测量内心',25,muted,510)
 d.line((1400,835,1400,1043),line,2)
 return arr(p)
@cache(None)
def banner(k,off):
 _,theme,word,tell=B[k]
 a,b,c=[('#39317b','#6048b7','#b695ff'),('#92184c','#d62661','#ff9993'),('#4c2755','#824276','#ee98b8')][theme]
 y,x=np.mgrid[0:302,0:456]
 t=np.clip((x/455*.78+y/301*.28),0,1)[:,:,None]
 u=np.clip(((x/455)**2.4)*(.42+.58*y/301),0,1)[:,:,None]
 bg=(1-u)*(np.array(src.rgb(a))*(1-t)+np.array(src.rgb(b))*t)+u*np.array(src.rgb(c))
 p=Image.fromarray(bg.astype('uint8'));d=ImageDraw.Draw(p,'RGBA')
 for z in range(11):
  d.arc((246+z*9,-114+z*6,604+z*11,253-z*2),85,277,fill=(255,255,255,42),width=2)
 d.ellipse((33,38,48,53),fill=white)
 text(d,63,43,'现场听感' if off else '情绪观感',28,white,580)
 text(d,30,129,word,98,white,845,'b')
 text(d,33,220,tell,34,white,570,width=393)
 mask=Image.new('L',p.size); ImageDraw.Draw(mask).rounded_rectangle((0,0,455,345),radius=26,fill=255)
 p.paste(paper,(0,0,456,302),Image.eval(mask,lambda x:255-x))
 return arr(p)
@cache(None)
def num(v):
 p,d=plate(126,48,white)
 text(d,121,23,('—' if v<0 else f'{v/10:.1f}%'),34,ink if v>=10 else muted,550,'m','rm')
 return arr(p)
@cache(None)
def badge(s):
 p,d=plate(200,46,white)
 text(d,198,21,s,23,muted,520,'s','rm')
 return arr(p)
@cache(None)
def copycard(k):
 _,h,l1,l2=C[k]
 p,d=plate(887,239,paper)
 d.rounded_rectangle((0,23,10,73),radius=4,fill=pink)
 text(d,30,45,h,49,wine,800,'s',width=848)
 for row,s in enumerate([l1,l2]):
  text(d,2,125+row*59,s,37,ink,570,width=876)
 return arr(p)
def motion(canvas,x,y,fn,times,k,n,hold,distance):
 tile=fn(k)
 h,w=tile.shape[:2];dst=canvas[y:y+h,x:x+w]
 if k and n-times[k]<hold:
  t=smooth((n-times[k]+1)/hold)
  old=fn(k-1)
  delta=round(t*distance)
  a=old.copy();a[:h-delta]=old[delta:];a[h-delta:]=old[-1:]
  b=tile.copy();dy=distance-delta;b[dy:]=tile[:h-dy];b[:dy]=tile[:1]
  if distance>20:
   shift=round(h*t)
   dst[:h-shift]=old[shift:]
   dst[h-shift:]=tile[:shift]
  else:
   dst[:]=cv.addWeighted(a,1-t,b,t,0)
 else:dst[:]=tile
@cache(None)
def bt(v):
 p,d=plate(103,48,white)
 text(d,102,21,'—' if v<0 else f'{v/100:.2f}',33,ink,550,'m','rm')
 return arr(p)
def left(base,i,n,j):
 k=bisect.bisect_right(bk,n)-1
 off=A['shot'][i]<0
 motion(base,24,24,lambda u:banner(u,off),bk,k,n,1,0)
 for q,a in enumerate(amp[max(0,2*i-55):2*i+1][::-1]):
  x=440-q*7;h=round(a*18)+1
  cv.line(base,(x,294-h),(x,294+h),(249,231,255),3,cv.LINE_AA)
 qok=valid[i] and not lowq[i]
 tag='未入镜' if off else '跟踪中断' if not valid[i] else ('低置信·侧脸' if abs(A['yaw'][i])>40 else '低置信·小脸') if lowq[i] else '右图逐帧' if j==3 or (j==5 and i>=925) else '慢放逐帧' if j else '逐帧更新'
 compose(base,badge(tag),250,355)
 s=val(i) if qok else [-1]*7
 ids=np.arange(max(0,i-60),i+1)
 ids=ids[valid[ids]]
 cv.line(base,(141,946),(335,946),bgr(line),2)
 for block in np.split(ids,np.where((np.diff(ids)>1)|(np.diff(A['shot'][ids])!=0))[0]+1):
  if not len(block):continue
  pts=np.column_stack((335-(i-block)*3.2,946-A['browUp'][block]*43)).round().astype('int32')
  cv.polylines(base,[pts],False,bgr(lilac),3,cv.LINE_AA)
  if block[-1]==i and qok:cv.circle(base,pts[-1],5,bgr(lilac),-1,cv.LINE_AA)
 compose(base,bt(round(A['browUp'][i]*100) if qok else -1),344,906)
 for row,t in enumerate(order):
  y=465+62*row
  compose(base,num(s[t]),326,y-23)
  if s[t]<=0:continue
  w=max(2,round(176*s[t]/1000));color=bgr(colors[t]);rad=min(8,w//2)
  cv.line(base,(140+rad,y),(140+w-rad,y),color,2*rad,cv.LINE_AA)
  if w<16:cv.line(base,(140+rad,y-8+rad),(140+rad,y+8-rad),color,2*rad,cv.LINE_AA)
@cache(None)
def graphlab(t,value,status):
 p,d=plate(222,46,paper)
 color=lilac if t==0 else wine
 text(d,1,21,['闭眼','嘴角上提'][t],27,color,710)
 text(d,215,22,status if status else f'{value/100:.2f}',23 if status else 33,ink,550,'s' if status else 'm','rm')
 return arr(p)
def details(base,i,imgs):
 for t,key in enumerate(['blink','smile']):
  top=824+120*t; x=1426
  compose(base,imgs[t],x,top)
  ok=valid[i]; col=bgr([lilac,pink][t])
  compose(base,graphlab(t,round(A[key][i]*100) if ok else 0,'' if ok else '前帧定格'),1675,top)
  x=1680;y=top+98
  cv.line(base,(x,y),(1891,y),bgr('#d9d1de'),2,cv.LINE_AA)
  ids=np.arange(max(0,i-60),i+1)
  ids=ids[valid[ids]]
  if not len(ids):continue
  points=np.column_stack((1890-(i-ids)*3.5,y-46*A[key][ids])).round().astype('int32')
  for block in np.split(points,np.where((np.diff(ids)>1)|(np.diff(A['shot'][ids])!=0))[0]+1):
   cv.polylines(base,[block],False,col,3,cv.LINE_AA)
  if ok:cv.circle(base,points[-1],5,col,-1,cv.LINE_AA)
def pair(im,i):
 tile=np.full((666,1184,3),bgr(r.cardbg),np.uint8)
 for n,(img,fr,cx,cy) in enumerate([(still(921),921,1050,274),(im,i,708,216)]):
  x=n*597;col=[r.gold,r.mint][n]
  tile[:556,x:x+587]=cv.resize(img[cy-138:cy+138,cx-146:cx+146],(587,556),interpolation=cv.INTER_CUBIC)
  compose(tile,label(('定格   ' if not n else '¼ 速   ')+clock(fr),23,col),x+16,16)
  p,d=plate(587,110,r.cardbg)
  text(d,23,26,'“对”' if not n else '“不、不、不、不联系了”',36,col,700)
  text(d,25,78,'闭眼  %.2f       嘴角上提  %.2f'%(A['blink'][fr],A['smile'][fr]),29,white,540)
  compose(tile,arr(p),x,556)
 return tile
@cache(1)
def mask():
 m=np.zeros((783,1392),np.uint8)
 for x in [19,1372]:
  for y in [19,763]:cv.circle(m,(x,y),19,255,-1,cv.LINE_AA)
 m[19:764,:]=255;m[:,19:1373]=255
 return m==0
class Movie:
 def __init__(self):self.f=-1;self.detail=None
 def make(self,n):
  i,j,_,_=frames[n]
  if self.f!=i:
   if self.f+1!=i:V.set(1,i)
   ok,im=V.read();assert ok
   self.f=i
   v=r.smile_view(im,i) if j==5 else pair(im,i) if j==3 else view(im,i,j)
   self.main=cv.resize(v,(1392,783),interpolation=cv.INTER_CUBIC)
   self.main[mask()]=bgr(paper)
   if valid[i] or self.detail is None:
    f=i if valid[i] else int(np.where(valid[:i])[0][-1])
    self.detail=[cv.resize(v[:,17:313],(232,107),interpolation=cv.INTER_AREA) for v in faceparts(im if f==i else still(f),f)]
  base=template().copy()
  compose(base,self.main,504,24)
  left(base,i,n,j)
  motion(base,505,819,copycard,ck,bisect.bisect_right(ck,n)-1,n,9,29)
  details(base,i,self.detail)
  if n>=N-13:base=cv.convertScaleAbs(base,alpha=(N-1-n)/12)
  return base
if __name__=='__main__':
 mv=Movie()
 if len(sys.argv)>1:
  for t in sys.argv[1:]:
   n=round(float(t)*30);cv.imwrite('tmp/new'+t+'.jpg',cv.resize(mv.make(n),(1280,720),interpolation=cv.INTER_AREA),[1,96])
 else:
  p=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-framerate','30','-i','-','-i','publish/V2/黄婷婷_微表情细读_第二季.mp4','-map','0:v:0','-map','1:a:0','-c:a','copy','-vf','scale=out_color_matrix=bt709,format=yuv420p','-color_primaries','bt709','-colorspace','bt709','-color_trc','bt709','-c:v','libx264','-crf','15','-preset','veryfast','-threads','6','-movflags','+faststart','-metadata','title=黄婷婷微表情细读 V3｜说完“对”，为什么又说“也不是”？',str(P/'黄婷婷_表情细读_V3.mp4')],stdin=subprocess.PIPE)
  for n in range(N):
   if n%300==0:print(n,flush=True)
   p.stdin.write(mv.make(n).tobytes())
  p.stdin.close();assert p.wait()==0



