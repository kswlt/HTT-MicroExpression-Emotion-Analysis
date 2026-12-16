import sys,bisect,subprocess,math,functools,json
from pathlib import Path
import cv2 as cv,numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.io import wavfile
from li_story import beats,readings
cv.setNumThreads(3)
cache=functools.lru_cache
cfg=json.loads(Path('scripts/focus/li90.json').read_text('utf-8-sig'))
D=Path(cfg['data']);P=Path('publish/Li90Plus')
V=cv.VideoCapture(str(D/'source.mp4'))
A=np.genfromtxt(D/'metrics.csv',names=True,delimiter=','); valid=A['valid'].astype(bool)
xyz=np.fromfile(D/'xyz.bin','<f4').reshape(-1,478,3)
frames=[(i,j,r,q) for j,(a,e,r,*_) in enumerate(cfg['blocks']) for i in range(a,e) for q in range(r)]
N=len(frames)
assert N==2728
white='#ffffff'
@cache(None)
def font(size,wt=500,kind='s'):
 if kind=='m':return ImageFont.truetype('C:/Windows/Fonts/consola.ttf',size)
 f=ImageFont.truetype('C:/Windows/Fonts/Noto'+('Serif' if kind=='b' else 'Sans')+'SC-VF.ttf',size)
 f.set_variation_by_axes([wt]);return f
def text(d,x,y,s,size,fill=white,wt=500,kind='s',pos='lm',width=None,stroke=0):
 f=font(size,wt,kind)
 while width and f.getlength(s)>width:size-=1;f=font(size,wt,kind)
 d.text((x,y),s,font=f,fill=fill,anchor=pos,stroke_width=stroke,stroke_fill='#100f11')
def multiline(d,x,y,s,size,dy,fill=white,wt=500,kind='s',width=600):
 lines=s.split('\n')
 while max(font(size,wt,kind).getlength(l) for l in lines)>width:size-=1
 for i,t in enumerate(lines):text(d,x,y+dy*i,t,size,fill,wt,kind)
def rgb(a):return tuple(bytes.fromhex(a[1:]))
def bgr(a):return rgb(a)[::-1]
def arr(im):return cv.cvtColor(np.asarray(im),cv.COLOR_RGB2BGR)
def compose(dst,src,x,y):
 h,w=src.shape[:2];crop=dst[y:y+h,x:x+w]
 if src.shape[2]==3:crop[:]=src
 else:
  blend=src[:,:,3:4].astype('float32')/255
  crop[:]=(1-blend)*crop+blend*src[:,:,:3]
def plate(w,h,col):
 p=Image.new('RGB',(w,h),col);return p,ImageDraw.Draw(p)
def rounded(d,box,r,c,l=None):d.rounded_rectangle(box,r,fill=c,outline=l,width=2)
def clock(i):return f'{i//1800:02d}:{i//30%60:02d}.{int((i%30)*1000/30):03d}'
@cache(160)
def label(s,size=25,color=white,bg='#111a21'):
 f=font(size,600);w=round(f.getlength(s))+36;h=size+24
 p=Image.new('RGBA',(w,h));d=ImageDraw.Draw(p)
 d.rounded_rectangle((0,0,w-1,h-1),radius=10,fill=rgb(bg)+(226,))
 text(d,w//2,h//2-2,s,size,color,600,'s','mm')
 return cv.cvtColor(np.asarray(p),cv.COLOR_RGBA2BGRA)
def faceparts(im,i):
 pts=xyz[i,:,:2];a,b=pts[33],pts[263]
 ang=math.degrees(math.atan2(*(b-a)[::-1]))
 eyes=(a+b)*.5;mouth=(pts[61]+pts[291])*.5
 imgs=[]
 for ctr,l in [(eyes,max(144,np.linalg.norm(b-a)*1.64)),(mouth,max(119,np.linalg.norm(pts[61]-pts[291])*2.38))]:
  mat=cv.getRotationMatrix2D(tuple(ctr),ang,330/l)
  mat[:,2]+=np.array([165,68])-ctr
  imgs.append(cv.warpAffine(im,mat,(330,136),flags=cv.INTER_CUBIC,borderMode=cv.BORDER_REPLICATE))
 return imgs
def smooth(u):u=min(1,max(0,u));return u*u*(3-2*u)
ink='#281b36'; muted='#756d82'; wine='#a11852';white='#ffffff';line='#e7e1eb'
paper='#f8f5f5'
pink='#e3356b'; lilac='#7054db'
scores=np.load('publish/Li90Plus/scores.npy')
lowq=valid & ((A['facePx']<60)|(np.abs(A['yaw'])>40))
starts={(j,i):n for n,(i,j,rep,q) in enumerate(frames) if not q}
B=sorted((starts[j,i],c,word,tell) for j,items in beats.items() for i,c,word,tell in items)
C=[(starts[j,i],head,x,y) for j,i,head,x,y in readings]
bk=[b[0] for b in B];ck=[b[0] for b in C]
sr,wave=wavfile.read('tmp/liVoice.wav')
amp=np.sqrt(np.mean((np.pad(wave,(0,1600))[:len(scores)*1600].astype(float).reshape(-1,800)/32768)**2,axis=1))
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
 text(d,54,978,'李艺彤｜百分比仅为表情分类得分',25,muted,510)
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
 bg=(1-u)*(np.array(rgb(a))*(1-t)+np.array(rgb(b))*t)+u*np.array(rgb(c))
 p=Image.fromarray(bg.astype('uint8'));d=ImageDraw.Draw(p,'RGBA')
 for z in range(11):
  d.arc((246+z*9,-114+z*6,604+z*11,253-z*2),85,277,fill=(255,255,255,42),width=2)
 d.ellipse((33,38,48,53),fill=white)
 text(d,63,43,globals().get('heading','现场听感' if off else '情绪观感'),28,white,580)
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
 qok=valid[i]
 tag='未入镜' if off else '跟踪中断' if not valid[i] else ('慎读·侧脸' if abs(A['yaw'][i])>40 else '慎读·小脸') if lowq[i] else '右图逐帧' if j in (2,3,5,7) else '慢放逐帧' if j in (0,9) else '逐帧更新'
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

@cache(8)
def still(f):
 cap=cv.VideoCapture(str(D/'source.mp4'));cap.set(1,f);ok,im=cap.read();assert ok;cap.release();return im
def view(im,i,j):
 if j in (2,3,5,7):
  ref,title,action={2:(1215,'歪头前','第一次合眼 · 6 帧'),3:(1226,'歪头时 · 0.20 秒','追问后 · 1.03 秒'),5:(1450,'“面露难色”','“不想总是提”'),7:(2356,'笑起来之前','嘴角上提' if i<2400 else '笑意回落')}[j]
  tile=np.full((666,1184,3),bgr('#331f3b'),np.uint8)
  for k,(frame,img,s) in enumerate([(ref,still(ref),title),(i,im,action)]):
   x=k*597;col=['#ffc8db','#ddd5ff'][k]
   if j==5:cx,cy,h=749,433,779
   elif j==7:
    cx,cy=xyz[frame,1,:2].round().astype(int);cy-=22;h=365
   else:cx,cy,h=(520,370,566) if frame>=1254 else (794,369,568)
   w=round(h*587/556);a=max(0,cx-w//2);y=max(0,cy-h//2)
   tile[:556,x:x+587]=cv.resize(img[y:y+h,a:a+w],(587,556),interpolation=cv.INTER_CUBIC)
   compose(tile,label(('定格   ' if not k else '1/'+str(cfg['blocks'][j][2])+' 速   ')+clock(frame),23,col),x+16,16)
   p,d=plate(587,110,'#331f3b')
   text(d,23,26,s,36,col,700)
   text(d,25,78,'闭眼  %.2f       嘴角上提  %.2f'%(A['blink'][frame],A['smile'][frame]),29,white,540)
   compose(tile,arr(p),x,556)
  return tile
 tile=cv.resize(im,(1392,783),interpolation=cv.INTER_AREA)
 tag=('原声   ' if j not in (0,9) else '1/'+str(cfg['blocks'][j][2])+' 速   ')+clock(i)
 compose(tile,label(tag,25,white),25,24)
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
   v=view(im,i,j)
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
   n=round(float(t)*30);cv.imwrite('tmp/plus'+t+'.jpg',cv.resize(mv.make(n),(1280,720),interpolation=cv.INTER_AREA),[1,96])
 else:
  p=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-framerate','30','-i','-','-i','publish/Li90/李艺彤_心动的一周.mp4','-map','0:v:0','-map','1:a:0','-c:a','copy','-vf','scale=out_color_matrix=bt709,format=yuv420p','-color_primaries','bt709','-colorspace','bt709','-color_trc','bt709','-c:v','libx264','-crf','15','-preset','veryfast','-threads','6','-movflags','+faststart','-metadata','title=李艺彤｜心动的一周 · 逐帧分析',str(P/'李艺彤_心动的一周_逐帧分析.mp4')],stdin=subprocess.PIPE)
  for n in range(N):
   if n%300==0:print(n,flush=True)
   p.stdin.write(mv.make(n).tobytes())
  p.stdin.close();assert p.wait()==0






