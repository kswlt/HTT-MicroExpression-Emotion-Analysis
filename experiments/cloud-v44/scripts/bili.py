"""Render the Bilibili edition. Input faces, coefficients and source PTS come from the local run."""
from pathlib import Path
import json,functools,math,sys,subprocess,bisect
from PIL import Image,ImageDraw,ImageFont
import numpy as np,cv2 as cv
from bili_notes import cuts,subs,notes,chapters
cv.setNumThreads(3)
cache=functools.lru_cache
D=Path('output/20261216_094929_42985851554-1-192')
A=np.genfromtxt(D/'metrics.csv',delimiter=',',names=True)
xyz=np.fromfile(D/'xyz.bin','<f4').reshape(-1,478,3)
valid=A['valid'].astype(bool)
V=cv.VideoCapture(str(D/'source.mp4'))
frames=[(i,j,rep,q) for a,b,rep,j in cuts for i in range(a,b) for q in range(rep)]
N=len(frames)
def cueat(k):
 return next(n for n,(i,j,_,__) in enumerate(frames) if (isinstance(k,str) and j==int(k[1:])) or (not isinstance(k,str) and j==0 and i/30>=k))
cues=[cueat(row[0]) for row in notes]
subs_at=[t for t,_,_ in subs]
white='#fff9ec';subtle='#a8b9bd';mint='#73e4cd';gold='#ffcc87';rose='#ff9795';panel='#18242d';line='#34444f'
pal=[mint,gold,rose,'#bfb4ff']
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
def wave(d,x,y,co):
 for j,k in enumerate([9,18,32,20,48,33,13,24,8]):
  d.rounded_rectangle((x+j*7,y-k//2,x+j*7+4,y+k//2),radius=2,fill=co)
@cache(None)
def background(ch):
 p,d=plate(1920,1080,'#0d151d')
 co=pal[ch]
 wave(d,47,61,co)
 text(d,131,58,'微表情观察',47,white,800,'b')
 d.line((406,40,406,83),line,2)
 text(d,435,61,'黄婷婷',34,white,640)
 text(d,562,62,'/  访谈细读',27,subtle,450)
 for k,t in enumerate(chapters):
  x=843+k*264
  c=co if k==ch else '#93a5af'
  if k==ch:rounded(d,(x-17,31,x+220,91),13,'#20323a')
  text(d,x,62,f'0{k+1}',27,c,500,'m')
  text(d,x+51,60,t,29,c,650 if k==ch else 440)
 d.line((48,112,1872,112),line,2)
 rounded(d,(1213,140,1871,778),24,panel,line)
 text(d,1250,186,'情绪解读',33,white,730)
 text(d,1420,188,'观众视角',24,subtle)
 d.line((1250,228,1834,228),line,2)
 # tracked details
 rounded(d,(48,807,772,1021),18,'#14212a',line)
 rounded(d,(794,807,1871,1021),18,'#14212a',line)
 for x,t in [(68,'眼部'),(424,'嘴部')]:
  text(d,x,837,t,26,white,650)
 d.line((407,827,407,1000),line,2)
 text(d,822,839,'面部动作曲线',26,white,650)
 text(d,1847,838,'系数 0–1     /     空白为无测量值',22,subtle,460,'s','rm')
 for j,(k,col,nm) in enumerate(series):
  y=884+j*52
  d.ellipse((828,y-5,838,y+5),fill=col)
  text(d,853,y-2,nm,25,col,570)
  d.line((1058,y+16,1840,y+16),'#34434b',1)
 text(d,48,1048,'《后会友期》访谈片段   ·   原声节选',22,'#8d9fa8',440)
 text(d,1871,1048,'表情系数反映动作幅度，情绪解读仅代表个人观感',22,'#93a5af',430,'s','rm')
 return arr(p)
series=[('browUp',gold,'抬眉'),('blink',mint,'合眼'),('smile',rose,'嘴角上提')]
@cache(None)
def card(j):
 _,ch,title,detail,label,read=notes[j];co=pal[ch]
 p,d=plate(596,519,panel)
 text(d,0,62,title,59,co,780,'b',width=593)
 multiline(d,2,165,detail,39,63,white,560,'s',590)
 d.line((2,294,590,294),line,2)
 d.rounded_rectangle((3,337,9,365),3,fill=co)
 text(d,28,350,label,29,co,650)
 multiline(d,3,420,read,35,53,'#d4dfe2',460,'s',589)
 return arr(p)
def smooth(u):u=min(1,max(0,u));return u*u*(3-2*u)
def panel_at(base,n,j):
 p=card(j)
 u=smooth((n-cues[j]+1)/14) if j else 1
 if u>=1:compose(base,p,1246,240)
 else:
  dst=base[240:759,1246:1842]
  old=card(j-1);dy=max(1,min(518,round(u*519)))
  dst[:519-dy]=cv.addWeighted(old[dy:],1-u,dst[:519-dy],u,0)
  dst[519-dy:]=cv.addWeighted(p[:dy],.42+.58*u,dst[519-dy:],.58*(1-u),0)
 cv.putText(base,f'{j+1:02d} / {len(notes):02d}',(1719,197),cv.FONT_HERSHEY_DUPLEX,.82,bgr(subtle),1,cv.LINE_AA)
 r=(n-cues[j])/((cues[j+1] if j+1<len(cues) else N)-cues[j])
 cv.line(base,(1250,228),(1250+int(r*583),228),bgr(pal[notes[j][1]]),3,cv.LINE_AA)
@cache(160)
def label(s,size=25,color=white,bg='#111a21'):
 f=font(size,600);w=round(f.getlength(s))+36;h=size+24
 p=Image.new('RGBA',(w,h));d=ImageDraw.Draw(p)
 d.rounded_rectangle((0,0,w-1,h-1),radius=10,fill=rgb(bg)+(226,))
 text(d,w//2,h//2-2,s,size,color,600,'s','mm')
 return cv.cvtColor(np.asarray(p),cv.COLOR_RGBA2BGRA)
@cache(150)
def subtitle(who,words,rep):
 p=Image.new('RGBA',(1136,154));d=ImageDraw.Draw(p)
 if words:
  txt=words;size=48
  if who and who!='黄婷婷':txt=who+'  /  '+words;size=43
  text(d,568,94,txt,size,gold if rep else white,720,'s','mm',1060,2)
 return cv.cvtColor(np.asarray(p),cv.COLOR_RGBA2BGRA)
def caption(i,j):
 if j==1:return '','手指靠近镜架   →   闭眼转头'
 if j==2:return '',('“就是这个答案……”' if i<1002 else '“我有了，好像。”')
 if j==3:return '',('双唇收圆' if i<1204 else '双眼接近闭合  ·  9 帧' if i<=1212 else '睁眼，继续说下去')
 if j==4:return '',('视线向上' if i<1831 else '眼睑合拢' if i<1839 else '再睁眼，视线落向下方')
 return subs[bisect.bisect_right(subs_at,i/30)-1][1:]
def grad():
 z=np.arange(639,dtype='float32')[:,None]
 return np.repeat((1-.89*np.clip((z-450)/188,0,1)**1.35-.23*np.clip((90-z)/90,0,1))[:,:,None],1136,axis=1)
shade=grad()
def view(im,i,j):
 # Camera reframing only. Do not mix time from different shots.
 x,y,w=640,348,1126
 if i<72:x,y,w=628,342,997
 elif i<351:x,y,w=603,341,1065
 elif 438<=i<483 or 560<=i<619:x,y,w=584,323,962
 elif 619<=i<730:x,y,w=696,351,1166
 elif 730<=i<793:x,y,w=673,315,933
 elif 829<=i<960:x,y,w=661,364,1105
 elif 960<=i<1056:x,y,w=686,337,1026
 elif 1099<=i<1350:x,y,w=710,337,1074
 elif 1450<=i<1542:x,y,w=664,340,1095
 elif 1663<=i:x,y,w=694,343,1086
 if j:
  x,y,w=[(),(687,246,695),(682,255,704),(715,294,884),(688,275,745)][j]
 h=round(w*9/16)
 a=min(1280-w,max(0,x-w//2));b=min(669-h,max(31,y-h//2))
 c=cv.resize(im[b:b+h,a:a+w],(1136,639),interpolation=cv.INTER_CUBIC)
 c[:90]=(c[:90]*shade[:90]).astype('uint8')
 c[450:]=(c[450:]*shade[450:]).astype('uint8')
 if j and valid[i]:
  # Highlight the observed region with corner ticks, leaving the face unobstructed.
  pts=xyz[i,:,:2]
  p=pts[[33,263,159,386,145,374]]
  xy=(p-[a,b])*[1136/w,639/h]
  x0,y0=np.rint(xy.min(0)-[38,31]).astype(int)
  x1,y1=np.rint(xy.max(0)+[38,30]).astype(int)
  for X,Y,dx,dy in [(x0,y0,1,1),(x1,y0,-1,1),(x0,y1,1,-1),(x1,y1,-1,-1)]:
   mark=np.array([[X+dx*21,Y],[X,Y],[X,Y+dy*17]],dtype='int32')
   cv.polylines(c,[mark],False,(31,34,32),4,cv.LINE_AA)
   cv.polylines(c,[mark],False,bgr(gold),2,cv.LINE_AA)
 tag='原声  /  '+clock(i) if not j else f'局部回放  ×{1/[1,4,2,4,2][j]:g}  /  '+clock(i)
 compose(c,label(tag,23,gold if j else white),23,21)
 who,words=caption(i,j)
 if words:compose(c,subtitle(who,words,j),0,485)
 return c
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
@cache(2000)
def detailtag(s,col):
 im,d=plate(244,40,'#14212a')
 text(d,242,19,s,21,col,470,'s','rm',240)
 return arr(im)
def chart(base,i):
 x=1495;dx=3.7
 for j,(key,col,_) in enumerate(series):
  y=884+j*52;z=A[key]
  cv.putText(base,f'{z[i]:.2f}' if valid[i] else ' -- ',(972,y+8),cv.FONT_HERSHEY_DUPLEX,.82,bgr(col),1,cv.LINE_AA)
  # Do not connect individuals, invalid frames or different shots.
  a=max(0,i-118);b=min(1994,i+94)
  for lo,hi,c in [(a,i+1,col),(i,b,None)]:
   vals=z[lo:hi];idx=np.arange(lo,hi)
   good=np.isfinite(vals)
   if not good.any():continue
   xy=np.column_stack((x+(idx[good]-i)*dx,y+15-38*vals[good])).round().astype('int32')
   splits=np.nonzero((np.diff(idx[good])>1)|(np.diff(A['shot'][lo:hi][good])!=0))[0]+1
   paths=np.split(xy,splits)
   cv.polylines(base,paths,False,bgr(c) if c else tuple(int(k*.46) for k in bgr(col)),2,cv.LINE_AA)
  if valid[i]:cv.circle(base,(x,y+15-round(38*z[i])),5,bgr(col),-1,cv.LINE_AA)
 cv.line(base,(x,859),(x,1007),bgr(white),1,cv.LINE_AA)
 cv.fillConvexPoly(base,np.array([[x-6,858],[x+6,858],[x,865]],np.int32),bgr(white),cv.LINE_AA)
@cache(4)
def normtag(j):return detailtag(['同步追踪','前镜定格','断检前定格','慢放同步'][j],mint if j in [0,3] else gold)
class Movie:
 def __init__(self):self.last=-1;self.detail=None
 def make(self,n):
  i,j,rep,q=frames[n]
  if i!=self.last:
   if i!=self.last+1:V.set(1,i)
   ok,self.im=V.read();assert ok
   self.last=i
   self.main=view(self.im,i,j)
   if valid[i]:
    self.detail=faceparts(self.im,i);self.f=i
   elif self.detail is None or self.f>i or self.f<np.where(valid[:i])[0][-1]:
    self.f=np.where(valid[:i])[0][-1];V.set(1,self.f);self.detail=faceparts(V.read()[1],self.f);V.set(1,i+1)
  t=bisect.bisect_right(cues,n)-1
  ch=notes[t][1];base=background(ch).copy()
  compose(base,self.main,48,140)
  panel_at(base,n,t)
  for idx,x in enumerate([68,424]):
   compose(base,self.detail[idx],x,868)
   if idx==0:badge=normtag((3 if j else 0) if valid[i] else 1 if A['shot'][i]<0 else 2)
   else:badge=detailtag('F '+str(self.f).zfill(4)+'   ·   '+clock(self.f),subtle)
   compose(base,badge,x+86,819)
  chart(base,i)
  cv.line(base,(48,778),(1183,778),bgr(line),4)
  cv.line(base,(48,778),(48+int(1134*n/N),778),bgr(pal[ch]),4)
  if n>N-18:base=cv.convertScaleAbs(base,alpha=(N-1-n)/17)
  return base
if __name__=='__main__':
 mv=Movie()
 print('frames',N,'duration',N/30, 'cues',cues,flush=True)
 if len(sys.argv)>1:
  for t in sys.argv[1:]:
   n=round(float(t)*30)
   cv.imwrite('tmp/bili'+t+'.jpg',mv.make(n),[1,95])
 else:
  p=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-framerate','30','-i','-','-an','-vf','scale=out_color_matrix=bt709,format=yuv420p','-color_primaries','bt709','-colorspace','bt709','-color_trc','bt709','-c:v','libx264','-crf','16','-preset','veryfast','-threads','6','tmp/visual.mp4'],stdin=subprocess.PIPE)
  for n in range(N):
   if n%300==0:print(n,flush=True)
   p.stdin.write(mv.make(n).tobytes())
  p.stdin.close();assert p.wait()==0

