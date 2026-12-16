"""Re-cut from source; read the original per-frame data without reinterpreting coefficients as feelings."""
from edit import *
import bili as src
from bili import (A,xyz,valid,cv,np,Image,ImageDraw,cache,pal,white,mint,gold,rose,
                  font,clock,bgr,subtle,compose,arr,plate,rounded,text,multiline,series,
                  smooth,faceparts,detailtag,V,view,label)
import subprocess,bisect
src.subs=subs
src.subs_at=[t for t,_,_ in subs]
oldcaption=src.caption
def caption(i,j):
 if j==4:return '',('视线向上' if i<1831 else '眼睑合拢' if i<1839 else '视线落向下方')
 if j==2:return '',('“就是这个答案……”' if i<1002 else '“我有了”' if i<1019 else '“我有了，好像。”')
 return oldcaption(i,j)
src.caption=caption
bg='#0b121a';cardbg='#14212a';rule='#32414d';ca='#d3dee6'
@cache(None)
def template():
 p,d=plate(1920,1080,bg)
 rounded(d,(1240,32,1887,697),20,cardbg,rule)
 rounded(d,(32,724,795,1017),18,cardbg,rule)
 rounded(d,(819,724,1887,1017),18,cardbg,rule)
 for x,lab in [(53,'眼部'),(437,'嘴部')]:text(d,x,761,lab,31,white,650)
 text(d,850,761,'面部动作',31,white,640)
 text(d,1855,762,'系数 0–1    ·    空白处无测量',23,subtle,430,'s','rm')
 for j,(k,col,nm) in enumerate(series):
  y=823+j*74
  d.rounded_rectangle((850,y-9,857,y+10),radius=3,fill=col)
  text(d,877,y-2,nm,28,col,640)
  d.line((1098,y+20,1855,y+20),rule,1)
 text(d,34,1045,'黄婷婷    /    《后会友期》访谈节选',24,subtle,460)
 text(d,1884,1045,'情绪为个人解读，曲线只表示面部动作幅度',23,subtle,430,'s','rm')
 return arr(p)
def lines(d,ss,y,dy,size,c,wt=530):
 a=ss.split('\n')
 while max(font(size,wt).getlength(x) for x in a)>570:size-=1
 for n,line in enumerate(a):text(d,4,y+n*dy,line,size,c,wt)
@cache(None)
def panel(idx,phase=0):
 key,m,feeling,extra,observed,thinking,why=notes[idx];col=pal[m]
 if key=='r5' and phase==1:feeling,extra='意外','低头笑了'
 if key=='r5b' and phase==2:feeling,extra='平静','笑意收住'
 p,d=plate(584,626,cardbg)
 d.ellipse((6,30,22,46),fill=col)
 text(d,38,36,'当前情绪观感' if key!=11.7 else '现场气氛',28,ca,520)
 text(d,0,124,feeling,88,col,795,'b')
 text(d,216,135,extra,36,white,560,width=356)
 d.line((6,208,575,208),rule,2)
 obs=observed.split('\n')
 size=39
 while font(size,580).getlength(observed)>566:size-=1
 if size<34:
  parts=[(abs(2*i-len(observed)),i) for i,c in enumerate(observed) if c in '，。？、' and i<len(observed)-1]
  if parts:
   a=min(parts)[1]+1;obs=[observed[:a],observed[a:]]
 if len(obs)==2:lines(d,'\n'.join(obs),257,55,39,white,590)
 else:text(d,4,282,observed,39,white,590,width=572)
 d.line((6,354,575,354),rule,2)
 text(d,4,410,thinking,36,col,670,width=574)
 lines(d,why,485 if why.count('\n')>1 else 501,55,36,ca,470)
 return arr(p)
def draw_reading(base,n,t):
 f,j,_,_=frames[n]
 phase=1 if j==5 and 917<=f<925 else 2 if j==5 and f>=956 else 0
 v=panel(t,phase)
 u=smooth((n-cues[t]+1)/10) if t else 1
 if u>=1:compose(base,v,1272,50)
 else:
  dest=base[50:676,1272:1856]
  old=panel(t-1,1 if notes[t-1][0]=='r5' else 2 if notes[t-1][0]=='r5b' else 0);dy=max(1,min(625,round(u*626)))
  dest[:626-dy]=cv.addWeighted(old[dy:],1-u,dest[:626-dy],u,0)
  dest[626-dy:]=cv.addWeighted(v[:dy],.5+.5*u,dest[626-dy:],.5*(1-u),0)
def draw_chart(base,i):
 cursor=1517;dx=4.0
 for j,(name,col,_) in enumerate(series):
  y=823+j*74;signal=A[name]
  val=f'{signal[i]:.2f}' if valid[i] else ' -- '
  cv.putText(base,val,(1006,y+9),cv.FONT_HERSHEY_DUPLEX,.89,bgr(white),1,cv.LINE_AA)
  for lo,hi,isPast in [(max(0,i-104),i+1,True),(i,min(1993,i+85),False)]:
   ids=np.arange(lo,hi);ids=ids[valid[ids]]
   if not len(ids):continue
   xy=np.column_stack((cursor+(ids-i)*dx,y+20-52*signal[ids])).round().astype('int32')
   splits=np.nonzero((np.diff(ids)>1)|(np.diff(A['shot'][ids])!=0))[0]+1
   paths=np.split(xy,splits)
   color=bgr(col) if isPast else tuple(int(k*.44) for k in bgr(col))
   cv.polylines(base,paths,False,color,3 if isPast else 2,cv.LINE_AA)
  if valid[i]:cv.circle(base,(cursor,y+20-round(52*signal[i])),6,bgr(col),-1,cv.LINE_AA)
 cv.line(base,(cursor,795),(cursor,999),bgr(white),1,cv.LINE_AA)
 cv.fillConvexPoly(base,np.array([[cursor-6,791],[cursor+6,791],[cursor,800]],np.int32),bgr(white),cv.LINE_AA)
@cache(4)
def still(i):
 v=cv.VideoCapture(str(src.D/'source.mp4'));v.set(1,i);ok,im=v.read();assert ok;v.release();return im
def smile_view(im,i):
 if i<925:
  # Zoom to the right panel of the studio split screen.
  x=round((i-888)*.5)
  tile=cv.resize(im[109+x:427+x,704:1269],(1184,666),interpolation=cv.INTER_CUBIC)
  tag='第二季？' if i<912 else '先垂眼' if i<918 else '笑着接了一声“对”'
  shade=np.clip((np.arange(666)-495)/168,0,1)
  tile[495:]=(tile[495:]*(1-shade[495:,None,None]*.93)).astype('uint8')
  compose(tile,src.subtitle('',tag,True),24,501)
  compose(tile,label('局部回放  ×0.25    '+clock(i),24,gold),22,22)
  return tile
 tile=np.full((666,1184,3),bgr(cardbg),np.uint8)
 # Hold first peak on the left and replay the reversal at natural aspect on the right.
 for k,(pic,mid,fr) in enumerate([(still(923),1060,923),(im,1030,i)]):
  x=k*597
  tile[:580,x:x+587]=cv.resize(pic[118:422,mid-154:mid+154],(587,580),interpolation=cv.INTER_CUBIC)
  compose(tile,label(('定格   ' if not k else '¼ 速   ')+clock(fr),23,gold if not k else mint),x+15,15)
  t='“对”' if not k else ('笑意回落' if i<935 else '短暂收口' if i<942 else '“也不是”' if i<955 else '笑意收住')
  p,d=plate(587,86,cardbg)
  text(d,14,40,t,42,gold if not k else mint,720)
  text(d,563,42,'嘴角上提  '+format(A['smile'][fr],'.2f'),26,white,490,'s','rm')
  compose(tile,arr(p),x,580)
 return tile
class Screen:
 def __init__(self):self.last=-1;self.detail=None;self.f=-1
 def make(self,n):
  i,j,reps,q=frames[n]
  if self.last!=(i,j):
   if self.last==-1 or i!=self.last[0]+1:V.set(1,i)
   ok,im=V.read();assert ok
   self.last=(i,j)
   self.main=smile_view(im,i) if j==5 else cv.resize(view(im,i,j),(1184,666),interpolation=cv.INTER_CUBIC)
   if valid[i]:
    self.detail=faceparts(im,i);self.f=i
   else:
    prev=np.where(valid[:i])[0][-1]
    if self.f!=prev:self.detail=faceparts(still(int(prev)),int(prev));self.f=int(prev)
  t=bisect.bisect_right(cues,n)-1
  base=template().copy()
  compose(base,self.main,32,32)
  draw_reading(base,n,t)
  for idx,x in enumerate([53,437]):
   detail=self.detail[idx]
   z=cv.resize(detail[:,48:282],(340,198),interpolation=cv.INTER_CUBIC)
   compose(base,z,x,798)
   if idx==0:
    tag='前镜定格' if A['shot'][i]<0 else '断检前定格' if not valid[i] else '慢放同步' if j else '同步追踪'
    badge=detailtag(tag,mint if valid[i] else gold)
   else:badge=detailtag('F '+str(self.f).zfill(4)+'    '+clock(self.f),subtle)
   compose(base,badge,x+96,742)
  draw_chart(base,i)
  if n>=N-13:base=cv.convertScaleAbs(base,alpha=(N-1-n)/12)
  return base
if __name__=='__main__':
 print(N,N/30,flush=True)
 mv=Screen()
 if len(sys.argv)>1:
  for t in sys.argv[1:]:
   n=round(float(t)*30)
   cv.imwrite('tmp/cut'+t+'.jpg',mv.make(n),[1,95])
 else:
  p=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-framerate','30','-i','-','-an','-vf','scale=out_color_matrix=bt709,format=yuv420p','-color_primaries','bt709','-colorspace','bt709','-color_trc','bt709','-c:v','libx264','-crf','15','-preset','veryfast','-threads','6','tmp/v2visual.mp4'],stdin=subprocess.PIPE)
  for n in range(N):
   if n%300==0:print(n,flush=True)
   p.stdin.write(mv.make(n).tobytes())
  p.stdin.close();assert p.wait()==0

