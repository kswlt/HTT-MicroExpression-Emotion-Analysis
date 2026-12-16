"""Continue the selected Li90Plus edit. Original source window starts at 90 seconds."""
import plus as m
from plus import np,cv,Path,sys,subprocess,arr,plate,compose,bgr,white,ink,wine,paper,label,text,cache
from next_story import beats,readings
from scipy.io import wavfile
import csv,json
P=Path('publish/Li4')
first=Path('publish/Li90Plus/李艺彤_心动的一周_逐帧分析.mp4')
m.D=Path('output/20261216_150156_liNext')
m.V.release();m.V=cv.VideoCapture(str(m.D/'source.mp4'))
m.xyz=np.fromfile(m.D/'xyz.bin','<f4').reshape(-1,478,3)
m.A=A=np.genfromtxt(m.D/'metrics.csv',delimiter=',',names=True)
m.scores=np.load(P/'scores.npy')
ids=np.arange(4500)
m.valid=ok=np.isfinite(m.scores).all(1)&(A['facePx']>=32)&~((ids>=4294)&(ids<4348))
m.lowq=ok&((A['facePx']<60)|(np.abs(A['yaw'])>40))
m.B=beats;m.C=readings;m.bk=[b[0] for b in beats];m.ck=[c[0] for c in readings]
assert m.bk==sorted(m.bk) and m.ck==sorted(m.ck)
sr,s=wavfile.read('tmp/nextvoice.wav')
assert sr==48000
m.amp=np.minimum(1,np.sqrt(np.mean((np.pad(s,(0,1600))[:7200000].reshape(-1,800).astype(float)/32768)**2,axis=1))/.35)**.77
start,stop=10,4482
assert 2728+stop-start==7200
@cache(8)
def frame(i):
 v=cv.VideoCapture(str(m.D/'source.mp4'));v.set(1,i);yes,pic=v.read();v.release();assert yes;return pic
def parts(im,i):
 pts=m.xyz[i,:,:2];l,r=pts[33],pts[263];dist=np.linalg.norm(l-r)
 result=[]
 for ctr,width in [((l+r)/2,dist*1.52),((pts[61]+pts[291])/2,dist*1.28)]:
  mat=cv.getRotationMatrix2D(tuple(ctr),np.degrees(np.arctan2(*(r-l)[::-1])).item(),232/max(width,34))
  mat[:,2]+=np.array([116,54])-ctr
  result.append(cv.warpAffine(im,mat,(232,107),flags=cv.INTER_CUBIC,borderMode=cv.BORDER_REPLICATE))
 return result
def clock(i):return m.clock(i+2700)
@cache(12)
def clocktag(i):return label('原声   '+clock(i),25,white)
@cache(4)
def before(f,word):
 pic=frame(f);x,y=m.xyz[f,1,:2].round().astype(int)
 d=int(A['facePx'][f]*1.85);y-=int(.18*d)
 z=cv.resize(pic[max(0,y-d):y+d,x-d:x+d],(332,332),interpolation=cv.INTER_CUBIC)
 p,t=plate(344,444,'#331f3b')
 text(t,172,365,word,29,'#ffd0df',660,'s','mm')
 text(t,172,410,'定格   '+clock(f),23,white,510,'s','mm')
 o=arr(p);compose(o,z,6,6);return o
@cache(8)
def pause_tag(f):return label('局部定格   '+clock(f),21,'#ffe3ee')
class Render:
 def __init__(self):self.last=-1;self.f=-1
 def make(self,i):
  if self.last+1!=i:m.V.set(1,i)
  yes,im=m.V.read();assert yes;self.last=i
  z=cv.resize(im,(1392,783),interpolation=cv.INTER_AREA)
  compose(z,clocktag(i),24,22)
  if 3190<=i<3380:
   compose(z,before(3074,'玩笑刚说完'),1017,100)
  if 3585<=i<3740:
   compose(z,before(3540,'切镜前的托腮'),1017,100)
  if ok[i]:
   self.detail=parts(im,i);self.f=i
  else:
   f=int(np.flatnonzero(ok[:i])[-1])
   if self.f!=f:self.f=f;self.detail=parts(frame(f),f)
  base=m.template().copy()
  z[m.mask()]=bgr(paper);compose(base,z,504,24)
  m.left(base,i,i,1)
  if not ok[i]:
   status='分组画面' if 4285<=i<4348 else '画面过小' if A['shot'][i]>=0 else '未入镜'
   compose(base,m.badge(status),250,355)
  m.motion(base,505,819,m.copycard,m.ck,m.bisect.bisect_right(m.ck,i)-1,i,9,29)
  m.details(base,i,self.detail)
  if not ok[i]:compose(base,pause_tag(self.f),1426,899)
  if i<start+7:base=cv.convertScaleAbs(base,alpha=(i-start+1)/7)
  if i>=stop-13:base=cv.convertScaleAbs(base,alpha=(stop-1-i)/12)
  return base
def run(*args):subprocess.run(['ffmpeg','-loglevel','error','-y',*map(str,args)],check=True)
def join():
 run('-i',first,'-map','0:v:0','-an','-c:v','copy','tmp/base_li4.mp4')
 Path('tmp/join_li4.txt').write_text("file 'base_li4.mp4'\nduration 90.933333333\nfile 'more_li4.mp4'\n")
 run('-f','concat','-safe',0,'-i','tmp/join_li4.txt','-i',first,'-i',m.D/'source.mp4','-filter_complex','[1:a]aresample=48000,atrim=end_sample=4364800,asetpts=PTS-STARTPTS[a];[2:a]aresample=48000,atrim=start_sample=16000:end_sample=7171200,asetpts=PTS-STARTPTS,afade=t=in:d=0.05,afade=t=out:st=148.95:d=0.11666[b];[a][b]concat=n=2:v=0:a=1[s]','-map','0:v','-map','[s]','-c:v','copy','-c:a','aac','-b:a','192k','-movflags','+faststart',P/'李艺彤_心动的一周_4分钟逐帧分析.mp4')
 with (P/'续段帧表.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['成片帧','成片秒','原片帧','原片秒','续段测量帧','有效','观感','短句','标题','解读1','解读2',*m.names,'抬眉','闭眼','嘴角上提'])
  for i in range(start,stop):
   n=2728+i-start
   w.writerow([n,round(n/30,4),i+2700,round(i/30+90,4),i,int(ok[i]),*beats[m.bisect.bisect_right(m.bk,i)-1][2:],*readings[m.bisect.bisect_right(m.ck,i)-1][1:],*([*(m.val(i)/10),A['browUp'][i],A['blink'][i],A['smile'][i]] if ok[i] else ['']*10)])
if __name__=='__main__':
 mv=Render()
 if sys.argv[1:]==['join']:join()
 elif len(sys.argv)>1:
  for a in sys.argv[1:]:cv.imwrite('tmp/more'+a+'.jpg',cv.resize(mv.make(int(a)),(864,486)))
 else:
  p=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-framerate','30','-i','-','-vf','scale=out_color_matrix=bt709,format=yuv420p','-color_primaries','bt709','-colorspace','bt709','-color_trc','bt709','-c:v','libx264','-crf','15','-preset','veryfast','-threads','7','tmp/more_li4.mp4'],stdin=subprocess.PIPE)
  for i in range(start,stop):
   if i%500==0:print(i,flush=True)
   p.stdin.write(mv.make(i).tobytes())
  p.stdin.close();assert p.wait()==0
  join()

