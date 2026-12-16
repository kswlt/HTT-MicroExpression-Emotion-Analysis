"""Li only. Each block refers to source frames [a,b), no footage or audio from any other program."""
import plus as m
from plus import cv,np,arr,text,plate,bgr,compose,white,paper,ink,wine,cache,Path,subprocess,sys,A,xyz,valid,clock,label
import check_local as test
from scipy.io import wavfile
import json,bisect
P=Path('publish/LiAsk');P.mkdir(exist_ok=True)
# mode / start / end / hold / headline / evidence / interpretation
blocks=[
('live',1253,1365,1,'“你谈过恋爱吗？”','她合上眼时，模型给出了 99.1% 的“喜悦”。','这个数，到底读到了什么？'),
('still',1309,1310,132,'先停在 43.633 秒，看看她的嘴角','双唇几乎合拢，嘴角刚开始往上走。','“局促”是看完的感受。“喜悦”是模型选的类别。'),
('live',1028,1140,1,'把原声往前倒，听清第一问','靳梦佳先问“小白到底有多么小白”。','这时她看向一侧，还没开始那次长闭眼。'),
('live',1140,1253,1,'第一次歪头，发生在追问之前','她拖长一声“嗯”，歪头、合眼，很快又睁开。','只看这个动作，读不出她会怎么回答。'),
('pair',1253,1316,3,'追问时，眼睛还睁着，喜悦分已很高','右边 42.33 秒，她仍看着提问者，喜悦分约 99.9%。','所以，闭眼之前模型就已经选了“喜悦”。'),
('lift',1285,1316,5,'先闭眼，约 0.7 秒后嘴角才明显上扬','从 42.83 秒开始，眼睛接近闭合。看右边的嘴角，','到 43.50 秒还很平，切镜前才有明显的上扬。'),
('still',1309,1310,141,'同一张脸，两个数字各自在说什么？','嘴角上提 0.20，是这个局部动作的系数。','喜悦 99.1%，是整张脸在七类表情里的分类得分。'),
('test',1309,1310,163,'这 99.1%，模型更看重眼睛还是嘴？','同一帧单独算是 99.42%。模糊眼周，仍有 98.17%。','只模糊嘴部，喜悦分降到了 0.24%。'),
('test2',1309,1310,148,'这张脸上，模型对嘴部细节更敏感','模糊会改变图像，这个测试只能看分数受哪里影响。','左侧用相邻九帧做平滑，所以显示 99.1%。'),
('compare',2352,2399,3,'同一个人，两种几乎满分的“喜悦”','右边是她稍后俯身笑的画面。留意嘴唇张开的幅度，','右图笑开时，嘴角上提峰值约 0.85。左图为 0.20。'),
('live',1316,1439,1,'再听现场，为什么会觉得她有些为难？','闭眼后切到近景，音效和笑声把停顿放大。','“这个能问吗”这句，原字幕标给了常雷。'),
('live',1439,1548,1,'“面露难色”，她自己也这么说','她托了一下下巴，又在说“不想总是提”时摆手。','听她把话说完，才能知道她想解释什么。'),
('live',1548,1720,1,'问的是过去，她讲的却是以后','她担心以后真想谈恋爱时，别人会觉得奇怪。','她没有在这段回答中明确说谈过或没谈过。'),
('last',1303,1316,11,'嘴角确实抬了。她当时开心吗？','画面能让我们看清，眼睛闭上之后，嘴角才慢慢抬起。','至于她当时的感受，99.1% 替她回答不了。')]
# Preserve layout but label editorial observations separately from model outputs.
m.heading='画面观察';m.names[3]='喜悦'
def cue(i,kind):
 if kind.startswith('test'):return (0,'复测','同一帧，只改一处')
 if kind in ('last','still'):return (2,'闭眼','嘴角开始上扬' if i>=1307 else '嘴唇仍然合拢')
 if kind=='compare':return (1,'笑开','看右图，嘴唇分开' if i>=2360 else '留意右图嘴角')
 return next(t[1:] for t in reversed(notes) if i>=t[0])
notes=[(1028,0,'提问','听第一问的措辞'),(1108,0,'侧看','看向说话的人'),(1199,0,'停顿','拖长一声“嗯”'),(1223,2,'歪头','合眼约 0.20 秒'),(1232,0,'睁眼','头仍歪向一侧'),(1253,0,'追问','眼神转向提问者'),(1270,0,'侧看','嘴角还没有明显抬起'),(1285,2,'合眼','嘴唇逐渐靠近'),(1306,1,'微扬','嘴角向上，眼睛仍闭着'),(1316,2,'偏头','切到近景，低下头'),(1365,1,'笑声','切回现场全景'),(1439,1,'托腮','她说“面露难色”'),(1494,0,'摆手','“不想总是提”'),(1540,0,'解释','她接着说原因'),(1610,0,'比画','说起将来的事'),(1682,0,'收手','“别人觉得我很奇怪”')]
def source(i):
 v=m.still(i);return v
def tile(im,i,kind):
 x,y,h=(528,379,556) if kind not in ('compare','pairL') else (789,377,558)
 if kind=='compare':x,y=xyz[i,1,:2].round().astype(int);y-=23;h=370
 w=round(h*686/650);a=max(0,x-w//2);b=max(0,y-h//2)
 return cv.resize(im[b:b+h,a:a+w],(687,650),interpolation=cv.INTER_CUBIC)
def split(im,i,kind,r):
 ref=1226 if kind=='pair' else 1295 if kind=='lift' else 1309
 canvas=np.full((783,1392,3),bgr('#321f39'),np.uint8)
 for k,f in enumerate([ref,i]):
  x=705*k;col=['#ffc0d8','#dacfff'][k]
  z=tile(im if k else source(f),f,kind if k else 'pairL' if ref==1226 else 'ref')
  compose(z,label(('定格   ' if not k else f'1/{r} 速   ')+clock(f),27,col),18,18)
  compose(canvas,z,x,0)
  p,d=plate(687,133,'#321f39')
  txt={'pair':['歪头时 · 6 帧','追问后 · 31 帧'],'compare':['被问到恋爱经历','稍后 · 听见“沉默”'],'lift':['刚闭眼，嘴角放平','仍闭眼，嘴角微扬' if f>=1307 else '注意右侧嘴角']}[kind][k]
  text(d,25,36,txt,40,col,740)
  text(d,27,96,'闭眼  %.2f       嘴角上提  %.2f'%(A['blink'][f],A['smile'][f]),34,white,590)
  compose(canvas,arr(p),x,650)
 return canvas
@cache(None)
def experiment(highlight):
 img=test.align(source(1309),xyz[1309]);images=[img,test.blur_region(img,52),test.blur_region(img,92)]
 p,d=plate(1392,783,'#302039')
 text(d,44,68,'同一帧复测   /   喜悦分类得分',48,white,735)
 text(d,1342,69,'原片  00:43.633',32,'#eadbf7',530,'s','rm')
 for k,im in enumerate(images):
  x=45+k*441;color='#ffc4da' if k==highlight else white
  text(d,x+210,181,['原始输入','仅模糊眼周','仅模糊嘴部'][k],41,color,630,'s','mm')
  text(d,x+210,681,f'{test.score(im):.2f}%',71,color,760,'s','mm')
  if k==highlight:d.rounded_rectangle((x+2,216,x+418,632),radius=6,outline=color,width=5)
 text(d,694,749,'模型输入示意   ·   单帧未平滑   ·   左栏保留原片分数',26,'#d6c9db',460,'s','mm')
 v=arr(p)
 for k,im in enumerate(images):compose(v,cv.resize(im,(400,400),interpolation=cv.INTER_CUBIC),55+k*441,224)
 return v
@cache(None)
def viewcard(k):
 h,s,t=blocks[k][4:]
 p,d=plate(888,243,paper);d.rounded_rectangle((0,22,10,74),radius=5,fill=m.pink)
 text(d,29,45,h,49,wine,800,width=850)
 for n,line in enumerate([s,t]):text(d,2,125+59*n,line,37,ink,560,width=876)
 return arr(p)
@cache(None)
def change(lab):
 p,d=plate(176,47,white);text(d,0,21,lab,35,ink,765);return arr(p)
def make(k,i,q):
 kind,a,e,r=blocks[k][:4]
 if make.last!=i:
  if make.last+1!=i:m.V.set(1,i)
  ok,im=m.V.read();assert ok;make.im=im;make.last=i
 im=make.im
 if kind.startswith('test'):v=experiment(1 if kind=='test' and q<96 else 2)
 elif kind in ('pair','lift','compare'):v=split(im,i,kind,r)
 elif kind=='live':v=m.view(im,i,1)
 else:
  v=cv.resize(im[120:633,20:932],(1392,783),interpolation=cv.INTER_CUBIC)
  compose(v,label(('定格   ' if kind=='still' else '慢放   ')+clock(i),27,white),18,18)
 canvas=m.template().copy();compose(canvas,v,504,24);canvas[24:807,504:1896][m.mask()]=bgr(paper)
 if not hasattr(make,'lookup'):make.lookup={};m.B=[]
 item=cue(i,kind)
 if item not in make.lookup:make.lookup[item]=len(m.B);m.B.append((0,*item))
 m.bk=[0]*(1+make.lookup[item])
 m.left(canvas,i,1,1)
 compose(canvas,change('模型评分'),54,354)
 note='原片定格' if kind in ('still','test','test2') else '右图逐帧' if kind in ('pair','lift','compare') else '慢放逐帧' if kind=='last' else '逐帧更新'
 if valid[i] and not m.lowq[i]:compose(canvas,m.badge(note),250,355)
 compose(canvas,viewcard(k),505,819)
 imgs=[cv.resize(z[:,17:313],(232,107),interpolation=cv.INTER_AREA) for z in m.faceparts(im,i)]
 m.details(canvas,i,imgs)
 return canvas
make.last=-1
def sound():
 raw=np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-i',str(m.D/'source.mp4'),'-ac','2','-ar','48000','-f','f32le','-']),'<f4').reshape(-1,2)
 buf=[];log=[];n=0
 for k,(mode,a,e,r,*words) in enumerate(blocks):
  size=(e-a)*r;log.append([round(n/30,3),mode,a,e,r,words]);n+=size
  if mode=='live':x=raw[a*1600:e*1600].copy()
  else:
   t=np.arange(size*1600)/48000;v=t*0
   for h,note in enumerate([[59,66,71,74],[55,62,69,71],[57,64,69,72],[55,62,66,71]][k%4]):
    u=np.maximum(t-.56*h,0);w=u*2*np.pi*440*2**((note-69)/12);v+=.038*(np.sin(w)+.24*np.sin(2*w))*np.exp(-1.55*u)*(1-np.exp(-30*u))
   x=np.stack([v,v],axis=1)
  fade=280 if mode=='live' else 9500
  if not(k and mode=='live' and blocks[k-1][2]==a):x[:fade]*=np.linspace(0,1,fade)[:,None]
  if not(k+1<len(blocks) and mode=='live' and blocks[k+1][1]==e):x[-fade:]*=np.linspace(1,0,fade)[:,None]
  buf.append(x)
 wavfile.write('tmp/ask.wav',48000,np.int16(np.clip(np.vstack(buf),-1,1)*32767))
 (P/'片段与原帧.json').write_text(json.dumps(log,ensure_ascii=False,indent=1),encoding='utf8');print(n,n/30,flush=True)
if __name__=='__main__':
 sound()
 if len(sys.argv)>1:
  for k in [0,1,4,5,6,7,8,9,11]:
   mode,a,e,r=blocks[k][:4];im=make(k,(a+e)//2,52)
   cv.imwrite(f'tmp/ask{k}.jpg',cv.resize(im,(960,540)))
 else:
  proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-framerate','30','-i','-','-i','tmp/ask.wav','-vf','scale=out_color_matrix=bt709,format=yuv420p','-color_primaries','bt709','-colorspace','bt709','-color_trc','bt709','-c:v','libx264','-crf','15','-preset','veryfast','-threads','7','-c:a','aac','-b:a','192k','-movflags','+faststart',str(P/'李艺彤_为什么是喜悦99.1.mp4')],stdin=subprocess.PIPE)
  for k,(mode,a,e,r,*_) in enumerate(blocks):
   print(k,flush=True)
   for i in range(a,e):
    z=make(k,i,0);raw=z.tobytes()
    for q in range(r):
     if mode=='test' and q==96:raw=make(k,i,q).tobytes()
     if k==len(blocks)-1 and i==e-1:raw=cv.convertScaleAbs(z,alpha=(r-1-q)/(r-1)).tobytes()
     proc.stdin.write(raw)
  proc.stdin.close();assert proc.wait()==0




