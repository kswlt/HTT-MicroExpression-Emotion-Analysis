"""A separate cross-program editorial cut. All timeline ranges below use 30 fps, exclusive end."""
import plus as m
from plus import cv,np,Path,subprocess,plate,text,arr,compose,label,cache,paper,ink,wine,pink,white
import sys,json
from scipy.io import wavfile
out=Path('publish/卡黄问答');out.mkdir(parents=True,exist_ok=True)
yellow=Path('publish/V3/黄婷婷_表情细读_V3.mp4')
li=Path('publish/Li90/李艺彤_心动的一周.mp4')
rawH=Path('output/20261216_094929_42985851554-1-192/source.mp4')
# L and H refer to the respective verified edits. S uses a pair of explicitly labelled stills.
edl=[
('L',715,827,[(0,'“你谈过恋爱吗？”她先闭上了眼','想起卡黄的那封信，你会怎么读这次闭眼？','先看她在听到问题之前，已经做了什么。')]),
('S',0,159,[]),('S',1,154,[]),
('L',112,247,[(0,'回到这次访谈，谁先说了“小白”？','李艺彤自己说的是“在恋爱方面还比较小白”。','“比较”说的是程度，她没在这里说“从没谈过”。')]),
('L',490,1522,[
(0,'“比较小白”，到了对方嘴里变成了追问','靳梦佳先问“到底有多么小白”。','这时候，她还没问“你谈过恋爱吗”。'),
(113,'第一次歪头，发生在直接追问之前','李艺彤拖长一声“嗯”，接着歪头、合眼。','把歪头全算成听到“谈过吗”的反应，时间对不上。'),
(226,'追问来了，留意她的头往哪边动','她先转眼，头从歪着慢慢回正，随后又闭上眼。','换到近景，她才明显地偏向另一边。'),
(337,'看起来像摇头，能当作回答“没有”吗？','第一次合眼只有 6 帧。再睁眼时头还歪着。','这一段发生在问句之前，不能算作对它的回答。'),
(433,'这次合眼更久，镜头却在中间切了','右边闭眼约 1.03 秒后切近景。头朝一侧偏去，','看不到完整的来回摇头，也没听到她说“没有”。'),
(557,'“这个能问吗？”是谁说的？','原片字幕把这句话标给了常雷。','别把旁边人的打趣，听成李艺彤在拒绝回答。'),
(636,'她自己说的是“面露难色”','她用手托住下巴，给自己的表情配了句话。','这能解释为什么看着为难，没交代为难的原因。'),
(739,'“我不想”后面，她接了什么？','“总是提这个事情。”她摆了摆手，又收回来。','听她把后半句说完，顾虑落在了以后。'),
(834,'问的是过去，她讲的却是以后','她担心以后真想谈恋爱，别人反而会觉得奇怪。','“以后想谈”这几个字，谈过和没谈过的人都能说。'),
(912,'把“小白”说久了，别人会怎么听？','再看这次摆手，更像是在强调不想被反复定义。','看《夜蝶》时，我们也会替两个人定义关系吗？')]),
('H',0,350,[
(0,'换一段原声，黄婷婷在《后会友期》举过例子','她谈到工作和生活能否分开。','这是另一档节目，并没有在回答李艺彤的问题。'),
(114,'说到台前，她用的是“可能”','她举例说，团队可能会限制公开互动。','这段话里，她没有点名李艺彤。'),
(214,'说到私下，她用的是“朋友”','她抬眉说“还是可以继续做朋友的”。','最后补上“我是这样想的”，只说了自己的看法。')]),
('S',2,160,[]),
('L',2395,2728,[
(0,'再回到李艺彤，她明确说过什么？','她把手放在胸前，开口说“有对人动过心”。','留意后面的“一周”，说的是哪件事。'),
(110,'“一周”说的是心动持续了多久','她说“仅仅”，节目写“长达”。这里说的是感受。','她没说双方确认过关系，也没提到黄婷婷。'),
(210,'到底谈没谈过？这段里没有明确答案','她承认动过心，也解释了为什么不想总被问。','至于那个人是谁，这段话没有给出名字。')]),
('S',3,161,[])]
cards=[
('2014   /   生日公演','那封信，有收信人。','资料记载，李艺彤在黄婷婷的生日公演读信。','开头那声“婷婷桑”，让很多人记住了她们。','《卡黄 CP 全纪录》 第 5 页 · 粉丝整理'),
('2015   /   《夜蝶》','那支舞，有搭档。','她们共同演过《夜蝶》。记得这个舞台的人，','听到“恋爱小白”，或许会想起当年的两个人。','《卡黄 CP 全纪录》 第 4 页 · 舞台记录'),
('两档节目   /   两种称呼','一个说“小白”，一个说“朋友”。','李艺彤在说自己，黄婷婷在举例。','把这两句话接在一起，仍然少了双方对关系的确认。','两段独立访谈 · 并非现场对话'),
('卡黄   /   回到问题','那封信有称呼，这次心动没提名字。','那封信是写给黄婷婷的。','这一次，她只说自己动过心。','两段访谈均未指认对方为恋爱对象')]
@cache(None)
def card(k):
 p,d=plate(1920,1080,paper)
 title,head,l1,l2,foot=cards[k]
 text(d,83,62,title,41,wine,720)
 text(d,1840,65,'访谈定格  ·  非当年现场',31,'#786e7b',530,'s','rm')
 text(d,80,757,head,74,ink,810,'b',width=1750)
 text(d,85,871,l1,46,ink,560);text(d,85,942,l2,46,ink,560)
 text(d,85,1030,foot,30,wine,560)
 base=arr(p)
 for side,(path,f,cx,cy,w,nm) in enumerate([(m.D/'source.mp4',[1220,1243,1216,1245][k],793,363,929,'李艺彤'),(rawH,[228,264,263,288][k],586,218,679,'黄婷婷')]):
  v=cv.VideoCapture(str(path));v.set(1,f);ok,im=v.read();assert ok;v.release()
  h=round(w*550/864);x=cx-w//2;y=max(32,cy-h//2)
  crop=cv.resize(im[y:y+h,x:x+w],(864,550),interpolation=cv.INTER_CUBIC)
  compose(crop,label(nm+'   '+m.clock(f),26,white),25,476)
  compose(base,crop,84+side*888,119)
 return base
@cache(None)
def note(h,s,t):
 p,d=plate(891,246,paper)
 d.rounded_rectangle((1,22,11,74),radius=5,fill=pink)
 text(d,31,45,h,48,wine,800,width=844)
 for z,line in enumerate((s,t)):text(d,4,127+z*59,line,37,ink,565,width=875)
 return arr(p)
def track():
 audio={key:np.frombuffer(subprocess.check_output(['ffmpeg','-loglevel','error','-i',str(path),'-vn','-ac','2','-ar','48000','-f','f32le','-']),'<f4').reshape(-1,2) for key,path in [('L',li),('H',yellow)]}
 chunks=[];log=[];n=0
 for key,a,b,notes in edl:
  start=n;size=b if key=='S' else b-a;n+=size
  log.append(dict(at=start/30,source=key,first=a,count=size,commentary=notes))
  if key=='S':
   t=np.arange(1600*b)/48000;z=t*0
   for j,tone in enumerate([[59,66,71,74],[55,62,69,71],[57,64,69,72],[55,62,66,71]][a]):
    u=np.maximum(0,t-.45*j);v=u*440*2*np.pi*2**((tone-69)/12)
    z+=.052*(np.sin(v)+.19*np.sin(2.004*v))*np.exp(-1.25*u)*(1-np.exp(-42*u))
   x=np.stack([z,z],axis=1)
  else:x=audio[key][a*1600:b*1600].copy()
  fade=550 if key!='S' else 9800
  x[:fade]*=np.linspace(0,1,fade)[:,None];x[-fade:]*=np.linspace(1,0,fade)[:,None];chunks.append(x)
 wavfile.write('tmp/kh_mix.wav',48000,np.int16(np.clip(np.concatenate(chunks),-1,1)*32767))
 (out/'剪辑时间表.json').write_text(json.dumps(log,ensure_ascii=False,indent=2),encoding='utf8')
 print(n,n/30,flush=True)
if __name__=='__main__':
 track();m.N+=20;mv=m.Movie();hv=cv.VideoCapture(str(yellow));preview=len(sys.argv)>1
 if not preview:
  proc=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-framerate','30','-i','-','-i','tmp/kh_mix.wav','-vf','scale=out_color_matrix=bt709,format=yuv420p','-color_primaries','bt709','-colorspace','bt709','-color_trc','bt709','-c:v','libx264','-crf','15','-preset','veryfast','-threads','7','-c:a','aac','-b:a','192k','-movflags','+faststart',str(out/'卡黄_你谈过恋爱吗_逐帧细读.mp4')],stdin=subprocess.PIPE)
 for idx,(key,a,b,notes) in enumerate(edl):
  count=b if key=='S' else b-a
  for q in range(count):
   if preview and q!=count//2:continue
   if key=='S':z=card(a).copy()
   else:
    if key=='L':z=mv.make(a+q)
    else:
     if preview:hv.set(1,a+q)
     ok,z=hv.read();assert ok
     compose(z,label('黄婷婷  ·  《后会友期》独立片段',28,white,'#692345'),1250,58)
    title=next(t for t in reversed(notes) if t[0]<=q)
    compose(z,note(*title[1:]),504,817)
   if idx==len(edl)-1 and q>=count-14:z=cv.convertScaleAbs(z,alpha=(count-q-1)/13)
   if preview:cv.imwrite(f'tmp/khp{idx}.jpg',cv.resize(z,(896,504)));continue
   proc.stdin.write(z.tobytes())
  print(idx,flush=True)
 if not preview:proc.stdin.close();assert proc.wait()==0


