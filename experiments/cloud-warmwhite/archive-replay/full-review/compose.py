"""Selective, archive-aligned editorial analysis. No inferred chart measurements."""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, io, subprocess
from functools import lru_cache
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageOps

ROOT=Path(__file__).resolve().parent
SRC=Path('/tmp/full-light-source.mp4')
SHA='a257db85434baec89de427d61365c748badbb16eb82f0d1dc14aac4400f438d1'
W,H,N=720,406,2867
BG='#F7F7F4'; INK='#24242B'; DIM='#585762'; LINE='#D9D8D2'; PUR='#73528B'; BLUE='#287782'
# Frames examined previously from this identical source. Start/end in archive-clock seconds.
CH=[
 (2.8,11.2,'台前少互动，不等于私下断交','她举例区分团队对台前互动的要求和私下关系。这里是在解释两者可以不同，不是在证实某个具体决定。','台前互动较少  ≠  私下关系结束'),
 (20.8,26.4,'她把「没说」归为自己的选择','这句话只交代她做了什么，没提供对方怎么想的证据。','节目字幕：「我的选择就是我没说」'),
 (31.0,36.5,'追问把焦点转向：双方都没开口','提问者把「她们也不说」和「你也不说」并列。两边都没说，不代表两边已经有共识。','节目字幕：「她们也不说，你也不说」'),
 (46.0,49.5,'她有了自己的判断，但没有求证','她先谈到自己好像已有答案，再解释为什么没问。两句话的先后，区分了她的判断和对方的回答。','节目字幕：「所以我没问」'),
 (58.0,63.30,'没有直接往来，仍有间接消息','说到从朋友那里看到对方的言论时，她双手再次展开。这里的重点是她如何得知消息，不是表情变了。','下面两帧是同一动作的前后，不是两次反应。'),
 (71.0,76.3,'想过缓和，后来决定不再推进','从提到可能想缓和，到说「算了吧」，说的是她当时的取舍。没有对方独立陈述，不能替对方下结论。','节目字幕：「但当时我已经觉得就是没法」'),
 (77.6,79.7,'一句追问：你怎么知道对方也这么想？','提问把「两边想的一样」变成了需要举证的说法。','证据问题：她有没有直接问过？'),
 (81.8,90.4,'截图不是一次直接求证','她说自己当时没问，随后提到从别人那里看到一些截图。这只交代了消息来源，不能证明双方想法一致。','节目字幕：「但反正当时我也没问」'),
]
HANDS=4

@lru_cache
def fnt(n,b=False):
 return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if b else 'Regular')+'.ttc',n,index=2)
def line(im,x,y,s,n,color=INK,b=False):
 ImageDraw.Draw(im).text((x,y),s,fill=color,font=fnt(n,b),anchor='lt')
def wrapped(s,f,w):
 out=[];cur=''
 for a in s:
  if not cur or f.getlength(cur+a)<=w:cur+=a
  else:out.append(cur);cur=a
 if cur:out.append(cur)
 return out
def para(im,x,y,s,n,w,color=DIM,b=False,step=1.45):
 for i,p in enumerate(wrapped(s,fnt(n,b),w)):
  line(im,x,y+round(n*step*i),p,n,color,b)
 return y+round(n*step*len(wrapped(s,fnt(n,b),w)))
def clock(t):return f'{int(t)//60:02}:{t%60:05.2f}'
@lru_cache
def proof(t):
 b=subprocess.check_output(['ffmpeg','-v','error','-ss',str(t),'-i',str(SRC),'-frames:v','1','-vf','crop=1392:784:504:24,scale=480:270','-c:v','mjpeg','-f','image2pipe','-'])
 return Image.open(io.BytesIO(b)).convert('RGB')
def pair(im,x,y,w,hh,n):
 gap=11; cw=(w-gap)//2
 for j,(t,label) in enumerate([(60.90,'双手靠拢'),(61.10,'向两侧展开')]):
  xx=x+j*(cw+gap);q=ImageOps.contain(proof(t),(cw,hh),method=Image.Resampling.LANCZOS)
  im.paste(q,(xx+(cw-q.width)//2,y))
  line(im,xx,y+q.height+7,clock(t)+'  '+label,n,DIM)
def chapter(i):
 t=i/30
 return next((j for j,r in enumerate(CH) if r[0]<=t<r[1]),-1)
@lru_cache(maxsize=20)
def art(portrait,k):
 im=Image.new('RGB',(720,1280) if portrait else (1280,720),BG)
 d=ImageDraw.Draw(im)
 if portrait:
  x,y,ww=34,448,578
  tick_x,tick_y,tick_w=35,1158,574
 else:
  x,y,ww=882,83,363
  tick_x,tick_y,tick_w=28,664,1218
 if k>=0:
  a,b,headline,detail,evidence=CH[k]
  line(im,x,y,'片段复核',16,PUR,True)
  line(im,x+(110 if portrait else 100),y,clock(a)+'–'+clock(b),14,DIM)
  d.line((x,y+34,x+ww,y+34),fill=LINE)
  top=para(im,x,y+56,headline,44 if portrait else 33,ww,INK,True,1.23)
  top=para(im,x,top+(22 if portrait else 20),detail,24 if portrait else 21,ww,DIM,False,1.52)
  d.line((x,top+22,x+ww,top+22),fill=LINE)
  top=para(im,x,top+42,evidence,19 if portrait else 15,ww,BLUE,True,1.35)
  if k==HANDS:
   pair(im,x,top+16,ww,164 if portrait else 110,16 if portrait else 13)
 # Single progress rail, with short segments indicating the actual reviewed passages.
 d.line((tick_x,tick_y,tick_x+tick_w,tick_y),fill=LINE,width=2)
 for a,b,*_ in CH:
  d.line((tick_x+round(tick_w*a/(N/30)),tick_y,tick_x+round(tick_w*b/(N/30)),tick_y),fill='#B795C3',width=3)
 return im

def frame(img,i,portrait):
 k=chapter(i);out=art(portrait,k).copy()
 if portrait:out.paste(img,(0,0));x,y,w=35,1158,574
 else:out.paste(img.resize((840,473),Image.Resampling.BILINEAR),(0,0));x,y,w=28,664,1218
 # Visual footprint in gaps: only archive position, no empty analysis furniture.
 xx=x+round(w*i/(N-1));ImageDraw.Draw(out).ellipse((xx-4,y-4,xx+4,y+4),fill=PUR)
 line(out,x,y+14,clock(i/30),13,DIM)
 line(out,x+w-50,y+14,'01:35.57',13,DIM)
 return out

def encode(form):
 portrait=form=='抖音竖版'
 base,scale=('720x1280','1080:1920') if portrait else ('1280x720','1920:1080')
 silent=ROOT/f'silent-{form}.mp4'; out=ROOT/f'黄婷婷-重点复核完整版-{form}.mp4'
 dec=subprocess.Popen(['ffmpeg','-v','error','-threads','1','-filter_threads','1','-i',str(SRC),'-map','0:v:0','-vf','crop=1392:784:504:24,scale=720:406:flags=bicubic,format=rgb24','-an','-frames:v',str(N),'-f','rawvideo','-threads','1','pipe:1'],stdout=subprocess.PIPE)
 enc=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-video_size',base,'-pix_fmt','rgb24','-framerate','30','-i','pipe:0','-vf',f'scale={scale}:flags=bicubic,setsar=1','-c:v','libx264','-threads','2','-filter_threads','1','-preset','veryfast','-crf','21','-pix_fmt','yuv420p','-an','-video_track_timescale','15360','-frames:v',str(N),str(silent)],stdin=subprocess.PIPE)
 try:
  for i in range(N):
   data=dec.stdout.read(W*H*3)
   if len(data)!=W*H*3:raise RuntimeError('Incomplete source frame')
   src=Image.frombytes('RGB',(W,H),data)
   pane=frame(src,i,portrait)
   if i==1831:pane.save(ROOT/f'复核-预览-{form}.jpg',quality=90)
   enc.stdin.write(pane.tobytes())
   if i and i%450==0:print(form,i,flush=True)
  enc.stdin.close()
  dec.stdout.close()
  if dec.wait(timeout=30) or enc.wait(timeout=45):raise RuntimeError('encode failed')
 finally:
  for p in (dec,enc):
   if p.poll() is None:p.kill();p.wait()
 subprocess.run(['ffmpeg','-y','-v','error','-i',str(silent),'-i',str(SRC),'-map','0:v:0','-map','1:a:0','-c','copy','-movie_timescale','48000','-movflags','+faststart',str(out)],check=True)
 print(out.name,flush=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['still','both']);a=p.parse_args()
 with SRC.open('rb') as b:
  if hashlib.file_digest(b,'sha256').hexdigest()!=SHA:raise RuntimeError('unsafe source mismatch')
 if a.mode=='still':
  im=proof(61.1).resize((W,H),Image.Resampling.BILINEAR)
  for form in (True,False):frame(im,1833,form).save(ROOT/f'still-{form}.jpg',quality=91)
 else:
  with concurrent.futures.ThreadPoolExecutor(2) as e:list(e.map(encode,['抖音竖版','B站横版']))
if __name__=='__main__':main()
