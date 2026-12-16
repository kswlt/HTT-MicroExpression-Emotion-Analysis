from kh_cut import *
from PIL import Image,ImageDraw
canvas=card(0)
# Use interview stills only.
s=arr(plate(1920,1080,'#23192d')[0])
for j,(path,f,cx,cy,w) in enumerate([(m.D/'source.mp4',1295,527,364,556),(rawH,228,590,231,390)]):
 v=cv.VideoCapture(str(path));v.set(1,f);ok,pic=v.read();v.release()
 y=cy-w//2;x=cx-w//2
 crop=cv.resize(pic[y:y+w,x:x+w],(960,960),interpolation=cv.INTER_CUBIC)
 a=np.clip((np.arange(960)-442)/510,0,1)[:,None,None]**1.4
 s[:960,j*960:(j+1)*960]=crop*(1-a)+s[:960,j*960:(j+1)*960]*a
im=Image.fromarray(cv.cvtColor(s,cv.COLOR_BGR2RGB));d=ImageDraw.Draw(im)
d.line((959,0,959,694),fill=paper,width=6)
for x,t in [(42,'李艺彤   /   再次心动'),(1003,'黄婷婷   /   后会友期')]:
 d.rounded_rectangle((x,35,x+495,114),radius=17,fill=wine)
 text(d,x+248,72,t,43,white,650,'s','mm')
text(d,960,747,'“你谈过恋爱吗？”',154,white,860,'b','mm',1750,3)
text(d,960,971,'卡黄  ｜  这次闭眼，能算回答吗？',79,'#ffc3da',730,'s','mm')
(out/'B站封面.jpg').write_bytes(cv.imencode('.jpg',arr(im),[1,96])[1].tobytes())
cv.imwrite('tmp/checkkc.jpg',cv.resize(arr(im),(704,396)))

