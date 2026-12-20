"""Design a title frame using the same source frame and tracking data as the replay."""
from bili import *
V.set(1,1206);ok,im=V.read()
assert ok
p,d=plate(1920,1080,'#0d151d')
wave(d,113,155,mint)
text(d,211,150,'黄婷婷',63,white,740)
d.line((449,121,449,189),line,3)
text(d,491,153,'微表情观察',54,mint,660)
text(d,105,367,'说到',95,white,650,'b')
text(d,70,575,'“不联系了”',161,white,860,'b')
text(d,102,808,'她闭眼的',93,white,720)
text(d,503,793,'0.3',172,gold,820)
text(d,784,803,'秒',94,gold,780)
out=arr(p)
# Unretouched source crop.
x,y,w,h=493,43,404,396
portrait=cv.resize(im[y:y+h,x:x+w],(1102,1080),interpolation=cv.INTER_CUBIC)
fade=np.clip((np.arange(1102)-16)/365,0,1)[None,:,None];fade=fade*fade*(3-2*fade)
out[:,818:]=portrait*fade+out[:,818:]*(1-fade)
for X,Y,dx,dy in [(1180,287,1,1),(1693,287,-1,1),(1180,449,1,-1),(1693,449,-1,-1)]:
 cv.polylines(out,[np.array([[X+dx*48,Y],[X,Y],[X,Y+dy*40]],'int32')],False,bgr(gold),7,cv.LINE_AA)
z=A['blink'][1150:1265]
pts=np.c_[np.linspace(111,964,len(z)),974-92*z].astype('int32')
cv.polylines(out,[pts],False,bgr(mint),5,cv.LINE_AA)
cv.circle(out,tuple(pts[56]),12,bgr(white),-1,cv.LINE_AA)
Path('publish/B站封面.jpg').write_bytes(cv.imencode('.jpg',out,[1,97])[1].tobytes())

