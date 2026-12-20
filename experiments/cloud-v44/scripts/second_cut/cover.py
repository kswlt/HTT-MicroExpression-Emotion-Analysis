from render import *
# Title frame, same two frames used in the side-by-side replay.
p,d=plate(1920,1080,bg)
out=arr(p)
for k,(fr,x,y) in enumerate([(923,1062,300),(946,1018,282)]):
 x0=960*k
 z=cv.resize(still(fr)[y-126:y+189,x-140:x+140],(960,1080),interpolation=cv.INTER_CUBIC)
 u=np.arange(1080)[:,None,None]/1080
 mix=np.clip(1-(np.maximum(0,u-.4)/.6)**1.2*1.3,0,1)
 out[:,x0:x0+960]=z*mix+out[:,x0:x0+960]*(1-mix)
p=Image.fromarray(cv.cvtColor(out,cv.COLOR_BGR2RGB))
d=ImageDraw.Draw(p)
d.line((959,0,959,806),fill=bg,width=7)
d.rounded_rectangle((50,38,707,147),fill='#0f1b22',radius=20)
text(d,78,88,'黄婷婷',56,white,780)
text(d,284,88,'/   微表情细读',53,mint,680)
text(d,469,798,'“对”',165,gold,880,'b','mm',800,3)
text(d,1434,798,'“也不是”',165,mint,880,'b','mm',898,3)
text(d,960,983,'聊到第二季，她为什么笑着改口？',79,white,770,'s','mm',1740)
Path('publish/V2/B站封面.jpg').write_bytes(cv.imencode('.jpg',arr(p),[1,97])[1].tobytes())
