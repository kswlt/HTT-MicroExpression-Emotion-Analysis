from plus import cv,arr,plate,text,white,Image,ImageDraw,np,Path,wine
out=arr(plate(1920,1080,'#2b1b33')[0])
for k,(file,f,x,y,h) in enumerate([('li90c',1309,536,403,566),('liNext',3088,1014,365,702)]):
 v=cv.VideoCapture('input/'+file+'.mp4');v.set(1,f);ok,im=v.read();assert ok;v.release()
 a=x-h//2;b=y-h//2
 tile=cv.resize(im[b:b+h,a:a+h],(960,960),interpolation=cv.INTER_CUBIC)
 m=np.clip((np.arange(960)-437)/515,0,1)[:,None,None]**1.6
 out[:960,k*960:k*960+960]=tile*(1-m)+out[:960,k*960:k*960+960]*m
p=Image.fromarray(cv.cvtColor(out,cv.COLOR_BGR2RGB));d=ImageDraw.Draw(p)
d.line((959,0,959,660),fill=white,width=6)
d.rounded_rectangle((48,42,621,139),radius=15,fill=wine)
text(d,335,84,'李艺彤   /   逐帧看表情',52,white,760,'s','mm',550)
text(d,960,765,'“你谈过恋爱吗？”',156,white,860,'b','mm',1770,3)
text(d,960,963,'从被追问到观察别人，她的表情变了',77,'#ffc5da',710,'s','mm',1770)
z=arr(p);Path('publish/Li4/B站封面.jpg').write_bytes(cv.imencode('.jpg',z,[1,96])[1].tobytes());cv.imwrite('tmp/coverfour.jpg',cv.resize(z,(720,405)))



