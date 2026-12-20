from movie import *
import shutil
p,d=plate(1920,1080,'#24142b')
out=arr(p)
for k,(fr,x,y) in enumerate([(923,1062,300),(946,1018,282)]):
 x0=960*k
 z=cv.resize(still(fr)[y-126:y+189,x-140:x+140],(960,1080),interpolation=cv.INTER_CUBIC)
 u=np.arange(1080)[:,None,None]/1080
 mix=np.clip(1-(np.maximum(0,u-.41)/.59)**1.5*1.4,0,1)
 out[:,x0:x0+960]=z*mix+out[:,x0:x0+960]*(1-mix)
p=Image.fromarray(cv.cvtColor(out,cv.COLOR_BGR2RGB))
d=ImageDraw.Draw(p)
d.line((958,0,958,806),fill='#faf6fa',width=6)
d.rounded_rectangle((55,55,625,153),fill=wine,radius=14)
text(d,340,99,'黄婷婷   /   逐帧看表情',52,white,740,'s','mm',545)
text(d,463,787,'“对”',165,'#ffb8da',865,'b','mm',800,3)
text(d,1436,787,'“也不是”',165,'#d7cdff',865,'b','mm',898,3)
text(d,960,974,'聊到第二季，她为什么笑着改口？',86,white,770,'s','mm',1740)
(P/'B站封面.jpg').write_bytes(cv.imencode('.jpg',arr(p),[1,96])[1].tobytes())
shutil.copyfile('publish/V2/原声字幕.srt',P/'原声字幕.srt')
a=Path('publish/V2/投稿文案.txt').read_text('utf-8-sig')
a=a.replace('还有一句也值得再听。','再看另一次闭眼。说“对”时嘴角上扬，说“不联系了”时双唇收圆，双手摊开。先听原声，再看慢放，同一个闭眼放在两句话里，读法并不一样。\n\n这一版把七类表情外观的模型得分放在左侧逐帧更新；情绪短句跟着垂眼、收口、改口切换，较长的解读单独放在下方，需要细读时可以暂停。\n\n还有一句也值得再听。').replace('曲线为逐帧测量的动作系数，与心理概率无关。','左侧百分比仅为七类表情外观的模型得分，曲线来自逐帧动作测量。模型会受说话口型、眼镜、画面和角度影响，无法测出一个人心里有几分喜悦或难过。').replace('00:58  说到“不联系了”，这次闭眼有什么不同\n01:13  两遍“算了吧”\n01:22  从“没说”到“没问”','00:58  说到“不联系了”，这次闭眼有什么不同\n01:04  两次闭眼并排：对 vs 不联系了\n01:15  两遍“算了吧”\n01:23  从“没说”到“没问”\n01:30  回看“从别人那儿”，视线落向下方')
(P/'投稿文案.txt').write_text(a,encoding='utf-8-sig')

