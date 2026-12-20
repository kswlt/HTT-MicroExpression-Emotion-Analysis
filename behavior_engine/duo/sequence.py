from pathlib import Path
import cv2 as cv, numpy as np,json,sys,hashlib
from collections import Counter
from itertools import groupby
D=Path('outputs/duo')
O=Path('outputs/sequence')
O.mkdir(exist_ok=True)
g=json.loads((D/'interaction.json').read_text())
src=Path(sys.argv[1])
assert hashlib.sha256(src.read_bytes()).hexdigest()==g['source']['sha256']
P=['huang','li']
tracks={p:{r['frame']:r for r in seq} for p,seq in g['frame_tracks'].items()}
def save(name,data):
 (O/(name+'.json')).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1))
def frames(a,b):
 v=cv.VideoCapture(str(src));v.set(1,a)
 for i in range(a,b):
  ok,img=v.read()
  assert ok and round(v.get(1))==i+1
  yield i,img
 v.release()
cv.setNumThreads(1)

def segment(im,delta=0):
 # Fixed shot. Split at the left edge of the light sleeve, suppress blue signage.
 b,h,r=cv.split(im.astype('int16'))
 y,x=np.indices(b.shape)
 white=((r>165)&(h>145)&(b>140)&(x>145)).astype('uint8')
 n,lab,stats,_=cv.connectedComponentsWithStats(white)
 ids=[j for j in range(1,n) if stats[j,4]>1500 and (lab[-10:]==j).any()]
 if not ids:return None
 sleeve=lab==max(ids,key=lambda j:stats[j,4])
 edge=np.where(sleeve,x,999).min(1)
 limit=np.where(edge==999,edge.min(),edge)
 hair=((r>h+7)&(r>b+delta)&(h<96)&(r<173)&(b<127)&(x<limit[:,None])&(x<edge.min()+6)).astype('uint8')
 hair=cv.morphologyEx(hair,cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
 n,lab,stats,_=cv.connectedComponentsWithStats(hair)
 ids=[j for j in range(1,n) if stats[j,4]>180 and (lab[:90,:62]==j).any()]
 if not ids:return None
 mask=np.isin(lab,ids)
 dist=cv.distanceTransform((~sleeve).astype('uint8'),cv.DIST_L2,5)
 return mask,sleeve,round(float(dist[mask].min()),1),int(x[mask].max()),int(edge.min())

def scan():
 dis=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
 rows=[];tiles=[];before=None
 for i,img in frames(20000,20450):
  im=img[235:420,340:610].copy()
  grey=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
  flow=dis.calc(before,grey,None) if before is not None else None
  before=grey
  row=dict(frame=i,t=i/25)
  for cut in [-15,0,12]:
   z=segment(im,cut)
   if z is None:continue
   mask,sl,dist,x,s=z
   row[str(cut)]=[dist,x+340,s+340]
   if cut==0:
    if flow is not None and last is not None:
     row['flow']=np.median(flow[last],axis=0).round(2).tolist()
    if 20145<=i<20157 or 20222<=i<20234:
     marked=im.copy();marked[mask]=(0,180,255);marked[sl]=(255,210,20)
     out=cv.addWeighted(im,.62,marked,.38,0)
     tiles.append(cv.putText(out,str(i/25)+' '+str(dist),(3,176),0,.52,(0,255,255)))
  last=segment(im)
  if last:last=last[0]
  rows.append(row)
 save('hair',rows)
 print('tiles',len(tiles))
 for cut in ['-15','0','12']:
  for a,b in [(804.4,806.6),(808.2,809.8),(800,804.4),(809.8,818)]:
   xs=[(r[cut][0],r['t']) for r in rows if cut in r and a<=r['t']<b]
   print(cut,a,len(xs),sorted(xs)[:3])
 if tiles:
  while len(tiles)%4:tiles.append(np.zeros_like(tiles[0]))
  cv.imwrite(str(O/'mask.jpg'),np.vstack([np.hstack(tiles[j:j+4]) for j in range(0,len(tiles),4)]))
if sys.argv[2]=='hair':scan()
