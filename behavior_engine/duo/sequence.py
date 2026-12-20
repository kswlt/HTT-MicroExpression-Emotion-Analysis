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

def probe():
 import mediapipe as mp,onnxruntime as ort
 from .models import align
 from v4.au import AU_INTENSITY
 from mediapipe.tasks.python import vision
 opt=vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path='models/face_landmarker.task'),num_faces=1)
 cfg=ort.SessionOptions();cfg.intra_op_num_threads=3
 net=ort.InferenceSession(str(D/'models/au.onnx'),cfg,providers=['CPUExecutionProvider'])
 data=[]
 with vision.FaceLandmarker.create_from_options(opt) as det:
  for p in P:
   lm=np.load(D/p/'face/points.npy')
   origin=None
   for idx,(i,img) in enumerate(frames(19250,21967),500):
    r=tracks[p][i];h=r['head']
    if h:origin=h
    if r['au'] and i%12 and not 20000<=i<20450:continue
    if not origin:continue
    size=max(115,origin['height'])
    cx=origin['x']+size*np.sin(np.radians(origin['yaw']))*.15
    x,y=round(cx-size),max(0,round(origin['y']-size))
    tile=img[y:y+int(2*size),x:x+int(2*size)]
    z=det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv.cvtColor(cv.resize(tile,(384,384)),cv.COLOR_BGR2RGB)))
    item=dict(i=i,p=p,base=r['au_reason'],geometry={},au_probe={},redetect=False)
    data.append(item)
    if not z.face_landmarks:continue
    q=np.array([(x+u.x*tile.shape[1],y+u.y*tile.shape[0]) for u in z.face_landmarks[0]])
    if abs(q[:,0].mean()-origin['x'])>.42*size:continue
    item['redetect']=True
    if h is None or not np.isfinite(lm[idx]).all():continue
    a=lm[idx,:,:2].astype(float)
    for k,(j,l,m,n) in dict(eye1=(159,145,33,133),eye2=(386,374,362,263),mouth=(13,14,61,291)).items():
     def ratio(b):
      w=np.linalg.norm(b[m]-b[n])
      if w>14 and np.linalg.norm(b[j]-b[l])<w:return round(float(np.linalg.norm(b[j]-b[l])/w),4)
     v,u=ratio(a),ratio(q)
     if v is not None and u is not None and abs(v-u)<.04:item['geometry'][k]=[v,u]
    patches=[align(img,l,'ls5') for l in (a,q)]
    if any(z is None for z in patches):continue
    aa,bb=net.run(None,{net.get_inputs()[0].name:np.stack([z[0] for z in patches])})[0]*5
    for key,v,u in zip(AU_INTENSITY,aa,bb,strict=True):
     k=f'AU{key:02d}'
     area=['eye1','eye2'] if key in [1,2,4,5,6] else ['mouth'] if key!=9 else ['mouth','eye1','eye2']
     item['au_probe'][k]=[round(float(v),4),round(float(u),4),bool(abs(v-u)<.15 and all(l in item['geometry'] for l in area))]
 save('repeatability',data)
 for p in P:
  for base in ('ok','pose','large_profile','no_face'):
   z=[r for r in data if r['base']==base and r['p']==p]
   print(p,base,len(z),sum(r['redetect'] for r in z),Counter(k for r in z for k in r['geometry']),sum(bool(r['au_probe']) for r in z),Counter(k for r in z for k,v in r['au_probe'].items() if v[2]))
if sys.argv[2]=='probe':probe()

def avg(xs):
 xs=[v for v in xs if v is not None]
 return round(float(np.mean(xs)),4) if xs else None

def fusion():
 results={}
 for w,win in g['windows'].items():
  for p,track in win['tracks'].items():
   rows=[]
   for slot in track['dynamic']:
    f=slot['frame'];a,b=slot['dfer'],slot['s2d']
    if slot['missing']:
     assert a is None and b is None
     continue
    assert set(a)==set(b)==set('happy sad neutral angry surprise disgust fear'.split())
    assert max(abs(sum(x.values())-1) for x in [a,b])<1e-5
    seq=[tracks[p][j] for j in range(f,f+16)]
    peak=max(abs(x['head']['yaw']) for x in seq)
    sync=any(x['av_candidate'] for x in seq)
    mouth=avg([x['au']['AU25'] for x in seq])
    quality=min(x['quality'] for x in seq)
    x,y=[max(m,key=m.get) for m in [a,b]]
    mean=max(a,key=lambda k:a[k]+b[k])
    # Abstain on conflict, weak geometry, and unsupported smile under mouth activity.
    veto=[]
    if x!=y:veto.append('conflict')
    if peak>20 or quality<.7:veto.append('geometry')
    if mean=='happy' and not slot['raised_corners']:veto.append('no_corner_support')
    if (sync or mouth>1) and mean in ('surprise','fear','happy') and avg([r['au']['AU06'] for r in seq])<=track['baseline']['AU06']['p10_p50_p90'][1]:veto.append('mouth_confound')
    rows.append(dict(t=f/25,pose=peak>=15,sync=sync,mouth=mouth>1,df=x,s2=y,dfmax=max(a.values()),s2max=max(b.values()),tv=sum(abs(a[k]-b[k]) for k in a)/2,old=mean,filtered=None if veto else mean,veto=veto))
   results[w+p]=rows
   for test in ('all','pose','mouth','sync'):
    s=[r for r in rows if test=='all' or r[test]]
    print(w,p,test,len(s),sum(r['df']!=r['s2'] for r in s),avg([r['tv'] for r in s]),sum(bool(r['filtered']) for r in s),avg([r['dfmax'] for r in s]),avg([r['s2max'] for r in s]))
 save('fusion',results)

def metrics(a,b):
 d={}
 for p in P:
  rows=[r for r in tracks[p].values() if a<=r['pts']<b and r['window']]
  h=[r['head'] for r in rows if r['head']]
  d[p]=dict(n=len(rows),heads=len(h),yaw=avg([r['yaw'] for r in h]),y=avg([r['y'] for r in h]),iris=avg([r['iris'] for r in rows]),shoulder=avg([r['body']['depth_proxy'] for r in rows if r['body']]),au=sum(bool(r['au']) for r in rows),au12=avg([r['au']['AU12'] for r in rows if r['au']]),wrist=avg([r['body']['arms']['left']['above'] for r in rows if r['body'] and 'left' in r['body']['arms']]))
 return d

def analysis():
 hair=json.loads((O/'hair.json').read_text())
 candidates=[x for x in hair if x.get('0',[999])[0]<=3]
 anchors=[]
 for _,group in groupby(enumerate(candidates),lambda z:z[1]['frame']-z[0]):
  group=list(group);anchors.append(group[0][1]['t'])
 interaction=[]
 for f in range(20000,20450):
  hs=[tracks[p][f]['head'] for p in P+['right']]
  def obj(i):
   if not hs[i]:return None
   yaw=hs[i]['yaw']
   if abs(yaw)<20:return 'unresolved'
   return 'right_seat_sector' if i==1 and yaw>0 else 'left_seat_sector' if i==1 else 'middle_or_right' if yaw>0 else 'outside_left'
  interaction.append(dict(t=f/25,sector=[obj(i) for i in range(2)],dx=round(hs[1]['x']-hs[0]['x'],2) if all(hs[:2]) else None,heads=hs))
 save('relative',interaction)
 events=[e for e in g['nodes'] if e['window'] and e['kind'] in ['wrist_left','wrist_right','leftward_texture','corner_support','look_R','look_L'] and e['end']-e['start']>=.36]
 clusters=[]
 for e in events:
  if not clusters or e['start']>clusters[-1]['end']+1:clusters.append(dict(start=e['start'],end=e['end'],ids=[]))
  c=clusters[-1];c['end']=max(c['end'],e['end']);c['ids'].append(e['id'])
 scenes=[]
 for t in anchors+[e['peak'] for e in events if e['kind'].startswith('wrist')]:
  scene=dict(t=t,comparisons=[],scales=[])
  for n in [.5,1,3,5]:
   pre,post=metrics(t-n,t),metrics(t,t+n)
   scene['comparisons'].append(dict(duration=n,pre=pre,post=post))
   print(t,n,*[(r['li']['yaw'],r['li']['y'],r['li']['shoulder'],r['li']['au'],r['li']['au12']) for r in (pre,post)])
  for n in (5,15,30,None):
   a,b=(max(770,t-n/2),min(878.68,t+n/2)) if n else (770,878.68)
   scene['scales'].append(dict(bounds=[a,b],metrics=metrics(a,b),events=[e['id'] for e in events if a<=e['end'] and b>e['start']],dialogue=[[r['start'],r['text']] for r in g['asr'] if a<r['end'] and b>r['start']]))
  scenes.append(scene)
 save('episodes',dict(projection_candidates=anchors,clusters=clusters,scenes=scenes))
if sys.argv[2]=='analyse':
 fusion();analysis()

def controls():
 # Same wide shot. Light glove near either side of the left face, retrieval only.
 thumbs={};scores=[]
 for i,img in frames(0,21967):
  if i%5:continue
  def light(x):
   z=img[210:317,x:x+94]
   return round(float((z.min(axis=2)>182).mean()),4)
  scores.append([i/25,light(130),light(365)])
  thumbs[i/25]=cv.resize(img[82:488,84:524],(143,132))
 save('glove',scores)
 top=[]
 for t,l,r in sorted(scores,key=lambda x:-max(x[1:])):
  if all(abs(t-b)>2.5 for b in top):top.append(t)
  if len(top)==80:break
 a=[cv.putText(thumbs[t],str(t),(1,128),0,.48,(0,255,255)) for t in top]
 cv.imwrite(str(O/'glove.jpg'),np.vstack([np.hstack(a[i:i+10]) for i in range(0,80,10)]))
if sys.argv[2]=='controls':controls()

def verify():
 def read(k):return json.loads((O/(k+'.json')).read_text())
 hair=read('hair');f=read('fusion');ep=read('episodes');test=read('repeatability')
 assert [r['frame'] for r in hair]==list(range(20000,20450))
 assert len(read('glove'))==4394
 assert len(read('relative'))==450
 for p in P:
  for w,win in g['windows'].items():
   d=win['tracks'][p]['dynamic']
   valid=[x for x in d if not x['missing']]
   for x,r in zip(valid,f[w+p],strict=True):
    assert x['person_id']==p and x['frame']==round(25*r['t'])
    assert r['filtered'] is None or r['df']==r['s2']==r['filtered']
 for row in test:
  orig=tracks[row['p']][row['i']]
  assert orig['au_reason']==row['base']
  if row['base']!='ok':assert orig['au'] is None
  if row['base']=='no_face':assert not row['au_probe']
 assert all(len(z['scales'])==len(z['comparisons'])==4 for z in ep['scenes'])
 assert all(abs(r['t']-806)<.12 for r in hair if r.get('0',[999])[0]<=3)
 assert len(ep['projection_candidates'])==1
 print('verified',len(test),len(ep['clusters']),len(ep['scenes']))
if sys.argv[2]=='verify':verify()
