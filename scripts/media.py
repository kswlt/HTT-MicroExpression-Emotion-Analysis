import sys,subprocess,json,shutil
from pathlib import Path
import cv2 as cv,numpy as np
cv.setNumThreads(2)
def render(d):
    m=json.loads((d/'analysis.json').read_text(encoding='utf8'));fps=m['fps'];W=m['W'];H=m['H']
    src=d/'source.mp4';v=cv.VideoCapture(str(src))
    xyz=np.fromfile(d/'xyz.bin','<f4').reshape(-1,478,3)
    def enc(p,w,h,rate,sound=False):
        args=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r',str(rate),'-i','-']
        if sound:args+=['-i',str(src),'-map','0:v','-map','1:a?','-c:a','aac']
        return subprocess.Popen(args+['-c:v','libx264','-threads','4','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(p)],stdin=subprocess.PIPE)
    def finish(proc):
        proc.stdin.close()
        if proc.wait():raise RuntimeError('ffmpeg')
    clips=d/'clips';keys=d/'keyframes';clips.mkdir(exist_ok=True);keys.mkdir(exist_ok=True)
    main=enc(d/'annotated.mp4',W,H,fps,True)
    boxes={}
    for e in m['events']:
        s,h=e['clip'];l=xyz[s:h,:,:2];mn=np.nanmin(l,axis=(0,1));mx=np.nanmax(l,axis=(0,1))
        side=min(W,H,int(max(mx-mn)*1.32));x,y=np.clip((mn+mx-side)*.5,0,[W-side,H-side]).astype(int)
        boxes[e['id']]=(x,y,side)
        subprocess.run(['ffmpeg','-loglevel','error','-y','-ss',str(s/fps),'-i',str(src),'-t',str((h-s)/fps),'-map','0:v','-map','0:a?','-c:v','libx264','-threads','3','-crf','16','-c:a','aac','-movflags','+faststart',str(clips/(e['id']+'.mp4'))],check=True)
    slow={};strips={}
    for i in range(m['n']):
        ok,im=v.read();assert ok
        active=''
        for e in m['events']:
            s,h=e['clip'];name=e['id']
            if not s<=i<h:continue
            if i==s:
                slow[name]=enc(clips/(name+'_slow.mp4'),480,480,fps/4);strips[name]=[]
            x,y,r=boxes[name]
            face=cv.resize(im[y:y+r,x:x+r],(480,480),interpolation=cv.INTER_CUBIC)
            slow[name].stdin.write(face.tobytes())
            if i in e['frames']:
                cv.imwrite(str(keys/f'{name}_{i}.png'),im)
                cv.imwrite(str(keys/f'{name}_{i}_face.jpg'),face,[1,97])
                strips[name].append(cv.resize(face,(300,300)))
            if i==h-1:
                finish(slow.pop(name));cv.imwrite(str(keys/(name+'.jpg')),np.hstack(strips.pop(name)),[1,97])
            if e['frames'][1]<=i<=e['frames'][3]:active=name+' '+e['key'].upper()+('  PEAK' if e['frames'][2]==i else '')
        found=np.isfinite(xyz[i,0,0])
        if found:
            pts=np.rint(xyz[i,:,:2]).astype('int32')
            for x,y in pts:cv.circle(im,(x,y),1,(107,242,149),-1,cv.LINE_AA)
        label=f'{i/fps:06.2f}s   F{i:04}   '+(active or ('478 POINTS' if found else 'NO TRACK'))
        cv.rectangle(im,(0,0),(435,31),(24,18,12),-1)
        cv.putText(im,label,(10,23),0,.62,(80,192,255) if active else (173,243,197),1,cv.LINE_AA)
        main.stdin.write(im.tobytes())
    finish(main);v.release()
    print('Rendered',len(m['events']))
if __name__=='__main__':render(Path(sys.argv[1]))
