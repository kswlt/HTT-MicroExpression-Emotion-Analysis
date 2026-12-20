"""Matched-window temporal ablations. No remapping into the emotion track."""
import json
from tracks import inputs,frames,align,gate,cv,np,sha
from v4 import dynamic44_probe as d

STARTS=[770,770.76,772.28,774.32,778,781.56,783.96,788.52,793.76,796.08,802,804.44,807.36,809.24,811.2,813.4,821.92,831.48,837.48,842.36,849.36,856,866]

def main():
    video,root,out,rows,lm=inputs()
    ck=out/'weights/dfer-clip/fold1.pth'
    torch,model,_=d.load_dferclip(next(out.glob('DFER-*')).resolve(),ck,4)
    print(sha(ck),sum(p.numel() for p in model.parameters()))
    cv.setNumThreads(1)
    ids=[range(round(t*25),round(t*25)+16) for t in STARTS]
    needed={i for window in ids for i in window}
    faces={}
    for r,img in frames(video,rows):
        if r["frame"] in needed and gate(r)=="eligible":
            crop=align(img,lm[r["landmark_index"]],False)
            if crop is not None:
                faces[r["frame"]]=crop[0]
    sheet=[]
    with (out/"dynamic.jsonl").open("x") as f:
        for t,window in zip(STARTS,ids):
            rr=[rows[i-rows[0]["frame"]] for i in window]
            rec=dict(start=t,frames=list(window),person=rr[0]["person_id"],macro=[(r["pts"],r["macro"]) for r in rr if r["macro"]],missing=[i for i in window if i not in faces])
            if not rec["missing"]:
                x=np.stack([faces[i] for i in window])
                strip=np.hstack([cv.resize(a[:,:,::-1],(90,90)) for a in x[::3]])
                cv.putText(strip,str(t),(1,86),0,.44,(0,255,255),1,cv.LINE_AA)
                sheet.append(strip)
                mouth_fixed=x.copy()
                mouth_fixed[:,145:]=x[8,145:]
                for name,seq in dict(live=x,frozen=np.repeat(x[8:9],16,0),reverse=x[::-1].copy(),mouth_fixed=mouth_fixed).items():
                    rec[name]=d.forward(torch,model,None,seq)
            print(t,rec.get("live",{}).get("top_class"),rec["missing"])
            print(json.dumps(rec,allow_nan=False),file=f,flush=True)
    cv.imwrite(str(out/"windows.jpg"),np.vstack(sheet))

if __name__=="__main__":
    main()
