"""Predeclared visual review strata, no speech identity or affect targets."""
import json,sys
from tracks import inputs,frames,align,gate,cv,np,sha
from compare import load_au
from v4 import dynamic44_probe as d

# start of the reference 16-frame crop, not claimed event onset
STRATA={"still_lips":[778,821.92,866],"lid":[770.76,774.32,842.36],
        "mouth_motion":[788.52,809.24,811.2,837.48,856],"smile":[783.96,796.08,831.48,849.36],
        "head_motion":[781.56,804.44,807.36,813.4]}
def main():
    video,root,out,rows,lm=inputs()
    name=sys.argv[4]
    if name=="s2d":
        sys.path.insert(0,str(out/"s2d_deps"))
        import timm
        assert timm.__version__=="0.6.13"
    method,pattern,ck={"s2d":(d.load_model,"S2D-*","s2d.pth"),
                       "dfer":(d.load_dferclip,"DFER-*","dfer-clip/fold1.pth")}[name]
    torch,model,aux=method(next(out.glob(pattern)).resolve(),out/"weights"/ck,4)
    cv.setNumThreads(1)
    print(name,sha(out/"weights"/ck),sum(p.numel() for p in model.parameters()))
    specs=[(group,t,stride,np.rint(round(t*25)+7.5+(np.arange(16)-7.5)*stride+.01).astype(int).tolist())
        for group,times in STRATA.items() for t in times for stride in (1,2,3)]
    need={i for _,_,_,ids in specs for i in ids}
    faces={}
    au={a["frame"]:a["ls5"] for a in load_au(root,out,rows,"ls5")}
    for row,img in frames(video,rows):
        i=row["frame"]
        if i in need and au[i] and gate(row)=="eligible":
            crop=align(img,lm[row["landmark_index"]],"ls5")
            if crop is not None:faces[i]=crop[0]
    resume=int(sys.argv[5]) if len(sys.argv)>5 else 0
    count=int(sys.argv[6]) if len(sys.argv)>6 else len(specs)
    dest=out/(name+"_sampling"+("_"+str(resume) if resume else "")+".jsonl")
    with dest.open("x") as fp:
        for group,t,stride,ids in specs[resume:resume+count]:
            rec=dict(group=group,t=t,stride=stride,ids=ids,missing=[i for i in ids if i not in faces])
            if not rec["missing"]:
                seq=np.stack([faces[i] for i in ids])
                rec.update(d.forward(torch,model,aux,seq))
                rec["AU"]={k:float(np.median([au[i]["intensity"][k] for i in ids])) for k in ["AU06","AU12","AU25"]}
                if t in [809.24,811.2] and stride==1:
                    rec["reverse"]=d.forward(torch,model,aux,seq[::-1].copy())
                    rec["frozen"]=d.forward(torch,model,aux,np.repeat(seq[8:9],16,axis=0))
            print(group,t,stride,rec.get("top_class"),len(rec["missing"]))
            print(json.dumps(rec,allow_nan=False),file=fp,flush=True)
if __name__=="__main__":
    main()
