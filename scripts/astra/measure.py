"""Compare two alignments on exactly the same V3 face track."""
import importlib.util
import json
import sys
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch
import torch
import timm
from tracks import inputs, frames, gate, align, au, sha, cv, np, save

def load(folder):
    arch, ck = folder/"RepVGG.py",folder/"repvgg.pt"
    if (sha(arch),sha(ck)) != (au.ARCH_SHA256,au.WEIGHT_SHA256):
        raise ValueError("LibreFace digest")
    spec=importlib.util.spec_from_file_location("libre",arch)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    create=timm.create_model
    with patch.object(timm,"create_model",lambda name,**kw:create(name,pretrained=False)):
        net=mod.RepVGG(SimpleNamespace(fm_distillation=False,dropout=.1,num_labels=12))
    net.load_state_dict(torch.load(ck,map_location="cpu",weights_only=True)["model"],strict=True)
    return net.eval().to(memory_format=torch.channels_last)

def main():
    video,root,out,rows,lm=inputs()
    torch.set_num_threads(5)
    cv.setNumThreads(1)
    model=load(out/"weights/libreface")
    stem="ls5" if "--ls5" in sys.argv else "au"
    names_of_modes=("ls5",) if stem=="ls5" else ("legacy","rigid")
    counts=Counter()
    buf=[]
    batch=[]
    names=[f"AU{i:02}" for i in au.AU_INTENSITY]
    data=out/(stem+".jsonl")
    with data.open("x") as fp:
        def flush():
            if batch:
                x=torch.from_numpy(np.stack([t for t,_ in batch])).float()/255
                x=(x-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])
                with torch.inference_mode():
                    values=model(x.permute(0,3,1,2)).numpy()
                if values.shape!=(len(batch),12) or not np.isfinite(values).all():
                    raise ValueError("AU model output")
                for (_,slot),v in zip(batch,values):
                    slot["raw"]=v.tolist()
                    slot["intensity"]=dict(zip(names,np.clip(v*5,0,5).tolist()))
            for rec in buf:
                fp.write(json.dumps(rec,allow_nan=False)+"\n")
            fp.flush()
            batch.clear()
            buf.clear()
        for i,(r,img) in enumerate(frames(video,rows)):
            status=gate(r)
            counts[status]+=1
            rec={k:r[k] for k in ("frame","pts","person_id","version","yaw","quality","reasons")}
            rec.update(gate=status,**dict.fromkeys(names_of_modes))
            buf.append(rec)
            if status!="invalid":
                for name in names_of_modes:
                    points=lm[r["landmark_index"]]
                    crop=align(img,points,False if name=="legacy" else name)
                    if crop is None:
                        continue
                    patch_rgb,m,err=crop
                    slot=dict(transform=m.tolist(),residual=err)
                    # Out-of-gate samples are retained only in a separate diagnostic field.
                    key=name if status=="eligible" else "probe_"+name
                    rec[key]=slot
                    counts[key]+=1
                    batch.append((patch_rgb,slot))
            if len(batch)>=16:
                flush()
            if i%250==0:
                print(i,counts,flush=True)
        flush()
    print(counts)
    save(out/(stem+"_meta.json"),dict(counts=dict(counts),model=au.WEIGHT_SHA256,labels=names,
         source=sha(video),features=sha(root/"stage1/features.jsonl"),data=sha(data)))

if __name__=="__main__":
    main()
