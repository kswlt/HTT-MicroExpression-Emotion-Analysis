"""Raw OpenFace 3.0 MLT head on real box crops. No AU-index guess or backfill."""
import json,sys
import torch
from tracks import inputs,frames,read,sha,cv,np

DIGESTS={"MLT.py":"ebc073d5cdc9f4927b3c577b83dfe507b4aed76eeda1c4481bcb6ef7813d9b47",
         "AU_model.py":"8287691fe7f5e5dbb4828113a46df8a8e7169267206d0978649358e1a973b2e5",
         "stage2_epoch_7_loss_1.1606_acc_0.5589.pth":"72f45843c7a3ed9500835c507467f32e864a23971160f733aeb23797a05a5bcd"}

def main():
    video,root,out,rows,lm=inputs()
    cv.setNumThreads(1)
    torch.set_num_threads(3)
    folder=out/"of3"
    folder.mkdir(exist_ok=True)
    for key,digest in DIGESTS.items():
        file=out/("of_"+key)
        if sha(file)!=digest:raise ValueError(key)
        if key.endswith(".py") and not (folder/key).exists():
            (folder/key).symlink_to(file.resolve())
    sys.path.insert(0,str(out.resolve()))
    from of3.MLT import MLT
    model=MLT()
    model.load_state_dict(torch.load(file,map_location="cpu",weights_only=True),strict=True)
    model.eval().to(memory_format=torch.channels_last)
    print("loaded",sum(p.numel() for p in model.parameters()))
    # Evaluate all profile frames plus every 10th frame, without selecting by response.
    for name,vid,track,points in [("source",video,read(root/"face/observations.jsonl"),lm),
            ("external",out/"holdout.mp4",read(out/"external.jsonl"),np.load(out/"external.npy",mmap_mode="r"))]:
        with (out/("of3_"+name+".jsonl")).open("x") as f:
            for i,(r,img) in enumerate(frames(vid,track)):
                if r.get("yaw") is None or (abs(r["yaw"])<=25 and i%10):continue
                p=points[i,:,:2]
                if not np.isfinite(p).all():continue
                x,y=p.min(0)
                w,h=p.max(0)-[x,y]
                if min(w,h)<55:continue
                crops=[]
                for pad in [0,.1]:
                    crop=img[max(0,int(y-pad*h)):int(y+(1+pad)*h),max(0,int(x-pad*w)):int(x+(1+pad)*w)]
                    crops.append(cv.resize(crop,(224,224))[:,:,::-1])
                crops.append(crops[0][:,::-1])
                a=torch.from_numpy(np.stack(crops)).float()/255
                a=(a-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])
                with torch.inference_mode():
                    _,_,resp=model(a.permute(0,3,1,2))
                rec=dict(t=r["pts"],frame=r["frame"],yaw=r["yaw"],raw=resp.tolist())
                print(json.dumps(rec,allow_nan=False),file=f)
        print(name,sha(out/("of3_"+name+".jsonl")))
if __name__=="__main__":
    main()
