"""Fixed 5s grid on a different person's 12Hz video. Never recalibrate a model here."""
import sys,json
from tracks import inputs,np,cv,frames,read,sha,align
from v4 import dynamic44_probe as d

def main():
    _,_,out,_,_=inputs()
    mode=sys.argv[4]
    video=out/"holdout.mp4"
    assert sha(video)=="e9290821ac0e0a186e8f5cae5e3b56e8062921642d46a5f65f1ca5b311811fc5"
    rr=read(out/"external.jsonl")
    track=read(out/"intel_profile.jsonl")
    lm=np.load(out/"external.npy",mmap_mode="r")
    cv.setNumThreads(1)
    if mode=="s2d":
        import onnxruntime as rt
        rt.preload_dlls(directory="")
        assert sha(out/"s2d.onnx")==json.loads((out/"gpu_parity.json").read_text())["graph"]
        net=rt.InferenceSession(str(out/"s2d.onnx"),providers=[("CUDAExecutionProvider",{"use_tf32":"0"}),"CPUExecutionProvider"])
        assert net.get_providers()[0]=="CUDAExecutionProvider"
        net.disable_fallback()
    elif mode=="dfer":
        torch,model,_=d.load_dferclip(next(out.glob("DFER-*")).resolve(),out/"weights/dfer-clip/fold1.pth",4)
    else:raise ValueError(mode)
    sheet=[]
    resume=int(sys.argv[5]) if len(sys.argv)>5 else 0
    dest=out/("holdout_"+mode+("_"+str(resume) if resume else "")+".jsonl")
    with dest.open("x") as f:
        for r,im in frames(video,rr):
            i=r["frame"]
            if i<resume*60: continue
            if i%60==0:
                crops=[]
                miss=[]
            if i%60>=16:continue
            if not r["valid"] or max(abs(r[k]) for k in ("pitch","yaw","roll"))>25 or "old" not in track[i]:
                miss.append(i)
            else:
                crops.append(align(im,lm[i],"ls5")[0])
            if i%60!=15:continue
            rec=dict(frame=i-15,missing=miss)
            if not miss:
                seq=np.stack(crops)
                if mode=="s2d":
                    prob=net.run(None,{"rgb16":seq})[0].reshape(-1)
                    rec.update(top_class=d.LABELS[int(prob.argmax())],scores=dict(zip(d.LABELS,prob.tolist())))
                else:
                    rec.update(d.forward(torch,model,None,seq))
                rec.update(AU12=float(np.median([np.clip(x["old"][6]*5,0,5) for x in track[i-15:i+1]])),
                           smile=float(np.median([x["smile"] for x in rr[i-15:i+1]])))
                strip=np.hstack([cv.resize(c[:,:,::-1],(70,70)) for c in seq[::5]])
                cv.putText(strip,str(i-15),(1,67),0,.45,(0,255,255),1)
                sheet.append(strip)
            print(json.dumps(rec),file=f,flush=True)
            print(i-15,rec.get("top_class"),len(miss))
    if mode=="s2d":cv.imwrite(str(out/"holdout_grid.jpg"),np.vstack(sheet))

if __name__=="__main__":
    main()
