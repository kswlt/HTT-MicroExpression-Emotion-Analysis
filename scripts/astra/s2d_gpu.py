"""GPU temporal model experiment. Check actual outputs against native CPU, no silent fallback."""
import time,json,subprocess
import onnxruntime as rt
from tracks import inputs,read,frames,align,gate,cv,np,sha,save
from v4.dynamic44_probe import LABELS

def main():
    video,root,out,rows,lm=inputs()
    cv.setNumThreads(1)
    reference=read(out/"s2d_sampling.jsonl")
    specs=read(out/"dfer_sampling.jsonl")
    need={i for s in specs for i in s["ids"] if not s["missing"]}
    images={}
    for row,img in frames(video,rows):
        if row["frame"] in need:
            assert gate(row)=="eligible"
            images[row["frame"]]=align(img,lm[row["landmark_index"]],"ls5")[0]
    cfg=rt.SessionOptions()
    cfg.intra_op_num_threads=2
    cfg.enable_profiling=True
    cfg.profile_file_prefix=str(out/"ort_ops")
    rt.preload_dlls(directory="")
    net=rt.InferenceSession(str(out/"s2d.onnx"),cfg,providers=[("CUDAExecutionProvider",{"use_tf32":"0"}),"CPUExecutionProvider"])
    if net.get_providers()[0]!="CUDAExecutionProvider":raise RuntimeError(net.get_providers())
    net.disable_fallback()
    print(rt.__version__,net.get_providers(),sha(out/"s2d.onnx"))
    def forward(seq):
        start=time.monotonic()
        p=net.run(None,{"rgb16":np.ascontiguousarray(seq)})[0].reshape(-1)
        if len(p)!=7 or not np.isfinite(p).all() or abs(p.sum()-1)>1e-5: raise ValueError(p)
        return dict(top_class=LABELS[int(p.argmax())],scores=dict(zip(LABELS,p.tolist())),elapsed_s=time.monotonic()-start)
    errors=[]
    with (out/"s2d_fp32.jsonl").open("x") as f:
        for j,s in enumerate(specs):
            rec={k:s[k] for k in ("group","t","stride","ids","missing")}
            if not rec["missing"]:
                seq=np.stack([images[i] for i in s["ids"]])
                rec.update(forward(seq))
                if j<len(reference):
                    assert reference[j]["ids"]==s["ids"]
                    errors.append(max(abs(rec["scores"][k]-reference[j]["scores"][k]) for k in LABELS))
                    if max(errors)>1e-4: raise ValueError("CPU/GPU mismatch",max(errors))
                if s["stride"]==1:
                    rec["reverse"]=forward(seq[::-1])
                    rec["frozen"]=forward(np.repeat(seq[8:9],16,axis=0))
            if j==0:
                path=net.end_profiling()
                from collections import Counter
                ops=Counter(x["args"].get("provider") for x in json.load(open(path)) if x["cat"]=="Node")
                print("first graph nodes",ops)
                if not ops["CUDAExecutionProvider"]: raise RuntimeError("no GPU kernels")
            print(rec["t"],rec["stride"],rec.get("top_class"))
            print(json.dumps(rec,allow_nan=False),file=f,flush=True)
    print("paired",len(errors),"max error",max(errors))
    save(out/"gpu_parity.json",dict(graph=sha(out/"s2d.onnx"),nodes=dict(ops),errors=errors))
if __name__=="__main__":
    _,_,out,_,_=inputs()
    with (out/"s2d_fp32.csv").open("x") as fp,subprocess.Popen(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits","--loop-ms=120"],stdout=fp) as mon:
        try:main()
        finally:mon.terminate()
