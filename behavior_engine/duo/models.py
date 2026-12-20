"""Export fixed DFER video classifier and per-frame LibreFace for serial ORT execution."""
import os,sys,json
from pathlib import Path
from ..v3.store import ROOT,write,sha
sys.path.insert(0,str(ROOT/"scripts/astra"))
from tracks import frames,align,read,np
from v4 import dynamic44_probe as d

ASSETS=Path(os.getenv("KH_ASSETS","../astra-core/outputs/astra")).resolve()
S2D="ec62963d34bcd1a8a460509c4a67fbd499f16f72531c92860e9cce6595b365dc"

def export(video,out):
    import torch,onnx
    from measure import load
    from v4.au import WEIGHT_SHA256
    out=Path(out)/"models"
    out.mkdir(parents=True,exist_ok=True)
    # Use the caller's original video for the graph check. None of these crops feed events.
    import cv2 as cv
    cap=cv.VideoCapture(str(video))
    cap.set(1,19250)
    examples=[]
    for i in range(16):
        ok,img=cap.read()
        if not ok:raise IOError(i)
        examples.append(cv.resize(img[120:340,180:400],(224,224))[:,:,::-1])
    cap.release()
    seq=torch.from_numpy(np.stack(examples))
    torch.set_num_threads(3)
    class AU(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net=load(ASSETS/"weights/libreface")
            self.register_buffer("mu",torch.tensor([.485,.456,.406]))
            self.register_buffer("sd",torch.tensor([.229,.224,.225]))
        def forward(self,seq):
            return self.net(((seq.float()/255-self.mu)/self.sd).permute(0,3,1,2))
    class DFER(torch.nn.Module):
        def __init__(self):
            super().__init__()
            _,net,_=d.load_dferclip(next(ASSETS.glob("DFER-*")),ASSETS/"weights/dfer-clip/fold1.pth",3)
            self.encoder=net.image_encoder
            self.temporal=net.temporal_net
            with torch.no_grad():
                text=net.text_encoder(net.prompt_learner(),net.tokenized_prompts)
                self.register_buffer("text",(text/text.norm(dim=-1,keepdim=True)).t().contiguous())
                self.expected=net(seq.float().permute(0,3,1,2).unsqueeze(0)/255).softmax(-1)
        def forward(self,x):
            image=self.encoder(x.float().permute(0,3,1,2)/255)
            y=self.temporal(image.reshape(1,16,-1))
            return (((y/y.norm(dim=-1,keepdim=True))@self.text)/.01).softmax(-1)
    for name,cls,digest in [("au",AU,WEIGHT_SHA256),("dfer",DFER,d.DFERCLIP_SHA)]:
        path=out/(name+".onnx")
        meta=out/(name+".json")
        if meta.exists():
            record=json.loads(meta.read_text())
            if record["graph"]!=sha(path) or record["code"]!=sha(__file__) or record["weight"]!=digest:raise ValueError("stale model")
            continue
        net=cls().eval()
        with torch.no_grad():
            expected=net(seq)
            if name=="dfer":torch.testing.assert_close(expected,net.expected)
        torch.onnx.export(net,seq,path,opset_version=17,input_names=["rgb"],output_names=["scores"],dynamo=False,
            dynamic_axes={"rgb":{0:"n"},"scores":{0:"n"}} if name=="au" else None)
        onnx.checker.check_model(str(path))
        write(meta,dict(graph=sha(path),weight=digest,code=sha(__file__),expected=expected.tolist()))
        print(name,sha(path))
        del net
    with (out/"reference.npy").open("wb") as f:
        np.save(f,seq.numpy())

if __name__=="__main__":
    export(*sys.argv[1:])
