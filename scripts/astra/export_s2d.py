"""Frozen fixed shape for this checkpoint, including MobileFaceNet and preprocessing."""
from tracks import inputs,sha,cv,frames,align,read,np
import sys
from v4 import dynamic44_probe as d

def main():
    video,root,out,rows,lm=inputs()
    sys.path.insert(0,str(out/"s2d_deps"))
    import onnx
    torch,model,aux=d.load_model(next(out.glob("S2D-*")).resolve(),out/"weights/s2d.pth",3)
    class Graph(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model=model
            self.aux=aux
            self.register_buffer("mean",torch.tensor([.485,.456,.406]).reshape(1,3,1,1,1))
            self.register_buffer("std",torch.tensor([.229,.224,.225]).reshape(1,3,1,1,1))
        def forward(self,seq):
            x=seq.float().permute(3,0,1,2).unsqueeze(0)/255
            x=(x-self.mean)/self.std
            return self.model(x,self.aux(x))[0].softmax(-1)
    ids=read(out/"s2d_sampling.jsonl")[0]["ids"]
    seq=[align(img,lm[r["landmark_index"]],"ls5")[0] for r,img in frames(video,rows[ids[0]-rows[0]["frame"]:ids[-1]-rows[0]["frame"]+1])]
    dest=out/"s2d.onnx"
    if dest.exists():raise FileExistsError(dest)
    torch.onnx.export(Graph().eval(),torch.from_numpy(np.stack(seq)),dest,opset_version=17,
                      input_names=["rgb16"],output_names=["scores"],dynamo=False)
    onnx.checker.check_model(str(dest))
    print(sha(dest))
if __name__=="__main__":
    main()
