"""Diagnostic only. Blurred eyes are out of distribution, never used as film scores."""
from .hse54 import config,load_net,crop,infer,V5Data,out_dir,cv,np,json

def run():
    c=config();d=V5Data(c);net,_=load_net()
    def score(im):
        return np.round(50*(infer(net,im)+infer(net,cv.flip(im,1))),2).tolist()
    rows={}
    for i in [1227,1270,1295,1309,1315,1330,1354,2368,2404]:
        im=d.still(i);p=d.xyz[i]
        result={str(k):score(crop(im,p,k)) for k in [1.,1.08,1.16]}
        tile=crop(im,p)
        a=p[:468,:2].min(0);b=p[:468,:2].max(0)
        xy=((p[:,:2]-(a+b)/2)*260/(max(b-a)*1.08)+130).astype(int)
        mask=np.zeros((260,260),np.uint8)
        for idx in (33,263):
            other=133 if idx==33 else 362
            cv.ellipse(mask,tuple((xy[idx]+xy[other])//2),(35,18),0,0,360,255,-1)
        alpha=cv.GaussianBlur(mask,(25,25),6)[:,:,None]/255
        result['eye_blur']=score((tile*(1-alpha)+cv.GaussianBlur(tile,(59,59),18)*alpha).astype('uint8'))
        assert np.allclose(result['1.08'],100*d.fer_raw[i],atol=.01)
        rows[i]=result
        print(i,[(round(x[3],1),round(x[5],1)) for x in result.values()])
    (out_dir(c)/'probe.json').write_text(json.dumps(rows,indent=1),encoding='utf8')
if __name__=='__main__':run()
