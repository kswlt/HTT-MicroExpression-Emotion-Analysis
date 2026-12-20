"""Order reversal control, no AU or ASR in prompt."""
import json
from tracks import inputs,frames,cv
from local_vl import server

IDS=[20100,20150,20180,20220,20260,20290]
QUESTION="按图片输入顺序编号1到6。左边的人手在自己头发旁是哪几帧？中间的人低头是哪几帧？最右的人明显侧身俯向中间是哪几帧？只报编号，看不清写未知，不解释。"

if __name__=="__main__":
    video,_,out,rows,_=inputs()
    with server(out,"blind") as ask:
        images=[cv.resize(img,(512,288)) for r,img in frames(video,rows[840:1041]) if r["frame"] in IDS]
        assert len(images)==6
        with (out/"blind.jsonl").open("x") as f:
            for arr in [images,images[::-1]]:
                print(json.dumps(ask(QUESTION,arr),ensure_ascii=False),file=f,flush=True)
