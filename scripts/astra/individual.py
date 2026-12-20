"""One full camera frame per query, blind to the temporal detector."""
import json
from tracks import inputs,frames,cv
from local_vl import server
from blind import IDS

PROMPT="""图中三人。按画面从左到右，分别回答三个独立问题。
左边人物有手举到耳侧或头发旁吗？中间人物正在明显低头吗？右边人物的头明显向中间人物肩膀俯靠吗？
每项填 是、否 或 不清。仅输出 JSON，键为 left、middle、right。"""

if __name__=="__main__":
    video,_,out,rows,_=inputs()
    ids=sorted(set(IDS+[20050,20125,20160,20200,20210,20250,20310]))
    with server(out,"individual") as ask,(out/"individual.jsonl").open("x") as fp:
        for row,img in frames(video,rows):
            if row["frame"] in ids:
                resp=ask(PROMPT,[img])
                print(row["pts"],resp["text"])
                print(json.dumps(dict(frame=row["frame"],pts=row["pts"],**resp),ensure_ascii=False),file=fp,flush=True)
