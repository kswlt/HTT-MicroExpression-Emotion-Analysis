"""Build a local comparison viewer without copying the historical movie."""
import csv
import json
import os
import sys
from pathlib import Path
from html import escape
from urllib.parse import quote

root,old=map(Path,sys.argv[1:])
meta=json.loads((root/"source.json").read_text())
lo,hi=meta["windows"][0]
start=lo/meta["fps"]
url=quote(os.path.relpath(old.resolve(),root.resolve()))
html=f'''<!doctype html><html lang="zh"><meta charset="utf-8">
<title>同帧复核 · V2 与 V3</title>
<style>body{{background:#f6f4fc;color:#372d50;font:18px/1.7 sans-serif;margin:3%}}
main{{display:grid;grid-template-columns:1fr 1fr;gap:15px}}video{{width:100%;background:#222}}
button{{cursor:pointer;background:white;border:1px solid #d2c5ef;border-radius:8px;padding:9px;color:#573596;margin:4px}}
a{{color:#714dbe}}section{{padding:15px;background:white;margin-top:18px}}</style>
<h2>左侧人物同帧复核 · V2 / V3</h2>
<p>点击双路播放，左侧静音。按钮使用原片时码。自动转录和候选均待复核。</p>
<p><button id="toggle" onclick="togglePair()">双路播放</button>　<a href="stage4/V3.mp4">直接播放 V3</a>　<span id="state" role="status"></span></p><main><div>V2 · 原成片<video id="old" muted preload="auto" src="{url}#t={start}"></video></div>
<div>V3 · 选段<video id="now" controls preload="auto" src="stage4/V3.mp4"></video></div></main>
<script>
const v=document.getElementById("now"),o=document.getElementById("old"),s={start};
const statusText=document.getElementById("state");
function sync(tolerance=.012){{
 if(o.readyState && !o.seeking && Math.abs(o.currentTime-s-v.currentTime)>tolerance) o.currentTime=s+v.currentTime;
}}
function togglePair(){{
 if(!v.paused){{v.pause();o.pause();return}}
 sync();o.muted=true;
 Promise.all([v.play(),o.play()]).then(()=>{{statusText.textContent=""}}).catch(err=>{{
   if(err.name!="AbortError")statusText.textContent="未能双路播放，可用时码按钮定位。"+err.name;
 }});
}}
function follow(){{
 if(v.paused || v.seeking || !o.paused) return;
 o.muted=true;
 o.playbackRate=v.playbackRate;
 o.play().then(()=>{{statusText.textContent=""}}).catch(err=>{{
  if(!v.paused)statusText.textContent="左侧播放被暂停，可用时码按钮对照。"+err.name;
 }});
}}
o.onerror=v.onerror=()=>{{statusText.textContent="加载失败，请使用本机支持 H.264 的播放器。"}};
function jump(t){{v.pause();v.currentTime=t-s; o.currentTime=t}}
v.onseeked=()=>{{sync();follow()}};v.onplaying=()=>{{document.getElementById("toggle").textContent="暂停";follow()}};
v.onratechange=()=>{{o.playbackRate=v.playbackRate}};
v.onpause=()=>{{document.getElementById("toggle").textContent="双路播放";o.pause();sync()}};
v.onwaiting=()=>o.pause();
v.ontimeupdate=()=>{{if(!v.paused && !v.seeking)sync(.08)}};
</script>'''
for r in csv.DictReader((Path(__file__).resolve().parents[1]/"audit_v3/review.tsv").open(),delimiter="\t"):
    t=float(r["pts"])
    if start<=t<hi/meta["fps"]:
        html+=f'<button onclick="jump({t})">{int(t//60):02}:{t%60:05.2f}</button>'
html+='<p><a href="audio/zh.srt">原片时码字幕</a> · <a href="stage3/review_queue/pending/">复核任务</a></p>'
for line in (root/"stage3/assessments.jsonl").open():
    r=json.loads(line)
    if r["role"]!="candidate" and r["status"]!="pending":
        continue
    html+='<section>'+escape(r["observation"])+'　'
    for key,name in zip(("onset","apex","offset"),("起","峰","末")):
        f=r["evidence"][key]
        html+=f'<button onclick="jump({f["pts"]})">{name} {f["pts"]:.2f}</button><a href="{f["uri"]}">帧</a> '
    html+='<br>'+escape(" · ".join(r["counter_evidence"]))+'</section>'
(root/"compare.html").write_text(html+"</html>")
