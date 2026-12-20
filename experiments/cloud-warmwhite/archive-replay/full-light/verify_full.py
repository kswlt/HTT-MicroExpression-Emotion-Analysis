"""Verify full warm-white archive exports against the exact decoded source."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
from fractions import Fraction

EXPECTED_COUNT=2867
EXPECTED_FPS=30
EXPECTED_SOURCE_SHA="a257db85434baec89de427d61365c748badbb16eb82f0d1dc14aac4400f438d1"
DEFAULT_SOURCE_ROI=(504,24,1392,784)
EXPECTED_VIEWS={"landscape":(1920,1080),"portrait":(1080,1920)}
VISUAL_FRAMES=(0,547,1081,1719,1831,2403,2866)


def checked(argv):
    proc=subprocess.run(argv,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)
    if proc.stderr.strip():
        raise ValueError(f"{Path(argv[0]).name} reported a media decode error")
    return proc.stdout


def ffprobe(file,options):
    return json.loads(checked(["ffprobe","-v","error",*options,"-of","json",str(file)]))


def whole_sha(path):
    h=sha256()
    with path.open("rb") as f:
        for item in iter(lambda:f.read(1024*1024),b""):
            h.update(item)
    return h.hexdigest()


def streams(path):
    return ffprobe(path,["-show_streams","-show_data_hash","sha256"])["streams"]


def video_clock(path,st):
    frames=ffprobe(path,["-threads","2","-select_streams","v:0","-show_frames",
                         "-show_entries","frame=best_effort_timestamp,width,height"])["frames"]
    if len(frames)!=EXPECTED_COUNT:
        raise ValueError(f"{path.name}: decoded {len(frames)} frames, need {EXPECTED_COUNT}")
    if any((r["width"],r["height"])!=(st["width"],st["height"]) for r in frames):
        raise ValueError(f"{path.name}: midstream dimension change")
    tb=Fraction(st["time_base"])
    pts=[Fraction(int(r["best_effort_timestamp"]))*tb for r in frames]
    if any(p!=Fraction(i,EXPECTED_FPS) for i,p in enumerate(pts)):
        raise ValueError(f"{path.name}: output is not on the exact original 30 fps frame clock")
    if int(st["duration_ts"])*tb!=Fraction(EXPECTED_COUNT,EXPECTED_FPS):
        raise ValueError(f"{path.name}: duration was trimmed or extended")
    return pts


def audio_packets(path,st):
    if st["codec_name"]!="aac" or not st.get("extradata_hash"):
        raise ValueError(f"{path.name}: expected AAC and available codec configuration hash")
    packets=ffprobe(path,["-select_streams","a:0","-show_packets","-show_data_hash","sha256",
                          "-show_entries","packet=pts,dts,duration,size,data_hash,flags:packet_side_data=side_data_type,skip_samples,discard_padding,skip_reason,discard_reason"])["packets"]
    if len(packets)!=4481 or any(not p.get("data_hash") for p in packets):
        raise ValueError(f"{path.name}: incomplete AAC packet hashes, expected 4481 packets")
    aclk=Fraction(st["time_base"])
    exact=({"pts":str(aclk*int(p["pts"])),"dts":str(aclk*int(p["dts"])),
            "duration":str(aclk*int(p["duration"])),"size":int(p["size"]),"hash":p["data_hash"],
            "flags":p.get("flags"),"side":p.get("side_data_list",[])} for p in packets)
    normalized=list(exact)
    stream_identity={k:st.get(k) for k in ("codec_name","profile","sample_rate","channels","channel_layout","extradata_hash")}
    stream_identity["start_us"]=round(float(st["start_time"])*1_000_000)
    stream_identity["duration"]=str(Fraction(st["duration_ts"])*aclk)
    return normalized,stream_identity


def aggregate(value):
    return sha256(json.dumps(value,sort_keys=True,ensure_ascii=True,separators=(",",":")).encode()).hexdigest()


def rgb_clip(path,n,roi):
    x,y,w,h=roi
    seek=max(Fraction(0),Fraction(4*n-1,4*EXPECTED_FPS))
    raw=checked(["ffmpeg","-v","error","-nostdin","-threads","2","-ss",f"{float(seek):.9f}",
                 "-i",str(path),"-map","0:v:0","-filter_threads","1",
                 "-vf",f"crop={w}:{h}:{x}:{y}:exact=1,scale=320:180:flags=bilinear,format=rgb24",
                 "-an","-frames:v","1","-threads","1","-f","rawvideo","pipe:"])
    if len(raw)!=320*180*3:
        raise ValueError(f"{path.name}: visual frame {n} did not decode")
    return raw


def image_diff(a,b):
    mae,above=0,0
    # Sample only the inner image; ignore rim rounding / corner time stamp.
    count=0
    for y in range(18,160):
        left=(y*320+24)*3
        right=(y*320+296)*3
        for s,v in zip(a[left:right],b[left:right]):
            d=abs(s-v)
            above+=int(d>42)
            mae+=d
            count+=1
    return round(mae/count,3),round(above/count,6)


def verify(args):
    sh=whole_sha(args.source)
    if sh!=EXPECTED_SOURCE_SHA:
        raise ValueError("Reference source does not match the archived Huang clip")
    src=streams(args.source)
    if len(src)!=2 or src[0]["codec_type"]!="video" or src[1]["codec_type"]!="audio":
        raise ValueError("Reference archive has unexpected streams")
    reference_pts=video_clock(args.source,src[0])
    reference_audio,reference_audio_codec=audio_packets(args.source,src[1])
    roi=args.source_roi
    reference_images={i:rgb_clip(args.source,i,roi) for i in VISUAL_FRAMES}
    detail={}
    for kind,path,view in (("landscape",args.landscape,args.landscape_view),
                           ("portrait",args.portrait,args.portrait_view)):
        st=streams(path)
        if len(st)!=2 or st[0]["codec_type"]!="video" or st[1]["codec_type"]!="audio":
            raise ValueError(f"{path.name}: expected one video plus one audio stream")
        width,height=EXPECTED_VIEWS[kind]
        if (st[0]["width"],st[0]["height"])!=(width,height):
            raise ValueError(f"{path.name}: incorrect output dimensions")
        x,y,w,h=view
        if min(x,y)<0 or min(w,h)<32 or x+w>width or y+h>height or abs(w/h-roi[2]/roi[3])>.04:
            raise ValueError(f"{path.name}: invalid crop rectangle for visual comparison")
        if video_clock(path,st[0])!=reference_pts:
            raise ValueError(f"{path.name}: decoded frame clock differs from source")
        packets,codec=audio_packets(path,st[1])
        if packets!=reference_audio or codec!=reference_audio_codec:
            summary={"packets_equal":packets==reference_audio,"codec_equal":codec==reference_audio_codec,
                     "packet_payload_equal":[p["hash"] for p in packets]==[p["hash"] for p in reference_audio],
                     "output_audio_stream":codec}
            raise ValueError(f"{path.name}: original AAC bitstream/clock was not preserved: {summary}")
        visual={}
        for n in VISUAL_FRAMES:
            mae,bad=image_diff(reference_images[n],rgb_clip(path,n,view))
            if mae>args.max_mae or bad>.26:
                raise ValueError(f"{path.name}: frame {n} ROI looks different (MAE {mae}, large errors {bad})")
            visual[str(n)]={"source_time_s":float(Fraction(n,EXPECTED_FPS)),"inner_rgb_pixel_mae":mae,
                            "fraction_channel_error_gt_42":bad}
        detail[kind]={"file":path.name,"container_sha256":whole_sha(path),
                      "byte_count":path.stat().st_size,"output_dimensions":[width,height],
                      "visible_source_view_xywh":view,"decoded_frames":EXPECTED_COUNT,
                      "video_pts_exact":True,"original_aac_payload_clock_and_extradata_exact":True,
                      "sampled_source_view_match":visual}
    return {"passed":True,"source_container_sha256":sh,"source_crop_xywh":roi,
            "duration_s":float(Fraction(EXPECTED_COUNT,EXPECTED_FPS)),"video_rate":"30/1",
            "original_audio_aac_packet_count":len(reference_audio),
            "original_audio_normalized_packet_manifest_sha256":aggregate(reference_audio),
            "original_audio_codec_and_clock":reference_audio_codec,"results":detail,
            "visual_check_limit":"ROI checks cover representative frames; they are not expression-model validation."}


def xywh(s):
    try:
        vals=tuple(int(a) for a in s.split(","))
    except ValueError:
        vals=()
    if len(vals)!=4:
        raise argparse.ArgumentTypeError("expected x,y,width,height")
    return vals


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","landscape","portrait","json-output"):
        p.add_argument("--"+key,type=Path,required=(key!="json-output"))
    p.add_argument("--source-roi",type=xywh,default=DEFAULT_SOURCE_ROI)
    p.add_argument("--landscape-view",type=xywh,required=True)
    p.add_argument("--portrait-view",type=xywh,required=True)
    p.add_argument("--max-mae",type=float,default=22)
    args=p.parse_args(argv)
    try:
        if not math.isfinite(args.max_mae) or args.max_mae<=0:
            raise ValueError("Invalid comparison threshold")
        report=verify(args)
    except (ValueError,KeyError,OSError,subprocess.CalledProcessError) as e:
        report={"passed":False,"reason":str(e)}
    out=json.dumps(report,ensure_ascii=False,indent=2)+"\n"
    if args.json_output:
        with args.json_output.open("x",encoding="utf-8") as f:
            f.write(out)
    print(out,end="")
    return 0 if report["passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
