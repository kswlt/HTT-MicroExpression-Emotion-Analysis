"""Reviewed two-person edit. Times are original CFR frame indices."""
import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import subprocess

import cv2
from PIL import Image, ImageDraw, ImageFont

INK = "#231935"
PURPLE = "#6642bb"


def clock(frame):
    minutes, rest = divmod(frame, 1500)
    return f"{minutes:02}:{rest // 25:02}.{rest % 25 * 4:02}"


@lru_cache(None)
def font(size, bold):
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc",
                              size, index=2)


def label(draw, x, y, text, size, color=INK, bold=True, width=650):
    face = font(size, bold)
    if draw.textlength(text, face) > min(width, draw.im.size[0]-x):
        raise ValueError(text)
    draw.text((x, y), text, color, face, anchor="lm")


def panel(scene, names, still):
    _, title, left, middle, note, detail = scene
    page = Image.new("RGB", (720, 1280), "#f3efff")
    d = ImageDraw.Draw(page)
    label(d, 30, 39, "双人回看    /    原片时间", 23, PURPLE)
    label(d, 27, 103, title, 48)
    for x, name, lines, color in zip((22, 369), names, (left, middle), (PURPLE, "#196966")):
        d.rounded_rectangle((x, 807, x+329, 1012), 24, "white")
        label(d, x+20, 846, name, 27, color, width=290)
        label(d, x+20, 911, lines[0], 37, width=290)
        label(d, x+20, 968, lines[1], 28, INK, False, 290)
    d.rounded_rectangle((22, 1032, 698, 1246), 24, "#362556")
    x = 46
    if still is not None:
        page.paste(still, (38, 1051))
        x = 273
    label(d, x, 1081, note, 26, "#d4c4ff")
    for i, line in enumerate(detail):
        label(d, x, 1144+i*51, line, 32, "white", False, 679-x)
    return page


def landscape_panel(scene, names, still):
    _, title, left, middle, note, detail = scene
    page = Image.new("RGB", (1600, 900), "#f3efff")
    d = ImageDraw.Draw(page)
    label(d, 1243, 55, "双人回看   /   原片时间", 26, PURPLE)
    label(d, 1241, 138, title, 46, width=345)
    for y, name, lines, color in zip((275, 578), names, (left, middle), (PURPLE, "#196966")):
        d.rounded_rectangle((1236, y, 1580, y+280), 26, "white")
        label(d, 1262, y+54, name, 32, color)
        d.line((1262, y+98, 1555, y+98), "#e9e4f5", 2)
        label(d, 1262, y+152, lines[0], 44, width=295)
        label(d, 1262, y+222, lines[1], 35, INK, False, 295)
    d.rounded_rectangle((18, 702, 1216, 882), 24, "#362556")
    if still is not None:
        page.paste(still, (40, 717))
        label(d, 251, 790, note, 30, "#d4c4ff")
    else:
        label(d, 53, 790, note, 31, "#d4c4ff")
    d.line((565, 741, 565, 842), "#8877ac", 2)
    for i, line in enumerate(detail):
        label(d, 598, 758+i*65, line, 36, "white", False, 610)
    return page


def main(argv):
    parser = argparse.ArgumentParser(prog="behavior-engine mobile")
    for arg in ("source", "plan", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--landscape", action="store_true")
    opt = parser.parse_args(argv)
    plan = json.loads(opt.plan.read_text())
    with opt.source.open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1048576), b""):
            digest.update(chunk)
    if digest.hexdigest() != plan["sha256"]:
        raise ValueError("原片不匹配")
    cap = cv2.VideoCapture(str(opt.source))
    scenes = plan["scenes"]
    start, end = scenes[0][0], plan["end"]
    frames = [s[0] for s in scenes] + [end]
    if frames != sorted(set(frames)) or cap.get(cv2.CAP_PROP_FPS) != 25:
        raise ValueError("时间轴无效")
    opt.output.parent.mkdir(exist_ok=True, parents=True)
    cmd = ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "1600x900" if opt.landscape else "720x1280", "-r", "25", "-i", "-", "-ss", str(start/25),
           "-t", str((end-start)/25), "-i", str(opt.source), "-map", "0:v", "-map", "1:a:0",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-maxrate", "6M",
           "-bufsize", "6M", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
           "-movflags", "+faststart", str(opt.output)]
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    render = landscape_panel if opt.landscape else panel
    still = None
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for scene, stop in zip(scenes, frames[1:]):
            for n in range(scene[0], stop):
                ok, raw = cap.read()
                if not ok:
                    raise EOFError(clock(n))
                if n == plan["detail_frame"]:
                    still = Image.fromarray(raw[242:392, 385:568, ::-1])
                    if not opt.landscape:
                        still = still.resize((214, 176))
                if n == scene[0]:
                    base = render(scene, plan["names"], still if n < plan["detail_end"] else None)
                page = base.copy()
                if opt.landscape:
                    label(ImageDraw.Draw(page), 1243, 215, clock(n), 41, PURPLE)
                    view = cv2.resize(raw, (1216, 684), interpolation=cv2.INTER_AREA)
                    page.paste(Image.fromarray(view[:, :, ::-1]), (0, 0))
                else:
                    label(ImageDraw.Draw(page), 529, 47, clock(n), 34, PURPLE)
                    page.paste(Image.fromarray(cv2.resize(raw[:, 52:862], (720, 640),
                                                         interpolation=cv2.INTER_AREA)[:, :, ::-1]), (0, 146))
                proc.stdin.write(page.tobytes())
    cap.release()
    return proc.returncode
