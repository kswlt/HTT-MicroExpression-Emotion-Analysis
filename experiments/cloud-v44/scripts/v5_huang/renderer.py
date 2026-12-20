"""Render the Huang Tingting V5 short (same 2867-frame / 95.57 s V3 cut, new V5 action-first UI)."""
import argparse
import bisect
import functools
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.io import wavfile

from .config import ROOT, load_all, pub_dir
from .data import HuangData


def rgb(a):
    return tuple(bytes.fromhex(a[1:]))


def bgr(a):
    return rgb(a)[::-1]


def arr(im):
    return cv.cvtColor(np.asarray(im), cv.COLOR_RGB2BGR)


def compose(dst, src, x, y):
    h, w = src.shape[:2]
    crop = dst[y:y + h, x:x + w]
    if src.shape[2] == 3:
        crop[:] = src
    else:
        blend = src[:, :, 3:4].astype("float32") / 255
        crop[:] = (1 - blend) * crop + blend * src[:, :, :3]


def plate(w, h, col):
    p = Image.new("RGB", (w, h), col)
    return p, ImageDraw.Draw(p)


def smooth(u):
    u = min(1, max(0, u))
    return u * u * (3 - 2 * u)


def clock(i):
    return f"{i // 1800:02d}:{i // 30 % 60:02d}.{int((i % 30) * 1000 / 30):03d}"


def save_jpg(path, im, quality=96):
    ok, buf = cv.imencode(".jpg", im, [1, quality])
    if not ok:
        raise IOError(path)
    Path(path).write_bytes(buf.tobytes())


class Renderer:
    def __init__(self, cfg=None):
        self.cfg = cfg or load_all()
        self.data = HuangData(self.cfg)
        self.out = ROOT / self.cfg["analysis"]["output_dir"]
        self.timeline = json.loads((self.out / "timeline.json").read_text(encoding="utf-8"))
        self.events = json.loads((self.out / "events.json").read_text(encoding="utf-8"))
        self.colors = self.cfg["colors"]; self.layout = self.cfg["layout"]; self.typo = self.cfg["typography"]
        self.render_cfg = self.cfg["rendering"]
        self.fps = int(self.timeline["fps"])
        self.N = int(self.timeline["total_frames"])
        self.frames = self.timeline["frames"]
        self.mode = self.render_cfg.get("action_mode", "hybrid")
        self.beats = self.timeline["beats"]; self.cards = self.timeline["cards"]
        self.beat_ns = [b["n"] for b in self.beats]; self.card_ns = [c["n"] for c in self.cards]
        self.a = self.data.a; self.scores = self.data.fer_display
        # waveform from the accepted V3 film audio (actual output mix)
        wavp = ROOT / "tmp" / "v5_huang" / "v3_audio.wav"
        if not wavp.exists():
            wavp.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(ROOT / self.cfg["analysis"]["legacy_audio"]),
                            "-vn", "-ac", "1", "-ar", "48000", "-c:a", "pcm_s16le", str(wavp)], check=True)
        sr, wave = wavfile.read(wavp)
        wave = wave.astype(float) / 32768.0
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        wave = np.pad(wave, (0, max(0, self.N * 1600 - len(wave))))[: self.N * 1600]
        self.amp = np.minimum(1.0, np.sqrt(np.mean(wave.reshape(-1, 800) ** 2, axis=1)) / 0.35) ** 0.77
        self._still = {}
        self.V = cv.VideoCapture(str(ROOT / self.cfg["analysis"]["data_dir"] / "source.mp4"))
        self.last_i = -1; self.last_im = None; self.detail_i = -1; self.detail = None

    @functools.lru_cache(None)
    def font(self, size, wt=500, kind="s"):
        if kind == "m":
            return ImageFont.truetype(self.typo["mono"], size)
        f = ImageFont.truetype(self.typo["sans"], size)
        f.set_variation_by_axes([wt])
        return f

    def text(self, d, x, y, s, size, fill="#ffffff", wt=500, kind="s", pos="lm", width=None, stroke=0):
        f = self.font(size, wt, kind)
        while width and f.getlength(s) > width:
            size -= 1
            f = self.font(size, wt, kind)
        d.text((x, y), s, font=f, fill=fill, anchor=pos, stroke_width=stroke, stroke_fill="#100f11")

    def still(self, i):
        i = int(i)
        if i not in self._still:
            cap = cv.VideoCapture(str(ROOT / self.cfg["analysis"]["data_dir"] / "source.mp4"))
            cap.set(cv.CAP_PROP_POS_FRAMES, i)
            ok, im = cap.read(); cap.release()
            if not ok:
                raise IOError(i)
            self._still[i] = im
        return self._still[i]

    def read_im(self, i):
        if self.last_i != i:
            if self.last_i + 1 != i:
                self.V.set(cv.CAP_PROP_POS_FRAMES, i)
            ok, im = self.V.read()
            if not ok:
                raise IOError(f"moving frame {i}")
            self.last_i, self.last_im = i, im
        return self.last_im

    def faceparts(self, im, i):
        pts = self.data.xyz[i, :, :2]
        a, b = pts[33], pts[263]
        ang = math.degrees(math.atan2(*(b - a)[::-1]))
        eyes = (a + b) * 0.5; mouth = (pts[61] + pts[291]) * 0.5
        out = []
        for ctr, length in [(eyes, max(144, np.linalg.norm(b - a) * 1.64)), (mouth, max(119, np.linalg.norm(pts[61] - pts[291]) * 2.38))]:
            mat = cv.getRotationMatrix2D(tuple(ctr), ang, 330 / length)
            mat[:, 2] += np.array([165, 68]) - ctr
            out.append(cv.warpAffine(im, mat, (330, 136), flags=cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE))
        return out

    def label(self, s, size=25, color="#ffffff", bg="#111a21"):
        f = self.font(size, 600); w = round(f.getlength(s)) + 36; h = size + 24
        p = Image.new("RGBA", (w, h)); d = ImageDraw.Draw(p)
        d.rounded_rectangle((0, 0, w - 1, h - 1), radius=10, fill=rgb(bg) + (226,))
        self.text(d, w // 2, h // 2 - 2, s, size, color, 600, "s", "mm")
        return cv.cvtColor(np.asarray(p), cv.COLOR_RGBA2BGRA)

    def badge(self, s):
        p, d = plate(200, 46, self.colors["white"])
        self.text(d, 198, 21, s, self.typo["sizes"]["badge"], self.colors["muted"], 520, "s", "rm")
        return arr(p)

    def num(self, s, color=None):
        p, d = plate(126, 48, self.colors["white"])
        self.text(d, 121, 23, s, self.typo["sizes"]["action_value"], color or self.colors["ink"], 550, "m", "rm")
        return arr(p)

    def graphlab(self, t, value, status=""):
        p, d = plate(222, 46, self.colors["paper"])
        col = self.colors["lilac"] if t == 0 else self.colors["pink"]
        self.text(d, 1, 21, ["闭眼", "嘴角上提"][t], 27, col, 710)
        self.text(d, 215, 22, status if status else f"{value / 100:.2f}", 23 if status else 33, self.colors["ink"], 550, "s" if status else "m", "rm")
        return arr(p)

    @functools.lru_cache(None)
    def template(self, mode):
        c = self.colors; L = self.layout
        p, d = plate(L["width"], L["height"], c["paper"])
        d.rounded_rectangle(tuple(L["left_panel"]), radius=26, fill=c["white"])
        if mode == "fer":
            head, sub = "表情分布（FER）", "百分比为七类表情模型分类得分"
            labels = ["中性", "喜悦", "惊讶", "悲伤", "愤怒", "恐惧", "厌恶"]
        else:
            head, sub = "动作指标", "0–100 动作强度（系数×100）"
            labels = ["嘴角上提", "眼周收紧", "双唇压紧", "闭眼", "下颌张开", "眉间收缩", "左右差异"]
            cols = [c["pink"], c["lilac"], "#b06a2e", c["lilac"], c["teal"], c["wine"], "#9265c2"]
        self.text(d, 55, L["header_y"], head, self.typo["sizes"]["section"], c["ink"], 775)
        self.text(d, 54, 405, sub, 21, c["muted"], 450)
        d.line((56, 420, 448, 420), c["line"], 2)
        for row, t in enumerate(labels):
            y = L["rows_y"][row]
            self.text(d, 55, y - 1, t, self.typo["sizes"]["action_label"], c["ink"], 580)
            d.rounded_rectangle((L["bar_x"][0], y - 8, L["bar_x"][1], y + 8), radius=8, fill=c["track"])
            d.rounded_rectangle((L["bar_x"][0], y - 8, L["bar_x"][0] + 3, y + 8), radius=2, fill="#d8d0de")
        d.line((56, 806, 448, 806), c["line"], 2)
        if mode == "hybrid":
            self.text(d, 54, 824, "FER 参考 · 七类外观分类", 22, c["muted"], 450)
            self.text(d, 54, 894, "仅作参考，不作为主标签", 20, c["muted"], 450)
        elif mode == "actions":
            self.text(d, 54, 842, "动作模式", 24, c["muted"], 520); self.text(d, 54, 884, "未显示 FER 分类分", 21, c["muted"], 450)
        else:
            self.text(d, 54, 842, "此模式只显示 FER 分类参考", 22, c["muted"], 450); self.text(d, 54, 884, "不显示动作条", 21, c["muted"], 450)
        d.line((56, 908, 448, 908), c["line"], 2)
        self.text(d, 54, L["brow_y"], "抬眉", 27, c["lilac"], 710)
        d.line((141, L["brow_base"], 335, L["brow_base"]), c["line"], 2)
        f1 = "黄婷婷｜动作强度=系数×100" if mode != "fer" else "黄婷婷｜百分比仅为表情分类得分"
        f2 = "观感为解读，非心理测量" if mode != "fer" else "情绪为解读，无法测量内心"
        self.text(d, 54, L["footer_y"][0], f1, 23, c["muted"], 450)
        self.text(d, 54, L["footer_y"][1], f2, 23, c["muted"], 450)
        d.line((1400, 835, 1400, 1043), c["line"], 2)
        return arr(p)

    @functools.lru_cache(None)
    def copycard(self, k):
        c = self.colors; cp = self.cards[k]
        p, d = plate(887, 239, c["paper"])
        d.rounded_rectangle((0, 23, 10, 73), radius=4, fill=c["pink"])
        self.text(d, 30, 45, cp["headline"], self.typo["sizes"]["card_headline"], c["wine"], 800, "s", width=848)
        for row, s in enumerate([cp["l1"], cp["l2"]]):
            self.text(d, 2, 125 + row * 59, s, self.typo["sizes"]["card_body"], c["ink"], 570, width=876)
        return arr(p)

    def motion(self, canvas, x, y, fn, times, k, n, hold, distance):
        tile = fn(k); h, w = tile.shape[:2]; dst = canvas[y:y + h, x:x + w]
        if k and n - times[k] < hold:
            t = smooth((n - times[k] + 1) / hold); old = fn(k - 1); shift = round(h * t)
            dst[:h - shift] = old[shift:]; dst[h - shift:] = tile[:shift]
        else:
            dst[:] = tile

    @functools.lru_cache(None)
    def banner(self, beat, heading):
        c = self.colors; b = self.beats[beat]
        a, b2, b3 = c["themes"][b["theme"] % len(c["themes"])]
        y, x = np.mgrid[0:302, 0:456]
        t = np.clip((x / 455 * 0.78 + y / 301 * 0.28), 0, 1)[:, :, None]
        u = np.clip(((x / 455) ** 2.4) * (0.42 + 0.58 * y / 301), 0, 1)[:, :, None]
        bg = (1 - u) * (np.array(rgb(a)) * (1 - t) + np.array(rgb(b2)) * t) + u * np.array(rgb(b3))
        p = Image.fromarray(bg.astype("uint8")); d = ImageDraw.Draw(p, "RGBA")
        for z in range(11):
            d.arc((246 + z * 9, -114 + z * 6, 604 + z * 11, 253 - z * 2), 85, 277, fill=(255, 255, 255, 42), width=2)
        d.ellipse((33, 38, 48, 53), fill=c["white"])
        self.text(d, 63, 43, heading, 28, c["white"], 580)
        self.text(d, 30, 129, b["word"], self.typo["sizes"]["banner_word"], c["white"], 845, "serif", width=402)
        self.text(d, 33, 220, b["tell"], self.typo["sizes"]["banner_tell"], c["white"], 570, width=393)
        mask = Image.new("L", p.size); ImageDraw.Draw(mask).rounded_rectangle((0, 0, 455, 345), radius=26, fill=255)
        p.paste(c["paper"], (0, 0, 456, 302), Image.eval(mask, lambda v: 255 - v))
        return arr(p)

    def _bt(self, v):
        p, d = plate(103, 48, self.colors["white"])
        self.text(d, 102, 21, "—" if v < 0 else f"{v / 100:.2f}", 33, self.colors["ink"], 550, "m", "rm")
        return arr(p)

    def left(self, base, n, kind, i, off):
        c = self.colors; L = self.layout
        k_beat = max(0, bisect.bisect_right(self.beat_ns, n) - 1)
        qok = bool(self.data.qok[i]); valid = bool(self.data.valid[i])
        if kind == 3:
            heading = "对照回看"
        elif off:
            heading = "现场听感"
        else:
            heading = "情绪观感"
        compose(base, self.banner(k_beat, heading), 24, 24)
        for q in range(43):
            idx = max(0, n - q); a = float(self.amp[idx]); x = 440 - q * 7; hh = round(a * 18) + 1
            cv.line(base, (x, 294 - hh), (x, 294 + hh), (249, 231, 255), 3, cv.LINE_AA)
        if off:
            badge = "未入镜"
        elif not valid:
            badge = "跟踪中断"
        elif self.data.lowq[i]:
            badge = "慎读·侧脸" if abs(self.data.yaw[i]) > self.cfg["thresholds"]["quality"]["max_abs_yaw"] else "慎读·小脸"
        elif kind == 3:
            badge = "右图逐帧"
        elif kind in (1, 2, 4, 5):
            badge = "慢放逐帧"
        else:
            badge = "逐帧更新"
        compose(base, self.badge(badge), 250, 355)
        mode = self.mode
        if mode == "fer":
            order = [4, 3, 6, 5, 0, 2, 1]; cols = [c["lilac"], c["pink"], "#159282", "#497adc", "#de5151", "#9265c2", "#a56436"]
            for row, t in enumerate(order):
                y = L["rows_y"][row]
                if qok and np.isfinite(self.scores[i]).all():
                    v = max(0, min(1000, int(round(self.scores[i, t] * 1000)))); col = bgr(cols[row]); w = max(2, round((L["bar_x"][1] - L["bar_x"][0]) * v / 1000)); rad = min(8, w // 2)
                    cv.line(base, (L["bar_x"][0] + rad, y), (L["bar_x"][0] + w - rad, y), col, 2 * rad, cv.LINE_AA)
                    if w < 16:
                        cv.line(base, (L["bar_x"][0] + rad, y - 8 + rad), (L["bar_x"][0] + rad, y + 8 - rad), col, 2 * rad, cv.LINE_AA)
                    compose(base, self.num(f"{v / 10:.1f}%"), L["value_x"], y - 23)
                else:
                    compose(base, self.num("—", c["muted"]), L["value_x"], y - 23)
        else:
            keys = ["smile", "squint", "press", "blink", "jaw", "browDown", "abs_asym"]
            cols = [c["pink"], c["lilac"], "#b06a2e", c["lilac"], c["teal"], c["wine"], "#9265c2"]
            for row, key in enumerate(keys):
                y = L["rows_y"][row]
                if qok:
                    raw = abs(float(self.a["asym"][i])) if key == "abs_asym" else float(self.a[key][i])
                    val = int(round(max(0.0, min(1.0, raw)) * 100)); col = bgr(cols[row]); w = max(2, round((L["bar_x"][1] - L["bar_x"][0]) * val / 100)); rad = min(8, w // 2)
                    cv.line(base, (L["bar_x"][0] + rad, y), (L["bar_x"][0] + w - rad, y), col, 2 * rad, cv.LINE_AA)
                    if w < 16:
                        cv.line(base, (L["bar_x"][0] + rad, y - 8 + rad), (L["bar_x"][0] + rad, y + 8 - rad), col, 2 * rad, cv.LINE_AA)
                    compose(base, self.num(str(val)), L["value_x"], y - 23)
                else:
                    compose(base, self.num("—", c["muted"]), L["value_x"], y - 23)
        if mode == "hybrid":
            top = self.data.top_fer(i, 2) if qok else []
            zh = {"anger": "愤怒", "disgust": "厌恶", "fear": "恐惧", "happiness": "喜悦", "neutral": "中性", "sadness": "悲伤", "surprise": "惊讶"}
            s = " · ".join(f"{zh[k]} {v * 100:.1f}%" for k, v in top) if top else "—"
            p, d = plate(390, 34, c["white"]); self.text(d, 0, 17, s, 25, c["ink"], 560); compose(base, arr(p), 54, 842)
        compose(base, self._bt(round(float(self.a["browUp"][i]) * 100) if qok else -1), 344, L["brow_y"] - 20)
        ids = np.arange(max(0, i - 60), i + 1)
        ids = ids[self.data.valid[ids]]
        ids = ids[self.data.shot[ids] == self.data.shot[i]]
        for blockids in np.split(ids, np.where((np.diff(ids) > 1) | (np.diff(self.data.shot[ids]) != 0))[0] + 1):
            if not len(blockids):
                continue
            pts = np.column_stack((335 - (i - blockids) * 3.2, L["brow_base"] - self.a["browUp"][blockids] * 35)).round().astype("int32")
            cv.polylines(base, [pts], False, bgr(c["lilac"]), 3, cv.LINE_AA)
            if blockids[-1] == i and qok:
                cv.circle(base, pts[-1], 5, bgr(c["lilac"]), -1, cv.LINE_AA)

    def details(self, base, n, kind, i, im):
        c = self.colors
        if not self.data.qok[i]:
            p, d = plate(494, 60, c["paper"])
            self.text(d, 0, 30, "未入镜 / 低质量，未做眼嘴局部", 26, c["muted"], 480)
            compose(base, arr(p), 1426, 900)
            return
        if self.detail_i != i:
            self.detail_i = i
            self.detail = [cv.resize(z[:, 17:313], (232, 107), interpolation=cv.INTER_AREA) for z in self.faceparts(im, i)]
        for t, key in enumerate(["blink", "smile"]):
            top = 824 + 120 * t
            compose(base, self.detail[t], 1426, top)
            col = bgr([c["lilac"], c["pink"]][t])
            compose(base, self.graphlab(t, round(float(self.a[key][i]) * 100)), 1675, top)
            x = 1680; y = top + 98
            cv.line(base, (x, y), (1891, y), bgr("#d9d1de"), 2, cv.LINE_AA)
            ids = np.arange(max(0, i - 60), i + 1)
            ids = ids[self.data.valid[ids]]
            ids = ids[self.data.shot[ids] == self.data.shot[i]]
            if not len(ids):
                continue
            points = np.column_stack((1890 - (i - ids) * 3.5, y - 46 * self.a[key][ids])).round().astype("int32")
            for b in np.split(points, np.where((np.diff(ids) > 1) | (np.diff(self.data.shot[ids]) != 0))[0] + 1):
                cv.polylines(base, [b], False, col, 3, cv.LINE_AA)
            cv.circle(base, points[-1], 5, col, -1, cv.LINE_AA)

    def _crop(self, im, i, w, h):
        if not np.isfinite(self.data.face_px[i]) or not np.isfinite(self.data.xyz[i, 1, 0]):
            return cv.resize(im, (w, h), interpolation=cv.INTER_AREA)
        pts = self.data.xyz[i, :, :2]
        cx, cy = (pts[33] + pts[263]) * 0.5
        pw = float(self.data.face_px[i])
        cw = int(np.clip(pw * 7.6, 320, 1000)); ch = int(round(cw * 9 / 16))
        ch = min(ch, im.shape[0]); cw = int(round(ch * 16 / 9))
        xx = int(max(0, min(im.shape[1] - cw, cx - cw / 2))); yy = int(max(0, min(im.shape[0] - ch, cy - ch / 2)))
        return cv.resize(im[yy:yy + ch, xx:xx + cw], (w, h), interpolation=cv.INTER_CUBIC)

    def pair_tile(self, i):
        c = self.colors
        tile = np.full((783, 1392, 3), bgr(c["panel"]), np.uint8)
        for k, (fr, title, live) in enumerate([(921, "定格 30.70s · “对”", False), (i, "1/4 速 " + clock(i) + " · 不联系了", True)]):
            x0 = k * 696
            im = self.still(fr) if not live else self.current_im
            tile[:686, x0:x0 + 696] = self._crop(im, fr, 696, 686)
            col = [c["pink"], c["lilac"]][k]
            compose(tile, self.label(title, 24, c["white"]), x0 + 14, 14)
            p, d = plate(696, 97, c["panel"])
            self.text(d, 20, 29, "闭眼 %.2f   嘴角 %.2f   下颌 %.2f" % (self.a["blink"][fr], self.a["smile"][fr], self.a["jaw"][fr]), 29, col, 650)
            self.text(d, 22, 71, "FER 参考：%s %.1f%%" % (("喜悦" if fr == 921 else "中性"), self.scores[fr, 3 if fr == 921 else 4] * 100), 24, c["white"], 500)
            compose(tile, arr(p), x0, 686)
        return tile

    def view(self, im, i, kind, off):
        c = self.colors
        if kind == 3:
            return self.pair_tile(i)
        if kind == 0:
            z = cv.resize(im, (1392, 783), interpolation=cv.INTER_AREA)
            tag = ("现场/他人  " if off else "原声  ") + clock(i)
            compose(z, self.label(tag, 25, c["white"]), 24, 22)
            return z
        rep = {1: 4, 2: 2, 4: 2, 5: 4}.get(kind, 1)
        z = self._crop(im, i, 1392, 783)
        compose(z, self.label(f"1/{rep} 速 原片 {clock(i)}" + ("  · 低质量仅语境" if self.data.lowq[i] else ""), 25, c["white"]), 24, 22)
        return z

    @functools.lru_cache(None)
    def mask(self):
        m = np.zeros((783, 1392), np.uint8)
        for x in [19, 1372]:
            for y in [19, 763]:
                cv.circle(m, (x, y), 19, 255, -1, cv.LINE_AA)
        m[19:764, :] = 255; m[:, 19:1373] = 255
        return m == 0

    def make(self, n):
        f = self.frames[n]; i = int(f["source"]); kind = int(f["kind"]); off = bool(self.data.off_camera[i])
        if kind == 3:
            self.current_im = self.read_im(i)
            im = self.current_im
        else:
            im = self.read_im(i)
        b = self.template(self.mode).copy()
        v = self.view(im, i, kind, off)
        compose(b, v, 504, 24)
        b[24:807, 504:1896][self.mask()] = bgr(self.colors["paper"])
        self.left(b, n, kind, i, off)
        k = max(0, bisect.bisect_right(self.card_ns, n) - 1)
        self.motion(b, 505, 819, self.copycard, self.card_ns, k, n, 9, 29)
        self.details(b, n, kind, i, im)
        if n < 8:
            b = cv.convertScaleAbs(b, alpha=(n + 1) / 8)
        if n >= self.N - 18:
            b = cv.convertScaleAbs(b, alpha=max(0.0, (self.N - 1 - n) / 17))
        return b

    def render(self, out_path=None):
        dst = Path(out_path) if out_path else (pub_dir(self.cfg) / self.render_cfg["video_name"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        audio = ROOT / "tmp" / "v5_huang" / "v3_audio.wav"
        args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x1080", "-framerate", str(self.fps), "-i", "-",
                "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0",
                "-vf", "scale=out_color_matrix=bt709,format=yuv420p",
                "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-c:v", self.render_cfg["codec"], "-crf", str(self.render_cfg["crf"]), "-preset", self.render_cfg["preset"],
                "-pix_fmt", self.render_cfg["pix_fmt"], "-threads", "6",
                "-c:a", self.render_cfg["audio_codec"], "-b:a", self.render_cfg["audio_bitrate"], "-ar", "48000", "-ac", "2",
                "-movflags", "+faststart", "-metadata", "title=黄婷婷微表情细读 V5｜动作与语境", str(dst)]
        proc = subprocess.Popen(args, stdin=subprocess.PIPE)
        for n in range(self.N):
            if n % 300 == 0:
                print(n, flush=True)
            proc.stdin.write(self.make(n).tobytes())
        proc.stdin.close(); rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed {rc}")
        print("rendered", dst, flush=True)
        return str(dst)

    def preview(self, times):
        for t in times:
            n = round(float(t) * self.fps)
            im = cv.resize(self.make(n), (1280, 720), interpolation=cv.INTER_AREA)
            out = ROOT / "tmp" / "v5_huang" / f"prev_{t}.jpg"
            out.parent.mkdir(parents=True, exist_ok=True)
            save_jpg(out, im, 96)
            print(out, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", nargs="*", type=float)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    r = Renderer()
    if a.preview is not None:
        r.preview(a.preview or [0.2, 5, 40, 43, 62, 75, 90])
    if a.render:
        r.render(a.out)
