"""Read existing Li90 measurements. V5 never treats a failed detection as a zero measurement."""
from pathlib import Path
import csv
import json
import numpy as np

from .config import ROOT

ACTION_METRICS = [
    "smile", "squint", "press", "blink", "jaw", "browDown", "asym",
    "browUp", "browGap", "stretch", "ear", "frown", "lipGap", "width",
]
CONTEXT_METRICS = ["yaw", "pitch", "roll", "facePx", "flow", "speed", "angular"]
ALL_METRICS = ACTION_METRICS + CONTEXT_METRICS


class V5Data:
    def __init__(self, cfg):
        self.cfg = cfg
        self.data_dir = ROOT / cfg["analysis"]["data_dir"]
        self.a = np.genfromtxt(self.data_dir / "metrics.csv", names=True, delimiter=",")
        self.n = len(self.a)
        self.fps = float(cfg["analysis"]["fps"])
        self.xyz = np.fromfile(self.data_dir / "xyz.bin", "<f4").reshape(-1, 478, 3)
        self.shots = json.loads((self.data_dir / "meta.json").read_text(encoding="utf-8-sig"))["shots"]
        self.valid = np.isfinite(self.a["time"]) & (self.a["valid"] == 1)
        self.shot = self.a["shot"].astype(int)
        self.face_px = self.a["facePx"]
        self.yaw = self.a["yaw"]
        q = cfg["thresholds"]["quality"]
        # Quality is about whether a face measurement is interpretable, not about emotion.
        self.lowq = self.valid & ((self.face_px < q["min_face_px"]) | (np.abs(self.yaw) > q["max_abs_yaw"]))
        self.qok = self.valid & ~self.lowq
        self.off_camera = self.shot < 0
        self._load_fer()

    def _load_fer(self):
        # The Li90Plus CSV is the immutable cache generated from the existing FER run; keep raw and display.
        path = ROOT / self.cfg["analysis"].get("fer_csv","publish/Li90Plus/逐帧表情分布.csv")
        names = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
        raw = np.full((self.n, 7), np.nan)
        display = np.full((self.n, 7), np.nan)
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                i = int(row["source_frame"])
                if i >= self.n:
                    continue
                for j, k in enumerate(names):
                    raw[i, j] = float(row[f"raw_{k}_%"]) / 100.0 if row[f"raw_{k}_%"] else np.nan
                    display[i, j] = float(row[f"display_{k}_%"]) / 100.0 if row[f"display_{k}_%"] else np.nan
        self.fer_names = names
        self.fer_raw = raw
        self.fer_display = display

    def frame_time(self, i):
        return i / self.fps

    def top_fer(self, i, k=2):
        if not self.qok[i] or not np.isfinite(self.fer_display[i]).all():
            return []
        idx = np.argsort(self.fer_display[i])[::-1][:k]
        return [(self.fer_names[j], float(self.fer_display[i, j])) for j in idx]

    def quality_label(self, i):
        if self.off_camera[i]:
            return "off_camera"
        if not self.valid[i]:
            return "missing"
        if self.lowq[i]:
            return "low_confidence_profile" if abs(self.yaw[i]) > self.cfg["thresholds"]["quality"]["max_abs_yaw"] else "low_confidence_small"
        return "ok"

    def still(self, i):
        import cv2 as cv
        cap = cv.VideoCapture(str(self.data_dir / "source.mp4"))
        cap.set(cv.CAP_PROP_POS_FRAMES, int(i))
        ok, im = cap.read()
        cap.release()
        if not ok:
            raise IOError(f"frame {i} could not be decoded")
        return im
