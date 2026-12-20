"""Read the existing Huang Tingting source measurements. V5 reuses the immutable 2122-frame cache."""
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


class HuangData:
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
        self.lowq = self.valid & ((self.face_px < q["min_face_px"]) | (np.abs(self.yaw) > q["max_abs_yaw"]))
        self.qok = self.valid & ~self.lowq
        self.off_camera = self.shot < 0
        self.fer_names = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
        self.fer_raw = np.full((self.n, 7), np.nan)
        self.fer_display = np.full((self.n, 7), np.nan)
        path = ROOT / cfg["analysis"]["fer_csv"]
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                i = int(row["source_frame"])
                if i >= self.n:
                    continue
                for j, k in enumerate(self.fer_names):
                    rk = f"raw_{k}_%"; dk = f"display_{k}_%"
                    self.fer_raw[i, j] = float(row[rk]) / 100.0 if row[rk] else np.nan
                    self.fer_display[i, j] = float(row[dk]) / 100.0 if row[dk] else np.nan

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
            raise IOError(f"frame {i} cannot decode")
        return im

