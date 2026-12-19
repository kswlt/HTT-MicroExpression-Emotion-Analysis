"""Negative-window sampling for missed-detection review and ablation runner."""
from __future__ import annotations

import random
from typing import Any


def sample_negative_windows(cluster_spans: list[tuple[float, float]], duration_sec: float,
                            window_sec: float = 5.0, n: int = 5, seed: int = 0,
                            guard_sec: float = 1.0) -> list[dict[str, float]]:
    """Select ordinary windows that do not overlap any candidate event cluster."""
    if duration_sec <= window_sec:
        spans = cluster_spans
        if not spans or all(max(e, 0) < 0 for s, e in spans):
            return [{"start_sec": 0.0, "end_sec": round(duration_sec, 3)}] if duration_sec > 0 else []
        return []
    rng = random.Random(seed)
    candidates = []
    step = max(window_sec / 2.0, 1.0)
    t = 0.0
    while t + window_sec <= duration_sec:
        candidates.append((round(t, 3), round(t + window_sec, 3)))
        t += step
    free = []
    for a, b in candidates:
        ok = True
        for s, e in cluster_spans:
            if not (b + guard_sec <= s or a - guard_sec >= e):
                ok = False
                break
        if ok:
            free.append((a, b))
    rng.shuffle(free)
    return [{"start_sec": a, "end_sec": b, "duration_sec": round(b - a, 3)} for a, b in free[:max(0, n)]]


def summarize_negative_sampling(timeline: dict[str, Any], n: int = 5, window_sec: float = 5.0,
                                seed: int = 0) -> dict[str, Any]:
    clusters = timeline.get("event_clusters", [])
    spans = [((c.get("time_range") or {}).get("start_sec", 0.0),
              (c.get("time_range") or {}).get("end_sec", 0.0)) for c in clusters]
    duration = float((timeline.get("video_meta") or {}).get("duration_sec") or 0.0)
    wins = sample_negative_windows(spans, duration, window_sec, n, seed)
    return {"duration_sec": duration, "cluster_spans": spans,
            "negative_windows": wins, "n_negative_windows": len(wins),
            "note": "sample ordinary untriggered windows for manual missed-detection review"}
