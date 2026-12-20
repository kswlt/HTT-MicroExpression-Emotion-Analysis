"""Score time-localized actions against independently labeled intervals.

Unlabeled material is explicitly not a benchmark.
"""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np
from scipy.optimize import linear_sum_assignment


def score_events(predicted, truth, *, min_iou=.3):
    if not 0 < min_iou <= 1:
        raise ValueError("min_iou must be in (0,1]")
    if not truth:
        raise ValueError("ground truth is empty; use an annotated benchmark")

    def group(items):
        grouped = defaultdict(list)
        for e in items:
            a, b = e["start_s"], e["end_s"]
            if not math.isfinite(a) or not math.isfinite(b) or not a < b:
                raise ValueError("event intervals must be finite and non-empty")
            grouped[(e["actor_id"], e["shot_id"], e["kind"])].append((a, b))
        return grouped

    preds, refs = group(predicted), group(truth)
    overlaps = []
    for key in preds.keys() & refs.keys():
        left, right = preds[key], refs[key]
        score = np.zeros((len(left), len(right)))
        for i, (a, b) in enumerate(left):
            for j, (c, d) in enumerate(right):
                score[i, j] = max(0, min(b, d) - max(a, c)) / (max(b, d) - min(a, c))
        good = score >= min_iou
        # Maximize eligible match count first, then overlap.
        costs = good * (min(score.shape) + 1 + score)
        ii, jj = linear_sum_assignment(costs, maximize=True)
        overlaps.extend(float(score[i, j]) for i, j in zip(ii, jj) if good[i, j])
    tp = len(overlaps)
    return {"true_positive": tp, "false_positive": len(predicted)-tp, "false_negative": len(truth)-tp,
            "precision": tp/len(predicted) if predicted else None, "recall": tp/len(truth),
            "mean_matched_iou": sum(overlaps)/tp if tp else None}
