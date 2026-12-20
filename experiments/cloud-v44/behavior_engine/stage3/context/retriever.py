"""Context retrieval: build ContextBundle from transcript/events/person info."""
from __future__ import annotations

from typing import Any

from ...core.schemas import ContextBundle, TimeRange, TranscriptSegment


class ContextRetriever:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg

    def retrieve(self, cluster_id: str, start_sec: float, end_sec: float,
                 transcript: list[dict[str, Any]], related_event_ids: list[str],
                 person_info: dict[str, Any] | None = None,
                 context_sec: float = 30.0,
                 duration: float | None = None) -> ContextBundle:
        lo = max(0.0, start_sec - context_sec)
        hi = end_sec + context_sec
        if duration is not None:
            hi = min(duration, hi)
        tr = TimeRange(lo, hi).validate()
        segs = []
        seg_objs = []
        topic_index = []
        for s in transcript:
            s0, s1 = float(s.get("start_sec", 0.0)), float(s.get("end_sec", 0.0))
            if s0 <= tr.end_sec and s1 >= tr.start_sec:
                segs.append(s)
                topic_index.append({"segment_id": s.get("segment_id"), "start_sec": s0, "end_sec": s1,
                                    "topic": str(s.get("text", ""))[:60]})
                try:
                    seg_objs.append(TranscriptSegment.from_dict(s))
                except Exception:
                    pass
        return ContextBundle(
            bundle_id=f"ctx_{cluster_id}", time_range=tr,
            transcript_segment_ids=[str(s.get("segment_id")) for s in segs if s.get("segment_id")],
            speaker_ids=sorted({str(s.get("speaker_id", "unknown")) for s in segs}),
            related_event_ids=list(related_event_ids),
            topic_index=topic_index,
            person_info=person_info or {},
            dialogue_windows=seg_objs,
            metadata={"retriever": "stage3.context.v1", "context_sec": context_sec,
                      "transcript_available": bool(transcript),
                      "no_asr_note": "if transcript is empty, ASR model was unavailable/disabled; speaker labels stay unknown"},
        ).validate()
