"""Stage1 perception protocol objects. All times are real PTS seconds from media start."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .common import BBox, DataVersion, EvidenceRef, SchemaError, TimeRange, _finite, utc_now


@dataclass
class FrameTime:
    frame_index: int
    pts_sec: float
    time_base: str | None = None

    def validate(self) -> "FrameTime":
        if int(self.frame_index) < 0:
            raise SchemaError("frame_index must be >= 0")
        _finite("pts_sec", self.pts_sec)
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {"frame_index": int(self.frame_index), "pts_sec": float(self.pts_sec),
                "time_base": self.time_base}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FrameTime":
        return cls(int(d["frame_index"]), float(d["pts_sec"]), d.get("time_base")).validate()


@dataclass
class VideoMeta:
    source_path: str
    source_sha256: str | None
    width: int
    height: int
    fps_nominal: float | None
    time_base: str | None = None
    duration_sec: float | None = None
    frame_count: int | None = None
    has_audio: bool = False
    audio_sample_rate: int | None = None
    rotation: int = 0
    is_vfr: bool = False
    frames: list[FrameTime] = field(default_factory=list)
    data_version: DataVersion = field(default_factory=DataVersion)
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "VideoMeta":
        if self.width <= 0 or self.height <= 0:
            raise SchemaError("VideoMeta width/height must be positive")
        if self.duration_sec is not None:
            _finite("duration_sec", self.duration_sec)
        if self.frames:
            for f in self.frames:
                f.validate()
        self.data_version.validate()
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            **{k: getattr(self, k) for k in (
                "source_path", "source_sha256", "width", "height", "fps_nominal",
                "time_base", "duration_sec", "frame_count", "has_audio",
                "audio_sample_rate", "rotation", "is_vfr", "metadata")},
            "frames": [f.to_dict() for f in self.frames],
            "data_version": self.data_version.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "VideoMeta":
        return cls(
            source_path=d["source_path"], source_sha256=d.get("source_sha256"),
            width=int(d["width"]), height=int(d["height"]),
            fps_nominal=d.get("fps_nominal"), time_base=d.get("time_base"),
            duration_sec=d.get("duration_sec"), frame_count=d.get("frame_count"),
            has_audio=bool(d.get("has_audio", False)),
            audio_sample_rate=d.get("audio_sample_rate"), rotation=int(d.get("rotation", 0)),
            is_vfr=bool(d.get("is_vfr", False)),
            frames=[FrameTime.from_dict(x) for x in d.get("frames", [])],
            data_version=DataVersion.from_dict(d.get("data_version") or {}),
            metadata=dict(d.get("metadata") or {}),
        ).validate()


@dataclass
class Shot:
    shot_id: int
    time_range: TimeRange
    start_frame: int | None = None
    end_frame: int | None = None
    cut_score: float | None = None
    source: str = "auto"

    def validate(self) -> "Shot":
        if int(self.shot_id) < 0:
            raise SchemaError("shot_id must be >= 0")
        self.time_range.validate()
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        d = asdict(self)
        d["time_range"] = self.time_range.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Shot":
        return cls(int(d["shot_id"]), TimeRange.from_dict(d["time_range"]),
                   d.get("start_frame"), d.get("end_frame"), d.get("cut_score"),
                   d.get("source", "auto")).validate()


@dataclass
class PersonTrack:
    person_id: str
    track_id: int
    shot_id: int
    bbox: BBox | None = None
    tracking_confidence: float | None = None
    cross_shot_linked: bool = False
    identity_link_confidence: float | None = None
    time_range: TimeRange | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "PersonTrack":
        if not str(self.person_id).strip():
            raise SchemaError("PersonTrack.person_id is required")
        if int(self.shot_id) < 0:
            raise SchemaError("PersonTrack.shot_id must be >= 0")
        if self.bbox:
            self.bbox.validate()
        if self.time_range:
            self.time_range.validate()
        if self.identity_link_confidence is not None:
            _finite("identity_link_confidence", self.identity_link_confidence)
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        d = asdict(self)
        d["bbox"] = self.bbox.to_dict() if self.bbox else None
        d["time_range"] = self.time_range.to_dict() if self.time_range else None
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PersonTrack":
        return cls(
            person_id=d["person_id"], track_id=int(d["track_id"]), shot_id=int(d["shot_id"]),
            bbox=BBox.from_dict(d["bbox"]) if d.get("bbox") else None,
            tracking_confidence=d.get("tracking_confidence"),
            cross_shot_linked=bool(d.get("cross_shot_linked", False)),
            identity_link_confidence=d.get("identity_link_confidence"),
            time_range=TimeRange.from_dict(d["time_range"]) if d.get("time_range") else None,
            metadata=dict(d.get("metadata") or {}),
        ).validate()


@dataclass
class FaceObservation:
    frame_index: int
    pts_sec: float
    person_id: str
    shot_id: int
    valid: bool
    quality_score: float | None = None
    occluded: bool = False
    blur_laplacian: float | None = None
    yaw: float | None = None
    pitch: float | None = None
    roll: float | None = None
    landmarks_ref: str | None = None
    blendshapes: dict[str, float] = field(default_factory=dict)
    quality_reasons: list[str] = field(default_factory=list)
    # MediaPipe blendshape naming must not be presented as standard FACS AU labels.
    blendshapes_are_facs: bool = False
    # Separate optional OpenFace AU channel; never merged into MediaPipe blendshapes.
    facs_au: dict[str, float] = field(default_factory=dict)
    facs_au_backend: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "FaceObservation":
        _finite("pts_sec", self.pts_sec)
        if self.blendshapes_are_facs:
            raise SchemaError("MediaPipe blendshapes must not be marked as FACS AUs")
        if self.facs_au and self.facs_au_backend not in ("openface",):
            raise SchemaError("facs_au must come from an explicit FACS backend such as openface")
        if self.quality_score is not None:
            _finite("quality_score", self.quality_score)
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FaceObservation":
        return cls(**{**d, "blendshapes": dict(d.get("blendshapes") or {}),
                      "quality_reasons": list(d.get("quality_reasons") or []),
                      "facs_au": dict(d.get("facs_au") or {}),
                      "metadata": dict(d.get("metadata") or {})}).validate()


@dataclass
class FlowObservation:
    frame_index: int
    pts_sec: float
    person_id: str
    method: str = "dis"  # dis / tv_l1 / raft_small
    rigid_compensated: bool = True
    regions: dict[str, dict[str, float | None]] = field(default_factory=dict)
    validity_score: float | None = None
    visual_ref: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "FlowObservation":
        _finite("pts_sec", self.pts_sec)
        if self.method not in ("dis", "tv_l1", "raft_small"):
            raise SchemaError(f"unsupported optical flow method: {self.method}")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FlowObservation":
        return cls(frame_index=int(d["frame_index"]), pts_sec=float(d["pts_sec"]),
                   person_id=d["person_id"], method=d.get("method", "dis"),
                   rigid_compensated=bool(d.get("rigid_compensated", True)),
                   regions=dict(d.get("regions") or {}),
                   validity_score=d.get("validity_score"), visual_ref=d.get("visual_ref"),
                   metadata=dict(d.get("metadata") or {})).validate()


@dataclass
class PoseObservation:
    frame_index: int
    pts_sec: float
    person_id: str
    shot_id: int
    keypoints: dict[str, list[float]] = field(default_factory=dict)
    joint_angles: dict[str, float | None] = field(default_factory=dict)
    torso_lean_deg: float | None = None
    shoulder_raise: float | None = None
    head_turn_deg: float | None = None
    arm_span_ratio: float | None = None
    hands_to_torso_ratio: float | None = None
    quality_score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "PoseObservation":
        _finite("pts_sec", self.pts_sec)
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PoseObservation":
        return cls(**{**d, "keypoints": dict(d.get("keypoints") or {}),
                      "joint_angles": dict(d.get("joint_angles") or {}),
                      "metadata": dict(d.get("metadata") or {})}).validate()


@dataclass
class HandObservation:
    frame_index: int
    pts_sec: float
    person_id: str
    shot_id: int
    handedness: str | None = None
    landmarks: list[list[float]] = field(default_factory=list)
    bbox: BBox | None = None
    touching_face: bool | None = None
    motion_speed: float | None = None
    quality_score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "HandObservation":
        _finite("pts_sec", self.pts_sec)
        if self.bbox:
            self.bbox.validate()
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        d = asdict(self)
        d["bbox"] = self.bbox.to_dict() if self.bbox else None
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "HandObservation":
        return cls(**{**d, "bbox": BBox.from_dict(d["bbox"]) if d.get("bbox") else None,
                      "metadata": dict(d.get("metadata") or {})}).validate()


@dataclass
class AudioFrameFeature:
    pts_sec: float
    frame_end_sec: float
    rms_db: float | None = None
    f0_hz: float | None = None
    speech_prob: float | None = None
    speech_mask_global: bool | None = None
    voice_activity_source: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "AudioFrameFeature":
        _finite("pts_sec", self.pts_sec)
        _finite("frame_end_sec", self.frame_end_sec)
        if self.frame_end_sec < self.pts_sec:
            raise SchemaError("frame_end_sec must be >= pts_sec")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AudioFrameFeature":
        return cls(**{**d, "metadata": dict(d.get("metadata") or {})}).validate()


@dataclass
class TranscriptSegment:
    segment_id: str
    start_sec: float
    end_sec: float
    text: str
    speaker_id: str = "unknown"
    words: list[dict[str, Any]] = field(default_factory=list)
    confidence: float | None = None
    backend: str | None = None
    person_speech_assignments: dict[str, bool | None] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "TranscriptSegment":
        if not str(self.segment_id).strip():
            raise SchemaError("segment_id is required")
        _finite("start_sec", self.start_sec)
        _finite("end_sec", self.end_sec)
        if self.end_sec < self.start_sec:
            raise SchemaError("TranscriptSegment end_sec must be >= start_sec")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TranscriptSegment":
        return cls(**{**d, "words": list(d.get("words") or []),
                      "person_speech_assignments": dict(d.get("person_speech_assignments") or {}),
                      "metadata": dict(d.get("metadata") or {})}).validate()


@dataclass
class MacroExpression:
    """Window-level HSEmotion B2 distribution; never a micro-expression label."""
    pts_sec: float
    person_id: str
    probabilities: dict[str, float]
    top1: str | None = None
    top1_prob: float | None = None
    model_id: str = "hsemotion_b2"
    role: str = "macro_context_only"
    window: TimeRange | None = None

    def validate(self) -> "MacroExpression":
        _finite("pts_sec", self.pts_sec)
        if self.role != "macro_context_only":
            raise SchemaError("MacroExpression.role must stay macro_context_only")
        total = sum(float(v) for v in self.probabilities.values())
        if self.probabilities and not (0.95 <= total <= 1.05):
            raise SchemaError("MacroExpression probabilities should sum to ~1")
        if self.window:
            self.window.validate()
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        d = asdict(self)
        d["window"] = self.window.to_dict() if self.window else None
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MacroExpression":
        return cls(pts_sec=float(d["pts_sec"]), person_id=d["person_id"],
                   probabilities={k: float(v) for k, v in (d.get("probabilities") or {}).items()},
                   top1=d.get("top1"), top1_prob=d.get("top1_prob"),
                   model_id=d.get("model_id", "hsemotion_b2"),
                   role=d.get("role", "macro_context_only"),
                   window=TimeRange.from_dict(d["window"]) if d.get("window") else None).validate()
