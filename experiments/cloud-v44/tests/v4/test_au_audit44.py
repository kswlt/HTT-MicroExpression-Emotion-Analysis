import numpy as np

from behavior_engine.v4.au import _sample_status, aligned_face


def row(**override):
    return {
        "frame_index": 7, "pts_sec": .233333, "shot_id": 0,
        "person_id": "within-shot-track", "raw_face_valid": 1,
        "raw_face_occluded": 0, "raw_face_quality_score": .85,
        "raw_face_yaw": 5.0,
        **override,
    }


def test_stride_gate_and_explicit_rejections():
    assert _sample_status(row(), 8) == "not_sampled_at_stride"
    assert _sample_status(row(), 1) == "pending_alignment"
    assert _sample_status(row(pts_sec=64), 1, [(57,64)]) == "outside_requested_pts_windows"
    assert _sample_status(row(pts_sec=57), 1, [(57,64)]) == "pending_alignment"
    assert _sample_status(row(pts_sec=float("nan")), 1) == "invalid_frame_metadata"
    assert _sample_status(row(observation_status="predicted"), 1) == "not_detected"
    assert _sample_status(row(raw_face_occluded=1), 1) == "occluded_face"
    assert _sample_status(row(raw_face_quality_score=float("inf")), 1) == "face_quality_below_gate"
    assert _sample_status(row(raw_face_yaw=25.2), 1) == "face_yaw_outside_gate"


def test_alignment_keeps_measurement_equivalent_with_optional_crop_diagnostics():
    template = np.float32([[38.3,51.7],[73.5,51.5],[56,71.7],[41.5,92.4],[70.7,92.2]]) * (256/112)
    landmarks = np.zeros((468, 3), dtype=np.float32)
    landmarks[[33, 133, 362, 263, 1, 61, 291], :2] = template[[0,0,1,1,2,3,4]]
    img = np.zeros((256,256,3), dtype=np.uint8)
    img[:,90:150] = [10,20,30]
    diag = {}
    crop = aligned_face(img, landmarks, diagnostics=diag)
    assert np.array_equal(aligned_face(img, landmarks), crop)
    assert crop.shape == (224,224,3)
    assert np.allclose(diag["center_source_px"], [128,128], atol=.01)
    assert abs(diag["crop_width_source_px"] - 224) < .01
    assert abs(diag["roll_deg"]) < .01
    assert diag["max_residual_aligned_px"] < .01
    diag = {}
    assert aligned_face(img, np.array(0), diagnostics=diag) is None
    assert diag == {}
