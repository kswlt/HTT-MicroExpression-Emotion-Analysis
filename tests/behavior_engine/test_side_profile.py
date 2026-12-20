import numpy as np

from experiments.side_profile.common import (AU_NAMES, gaps_from_flags, geometry,
                                             per_au_regions, visibility_weights,
                                             weighted_align)


def _synthetic_lm(eye_r_scale=1.0, mouth_scale=1.0):
    lm = np.zeros((478, 3), dtype=np.float32)
    # Construct a minimal frontal face around (160, 120) with controllable compression.
    lm[33] = [110, 110, 0]
    lm[133] = [148, 110, 0]
    lm[362] = [172, 110, 0]
    lm[263] = [210, 110, 0]
    lm[1] = [160, 130, 0]
    lm[61] = [125, 175, 0]
    lm[291] = [195, 175, 0]
    # Make other landmarks finite within a sensible face bbox.
    lm[:, 0] = np.linspace(100, 220, 478)
    lm[:, 1] = np.linspace(80, 210, 478)
    lm[33] = [110, 110, 0]
    lm[133] = [148, 110, 0]
    lm[362] = [160 + (172 - 160) * eye_r_scale, 110, 0]
    lm[263] = [160 + (210 - 160) * eye_r_scale, 110, 0]
    lm[1] = [160, 130, 0]
    lm[61] = [160 - (160 - 125) * mouth_scale, 175, 0]
    lm[291] = [160 + (195 - 160) * mouth_scale, 175, 0]
    return lm


def test_geometry_visibility_and_regions():
    lm = _synthetic_lm()
    g = geometry(lm)
    assert g["eye_l_visible"] and g["eye_r_visible"] and g["mouth_visible"]
    regs = per_au_regions(g)
    assert all(regs[a]["visible"] for a in AU_NAMES)
    # Compress the right eye and mouth: upper AUs become unilateral, mouth partial/becomes invalid at extreme.
    lm2 = _synthetic_lm(eye_r_scale=0.10, mouth_scale=0.20)
    g2 = geometry(lm2)
    assert g2["eye_l_visible"] and not g2["eye_r_visible"]
    regs2 = per_au_regions(g2)
    assert regs2["AU01"]["visible"] and regs2["AU01"]["scope"] == "unilateral_visible"
    assert regs2["AU12"]["visible"] is g2["mouth_visible"]
    w, _ = visibility_weights(lm2)
    assert w[0] > w[1]  # left eye weight higher than compressed right eye


def test_weighted_alignment_returns_224_rgb():
    lm = _synthetic_lm()
    img = np.zeros((300, 320, 3), dtype=np.uint8)
    res = weighted_align(img, lm)
    assert res is not None
    crop, matrix, residual, weights, geo = res
    assert crop.shape == (224, 224, 3)
    assert matrix.shape == (2, 3)
    assert residual < 42
    assert weights.shape == (5,)


def test_gap_metrics():
    flags = [True, False, False, False, True, False, True, False, False]
    m = gaps_from_flags(flags)
    assert m["valid"] == 3 and m["total"] == 9
    assert m["longest_gap_frames"] == 3
    assert m["gap_count"] == 3
    assert m["gaps_ge_5"] == 0
