from PIL import ImageFont

from scripts.render_review_samples import fit
from behavior_engine.v3.render import caption


def test_caption_uses_word_timestamps_and_marks_low_confidence():
    words = []
    for i in range(8):
        words.append({"start": 1.0 + i, "end": 1.5 + i,
                      "text": f"词语内容补充资料{i}", "prob": 0.9 if i < 2 else 0.4})
    segment = {"text": "".join(w["text"] for w in words), "words": words}
    first, first_uncertain = caption(segment, 1.1)
    later, later_uncertain = caption(segment, 3.1)
    assert first == "词语内容补充资料0词语内容补充资料1"
    assert not first_uncertain
    assert later.startswith("词语内容补充资料2")
    assert later_uncertain


def test_fit_keeps_single_line_inside_panel_width():
    text = "这是一段用于手机画面的中文语音转录"
    result = fit(text, 24, 180)
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 24)
    assert result.endswith("…")
    assert font.getlength(result) <= 180
