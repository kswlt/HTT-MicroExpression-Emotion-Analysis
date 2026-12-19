import json
from pathlib import Path

from behavior_engine.mobile import clock, panel


def test_mobile_review():
    plan = json.loads((Path(__file__).parents[2] / "docs/mobile31.json").read_text())
    scenes = plan["scenes"]
    assert clock(plan["detail_frame"]) == "13:26.00"
    assert clock(20174) == "13:26.96"
    assert clock(20175) == "13:27.00"
    assert scenes[0][1] == scenes[-1][1] == "普通对话"
    for a, b in zip(scenes, scenes[1:]):
        assert b[0] - a[0] >= 25 and a[1] != b[1]
    from PIL import Image
    for s in scenes:
        show = plan["detail_frame"] <= s[0] < plan["detail_end"]
        assert panel(s, plan["names"], Image.new("RGB", (214,176)) if show else None).size == (720,1280)
