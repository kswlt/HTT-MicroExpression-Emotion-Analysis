import json
import tempfile
import unittest
from pathlib import Path

from behavior_engine.v3 import render as render_module


class Store:
    windows = [[10, 15], [30, 37]]
    fps = 25.0
    video = "/source/video.mp4"
    ids = {"stage1": "abc", "stage2": "def", "stage3": "ghi"}

    def stage(self, name, deps, params, modules, run):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run(root, "version")
            assert sorted(path.name for path in root.glob("V3_window_*.mp4")) == [
                "V3_window_00.mp4", "V3_window_01.mp4"
            ]
            timeline = json.loads((root / "timeline.json").read_text())
            assert timeline["windows"] == [
                {"file": "V3_window_00.mp4", "first": 10, "exclusive_end": 15,
                 "source_start": 0.4, "duration": 0.2},
                {"file": "V3_window_01.mp4", "first": 30, "exclusive_end": 37,
                 "source_start": 1.2, "duration": 0.28},
            ]
            assert timeline["audio_source"] == self.video
        return name


class RenderWindowTests(unittest.TestCase):
    def test_stage4_renders_disjoint_windows_separately(self):
        calls = []
        original = render_module.render
        def fake_render(store, lo, hi, dest, encoder):
            calls.append((lo, hi, dest.name, encoder))
            dest.write_bytes(b"test video")
        render_module.render = fake_render
        try:
            result = render_module.stage4(Store(), "libx264")
        finally:
            render_module.render = original
        self.assertEqual(result, "stage4")
        self.assertEqual(calls, [
            (10, 15, "V3_window_00.mp4", "libx264"),
            (30, 37, "V3_window_01.mp4", "libx264"),
        ])
