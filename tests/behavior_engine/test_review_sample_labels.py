import unittest

from scripts.render_review_samples import body_values


class ReviewSampleLabelTests(unittest.TestCase):
    def test_body_metrics_include_units_and_keep_missing_values_unavailable(self):
        self.assertEqual(
            body_values({"torso_lean_deg": 2.3, "arm_span_ratio": 0.85,
                         "left_elbow": None, "right_elbow": 164.7}, None),
            [
                ("躯干侧倾", "+2.3°"),
                ("双腕间距", "0.85 肩宽"),
                ("手部速度", None),
                ("肘角（左/右）", "左 不可用 / 右 165°"),
            ],
        )

    def test_missing_pose_is_not_rendered_as_zero(self):
        self.assertEqual(body_values({}, None), [
            ("躯干侧倾", None),
            ("双腕间距", None),
            ("手部速度", None),
            ("肘角（左/右）", "左 不可用 / 右 不可用"),
        ])


if __name__ == "__main__":
    unittest.main()
