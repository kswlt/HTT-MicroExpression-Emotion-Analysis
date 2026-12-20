import unittest

import cv2 as cv
import numpy as np

from behavior_engine.v4.flow import estimate_similarity


class FlowTests(unittest.TestCase):
    def test_recovers_scaled_rotation_despite_outlier(self):
        src = np.float32([[10,10],[30,10],[50,13],[12,30],[50,30],[20,50],[45,50],[33,36]])
        expected = cv.getRotationMatrix2D((30,30), 8, 1.08)
        expected[:,2] += [2,-3]
        dst = src@expected[:,:2].T+expected[:,2]
        dst[-1] += [22,22]
        fit, ok = estimate_similarity(src,dst)
        np.testing.assert_allclose(fit,expected,atol=.003)
        self.assertEqual(ok.sum(),7)

    def test_abstains_from_degenerate_landmarks(self):
        src=np.float32([[n,n] for n in range(8)])
        fit,_=estimate_similarity(src,src)
        self.assertIsNone(fit)
