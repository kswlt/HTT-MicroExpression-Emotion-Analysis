import unittest
import numpy as np
import cv2 as cv

from behavior_engine.v4.flow44 import face_motion


class FlowControlsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(2)

    def test_pure_translation_reduction(self):
        rng=np.random.default_rng(162)
        gray=cv.GaussianBlur(rng.integers(0,255,(220,220),dtype=np.uint8),(3,3),0)
        l=rng.uniform(48,171,(478,2)).astype(np.float32)
        l[33]=[73,80]
        l[263]=[149,80]
        shift=np.array([6,-4],dtype=np.float32)
        m=np.array([[1,0,shift[0]],[0,1,shift[1]]],dtype=np.float32)
        moved=cv.warpAffine(gray,m,(220,220))
        out=face_motion(gray,moved,l,l+shift)
        self.assertIsNotNone(out)
        for k in ('mouth','nose_control'):
            self.assertGreater(out['regions'][k]['raw_median_px'],3)
            self.assertLess(out['regions'][k]['residual_median_px'],.6)

    def test_rejects_missing_or_too_small(self):
        a=np.zeros((160,160),np.uint8)
        self.assertIsNone(face_motion(a,a,np.zeros((10,2)),np.zeros((10,2))))
        self.assertIsNone(face_motion(a,a,np.ones((478,2)),np.ones((478,2))))
