"""No project images required. Run with python validation/test_automatic.py."""
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Y-L and other methods'))
import precision as pr


def scene(light=True, tilt=.012, thickness=24, empty=False, specular=False):
    """Opaque stripe against air, with a second lower rim and a circular drop."""
    y, x = np.ogrid[:480, :640]
    height = y - (320 + (x - 320) * tilt)
    g = np.where((height > 0) & (height < thickness), 144, 28)
    if thickness > 10:
        g[(height > thickness - 5) & (height < thickness - 2)] = 240
    if not empty:
        inside = ((x - 320)**2 + (y - 286)**2 < 115**2) & (height <= 0)
        g[inside] = 230
        if specular:
            g[inside & (np.abs(x-310)<52) & (y>235)] = 102
    img = cv2.GaussianBlur(g.astype('uint8'), (5,5), .7)
    return img if light else 255-img


class SurfaceTest(unittest.TestCase):
    def test_tilt_thin_stripe_and_reversed_light(self):
        for bright in (True, False):
            for tilt in (-.07, .012, .06):
                for depth in (2, 7, 24, 90):
                    with self.subTest(bright=bright, tilt=tilt, depth=depth):
                        result = pr.measure(scene(bright, tilt, depth))
                        self.assertAlmostEqual(result['k'], tilt, delta=.003)
                        self.assertAlmostEqual(result['k']*320+result['b'], 320, delta=.6)
                        self.assertEqual(result['polarity'], 'bright' if bright else 'dark')
                        self.assertTrue(100 < result['avg'] < 114)

    def test_empty_prefix_and_multiple_rims(self):
        empty = scene(empty=True)
        drop = scene(specular=True)
        plane = pr.lock_plane([empty]*10+[drop]*7)
        self.assertEqual(plane[2], 'upper_bright')
        self.assertAlmostEqual(plane[0]*320+plane[1], 320, delta=.6)
        with self.assertRaises(pr.Unmeasurable):
            pr.measure(empty, plane)
        good = pr.measure(drop, plane)
        manual = pr.measure(drop, (*plane[:2], 'manual', 0))
        self.assertAlmostEqual(good['avg'], manual['avg'], places=6)
        self.assertEqual(manual['polarity'], 'bright')

    def test_drop_between_sampled_frames(self):
        plane = pr.lock_plane([scene(empty=True)]*5)
        self.assertEqual(pr.measure(scene(), plane)['polarity'], 'bright')
        with self.assertRaises(pr.Unmeasurable):
            pr.measure(scene(empty=True), plane)

    def test_no_invented_baseline(self):
        flat = np.full((480,640), 86, np.uint8)
        noise = np.random.default_rng(27).integers(60,110,size=flat.shape,dtype='uint8')
        for image in (flat,noise):
            with self.assertRaises(pr.Unmeasurable):
                pr.lock_plane([image]*3)
            with self.assertRaises(pr.Unmeasurable):
                pr.measure(image)
        with self.assertRaises(pr.Unmeasurable):
            pr.measure(scene(empty=True))

    def test_reject_vertical_stage_displacement(self):
        shifted = [np.roll(scene(), offset, axis=0) for offset in range(-18,19,6)]
        with self.assertRaises(pr.Unmeasurable):
            pr.lock_plane(shifted)


if __name__ == '__main__':
    cv2.setNumThreads(1)
    unittest.main()
