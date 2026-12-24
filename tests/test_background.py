"""正常亮度、盘沿背景干扰回归。无需本地对局截图。"""
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

import wind_reader as W
from experiments.benchmark_background import COLORS, SCENES, background, cases
from experiments.compare_angles import raster


class BackgroundTests(unittest.TestCase):
    def setUp(self):
        self.dial = W.Dial(W.KIND_GAUGE, 150, 150, 115.2, .82)

    def test_same_color_contact(self):
        errors = []
        for theta, speed, seed in cases():
            with self.subTest(theta=theta, speed=speed):
                rgb = background(theta, speed, "same", seed)
                self.assertEqual(W.detect_arrow_band(rgb, self.dial), W.wind_color(speed))
                fr = W.read_wind(rgb, self.dial, speed=speed, do_ocr=False, angle_mode="shadow")
                self.assertTrue(fr.ok)
                errors.append(W._ang_gap(theta, fr.theta))
        self.assertEqual(len(errors), 72)
        self.assertLess(max(errors), 5)
        self.assertLess(np.percentile(errors, 95), 3)

    def test_outline_wraps_and_scales(self):
        for size in (300, 200, 150):
            dial = W.Dial(W.KIND_GAUGE, size/2, size/2, 115.2*size/300, .82)
            for theta, speed in ((359, 3), (90, 7), (255, 12)):
                with self.subTest(size=size, theta=theta):
                    im = Image.fromarray(background(theta, speed, "same", 11))
                    rgb = np.asarray(im.resize((size, size)))
                    fr = W.read_wind(rgb, dial, speed=speed, do_ocr=False, angle_mode="axis")
                    self.assertEqual(fr.arrow.source, "轮廓匹配")
                    self.assertLess(W._ang_gap(fr.theta, theta), 3)
                    self.assertGreater(fr.arrow.phi_samples["margin"], 0)

    def test_foreshortened_arrow_with_attached_patch(self):
        self.dial.k = .74
        rgb = background(356, 7, "same", 1170, k=.74)
        fr = W.read_wind(rgb, self.dial, speed=7, do_ocr=False)
        self.assertTrue(fr.ok)
        self.assertLess(W._ang_gap(fr.theta, 356), 5)

    def test_ambiguous_outline_abstains_instead_of_guessing(self):
        # 两端都有箭头的剪影不能靠候选枚举顺序定正反。
        y, x = np.mgrid[:300, :300]
        along = np.abs(x - 150)
        across = np.abs(y - 102) / .82
        double = ((along <= 12) & (across <= 11)) | (
            (along > 12) & (across < .67*(50-along)))
        result = W._match_arrow_outline(double, np.ones_like(double), self.dial, 150, 150, 115.2)
        self.assertIsNone(result)

    def test_empty_disc_rejects_rim_colors_even_with_supplied_speed(self):
        for scene in SCENES:
            for speed in COLORS:
                with self.subTest(scene=scene, speed=speed):
                    rgb = background(30, speed, scene, 5, empty=True)
                    self.assertIsNone(W.detect_arrow_band(rgb, self.dial))
                    fr = W.read_wind(rgb, self.dial, speed=speed, do_ocr=False)
                    self.assertIsNone(fr.theta)

    def test_larger_foreign_color_cannot_change_band(self):
        for speed in COLORS:
            rgb = background(160, speed, "other", 4)
            self.assertEqual(W.detect_arrow_band(rgb, self.dial), W.wind_color(speed))

    def test_detached_color_preserves_original_silhouette(self):
        rgb = raster(65, 4, .82).copy()
        old = W.measure_arrow(rgb, None, self.dial, 2, W.wind_color(7))
        rgb[100:158, 209:231] = COLORS[7]
        arrow = W.measure_arrow(rgb, None, self.dial, 2, W.wind_color(7))
        self.assertEqual(arrow.source, "剪影")
        self.assertAlmostEqual(arrow.phi, old.phi)
        self.assertEqual(arrow.n_pixels, old.n_pixels)

    def test_symmetric_impostors_do_not_have_a_direction(self):
        for name in ("bar", "ellipse", "double"):
            im = Image.new("RGB", (300, 300), (65, 190, 48))
            draw = ImageDraw.Draw(im)
            if name == "bar":
                draw.rectangle((100, 91, 200, 113), COLORS[7])
            elif name == "ellipse":
                draw.ellipse((114, 79, 185, 124), COLORS[7])
            else:
                draw.polygon([(100, 102), (130, 82), (130, 92), (170, 92), (170, 82),
                              (200, 102), (170, 122), (170, 112), (130, 112), (130, 122)], COLORS[7])
            fr = W.read_wind(np.asarray(im), self.dial, speed=7, do_ocr=False)
            self.assertIsNone(fr.theta, name)

    def test_uniform_bright_sky_is_not_a_ring(self):
        rgb = np.full((300, 300, 3), (182, 215, 238), np.uint8)
        self.assertEqual(W._gauge_ring_cover(rgb, 150, 150, 115.2), 1)
        with patch.object(W, "_find_text_lines", return_value=[(108, 193, 190, 210)]):
            self.assertFalse(W.gauge_verified(rgb, self.dial))

    def test_oversized_grass_cannot_change_calibration(self):
        y, x = np.ogrid[:300, :300]
        for rx, ry in ((110, 67), (60, 44)):
            rgb = np.zeros((300, 300, 3), dtype=np.uint8)
            rgb[((x-150)/rx)**2 + ((y-124)/ry)**2 <= 1] = (105, 205, 53)
            W._calibrate_disc(rgb, self.dial)
            if rx == 110:
                self.assertIsNone(self.dial.disc)
                self.assertEqual(self.dial.k, .82)
            else:
                self.assertAlmostEqual(self.dial.k, ry/rx, delta=.02)
