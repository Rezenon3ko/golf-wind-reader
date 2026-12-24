"""P2 风向回归。合成素材有盘面角真值，不依赖本地截图。"""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import obs_live_wind_reader as O
import overlay
import wind_reader as W
from experiments.benchmark_angles import JPEG_QUALITIES, span
from experiments.benchmark_weather import conditions, synthetic_cases
from experiments.compare_angles import angle_cases, raster, synthetic, turn_response
from experiments.compare_readers import jpeg


DIAL = W.Dial(W.KIND_GAUGE, 150, 150, 115.2, 0.82)


class AngleAccuracyTests(unittest.TestCase):
    def check_cases(self, images):
        old, new = [], []
        for target, wall, pair, selected in angle_cases(images):
            with self.subTest(theta=target, wall=wall):
                self.assertEqual(pair.used, "axis")
                self.assertLess(W._ang_gap(selected, pair.axis), 1e-8)
                old.append(W._ang_gap(pair.legacy, target))
                new.append(W._ang_gap(selected, target))
        self.assertEqual(len(new), 120)
        self.assertLess(max(old), 4)
        self.assertLess(max(new), 2.5)
        self.assertLess(np.mean(new), np.mean(old))
        self.assertLess(np.percentile(new, 95), min(2.1, np.percentile(old, 95)))

    def test_ground_axis_on_120_silhouettes(self):
        self.check_cases(False)

    def test_120_images_including_color_segmentation(self):
        self.check_cases(True)

    def test_projection_and_wraparound(self):
        for k in (0.6, 0.82, 1):
            for angle in (0, 1, 45, 90, 150, 230, 359):
                phi = W.true_to_apparent(angle, k)
                self.assertLess(W._ang_gap(W.apparent_to_true(phi, k), angle), 1e-8)
                axis, _, _ = W.estimate_ground_axis(synthetic(angle, 0, k), k)
                self.assertLess(W._ang_gap(axis, angle), 1)

    def test_width_bins_match_original_half_open_intervals(self):
        # 包含分箱边界、单点、空箱以及正好落在最右端的离群点。
        points = np.array([(0, 0), (0, 1), (1, 4), (3, 2), (3, 4), (24, 99), (24, -99)])
        for p in (points, np.random.default_rng(42).normal(size=(2000, 2))):
            for axis in (np.array([1., 0.]), np.array([.6, .8])):
                t, widths, center = W._width_profile(p, axis)
                y = (p - center) @ np.array([-axis[1], axis[0]])
                edges = np.linspace(t.min(), t.max(), 25)
                expected = []
                for lo, hi in zip(edges, edges[1:]):
                    group = y[(t >= lo) & (t < hi)]
                    expected.append(np.ptp(group) if len(group) else 0.)
                np.testing.assert_array_equal(widths, expected)


class AngleSelectionTests(unittest.TestCase):
    def test_bad_inputs_and_missing_axis(self):
        pts = synthetic(45, 2, DIAL.k)
        for p, k in ((pts[:39], .82), (pts, 0), (pts, 1.1), (pts, np.nan),
                     (np.full((80, 2), np.inf), .82), (np.zeros((80, 2)), .82)):
            self.assertIsNone(W.estimate_ground_axis(p, k)[0])
        pair = W.compare_direction(pts[:39], DIAL, 90, 1, "axis")
        self.assertEqual((pair.used, pair.reason, pair.gap), ("legacy", "no_axis", None))

    def test_gates_and_circular_difference(self):
        def compare(angle=1, conf=1, axis_conf=1, **overrides):
            stats = dict(length=100, aspect=2, end_vote=.3, peak_vote=.5)
            stats.update(overrides)
            with patch.object(W, "estimate_ground_axis", return_value=(angle, axis_conf, stats)):
                return W.compare_direction(None, DIAL, W.true_to_apparent(359, DIAL.k), conf, "axis")

        self.assertAlmostEqual(compare().gap, 2)
        self.assertEqual(compare().used, "axis")
        for reason, inputs in (
            ("disagree", dict(angle=5)), ("disagree", dict(angle=179)),
            ("shape", dict(length=50)), ("shape", dict(length=150)),
            ("shape", dict(aspect=1.2)), ("shape", dict(aspect=4)),
            ("votes", dict(conf=.59)), ("votes", dict(axis_conf=.59)),
            ("votes", dict(peak_vote=0)), ("votes", dict(end_vote=-.1)),
        ):
            with self.subTest(inputs=inputs):
                pair = compare(**inputs)
                self.assertEqual((pair.used, pair.reason), ("legacy", reason))

    def test_three_colors_shadow_equivalence_and_axis_conversion(self):
        for speed in (3, 7, 12):
            rgb = raster(45, 4, DIAL.k, speed)
            original, shadow, axis = [W.read_wind(rgb, DIAL, speed=speed, do_ocr=False,
                                                 angle_mode=m) for m in ("legacy", "shadow", "axis")]
            self.assertIsNone(original.arrow.comparison)
            self.assertEqual(shadow.theta, original.theta)
            self.assertEqual(shadow.arrow.conf, original.arrow.conf)
            self.assertEqual(shadow.arrow.n_pixels, original.arrow.n_pixels)
            self.assertEqual(shadow.arrow.tip, original.arrow.tip)
            self.assertEqual(shadow.arrow.comparison.used, "legacy")
            self.assertEqual(axis.arrow.comparison.used, "axis")
            self.assertAlmostEqual(axis.theta, shadow.arrow.comparison.axis)
            self.assertGreater(W._ang_gap(axis.theta, original.theta), .05)
            self.assertLess(W._ang_gap(axis.theta, 45), 2)

    def test_relaxed_color_keeps_original(self):
        # 洗淡和压暗都要走放宽色带，但洗淡图缺乏稳定的高饱和核心。
        rgb = (raster(45, 4, .82) * .5 + 87).astype(np.uint8)
        fr = W.read_wind(rgb, DIAL, speed=7, do_ocr=False, angle_mode="axis")
        self.assertTrue(fr.arrow.relaxed)
        self.assertEqual(fr.arrow.comparison.reason, "no_axis")
        self.assertEqual(fr.theta, fr.arrow.comparison.legacy)

    def test_wide_band_keeps_original(self):
        rgb = raster(90, 4, DIAL.k)
        old = W.measure_arrow(rgb, None, DIAL, 2)
        arrow = W.measure_arrow(rgb, None, DIAL, 2, angle_mode="axis")
        self.assertEqual(arrow.comparison.reason, "wide")
        self.assertEqual(arrow.comparison.used, "legacy")
        self.assertEqual(arrow.phi, old.phi)

    def test_mode_independent_of_speed_reader(self):
        for value, expected in ((None, "shadow"), ("AXIS", "axis"), ("legacy", "legacy"),
                                ("unexpected", "legacy")):
            with patch.dict(os.environ, NSS_READER_MODE="legacy"), redirect_stdout(io.StringIO()):
                if value is None:
                    os.environ.pop("NSS_ANGLE_MODE", None)
                else:
                    os.environ["NSS_ANGLE_MODE"] = value
                rec = O.Recognizer(SimpleNamespace(verbose=False))
                self.assertEqual((rec.mode, rec.angle_mode), ("legacy", expected))

    def test_diagnostics_record_both_angles_and_votes(self):
        rgb = raster(45, 4, DIAL.k)
        arrow = W.measure_arrow(rgb, None, DIAL, 2, W.wind_color(7), angle_mode="shadow")
        st = dict(dial=DIAL, arrow=arrow, angle_mode="shadow")
        self.assertIn("采用=legacy", overlay.Reader._evidence(st))
        with tempfile.TemporaryDirectory() as directory, patch.object(
                overlay, "_artifact_dir", return_value=directory), patch.object(
                overlay.Reader, "_DUMPS", 0):
            overlay.Reader._dump(rgb, st)
            meta = json.loads((Path(directory) / "nss-fail-1.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["angle_mode"], "shadow")
        self.assertFalse(meta["relaxed"])
        self.assertTrue(meta["comparison"]["weighted"])
        self.assertEqual(meta["n_pixels"], arrow.n_pixels)
        self.assertEqual(meta["comparison"], vars(arrow.comparison))


class DegradedAngleTests(unittest.TestCase):
    def test_textured_arrows_under_blur_and_low_light(self):
        groups = {name: [] for name in ("clean", "blur", "dim", "mixed")}
        for name, theta, fr in synthetic_cases(W, "axis", textured=True):
            self.assertTrue(fr.ok, (name, theta))
            self.assertEqual(fr.arrow.comparison.used, "axis")
            groups[name].append(W._ang_gap(theta, fr.theta))
        for name, values in groups.items():
            with self.subTest(group=name):
                self.assertEqual(len(values), 120)
                self.assertLess(max(values), 2)
                self.assertLess(np.percentile(values, 95), 1.25)

    def test_dim_retry_reuses_hsv_and_keeps_weak_band(self):
        for speed in (3, 7, 12):
            rgb = (raster(45, 4, .82, speed) * .62).astype(np.uint8)
            with patch.object(W, "rgb_to_hsv", wraps=W.rgb_to_hsv) as hsv:
                fr = W.read_wind(rgb, DIAL, speed=speed, do_ocr=False, angle_mode="axis")
            self.assertEqual(hsv.call_count, 1)
            self.assertTrue(fr.arrow.relaxed)
            self.assertEqual(fr.band_source, "relaxed")
            self.assertTrue(fr.arrow.comparison.weighted)
            self.assertEqual(fr.arrow.comparison.used, "axis")
            self.assertAlmostEqual(fr.theta, fr.arrow.comparison.axis)

    def test_shadow_matches_two_pass_legacy_on_dark_frame(self):
        rgb = (raster(135, 6, .82, 3, textured=True) * .62).astype(np.uint8)
        band = W.wind_color(3)
        self.assertIsNone(W.measure_arrow(rgb, None, DIAL, 2, band))
        old = W.measure_arrow(rgb, None, DIAL, 2, W._relax_band(band))
        fr = W.read_wind(rgb, DIAL, speed=3, do_ocr=False, angle_mode="shadow")
        self.assertEqual(fr.arrow.comparison.used, "legacy")
        self.assertEqual((fr.phi, fr.arrow.conf, fr.arrow.n_pixels), (old.phi, old.conf, old.n_pixels))

    def test_mixed_jpeg_stability(self):
        for speed, theta in ((3, 359), (7, 90), (12, 225)):
            im = Image.fromarray(raster(theta, 6, .82, speed, textured=True))
            mixed = dict(conditions(im))["mixed"]
            angles = []
            for quality in JPEG_QUALITIES:
                rgb = np.asarray(jpeg(mixed, quality))
                fr = W.read_wind(rgb, DIAL, speed=speed, do_ocr=False, angle_mode="axis")
                self.assertLess(W._ang_gap(fr.theta, theta), 2)
                angles.append(fr.theta)
            self.assertLess(span(angles), 1)

    def test_dark_empty_panel_does_not_create_arrow(self):
        blank = np.full((300, 300, 3), (40, 115, 29), dtype=np.uint8)
        fr = W.read_wind(blank, DIAL, speed=0, do_ocr=False, angle_mode="axis")
        self.assertTrue(fr.no_wind)
        self.assertIsNone(fr.theta)
        fr = W.read_wind(blank, DIAL, speed=7, do_ocr=False, angle_mode="axis")
        self.assertIsNone(fr.arrow)


class AngleStabilityTests(unittest.TestCase):
    def test_recompressed_stationary_images(self):
        original, selected = [], []
        for theta in (359, 45, 90, 135, 180):
            im = Image.fromarray(raster(theta, 4, DIAL.k))
            old, new = [], []
            for quality in JPEG_QUALITIES:
                fr = W.read_wind(np.asarray(jpeg(im, quality)), DIAL, speed=7,
                                 do_ocr=False, angle_mode="axis")
                old.append(fr.arrow.comparison.legacy)
                new.append(fr.theta)
            original.append(span(old))
            selected.append(span(new))
        self.assertLess(max(selected), 1)
        self.assertLess(np.median(selected), np.median(original))

    def test_circular_span(self):
        self.assertEqual(span([359.5, 0, .5]), 1)
        self.assertEqual(span([0, 360]), 0)
        self.assertEqual(span([90]), 0)

    def test_turn_crossing_zero_without_extra_lag(self):
        for mode in ("legacy", "shadow", "axis"):
            self.assertEqual(list(turn_response(mode)), [O.TURN_RUN] * 12)

    def test_low_confidence_flip_guard(self):
        rec = object.__new__(O.Recognizer)
        rec._reset_angle_state()
        self.assertEqual(rec._flip_guard(359, 1), 359)
        for _ in range(O.FLIP_RUN - 1):
            self.assertEqual(rec._flip_guard(179, .2), 359)
        self.assertEqual(rec._flip_guard(179, .2), 179)
        self.assertEqual(rec._flip_guard(359, 1), 359)
