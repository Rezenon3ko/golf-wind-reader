"""锁定、整值匹配和接入回归。只依赖随程序分发的两个模板库。"""
from contextlib import redirect_stdout
from dataclasses import replace
import io
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

import obs_live_wind_reader as O
import speed_labels as L
import wind_reader as W

ROOT = Path(__file__).resolve().parents[1]


def reader(mode="hybrid"):
    with patch.dict(os.environ, NSS_READER_MODE=mode), redirect_stdout(io.StringIO()):
        return O.Recognizer(SimpleNamespace(verbose=False))


def reading(value=7, **kwargs):
    fr = W.FrameReading(ok=True, speed=value, arrow_band=W.wind_color(value), theta=20,
                        ocr={"conf": 0.95}, read_mode="strict", band_source="strict")
    return replace(fr, **kwargs)


def push(rec, fr, n, start=100):
    for i in range(n):
        with patch.object(O.time, "time", return_value=start+i/O.FPS):
            rec._update_lock(fr)


class VotingTests(unittest.TestCase):
    def test_strict_locks_after_span(self):
        rec = reader()
        n = max(O.LOCK_EARLY_VOTES, O.LOCK_MIN_VOTES, math.ceil(O.LOCK_EARLY_SPAN_S * O.FPS) + 1)
        push(rec, reading(), n-1)
        self.assertIsNone(rec.locked)
        push(rec, reading(), 1, 100+(n-1)/O.FPS+1e-6)
        self.assertEqual(rec.locked, 7)

    def test_weak_or_unverified_never_locks(self):
        for changes in ({"speed_note": "?"}, {"read_mode": "recheck"},
                        {"read_mode": "weak"}, {"band_source": "relaxed"},
                        {"band_source": "generic"}, {"arrow_band": W.wind_color(3)}):
            with self.subTest(changes=changes):
                rec = reader()
                push(rec, reading(**changes), O._frames(O.WIND_MEASURE_S) + 2)
                self.assertFalse(rec.votes)
                self.assertIsNone(rec.locked)
                self.assertEqual(rec.choice_options[0][0], 7)

    def test_one_vote_then_range_opens_choices(self):
        rec = reader()
        push(rec, reading(), 1)
        push(rec, reading(None, speed_range=(6, 10), read_mode="range"), 1, 103)
        self.assertIsNone(rec.locked)
        self.assertEqual({row[0] for row in rec.choice_options}, set(range(6, 11)))
        push(rec, reading(), 6, 104)
        self.assertIsNone(rec.locked)
        rec.choose(10)
        push(rec, reading(), 1, 106)
        self.assertEqual(rec.locked, 10)
        self.assertIsNone(rec.choice_options)

    def test_replacement_must_be_consecutive(self):
        rec = reader()
        rec.locked = 7
        for i in range(2 * O.LOCK_VALUE_RUN):
            rec._update_lock(reading(8+i%2))
        self.assertIsNone(rec.choice_options)
        self.assertEqual(rec.value_run, 1)
        rec._update_lock(reading(12))
        self.assertEqual(rec.value_run, 0)
        self.assertEqual(rec.break_run, 1)
        rec._wind_gone()
        self.assertEqual(rec.break_run, 0)
        push(rec, reading(9), O.LOCK_VALUE_RUN)
        self.assertEqual([v[0] for v in rec.choice_options], [7, 9])
        push(rec, reading(9), 1, rec.ask_since + O.CHOICE_TIMEOUT_S)
        self.assertEqual(len(rec.choice_options), 15)
        push(rec, reading(12), O.LOCK_BREAK_RUN)
        self.assertIsNone(rec.locked)
        self.assertIsNone(rec.choice_options)

    def test_zero_needs_two_consecutive_frames_and_preserves_raw(self):
        rec = reader("legacy")
        rec.locked = 7
        rec.dial = W.Dial(W.KIND_GAUGE, 150, 150, 115)
        rec.shape = (300, 300)
        rgb = np.zeros((300, 300, 3), dtype=np.uint8)
        zero = reading(0, no_wind=True, theta=None)
        with patch.object(W, "gauge_verified", return_value=True), patch.object(
                W, "read_wind", side_effect=[zero, reading(8), zero, zero]):
            rec.recognize(rgb)
            self.assertEqual(rec.locked, 7)
            st = rec.recognize(rgb)
            self.assertEqual((st["speed"], st["raw_speed"], st["raw_theta"]), (7, 8, 20))
            self.assertIn("ocr", st)
            rec.recognize(rgb)
            self.assertEqual(rec.locked, 7)
            rec.recognize(rgb)
            self.assertIsNone(rec.locked)


def scene(n, *, dx=0, dy=0, unit=True, ring=True, brightness=1., left=False):
    """仅为几何/控制流构造输入。模板回绘不用于报告真机准确率。"""
    im = Image.new("RGB", (1920, 1080), "#406080")
    draw = ImageDraw.Draw(im)
    cx, cy = (230 if left else 1690)+dx, 140+dy
    if ring:
        draw.ellipse((cx-115, cy-115, cx+115, cy+115), outline="white", width=3)
    draw.ellipse((cx-60, cy-75, cx+60, cy+22), fill=(65, 190, 48))
    if n:
        color = (0, 216, 240) if n < 6 else (240, 235, 0) if n <= 10 else (240, 76, 170)
        draw.polygon([(cx+x, cy+y-30) for x, y in
                      [(-50,-8),(15,-8),(15,-20),(51,0),(15,20),(15,8),(-50,8)]], fill=color)
    with np.load(ROOT / "speed_labels.npz", allow_pickle=False) as bank:
        row = np.hstack((bank["digits"][n], bank["unit"] * int(unit)))
    x = cx + (-11 if n >= 10 else -23 if n == 1 else -20)
    im.paste(Image.fromarray((60 + row*0.75).astype("uint8")).convert("RGB"),
             (x-L.NUMBER, cy+42))
    return (np.asarray(im)*brightness).astype("uint8")


class LabelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = L.load(ROOT / "speed_labels.npz")
        cls.d = W.Dial(W.KIND_GAUGE, 1690, 140, 115.2)

    def test_all_labels_aligned_and_dim(self):
        for n in range(16):
            with self.subTest(n=n):
                result = L.inspect(scene(n, dx=5, dy=-4, brightness=0.62), self.d, self.bank)
                self.assertIsNotNone(result)
                self.assertEqual(result.value, n)

    def test_requires_both_ring_and_unit(self):
        for change in ({"unit": False}, {"ring": False}):
            self.assertIsNone(L.inspect(scene(8, **change), self.d, self.bank))
        self.assertIsNone(L.inspect(scene(8)[:50, :50], self.d, self.bank))

    def test_synthetic_needs_confirmation_and_color(self):
        label = L.inspect(scene(15), self.d, self.bank)
        label = replace(label, synthetic=True)
        for other in (None, 1, 14):
            self.assertIsNone(W._combine_label(label, dict(value=other), W.wind_color(15))["value"])
        glyph = dict(value=15, conf=0.97)
        self.assertEqual(W._combine_label(label, glyph, W.wind_color(15))["value"], 15)
        self.assertIsNone(W._combine_label(label, glyph, W.wind_color(3))["value"])

    def test_real_pipeline_for_two_digits(self):
        for n in range(10, 16):
            with self.subTest(n=n):
                st = reader().recognize(scene(n))
                self.assertTrue(st["ok"], st)
                self.assertEqual(st["speed"], n, st.get("ocr"))
                self.assertEqual(st["band_source"], "strict")

    def test_shadow_observes_before_rejection_and_hybrid_handles_left(self):
        rgb = scene(7, brightness=0.62, left=True)
        with patch.object(W, "find_dials", return_value=[]):
            shadow = reader("shadow").recognize(rgb)
            self.assertFalse(shadow["ok"])
            self.assertEqual(shadow["label"].value, 7)
            hybrid = reader().recognize(rgb)
            self.assertEqual(hybrid["speed"], 7)
            self.assertLess(hybrid["dial"].cx, 960)

    def test_dark_axis_reading_cannot_supply_strict_lock_votes(self):
        for speed in (3, 7, 12):
            rec = reader()
            rec.angle_mode = "axis"
            rgb = scene(speed, brightness=.62, left=True)
            for _ in range(4):
                st = rec.recognize(rgb)
                self.assertEqual(st["arrow"].comparison.used, "axis")
                self.assertEqual(st["band_source"], "relaxed")
                self.assertLess(W._ang_gap(st["raw_theta"], 90), 1)
            self.assertFalse(rec.votes)
            self.assertIsNone(rec.locked)

    def test_cold_start_with_grass_and_overlapping_rim(self):
        from experiments.benchmark_background import background

        for theta, speed, seed in ((180, 7, 37), (7, 3, 700), (35, 12, 6)):
            rgb = scene(speed)
            patch_rgb = background(theta, speed, "same", seed)
            rgb[59:175, 1610:1770] = patch_rgb[69:185, 70:230]
            st = reader("shadow").recognize(rgb)
            self.assertTrue(st["ok"])
            self.assertEqual(st["raw_speed"], speed)
            self.assertLess(W._ang_gap(st["raw_theta"], theta), 5)

    def test_no_stale_match(self):
        rec = reader()
        self.assertEqual(rec.recognize(scene(6))["speed"], 6)
        self.assertFalse(rec.recognize(scene(6, unit=False))["ok"])
        self.assertEqual(rec.recognize(scene(9))["raw_speed"], 9)

    def test_corrupt_bank_falls_back(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing.npz"
            self.assertIsNone(L.load(path))
            path.write_bytes(b"broken")
            self.assertIsNone(L.load(path))
            np.savez(path, version=999)
            self.assertIsNone(L.load(path))
        with patch.object(L, "load", return_value=None):
            self.assertEqual(reader().mode, "legacy")

    def test_rescale_low_resolution_before_morphology(self):
        im = Image.fromarray(scene(4)).resize((960, 540), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=55, subsampling=2)
        rgb = np.asarray(Image.open(buf).convert("RGB"))
        st = reader().recognize(rgb)
        self.assertEqual(st["speed"], 4)
        self.assertEqual(st["ocr"]["glyph"], 4)

    def test_narrow_spacing_on_11_does_not_truncate(self):
        rgb = scene(11)
        x = 1690-11-L.NUMBER
        patch = rgb[182:216, x:x+26]
        prefix = patch[:, 8:23].copy()
        patch[:] = 60
        rgb[182:216, x+18:x+33] = prefix
        st = reader().recognize(rgb)
        self.assertEqual(st["raw_speed"], 11)
        self.assertEqual(st["label"].value, 11)

    def test_unexplained_leading_ink_can_never_be_a_single_digit(self):
        rgb = scene(5)
        rgb[188:210, 1622:1632] = 255
        st = reader().recognize(rgb)
        self.assertIsNone(st["raw_speed"])
        self.assertEqual(st["speed_range"], (1, 5))

    def test_large_offset_refits_ring(self):
        rgb = scene(6, dx=10, dy=6)
        self.assertIsNone(L.inspect(rgb, self.d, self.bank))
        with patch.object(W, "find_dials", return_value=[]):
            st = reader().recognize(rgb)
        self.assertTrue(st["ok"])
        self.assertAlmostEqual(st["dial"].cx, 1700, delta=2)
        self.assertEqual(st["speed"], 6)

    def test_digit_occlusion_keeps_direction_and_range(self):
        rgb = scene(7)
        rgb[182:216, 1618:1670] = 60
        rec = reader()
        st = rec.recognize(rgb)
        self.assertTrue(st["ok"])
        self.assertIsNone(st["speed"])
        self.assertEqual(st["speed_range"], (6, 10))
        self.assertIsNotNone(st["theta"])
        self.assertFalse(rec.votes)

    def test_diagnostics_preserve_original_measurement(self):
        import json
        import overlay
        rgb = scene(8)
        rec = reader()
        rec.locked = 7
        st = rec.recognize(rgb)
        with tempfile.TemporaryDirectory() as directory, patch.object(
                overlay, "_artifact_dir", return_value=directory), patch.object(
                overlay.Reader, "_DUMPS", 0):
            overlay.Reader._dump(rgb, st)
            meta = json.loads((Path(directory) / "nss-fail-1.json").read_text(encoding="utf-8"))
            self.assertEqual((meta["raw_speed"], meta["speed"]), (8, 7))
            box = meta["box"]
            with Image.open(Path(directory) / "nss-fail-1-dial.png") as im:
                np.testing.assert_array_equal(im, rgb[box[1]:box[3], box[0]:box[2]])


class GlyphScoringTests(unittest.TestCase):
    def test_weak_accept_uses_entire_speed(self):
        # 第二位低于严格线，但允许整值补救。第一位 1 单独不属于黄档或品红档。
        for n in range(10, 16):
            with self.subTest(n=n):
                self.assertIsNone(self._score(n, 0.55, 0.20, weak=False))
                result = self._score(n, 0.55, 0.20, weak=True)
                self.assertEqual(result[0], str(n))

    def test_close_scores_do_not_pass_strict(self):
        self.assertIsNone(self._score(12, 0.93, 0.90))
        self.assertIsNone(self._score(12, 0.75, 0.68))
        self.assertEqual(self._score(12, 0.93, 0.85)[0], "12")
        self.assertEqual(self._score(12, 0.75, 0.63)[0], "12")

    def _score(self, n, top, other, weak=False):
        state = W.OcrState(bank={str(d): [d] for d in range(10)})
        matrices = [np.full((48, 32), i) for i in (1, 2)]

        def similarity(g, d):
            if g is matrices[0]:
                return 1.0 if d == 1 else 0.0
            return top if d == n % 10 else other

        allowed = (lambda v: 6 <= v <= 10) if n == 10 else (lambda v: 11 <= v <= 15)
        with patch.object(W, "_glyph_windows", return_value=[[(0, 14), (18, 42)], [(0, 14)]]), \
                patch.object(W, "_glyph_norm", side_effect=matrices), \
                patch.object(W, "_glyph_sim_soft", side_effect=similarity), \
                patch.object(W, "_template_holes", return_value=0), \
                patch.object(W, "_hole_count", return_value=0):
            return W.match_glyphs(Image.new("RGB", (64, 48)), state, allowed, weak)
