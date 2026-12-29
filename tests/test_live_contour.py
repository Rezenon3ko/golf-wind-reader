"""离线验证实际默认读数、跨帧行为和用户选择，不需要 OBS。"""
import contextlib
import io
import os
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

import obs_live_wind_reader as live
import wind_reader as wind

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "字形素材" / "NSSR" / "风向图"


def reader(game):
    with patch.dict(os.environ), contextlib.redirect_stdout(io.StringIO()):
        os.environ.pop("NSS_READER_MODE", None)
        os.environ.pop("NSS_ANGLE_MODE", None)
        return live.Recognizer(SimpleNamespace(game=game, verbose=False))


def frame(game, n, angle=45, *, left=False, dx=0, color=None, vertical=0):
    """按两种窗口布局回绘一张带有已知方向的测试帧。"""
    remix = game == "nssr"
    x = (230 if left else 1690) + dx
    y = 158 if remix else 140
    image = Image.new("RGB", (1920, 1080), "#406080")
    draw = ImageDraw.Draw(image)
    r = 118 if remix else 115
    draw.ellipse((x-r, y-r, x+r, y+r), fill="#233537", outline="white", width=3)
    key = "nssr_" if remix else ""
    with np.load(ROOT / "speed_labels.npz") as data:
        word = np.hstack((data[key+"digits"][n], data[key+"unit"]))
    scale = 1.167 if remix else 1.
    offset = (-20 if n < 10 else -11) + int(remix) - (3 if n in (1, 11) else 0)
    label = Image.fromarray((45 + .8*word).astype(np.uint8))
    label = label.resize(tuple(round(d*scale) for d in label.size))
    image.paste(label, (x+round((offset-52)*scale), y+round((46 if remix else 42)*scale)))
    rgb = np.array(image)
    if n:
        yy, xx = np.ogrid[-64:64, -72:72]
        yy = yy / (.79 if remix else .82)
        rad = np.radians(angle)
        f = xx*np.sin(rad) - yy*np.cos(rad)
        u = abs(xx*np.cos(rad) + yy*np.sin(rad))
        length, shoulder = (46, 0) if remix else (50, 9)
        side = ((f >= -length) & (f < shoulder) & (u < 11)) | (
            (f >= shoulder) & (u < (length-f)*.67))
        row = y-(46 if remix else 49)+vertical
        roi = rgb[row-64:row+64, x-72:x+72]
        roi[(xx**2+yy**2) < 60**2] = [70, 190, 52]
        colors = [(32, 220, 240), (200, 246, 41) if remix else (240, 235, 0), (240, 76, 170)]
        roi[side] = colors[((color or n)-1)//5]
    return rgb


def feed(r, rgb, count, start):
    for i in range(count):
        with patch.object(time, "time", return_value=start+i/live.FPS):
            st = r.recognize(rgb)
    return st


class ContourTests(unittest.TestCase):
    def test_default_both_layouts_and_sides(self):
        for game in ("nss", "nssr"):
            rec = reader(game)
            self.assertEqual((rec.mode, rec.angle_mode), ("panel", "contour"))
            for i, n in enumerate(range(1, 16)):
                with self.subTest(game=game, n=n):
                    angle = (i*23+7) % 360
                    st = rec.recognize(frame(game, n, angle, left=i%2, dx=(i%3-1)*12))
                    self.assertTrue(st["ok"])
                    self.assertTrue(st["label"].joint)
                    self.assertEqual(st["raw_speed"], n)
                    self.assertEqual(st["arrow"].source, "七边拟合")
                    self.assertLess(wind._ang_gap(st["raw_theta"], angle), 1.5)

    def test_conflict_manual_choice_and_calm(self):
        for game in ("nss", "nssr"):
            with self.subTest(game=game):
                rec = reader(game)
                count = live._frames(1.5)
                st = feed(rec, frame(game, 7), count, 100.)
                self.assertTrue(st["speed_locked"])
                other = frame(game, 9)
                st = feed(rec, other, live.CONFIRM_FRAMES, 102.)
                self.assertEqual((st["raw_speed"], st["speed"]), (9, 7))
                self.assertEqual([v for v, *_ in st["choice_options"]], [7, 9])
                rec.choose(9)
                st = feed(rec, other, 1, 106.)
                self.assertEqual(st["speed"], 9)
                self.assertFalse(st["need_choice"])
                self.assertEqual(st["wind"], wind.wind_metrics(9., st["theta"]))
                calm = frame(game, 0)
                self.assertTrue(rec.recognize(calm)["no_wind"])
                self.assertEqual(rec.locked, 9)
                self.assertTrue(rec.recognize(calm)["no_wind"])
                self.assertIsNone(rec.locked)

    def test_partial_label_and_color_conflict_cannot_lock(self):
        for game in ("nss", "nssr"):
            for missing in (True,False):
                with self.subTest(game=game, missing=missing):
                    rec = reader(game)
                    rgb = frame(game, 8 if missing else 13, color=8)
                    if missing:
                        if game == "nssr":
                            rgb[211:250, 1632:1667] = 0
                        else:
                            rgb[182:216, 1620:1670] = 0
                    st = feed(rec, rgb, 2, 100.)
                    self.assertTrue(st["ok"])
                    self.assertIsNone(st["raw_speed"])
                    self.assertEqual(st["speed_range"], (6, 10))
                    self.assertFalse(rec.votes)
                    st = feed(rec, rgb, 1, 104.)
                    self.assertTrue(st["need_choice"])
                    st = feed(rec, rgb, 1, 110.)
                    self.assertEqual(len(st["choice_options"]), 15)
                    rec.choose(8)
                    self.assertEqual(rec.recognize(rgb)["speed"], 8)

    def test_turn_wrap_reverse_and_spike(self):
        for game in ("nss", "nssr"):
            rec = reader(game)
            for angle in (348, 352, 356, 359, 1, 5, 10, 30, 12):
                with self.subTest(game=game, angle=angle):
                    st = rec.recognize(frame(game, 8, angle))
                    self.assertLess(wind._ang_gap(st["theta"], angle), 1.2)
            big = frame(game, 8, 115)
            self.assertLess(wind._ang_gap(rec.recognize(big)["theta"], 12), 1.)
            self.assertLess(wind._ang_gap(rec.recognize(big)["theta"], 115), 1.)

    def test_another_nss_height_and_unexplained_tens(self):
        rgb = frame("nss", 5, 90, vertical=19)
        rgb[188:210, 1622:1632] = 255
        st = reader("nss").recognize(rgb)
        self.assertIsNone(st["raw_speed"])
        self.assertEqual(st["speed_range"], (1, 5))
        self.assertLess(wind._ang_gap(st["raw_theta"], 90), 1.)

    def test_symmetric_bar_cannot_supply_direction(self):
        image = np.full((300, 300, 3), [65, 190, 48], np.uint8)
        image[91:114, 100:201] = [240, 235, 0]
        d = wind.Dial(wind.KIND_GAUGE, 150, 150, 115.2)
        self.assertIsNone(wind.read_wind(image, d, speed=7, do_ocr=False).theta)

    @unittest.skipUnless(SAMPLES.is_dir(), "本机未保留游戏截图")
    def test_real_samples_and_shift(self):
        for n in range(16):
            with self.subTest(speed=n), Image.open(SAMPLES/f"{n}.png") as img:
                for dx,dy in ((0,0),(-14,8)):
                    st=reader("nssr").recognize(np.roll(np.asarray(img.convert("RGB")), (dy,dx),(0,1)))
                    self.assertTrue(st["ok"])
                    self.assertEqual(st["raw_speed"], n)
                    self.assertEqual(st.get("no_wind",False), not n)
                    if n:
                        self.assertEqual(st["arrow"].pose.guide_name, "白边")


if __name__ == "__main__":
    unittest.main()
