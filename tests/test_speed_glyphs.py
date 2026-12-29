"""覆盖 NSS 单字识别、共用字形库和真实风速回放，无需连接 OBS。"""
import contextlib
import io
import os
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

import obs_live_wind_reader as live
import speed_labels
import wind_reader as wind


ROOT = Path(__file__).resolve().parents[1]
NSS = ROOT / "nss风向"


def jpeg(image, quality):
    data = io.BytesIO()
    image.save(data, "JPEG", quality=quality)
    with Image.open(data) as decoded:
        return np.array(decoded.convert("RGB"))


class SpeedGlyphTests(unittest.TestCase):
    def setUp(self):
        self.state = wind.OcrState()
        self.assertEqual(wind.load_glyph_bank(ROOT / "glyph_bank.npz", self.state), 10)

    def test_one_shared_glyph_per_digit(self):
        self.assertEqual(set(self.state.bank), set("0123456789"))
        self.assertIs(self.state.bank, self.state.nssr)
        for digit, templates in self.state.bank.items():
            with self.subTest(digit=digit):
                self.assertEqual(len(templates), 1)
                self.assertEqual(templates[0].shape, (48, 32))
        holes = [wind._hole_count(self.state.bank[k][0] > .5) for k in "689"]
        self.assertEqual(holes, [1, 2, 1])

    def test_dense_white_digits_and_double_digits(self):
        # 使用整行灰度素材生成高对比度画面，独立于待测的单字模板。
        with np.load(ROOT / "speed_labels.npz") as z:
            lines = [np.hstack((digits, z["unit"])) for digits in z["digits"]]
        for n, line in enumerate(lines):
            for cut in (85, 110, 145, 170):
                with self.subTest(speed=n, cut=cut):
                    pixels = np.where(line > cut, 255, 48).astype(np.uint8)
                    image = Image.fromarray(pixels).convert("RGB")
                    if n == 8:
                        a, b = wind._glyph_windows(image)[0][0]
                        self.assertGreater(np.mean(pixels[:, a:b] == 255), .5)
                    result = wind.match_glyphs(image, self.state)
                    self.assertIsNotNone(result)
                    self.assertEqual(result[0], str(n))

    @unittest.skipUnless((NSS / "8.png").is_file(), "需要本机 NSS 原图")
    def test_real_eight_locks_without_manual_choice(self):
        with Image.open(NSS / "8.png") as im:
            original = im.convert("RGB")
        for mode, angle in (("panel", "contour"), ("shadow", "shadow")):
            with self.subTest(mode=mode), patch.dict(
                os.environ, NSS_READER_MODE=mode, NSS_ANGLE_MODE=angle
            ), contextlib.redirect_stdout(io.StringIO()):
                reader = live.Recognizer(SimpleNamespace(game="nss", verbose=False))
                for i, quality in enumerate((None, 90, 87, 93, 88, 94, 89, 92, 91)):
                    rgb = np.array(original) if quality is None else jpeg(original, quality)
                    with patch.object(time, "time", return_value=100 + i * .1):
                        st = reader.recognize(rgb)
                    self.assertTrue(st["ok"])
                    self.assertEqual(st["raw_speed"], 8)
                    self.assertEqual(st["band_source"], "strict")
                    self.assertFalse(st.get("need_choice"))
                self.assertEqual(reader.locked, 8)

    @unittest.skipUnless((NSS / "15.png").is_file(), "需要本机 NSS 原图")
    def test_real_nss_glyphs_after_jpeg(self):
        # 强制走单字路径，以免清晰的整行读数掩盖单字识别失败。
        labels = speed_labels.load(ROOT / "speed_labels.npz")
        for path in NSS.glob("*.png"):
            if not path.stem.isdecimal():
                continue
            with self.subTest(image=path.name), Image.open(path) as im:
                rgb = jpeg(im.convert("RGB"), 90)
                dial, _ = wind.register_panel(rgb, labels, "nss")
                self.assertIsNotNone(dial)
                result = wind.ocr_speed(rgb, dial, self.state)
                self.assertEqual(result["value"], int(path.stem))

    @unittest.skipUnless(all((NSS / name).is_file() for name in ("6.png", "8.png")),
                         "需要本机 NSS 的 6 和 8 m/s 原图")
    def test_same_band_six_to_eight_needs_confirmation(self):
        with patch.dict(os.environ, NSS_READER_MODE="panel", NSS_ANGLE_MODE="contour"), \
                contextlib.redirect_stdout(io.StringIO()):
            reader = live.Recognizer(SimpleNamespace(game="nss", verbose=False))
        for n, count in ((6, live._frames(1.5)), (8, live.CONFIRM_FRAMES)):
            with Image.open(NSS / f"{n}.png") as im:
                rgb = jpeg(im.convert("RGB"), 90)
            for i in range(count):
                with patch.object(time, "time", return_value=100 + n + i/live.FPS):
                    st = reader.recognize(rgb)
                self.assertEqual(st["raw_speed"], n)
                self.assertEqual(st["speed"], 6)
            self.assertEqual(reader.locked, 6)
        self.assertEqual([option[0] for option in st["choice_options"]], [6, 8])
        reader.choose(8)
        st = reader.recognize(rgb)
        self.assertEqual(st["speed"], 8)
        self.assertFalse(st["need_choice"])


if __name__ == "__main__":
    unittest.main()
