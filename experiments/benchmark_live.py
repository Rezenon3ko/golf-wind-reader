"""回放真实 Recognizer。--source 指向导出的历史源码目录，素材始终从当前项目读取。"""
import argparse
import contextlib
import io
import sys
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def replay_locks(O):
    """用相同的观测序列比较锁定行为，不把合成输入混入截图统计。"""
    def new():
        with contextlib.redirect_stdout(io.StringIO()):
            return O.Recognizer(SimpleNamespace(verbose=False))

    def frame(value, weak=False):
        return SimpleNamespace(speed=value, speed_range=None, speed_note="?" if weak else "",
                               ocr={"conf": 0.95}, arrow_band=O.W.wind_color(value),
                               read_mode="weak" if weak else "strict", band_source="strict")

    def push(r, fr, now):
        with patch.object(O.time, "time", return_value=now):
            r._update_lock(fr)

    for weak in (False, True):
        rec = new()
        for i in range(13):
            push(rec, frame(7, weak), 100+i/4)
            if i in (3, 12):
                print("弱读" if weak else "严格", i+1, "帧", "锁定", rec.locked,
                      "弹窗", bool(rec.choice_options))
    for alternating in (True, False):
        rec = new()
        rec.locked = 7.0
        for i in range(O.LOCK_VALUE_RUN):
            push(rec, frame(8+i%2 if alternating else 8), 100+i/4)
        print("交替" if alternating else "连续", "冲突后弹窗", bool(rec.choice_options))
        if not alternating:
            push(rec, frame(8), 110)
            print("冲突超时后选项数", len(rec.choice_options or []))


def two_digit_samples(samples):
    """用留出的单字组成两位数，改变字距。只测风速和判档，不验证真实箭头测角。"""
    from PIL import ImageDraw
    from compare_readers import jpeg

    def load(n, i):
        return Image.open(samples / str(n) / f"{n}-{i}.png").convert("RGB")

    for n in range(10, 16):
        for i in (2, 3):
            first = load(1, i).crop((1650, 182, 1663, 216))
            last = load(n % 10, i)
            x0, x1 = (1650, 1732) if n == 11 else (1645, 1735)
            tail = last.crop((x0, 182, x1, 216))
            for gap in (2, 5):
                im = load(6, i)
                draw = ImageDraw.Draw(im)
                draw.rectangle((1622, 181, 1757, 217), fill=(55, 75, 90))
                left = 1690 - (first.width + tail.width + gap)//2
                im.paste(first, (left, 182))
                im.paste(tail, (left + first.width + gap, 182))
                if n > 10:
                    draw.ellipse((1628, 50, 1752, 168), fill=(72, 190, 52))
                    draw.polygon([(1640, 100), (1705, 100), (1705, 87), (1741, 108),
                                  (1705, 129), (1705, 116), (1640, 116)], fill=(240, 76, 170))
                yield n, np.asarray(jpeg(im, 90))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--sequences-only", action="store_true")
    parser.add_argument("--two-digit-only", action="store_true")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat 必须为正")
    sys.path.insert(0, str(args.source.resolve()))
    import obs_live_wind_reader as O
    from compare_readers import variants
    W = O.W
    with contextlib.redirect_stdout(io.StringIO()):
        mode = getattr(O.Recognizer(SimpleNamespace(verbose=False)), "mode", "baseline")
    print("source", W.__file__, "mode", mode, "repeat", args.repeat)
    replay_locks(O)
    if args.sequences_only:
        return
    timings = defaultdict(list)
    totals = defaultdict(Counter)
    samples = ROOT / "字形素材" / "多帧样本"
    if not samples.is_dir():
        parser.error("缺少本地 字形素材/多帧样本")

    def measure(rgb, truth, group, cold):
        key = ("冷启动 " if cold else "缓存 ") + group
        observed = set()
        for _ in range(args.repeat):
            # 不复用上一张图的票、锁定值或角度。初始化和模板载入不计时。
            with contextlib.redirect_stdout(io.StringIO()):
                rec = O.Recognizer(SimpleNamespace(verbose=False))
            if not cold:
                h, w = rgb.shape[:2]
                x, y, r = W.GAUGE_PRIOR
                rec.dial = W.Dial(W.KIND_GAUGE, x*w, y*h, r*w, W.DEFAULT_K)
                rec.shape = h, w
            t = perf_counter()
            st = rec.recognize(rgb)
            timings[key].append((perf_counter()-t)*1000)
            observed.add((st.get("speed") if st["ok"] else None, bool(st.get("dial")),
                          bool(st.get("ok")), bool(rec.votes)))
        if len(observed) != 1:
            raise RuntimeError(f"{key} 重放结果不一致 {observed}")
        val, passed, ok, vote = observed.pop()
        if truth is not None and val != truth:
            print(key, "真值", truth, "读出", val, st.get("ocr"))
        if truth is None and ok:
            raise RuntimeError("无盘时误报")
        totals[key]["可投票"] += int(vote)
        totals[key]["过闸"] += int(passed)
        totals[key]["对" if val == truth else "空" if val is None else "错"] += 1

    if args.two_digit_only:
        for n, rgb in two_digit_samples(samples):
            measure(rgb, n, "合成两位数", False)
        print(totals, "P50/P95 ms", np.percentile(timings["缓存 合成两位数"], [50, 95]).round(2))
        return
    for n in range(10):
        for i in (2, 3):
            im = Image.open(samples / str(n) / f"{n}-{i}.png").convert("RGB")
            for name, sample in variants(im):
                rgb = np.asarray(sample)
                measure(rgb, n, name, False)
                if name in ("JPEG90", "dim 0.62", "540p Q55"):
                    measure(rgb, n, name, True)
    for p in sorted((ROOT / "dist" / "NSS日志").glob("nss-fail-*.jpg")):
        print("诊断图按无盘计，请核对", p.name)
        rgb = np.asarray(Image.open(p).convert("RGB"))
        for cold in (False, True):
            measure(rgb, None, "无盘", cold)
    for key, ts in timings.items():
        counts = totals[key]
        print(key, "对/错/空", "/".join(str(counts[k]) for k in "对错空"),
              "过闸", counts["过闸"], "入票", counts["可投票"], "P50/P95 ms", np.percentile(ts, [50, 95]).round(2))


if __name__ == "__main__":
    main()
