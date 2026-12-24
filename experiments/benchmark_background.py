"""正常亮度下的复杂背景回放。默认使用已知角度的合成图，--real 用本地整帧。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
COLORS = {3: (0, 216, 240), 7: (240, 235, 0), 12: (240, 76, 170)}
SCENES = ("foliage", "sky", "other", "same")


def background(theta, speed, scene, seed, *, k=.82, empty=False):
    """纹理只出现在盘面外，箭头、条纹与侧壁在最上层。坐标为 1080p 局部。"""
    from experiments.compare_readers import jpeg

    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:300, :300]
    x, y = x - 150, y - 150
    detail = rng.normal(size=x.shape)
    texture = np.asarray(Image.fromarray(rng.normal(size=(36, 36)).astype('f')).resize(
        (300, 300), Image.Resampling.BICUBIC))
    cloud = np.sin(.061*x + .035*y + seed) + .55*texture
    if scene == "sky":
        layer = np.where((cloud > .8)[..., None], [212, 239, 250], [58, 167, 212])
    else:
        layer = np.where((cloud > 0)[..., None], [87, 135, 53], [17, 72, 56])
    layer = layer + (14*detail + 11*texture)[..., None]
    if scene in ("same", "other"):
        color = COLORS[speed if scene == "same" else {3: 7, 7: 12, 12: 3}[speed]]
        # 盘沿连续色块和细碎斑点，模拟同档/异档彩色背景从透明处透出。
        blobs = ((x + (seed % 3 - 1)*31)**2 + (y + 85)**2 < (37+6*texture)**2)
        blobs |= (cloud > 1.1) & (texture > .4)
        layer[blobs] = color + (7*detail[blobs])[:, None]
    grass = x*x + ((y+23)/k)**2 < 60**2
    layer[grass] = [117, 200, 48] + (15*detail[grass])[:, None]
    if not empty:
        # 使用独立的三角头/平尾几何。真实尺寸附近随机改变中心、头宽、杆宽和侧壁高度。
        a = np.radians(theta)
        dx, dy = x-rng.uniform(-2, 2), y+rng.uniform(46, 52)
        half = rng.uniform(48, 52)
        shoulder = rng.uniform(6, 13)
        width, head = rng.uniform(10, 13), rng.uniform(24, 28)
        t = dx*np.sin(a) - dy*np.cos(a)/k
        p = np.abs(dx*np.cos(a) + dy*np.sin(a)/k)
        top = ((t >= -half) & (t < shoulder) & (p <= width)) | (
            (t >= shoulder) & (t <= half) & (p <= (half-t)*head/(half-shoulder)))
        color = np.array(COLORS[speed])
        for offset in range(1, rng.integers(7, 13)):
            layer[offset:][top[:-offset]] = .69*color
        layer[top] = color * (.94+.06*np.cos(t[top, None]*.5))
    return np.asarray(jpeg(Image.fromarray(np.clip(layer, 0, 255).astype('uint8')), 90))


def cases(start=0):
    for i in range(24):
        for j, speed in enumerate(COLORS):
            yield (15*i + start) % 360, speed, 3*i+j+100*start


def synthetic(W, mode, start, k):
    dial = W.Dial(W.KIND_GAUGE, 150, 150, 115.2, k)
    for scene in SCENES:
        outcomes = Counter()
        errors = []
        for theta, speed, seed in cases(start):
            rgb = background(theta, speed, scene, seed, k=k)
            if W.detect_arrow_band(rgb, dial) != W.wind_color(speed):
                outcomes["band_error"] += 1
            fr = W.read_wind(rgb, dial, speed=speed, do_ocr=False, angle_mode=mode)
            if fr.theta is None:
                outcomes["missing"] += 1
            else:
                err = W._ang_gap(theta, fr.theta)
                errors.append(err)
                outcomes["within5"] += int(err <= 5)
                outcomes["flip"] += int(err > 90)
            if (seed // 3) % 3 == 0:
                empty = background(theta, speed, scene, seed, k=k, empty=True)
                outcomes["empty_band"] += int(W.detect_arrow_band(empty, dial) is not None)
                other = W.read_wind(empty, dial, speed=speed, do_ocr=False, angle_mode=mode)
                outcomes["empty_direction"] += int(other.theta is not None)
        print(scene, len(errors), "P50/P95/max", np.percentile(errors, [50, 95, 100]).round(3)
              if errors else [], dict(outcomes))


def rim_test(im, n, index):
    """只改变盘的左右外缘，保留中心 117 px、风速文字和白环。"""
    rgb = np.array(im)
    y, x = np.mgrid[-83:39, -100:101]
    rng = np.random.default_rng(31*n+index)
    region = rgb[57:179, 1590:1791]
    noise = rng.normal(size=x.shape)
    exposed = (np.abs(x) >= 59) & (x*x+y*y < 104**2)
    exposed &= np.sin(.08*x+.1*y+index) + .28*noise > -.5
    color = COLORS[3 if n <= 5 else 7]
    region[exposed] = np.clip(color + 6*noise[exposed, None], 0, 255)
    return Image.fromarray(rgb)


def cold(O, mode, start, k):
    """模板回绘数字和单位，每次创建空缓存识别器，覆盖真实定位及 k 校准代码。"""
    from tests.test_p0_p1 import scene as panel

    for name in SCENES:
        scores, errors = Counter(), []
        for theta, speed, seed in cases(start):
            rgb = panel(speed)
            pic = background(theta, speed, name, seed, k=k)
            rgb[59:175, 1610:1770] = pic[69:185, 70:230]
            with redirect_stdout(io.StringIO()):
                rec = O.Recognizer(SimpleNamespace(verbose=False))
            if rec.mode != mode:
                raise ValueError("风速模式不匹配，请检查指定源码下的模板")
            st = rec.recognize(rgb)
            correct = st.get("raw_speed") == speed
            scores["speed_ok"] += int(correct)
            if st.get("raw_theta") is None:
                scores["missing"] += 1
                continue
            err = O.W._ang_gap(st["raw_theta"], theta)
            errors.append(err)
            scores["both_ok_5deg"] += int(correct and err <= 5)
            scores["flip"] += int(err > 90)
        print(name, len(errors), "P50/P95/max", np.percentile(errors, [50, 95, 100]).round(3)
              if errors else [], dict(scores))


def real(O, left):
    from experiments.compare_readers import prior, jpeg

    def replay(im):
        with redirect_stdout(io.StringIO()):
            rec = O.Recognizer(SimpleNamespace(verbose=False))
        rgb = np.asarray(im)
        rec.dial, rec.shape = prior(rgb, left), rgb.shape[:2]
        return rec.recognize(rgb)

    totals = defaultdict(Counter)
    drift = defaultdict(list)
    for n in range(10):
        for i in (1, 2, 3):
            im = Image.open(ROOT / f"字形素材/多帧样本/{n}/{n}-{i}.png").convert("RGB")
            ref = None
            variants = [("png", im), ("q90", jpeg(im, 90))]
            if not left:
                variants.append(("rim", jpeg(rim_test(im, n, i), 90)))
            for tag, img in variants:
                st = replay(img)
                angle = st.get("raw_theta")
                if left:
                    totals[tag]["false_read"] += int(bool(st.get("ok")))
                else:
                    totals[tag]["speed_ok"] += int(st.get("ok") and st.get("raw_speed") == n)
                    totals[tag]["direction"] += int(angle is not None and n > 0)
                    totals[tag]["false_direction"] += int(angle is not None and n == 0)
                    if ref is not None and angle is not None:
                        drift[tag].append(O.W._ang_gap(angle, ref))
                    ref = angle
    print("对侧" if left else "原位置", dict(totals))
    for tag, values in drift.items():
        print(tag, "相对上组漂移", len(values), np.percentile(values, [50, 95, 100]).round(3),
              "超过90°", sum(d > 90 for d in values))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=ROOT)
    ap.add_argument("--mode", choices=("legacy", "shadow", "axis"), default="shadow")
    ap.add_argument("--reader", choices=("legacy", "shadow", "hybrid"), default="shadow")
    ap.add_argument("--offset", type=int, default=0, help="改变角度起点与纹理种子")
    ap.add_argument("--k", type=float, default=.82, help="合成风盘俯视压缩比")
    kind = ap.add_mutually_exclusive_group()
    kind.add_argument("--real", action="store_true")
    kind.add_argument("--cold", action="store_true", help="用合成完整面板测试首次定位与读数")
    args = ap.parse_args()
    sys.path[:0] = [str(args.source.resolve()), str(ROOT)]
    os.environ.update(NSS_READER_MODE=args.reader, NSS_ANGLE_MODE=args.mode)
    import obs_live_wind_reader as O
    if Path(O.W.__file__).resolve().parent != args.source.resolve():
        ap.error("无法加载指定版本")
    if not .55 <= args.k <= 1:
        ap.error("k 需要在 0.55 至 1.0 范围内")
    print(O.W.__file__, args.mode, args.reader, "实帧" if args.real else f"k={args.k}, 偏移={args.offset}°")
    if args.cold:
        cold(O, args.reader, args.offset, args.k)
    elif args.real:
        real(O, False)
        real(O, True)
        for path in (ROOT / "dist/NSS日志").glob("nss-fail-*.jpg"):
            from experiments.compare_readers import prior
            rgb = np.asarray(Image.open(path).convert("RGB"))
            with redirect_stdout(io.StringIO()):
                rec = O.Recognizer(SimpleNamespace(verbose=False))
            rec.dial, rec.shape = prior(rgb), rgb.shape[:2]
            print(path.name, "gate", O.W.gauge_verified(rgb, rec.dial), "ok", rec.recognize(rgb)["ok"])
    else:
        synthetic(O.W, args.mode, args.offset, args.k)


if __name__ == "__main__":
    main()
