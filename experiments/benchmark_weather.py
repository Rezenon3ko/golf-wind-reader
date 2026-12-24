"""测量曝光和模糊扰动对风向的影响，无真机素材时可仅跑 --synthetic。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[1]


def conditions(im):
    blur = im.filter(ImageFilter.GaussianBlur(1.2))
    yield "clean", im
    yield "blur", blur
    yield "dim", ImageEnhance.Brightness(im).enhance(.62)
    yield "mixed", ImageEnhance.Brightness(blur).enhance(.62)


def synthetic_cases(W, mode, textured=False):
    from experiments.compare_angles import raster

    dial = W.Dial(W.KIND_GAUGE, 150, 150, 115.2, .82)
    for i, theta in enumerate(range(0, 360, 15)):
        for j, wall in enumerate((0, 2, 4, 6, 8)):
            speed = (3, 7, 12)[(i+j) % 3]
            im = Image.fromarray(raster(theta, wall, dial.k, speed, textured=textured))
            for name, img in conditions(im):
                fr = W.read_wind(np.asarray(img), dial, speed=speed, do_ocr=False, angle_mode=mode)
                yield name, theta, fr


def stress_cases(W, mode, samples, indices, prior, percentiles):
    """固定盘位和风速，隔离白环校验和 OCR 的影响，拒识单独计数。"""
    errors = defaultdict(list)
    counts = defaultdict(Counter)
    for n in range(1, 10):
        for j in indices:
            im = Image.open(samples / str(n) / f"{n}-{j}.png").convert("RGB")
            dial = prior(np.asarray(im))
            for exposure in (1., .9, .85, .8, .75, .70, .62, .55, .50, .45, .40):
                img = ImageEnhance.Brightness(im).enhance(exposure)
                fr = W.read_wind(np.asarray(img), dial, speed=n, do_ocr=False, angle_mode=mode)
                if exposure == 1:
                    ref = fr.theta
                if fr.theta is None or ref is None:
                    counts[exposure]["missing"] += 1
                    continue
                pair = fr.arrow.comparison
                method = (pair.reason or pair.used) if pair else fr.arrow.source
                counts[exposure][method] += 1
                errors[exposure].append(W._ang_gap(fr.theta, ref))
    for exposure, count in counts.items():
        print(exposure, "drift", percentiles(errors[exposure]), dict(count))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=ROOT)
    ap.add_argument("--mode", choices=("legacy", "shadow", "axis"), default="axis")
    ap.add_argument("--reader", choices=("hybrid", "shadow"), default="hybrid")
    ap.add_argument("--synthetic", action="store_true", help="仅跑已知角度合成图")
    ap.add_argument("--textured", action="store_true", help="合成图增加暗侧壁和条纹")
    ap.add_argument("--extra", action="store_true", help="只回放额外的 N-1 截图")
    ap.add_argument("--stress", action="store_true", help="已知风盘位置和风速，逐档降低亮度")
    ap.add_argument("--repeat", type=int, default=3)
    args = ap.parse_args()
    if args.repeat < 1:
        ap.error("repeat 必须为正")
    sys.path.insert(0, str(args.source.resolve()))
    sys.path.insert(1, str(ROOT))
    os.environ.update(NSS_READER_MODE=args.reader, NSS_ANGLE_MODE=args.mode)
    import obs_live_wind_reader as O
    from experiments.benchmark_angles import span, percentiles, JPEG_QUALITIES
    from experiments.compare_readers import prior, jpeg
    W = O.W
    if Path(W.__file__).resolve().parent != args.source.resolve():
        ap.error("无法加载指定版本")
    print(W.__file__, args.mode, args.reader, "P50/P95/max")
    errors = defaultdict(list)
    counts = defaultdict(Counter)
    if args.synthetic or args.textured:
        for name, theta, fr in synthetic_cases(W, args.mode, args.textured):
            if fr.theta is None:
                counts[name]["missing"] += 1
                continue
            errors[name].append(W._ang_gap(fr.theta, theta))
            pair = fr.arrow.comparison
            counts[name][(pair.reason or pair.used) if pair else fr.arrow.source] += 1
        for name in counts:
            values = errors[name]
            print(name, len(values), "MAE", round(float(np.mean(values)), 3) if values else None,
                  percentiles(values), ">90°", sum(e > 90 for e in values), dict(counts[name]))
        return

    def reader(rgb):
        with redirect_stdout(io.StringIO()):
            rec = O.Recognizer(SimpleNamespace(verbose=False))
        if (rec.angle_mode, rec.mode) != (args.mode, args.reader):
            raise ValueError("模式或模板库不匹配")
        rec.dial, rec.shape = prior(rgb), rgb.shape[:2]
        return rec

    samples = ROOT / "字形素材" / "多帧样本"
    if not samples.is_dir():
        ap.error("缺少本地真机素材")
    indices = (1,) if args.extra else (2, 3)
    if args.stress:
        stress_cases(W, args.mode, samples, indices, prior, percentiles)
        return
    timings, measures, spans = defaultdict(list), defaultdict(list), defaultdict(list)
    for n in range(1, 10):
        for j in indices:
            im = Image.open(samples / str(n) / f"{n}-{j}.png").convert("RGB")
            for name, img in conditions(im):
                rgb = np.asarray(img)
                for _ in range(args.repeat):
                    rec = reader(rgb)
                    t = perf_counter()
                    result = rec.recognize(rgb)
                    timings[name].append((perf_counter()-t)*1000)
                    d = prior(rgb)
                    t = perf_counter()
                    f = W.read_wind(rgb, d, speed=n, do_ocr=False, angle_mode=args.mode)
                    measures[name].append((perf_counter()-t)*1000)
                angle = result.get("raw_theta")
                if name == "clean":
                    ref = angle
                if angle is None or ref is None:
                    counts[name]["missing"] += 1
                else:
                    if result["raw_speed"] != n or f.theta is None or W._ang_gap(f.theta, angle) > 1e-6:
                        raise ValueError(f"{n}-{j} {name} 风速或测角与整帧不一致")
                    pair = result["arrow"].comparison
                    counts[name][(pair.reason or pair.used) if pair else result["arrow"].source] += 1
                    errors[name].append(W._ang_gap(angle, ref))

                # 同场景不同压缩质量，连续通过同一个识别器。只统计完整 8 帧。
                if name == "clean":
                    continue
                rec = reader(rgb)
                raw, shown = [], []
                for quality in JPEG_QUALITIES:
                    st = rec.recognize(np.asarray(jpeg(img, quality)))
                    if st.get("raw_theta") is None:
                        counts[name]["seq_miss"] += 1
                        continue
                    raw.append(st["raw_theta"])
                    shown.append(st["theta"])
                if len(raw) == len(JPEG_QUALITIES):
                    spans[name, "raw"].append(span(raw))
                    spans[name, "shown"].append(span(shown))
    for name, values in timings.items():
        print(name, "drift", percentiles(errors[name]), ">90°", sum(x > 90 for x in errors[name]),
              "counts", dict(counts[name]), "ms", len(values), "测角", percentiles(measures[name]),
              "整帧", percentiles(values))
    for key, values in spans.items():
        print(key, "8 帧极差", percentiles(values), "<1°", sum(v < 1 for v in values), "/", len(values))


if __name__ == "__main__":
    main()
