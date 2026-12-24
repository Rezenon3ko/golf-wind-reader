"""按相同输入比较测角。运行方法见 风向回放报告.md。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
JPEG_QUALITIES = (90, 87, 93, 88, 94, 89, 92, 91)


def percentiles(values):
    return np.percentile(values, [50, 95, 100]).round(3).tolist() if values else []


def span(angles):
    """覆盖全部样本的最短圆弧长度，跨零度也适用。"""
    if not angles:
        raise ValueError("没有角度")
    a = np.sort(np.asarray(angles) % 360)
    return float(360 - np.diff(np.r_[a, a[0]+360]).max())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=ROOT)
    ap.add_argument("--reader-mode", choices=("legacy", "shadow", "hybrid"), default="hybrid")
    ap.add_argument("--mode", choices=("legacy", "shadow", "axis"), default="axis")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--save", type=Path, help="输出未平滑角度和剪影摘要 JSON")
    ap.add_argument("--check", type=Path, help="对照 --save 保存的旧版结果")
    ap.add_argument("--timing-only", action="store_true")
    args = ap.parse_args()
    if args.repeat < 1:
        ap.error("--repeat 必须为正")
    for module in ("obs_live_wind_reader.py", "wind_reader.py"):
        if not (args.source / module).is_file():
            ap.error(f"源码目录缺少 {module}")
    sys.path.insert(0, str(args.source.resolve()))
    import obs_live_wind_reader as O
    from compare_readers import prior, jpeg, variants
    W = O.W
    os.environ["NSS_READER_MODE"] = args.reader_mode
    os.environ["NSS_ANGLE_MODE"] = args.mode
    source = ROOT / "字形素材" / "多帧样本"
    if not source.is_dir():
        ap.error("需要本地 字形素材/多帧样本")

    def reader(rgb):
        with redirect_stdout(io.StringIO()):
            rec = O.Recognizer(SimpleNamespace(verbose=False))
        if rec.mode != args.reader_mode or getattr(rec, "angle_mode", args.mode) != args.mode:
            raise ValueError("运行模式和请求不一致，请检查模板库及源码版本")
        rec.dial, rec.shape = prior(rgb), rgb.shape[:2]
        return rec

    params = {"angle_mode": args.mode} if hasattr(W, "compare_direction") else {}
    print(W.__file__, "风速", args.reader_mode, "测角", args.mode if params else "P1", "FPS", O.FPS)
    durations = defaultdict(list)
    records = {}
    drift = defaultdict(list)
    spans = defaultdict(list)
    methods = defaultdict(Counter)
    old = json.loads(args.check.read_text()) if args.check else None

    def observe(rgb, key, speed):
        rec = reader(rgb)
        # 在单独的非计时回放中校验像素集合，避免把哈希和 mock 成本计入识别。
        original = W.estimate_direction
        points = []

        def capture(p):
            points.append(p)
            return original(p)

        with patch.object(W, "estimate_direction", capture):
            st = rec.recognize(rgb)
        if not st["ok"] or st["raw_speed"] != speed or st.get("arrow") is None:
            raise ValueError(f"{key} 风速或剪影缺失")
        theta = st["raw_theta"]
        arrow = st["arrow"]
        comparison = getattr(arrow, "comparison", None)
        # 轮廓匹配不走点集 PCA。若严格色带曾失败，不能将其点集当作最终输入。
        p = points[-1] if points and arrow.source not in ("轮廓匹配", "通用掩膜") else None
        method = (comparison.reason or comparison.used) if comparison else (
            arrow.source if p is None else "legacy")
        legacy = comparison.legacy if comparison else theta
        records[key] = dict(mask=hashlib.sha256(p.tobytes()).hexdigest() if p is not None else None,
                            legacy=legacy, theta=theta)
        if old is not None:
            if (old[key]["mask"] != records[key]["mask"]
                    or W._ang_gap(old[key]["legacy"], legacy) > 1e-8):
                raise ValueError(f"{key} 剪影或原法角度不一致")
        if args.mode == "shadow" and theta != legacy:
            raise ValueError("旁路改变了输出")
        return theta, method, p

    def timing(rgb, speed, p):
        d = prior(rgb)
        band = W.wind_color(speed)
        for _ in range(args.repeat):
            rec = reader(rgb)
            start = perf_counter()
            st = rec.recognize(rgb)
            durations["识别"].append((perf_counter()-start)*1000)
            start = perf_counter()
            arrow = W.measure_arrow(rgb, None, d, supersample=W.SUPERSAMPLE, band=band, **params)
            durations["测角含分割"].append((perf_counter()-start)*1000)
            if p is not None:
                start = perf_counter()
                phi, info = W.estimate_direction(p)
                if params and args.mode != "legacy":
                    W.compare_direction(p, d, phi, info["conf"], args.mode)
                durations["仅几何点集对照（不含图像加权）"].append((perf_counter()-start)*1000)
            if not st["ok"] or arrow is None or W._ang_gap(st["phi"], arrow.phi) > 1e-8:
                raise ValueError("测角与整帧识别结果不同")

    for speed in range(1, 10):
        for index in (2, 3):
            stem = f"{speed}-{index}"
            im = Image.open(source / str(speed) / f"{stem}.png").convert("RGB")
            for name, img in variants(im):
                if args.timing_only and name != "JPEG90":
                    continue
                rgb = np.asarray(img)
                theta, method, p = observe(rgb, stem+"/"+name, speed)
                if name == "JPEG90":
                    timing(rgb, speed, p)
                if args.timing_only:
                    break
                if name == "PNG":
                    ref = theta
                drift[name].append(W._ang_gap(theta, ref))
                methods[name][method] += 1
            if args.timing_only:
                continue
            raw, shown = [], []
            # 固定同一张图，仅改变 JPEG 量化参数。这些并非连续实机帧。
            for q in JPEG_QUALITIES:
                rgb = np.asarray(jpeg(im, q))
                if not raw:
                    rec = reader(rgb)
                st = rec.recognize(rgb)
                if not st["ok"] or st["raw_speed"] != speed:
                    raise ValueError(f"{stem} Q{q} 识别失败")
                raw.append(st["raw_theta"])
                shown.append(st["theta"])
            spans["原始"].append(span(raw))
            spans["显示"].append(span(shown))
    if args.save:
        args.save.write_text(json.dumps(records, indent=2))
    if old is not None and set(old) != set(records):
        raise ValueError("回放样本范围不同")
    print("已核对" if old else "记录", len(records), "帧。以下为 P50/P95/max")
    for name, values in durations.items():
        print(name, len(values), "ms", percentiles(values))
    for name, values in drift.items():
        print(name, "角度漂移", percentiles(values), "翻转", sum(x > 90 for x in values),
              dict(methods[name]))
    for name, values in spans.items():
        print(name, "8 帧极差", percentiles(values), "<1°", sum(v < 1 for v in values), "/", len(values))


if __name__ == "__main__":
    main()
