"""离线对比实验。只读取本地素材，不连接 OBS，不改模板或运行时配置。"""
from __future__ import annotations

import io
import json
import sys
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import build_glyph_bank as build
import wind_reader as W
from experiments.compare_angles import ground_axis


@dataclass
class Results:
    counts: Counter = field(default_factory=Counter)
    scores: list = field(default_factory=list)
    times: list = field(default_factory=list)
    angles: list = field(default_factory=list)
    axes: list = field(default_factory=list)
    gaps: list = field(default_factory=list)

    def show(self, name):
        def percentiles(data):
            return np.percentile(data, [50, 95, 100]).round(2) if data else "-"

        triples = [f"{key} {self.counts[key]}" for key in ("过闸", "弱读")]
        for method in ("切字", "分区", "正式", "实验"):
            triples.append(method + " " + "/".join(str(self.counts[method+k]) for k in "对错空"))
        print(name, *triples, f"单位最高分的最小值 {min(self.scores):.3f}",
              "OCR 中位耗时 ms", np.median(self.times, axis=0).round(2))
        print("  测角对数", len(self.angles), "相对原图偏差 P50/P95/max", percentiles(self.angles),
              "主轴对数", len(self.axes), "相对自身原图 P50/P95/max", percentiles(self.axes),
              "两法最大差", round(max(self.gaps), 2) if self.gaps else "-")


def prior(rgb, left=False):
    h, w = rgb.shape[:2]
    x, y, r = W.GAUGE_PRIOR_LEFT if left else W.GAUGE_PRIOR
    return W.Dial(W.KIND_GAUGE, x*w, y*h, r*w, W.DEFAULT_K)


def ring_contrast(rgb, d):
    # 只比较圆环和面板内侧，外侧有时是明亮的天空。
    angles = np.arange(72)[:, None] * (2*np.pi / 72)
    radii = d.r * np.r_[np.linspace(0.89, 0.93, 5), np.linspace(0.96, 1.04, 11)]
    x = np.rint(d.cx + np.cos(angles)*radii).astype(int)
    y = np.rint(d.cy + np.sin(angles)*radii).astype(int)
    white = rgb[y, x].min(axis=2).astype(float)
    delta = white[:, 5:].max(axis=1) - np.median(white[:, :5], axis=1)
    return float(np.mean(delta >= 24))


def trial_read(rgb, d, digit):
    if digit is None or ring_contrast(rgb, d) < 0.75:
        return None, None
    strict = W.detect_arrow_band(rgb, d)
    if strict is not None and strict != W.wind_color(digit):
        return None, None
    # 使用正式的测角路径，关掉二次 OCR。无风仍需零字形且没有严格色档。
    # 在同一个剪影上旁路测角。新角度不参与判定，不给通用掩膜补造主轴数据。
    original = W.estimate_direction
    axis = None

    def observe(points):
        nonlocal axis
        axis = ground_axis(points, d.k)
        return original(points)

    with patch.object(W, "estimate_direction", observe):
        fr = W.read_wind(rgb, d, speed=digit, do_ocr=False)
    return (fr, axis) if fr.ok else (None, None)


def strip(rgb, d):
    # 1080p 等效坐标，保留笔画灰度，min(R,G,B) 压低彩色背景。
    s = d.r / 115.2
    x, y = round(d.cx), round(d.cy)
    bounds = (x-round(50*s), y+round(40*s), x+round(50*s), y+round(78*s))
    x0, y0, x1, y1 = bounds
    part = Image.fromarray(rgb[y0:y1, x0:x1]).resize((100, 38), Image.Resampling.BICUBIC)
    return np.asarray(part, dtype=np.float32).min(axis=2)


def normalize(a):
    z = a - a.mean(axis=(-2, -1), keepdims=True)
    return z / np.maximum(np.linalg.norm(z, axis=(-2, -1), keepdims=True), 1e-6)


def templates(base):
    meta = json.loads((base / "_meta.json").read_text(encoding="utf-8"))
    digits, labels = W.OcrState(), []
    for ch in "0123456789":
        rgb = np.asarray(Image.open(base / f"{ch}.png").convert("RGB"))
        d = build._dial_from_meta(meta[ch], rgb.shape)
        digits.bank[ch] = [build.digit_glyph(rgb, d)[0]]
        labels.append(strip(rgb, d)[2:-2, 2:-2])
    labels = np.stack(labels)
    # 数字和单位分别计算，避免共同的 m/s 抬高所有数字的分数。
    return digits, (normalize(labels[:, :, :28]), normalize(labels[:, :, 28:]))


def label_read(rgb, d, bank):
    # 仅验证个位数假设。±2 px 平移，两个子区必须使用同一位移。
    crops = np.lib.stride_tricks.sliding_window_view(strip(rgb, d), (34, 96))
    crops = crops.reshape(-1, 34, 96)

    def ncc(patches, refs):
        return np.einsum("ijk,ljk->il", normalize(patches), refs)

    digit = ncc(crops[:, :, :28], bank[0])
    suffix = ncc(crops[:, :, 28:], bank[1])
    scores = np.where(suffix >= 0.70, digit, -1).max(axis=0)
    second, first = np.argsort(scores)[-2:]
    ok = scores[first] >= 0.72 and scores[first] - scores[second] >= 0.04
    return int(first) if ok else None, float(suffix.max())


def jpeg(im, quality):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality, subsampling=2)
    return Image.open(buf).convert("RGB")


def variants(im):
    yield "PNG", im
    yield "JPEG90", jpeg(im, 90)
    yield "720p Q90", jpeg(im.resize((1280, 720), Image.Resampling.LANCZOS), 90)
    small = jpeg(im.resize((960, 540), Image.Resampling.LANCZOS), 55)
    yield "540p Q55", small
    yield "回扩 Q90", jpeg(small.resize(im.size, Image.Resampling.BICUBIC), 90)
    yield "blur 1.2", im.filter(ImageFilter.GaussianBlur(1.2))
    yield "dim 0.62", ImageEnhance.Brightness(im).enhance(0.62)


def tally(truth, pred):
    return "空" if pred is None else "对" if pred == truth else "错"


def run():
    base = ROOT / "字形素材"
    if not (base / "裁切" / "_meta.json").is_file():
        sys.exit("需要本地 字形素材/裁切/0.png 至 9.png 和 _meta.json，以及 多帧样本/N/N-{2,3}.png。")
    digits, labels = templates(base / "裁切")
    prod = W.OcrState()
    if not W.load_glyph_bank(str(ROOT / "glyph_bank.npz"), prod):
        sys.exit("缺少正式字形库")
    results = {}
    negatives = []
    offsets = Counter()
    for truth in range(10):
        for idx in (2, 3):
            path = base / "多帧样本" / str(truth) / f"{truth}-{idx}.png"
            im = Image.open(path).convert("RGB")
            reference = axis_ref = None
            for name, sample in variants(im):
                rgb = np.asarray(sample)
                d = prior(rgb)
                row = results.setdefault(name, Results())
                # 等量模板、同一定位、都不使用颜色。另列正式库经过缓存校验后的单帧结果。
                start = perf_counter()
                current = W.ocr_speed(rgb, d, state=digits)["value"]
                split = perf_counter()
                new, suffix = label_read(rgb, d, labels)
                row.times.append(((split-start)*1000, (perf_counter()-split)*1000))
                row.scores.append(suffix)
                gate = W.gauge_verified(rgb, d)
                fr = W.read_wind(rgb, d, ocr_state=prod) if gate else None
                value = fr.speed if fr and fr.ok else None
                trial, axis = trial_read(rgb, d, new)
                if name == "PNG" and fr and fr.ok:
                    reference = fr.theta
                    axis_ref = axis
                if trial and trial.theta is not None and reference is not None:
                    row.angles.append(abs(W.signed_angle(trial.theta - reference)))
                    if axis is not None and axis_ref is not None:
                        row.axes.append(abs(W.signed_angle(axis - axis_ref)))
                        row.gaps.append(abs(W.signed_angle(axis - trial.theta)))
                row.counts["过闸"] += int(gate)
                row.counts["弱读"] += int(bool(fr and fr.ok and fr.speed_note))
                methods = {"切字": current, "分区": new, "正式": value,
                           "实验": trial.speed if trial else None}
                for method, pred in methods.items():
                    row.counts[method + tally(truth, pred)] += 1
                    if pred is not None and pred != truth:
                        print("误读", name, path.stem, method, pred)
                if name == "PNG":
                    negatives.append(check_negative(rgb, prior(rgb, left=True), labels))
                    for dx in (-4, -3, 3, 4):
                        shifted, _ = label_read(rgb, replace(d, cx=d.cx+dx), labels)
                        offsets[dx, tally(truth, shifted)] += 1
    print("风速按 正确/错误/未读出 计数。角度单位为度。")
    for name, row in results.items():
        row.show(name)
    print("原图水平定位偏移与分区结果", dict(offsets))
    print("原图对侧", len(negatives), "旧闸通过数", sum(x[0] for x in negatives),
          "分区读出数", sum(x[1] is not None for x in negatives),
          "单位最高分", max(x[2] for x in negatives))
    for path in sorted((ROOT / "dist" / "NSS日志").glob("nss-fail-*.jpg")):
        rgb = np.asarray(Image.open(path).convert("RGB"))
        print("诊断图（需人工确认是否有盘）", path.name, "冷启动", bool(W.find_dials(rgb)),
              "右侧缓存校验/分区值/单位分", check_negative(rgb, prior(rgb), labels))


def check_negative(rgb, d, labels):
    return W.gauge_verified(rgb, d), *label_read(rgb, d, labels)


if __name__ == "__main__":
    run()
