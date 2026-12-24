#!/usr/bin/env python3
"""从整帧或已有裁切图重建并自检风速模板。--samples 合并多帧，--labels 生成整值库。"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

import wind_reader as W

DIGITS = "0123456789"
META_NAME = "_meta.json"

def _dial_of_frame(rgb: np.ndarray) -> W.Dial:
    dials = W.find_dials(rgb)
    if not dials:
        raise SystemExit("✗ 这张素材里没定位到风盘（不是瞄准界面？）")
    return dials[0]

def _dial_from_meta(meta, crop_shape=None) -> W.Dial:
    x, y = meta["box"][:2]
    return W.Dial(W.KIND_GAUGE, meta["cx"]-x, meta["cy"]-y, meta["r"],
                  meta.get("k", W.DEFAULT_K), disc=tuple(meta["disc"]) if meta.get("disc") else None)

def _text(rgb, dial):
    lines = W._find_text_lines(rgb, dial)
    if not lines:
        raise ValueError("找不到 'Nm/s' 文字行")
    x0, y0, x1, y1 = lines[0]
    crop = Image.fromarray(rgb[y0:y1, x0:x1])
    mask = W._clean_white_mask(W._bin_white(crop))
    return lines[0], crop, mask, W._column_runs(mask)

def digit_glyph(rgb, dial):
    try:
        box, crop, mask, runs = _text(rgb, dial)
    except ValueError as exc:
        raise SystemExit(f"✗ {exc}") from exc
    if not runs:
        raise SystemExit("✗ 文字行里没切出列块")
    a, b = runs[0]
    g = W._glyph_norm(crop.crop((a, 0, b, crop.height)), W._line_band(mask))
    if g is None:
        raise SystemExit("✗ 最左列块归一化失败（墨太少）")
    return g, box, runs

def _samples(materials, crops_dir, multi, save=False):
    base = Path(materials)
    crops = Path(crops_dir) if crops_dir else None
    meta, wrote = {}, False
    for ch in DIGITS:
        raw = base / f"{ch}.png"
        paths = [raw] if raw.exists() or not multi else sorted((base/ch).glob("*.png"))
        if not paths:
            raise SystemExit(f"✗ 缺多帧素材：{base/ch}/*.png")
        for i, path in enumerate(paths, 1):
            name = f"{ch}-{i}" if multi else ch
            folder = crops/ch if crops and multi else crops
            cut = folder / f"{name}.png" if folder else None
            if path.exists():
                rgb = np.asarray(Image.open(path).convert("RGB"))
                d = _dial_of_frame(rgb)
                if save and cut:
                    folder.mkdir(parents=True, exist_ok=True)
                    box = W._dial_box(d, rgb.shape)
                    Image.fromarray(rgb).crop(box).save(cut)
                    wrote = True
                    meta[name] = dict(cx=d.cx, cy=d.cy, r=d.r, k=d.k, box=box, disc=d.disc)
            elif cut and cut.exists():
                info = folder / META_NAME
                if not info.exists():
                    raise SystemExit(f"✗ 只有裁切图却找不到 {META_NAME}，没法还原风盘几何")
                rgb = np.asarray(Image.open(cut).convert("RGB"))
                meta[ch] = json.loads(info.read_text(encoding="utf-8"))[ch]
                d = _dial_from_meta(meta[ch])
            else:
                raise SystemExit(f"✗ 缺素材：{path}（或 {cut}）")
            yield ch, path.name, rgb, d
    if wrote:
        target = crops / ("_meta_multi.json" if multi else META_NAME)
        target.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

def collect(materials, crops_dir, *, multi=False):
    bank, stats = {}, []
    for ch, name, rgb, d in _samples(materials, crops_dir, multi, save=True):
        glyph, line, runs = digit_glyph(rgb, d)
        bank.setdefault(ch, []).append(glyph)
        key = (ch, name) if multi else (ch,)
        stats.append((*key, line, runs, (d.cx, d.cy, d.r)))
    if multi:
        for ch, glyphs in bank.items():
            bank[ch] = [(np.median(glyphs, axis=0) >= .5).astype(np.float32)]
    return bank, stats

def collect_multi(materials, crops_dir):
    return collect(materials, crops_dir, multi=True)

def self_test(bank, materials, crops_dir, *, multi=False):
    state, bad = W.OcrState(bank), []
    for ch, name, rgb, dial in _samples(materials, crops_dir, multi):
        got = None
        for x0, y0, x1, y1 in W._find_text_lines(rgb, dial):
            result = W.match_glyphs(Image.fromarray(rgb[y0:y1, x0:x1]), state=state)
            if result:
                got = result[0]
                break
        if got != ch:
            bad.append((name, ch, got) if multi else (ch, got))
    return bad

def self_test_multi(bank, materials, crops_dir):
    return self_test(bank, materials, crops_dir, multi=True)

def confusion(bank: dict) -> None:
    pairs = [(W._glyph_sim(bank[a][0], bank[b][0]), a, b) for a, b in combinations(DIGITS, 2)]
    print("  最像的 6 对（越像越危险）：" +
          "  ".join(f"{a}-{b}:{v:.3f}" for v, a, b in sorted(pairs, reverse=True)[:6]))
    print("  6 和 8 靠孔数区分。1 和 4 误识别时请先检查切分位置。")

def build_labels(crops: str, output: str | None) -> None:
    import speed_labels as L
    base = Path(crops)
    meta = json.loads((base / META_NAME).read_text(encoding="utf-8"))
    fronts, units, sources, samples = [], [], [], []
    synthetic = np.zeros(16, dtype=bool)
    for n in range(16):
        path = base / f"{n}.png"
        if n >= 10 and not path.exists():
            first = fronts[1][:, -20:]
            last = fronts[n-10][:, -26:]
            fronts.append(np.pad(np.hstack((first, last)), ((0, 0), (6, 0))))
            sources.append(f"synthetic:1+{n-10}")
            synthetic[n] = True
            continue
        rgb = np.asarray(Image.open(path).convert("RGB"))
        dial = _dial_from_meta(meta[str(n)])
        (x0, _, _, _), _, _, runs = _text(rgb, dial)
        if len(runs) != len(str(n)) + 3:
            raise ValueError(f"{path} 无法分出数字和 m/s")
        s = dial.r / 115.2
        x, y = x0 + runs[-3][0] - round(2*s), round(dial.cy + 42*s)
        rect = (x-round(L.NUMBER*s), y, x+round(L.UNIT*s), y+round(L.HEIGHT*s))
        crop = Image.fromarray(rgb).crop(rect).resize((L.NUMBER+L.UNIT, L.HEIGHT))
        gray = np.asarray(crop).min(axis=2).astype(float)
        bg, white = np.percentile(gray, [35, 95])
        label = np.clip((gray-bg)*255 / max(white-bg, 1), 0, 255).astype(np.uint8)
        fronts.append(label[:, :L.NUMBER])
        units.append(label[:, L.NUMBER:])
        sources.append(path.name)
        samples.append((n, rgb, dial))
    digits = np.stack(fronts)
    unit = np.median(units, axis=0).astype(np.uint8)
    bank = L.make_bank(digits, unit, synthetic)
    for n, rgb, dial in samples:
        result = L.inspect(rgb, dial, bank)
        if not result or result.value != n:
            raise ValueError(f"{n} 自检失败 {result}")
    print(f"整值模板自检 {len(samples)} 张通过，合成 {synthetic.sum()} 个")
    if output:
        np.savez_compressed(output, version=L.VERSION, digits=digits, unit=unit,
                            synthetic=synthetic, sources=np.array(sources))

def main(argv=None) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="重建风速数字字形库")
    ap.add_argument("--materials", type=Path, default=here/"字形素材")
    ap.add_argument("--samples", help="多帧样本根目录（例如 字形素材/多帧样本）")
    ap.add_argument("--crops", help="裁切目录（默认按单样本或多帧模式选择）")
    ap.add_argument("--out", type=Path, default=here/"glyph_bank.npz")
    ap.add_argument("--no-write", action="store_true", help="只跑自检，不覆盖已有的库")
    ap.add_argument("--no-crops", action="store_true", help="不落盘裁切图")
    ap.add_argument("--labels", action="store_true", help="从裁切图生成 speed_labels.npz")
    args = ap.parse_args(argv)
    if args.labels:
        out = args.out if args.out != ap.get_default("out") else here/"speed_labels.npz"
        build_labels(args.crops or args.materials/"裁切", None if args.no_write else out)
        return 0
    multi, source = bool(args.samples), args.samples or args.materials
    default = here/"字形素材"/("多帧裁切" if multi else "裁切")
    crops = None if args.no_crops else (args.crops or default)
    bank, stats = collect(source, crops, multi=multi)
    print(f"[1/3] {'多帧' if multi else ''}提取完成：{len(bank)} 个数字，共 {len(stats)} 张样本")
    for ch, *names, line, runs, (x, y, r) in stats:
        print(f"      {ch}: {' '.join(names)} 风盘({x:.0f},{y:.0f}) r={r:.0f} "
              f"文字框{line} 列块{len(runs)}个 首块={runs[0]} 宽={runs[0][1]-runs[0][0]}")
    bad = self_test(bank, source, crops, multi=multi)
    if bad:
        print("✗ 自检没通过：", bad)
        print("  未写盘，请检查切分和字形。")
        return 1
    print("[2/3] 自检通过：每张素材都读回自己的数字")
    confusion(bank)
    if args.no_write:
        print("[3/3] --no-write：没有覆盖 glyph_bank.npz")
        return 0
    np.savez_compressed(args.out, **bank)
    n = W.load_glyph_bank(args.out)
    print(f"[3/3] 已写入 {args.out}（载入校验：{n} 个数字 {W.glyph_bank_digits()}）")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
