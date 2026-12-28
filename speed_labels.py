"""基于白环对比度和 m/s 锚点的整值匹配。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

VERSION = 1
HEIGHT, NUMBER, UNIT = 34, 52, 66
UNIT_MIN, SCORE_MIN, GAP_MIN = 0.70, 0.72, 0.04
# NSSR 的字比 NSS 大，缩到相同的模板画布后，白环半径相应变小。
NSSR_RADIUS = 100.
NSS_RADIUS = 115.2

@dataclass(frozen=True)
class Bank:
    digits: np.ndarray
    unit: np.ndarray
    synthetic: np.ndarray
    spacing: dict[int, np.ndarray]
    nssr: Bank | None = None

@dataclass(frozen=True)
class Match:
    box: tuple[int, int, int, int]
    ring: float
    unit: float
    value: int | None
    score: float
    runner_up: int
    gap: float
    synthetic: bool
    reason: str = ""

def normalize(a):
    z = a.astype(np.float32)
    z -= z.mean(axis=(-2, -1), keepdims=True)
    return z / np.maximum(np.linalg.norm(z, axis=(-2, -1), keepdims=True), 1e-6)

def make_bank(digits, unit, synthetic, nssr=None):
    # 数字 1 比其它字窄。合成双位数按实际墨迹边界留白，多个字距归入同一值。
    spacing = {}
    one = digits[1]
    active = np.flatnonzero((one > 128).any(axis=0))
    for n in np.flatnonzero(synthetic):
        tail = digits[n-10]
        edge = np.flatnonzero((tail > 128).any(axis=0))
        if not len(edge) or not len(active):
            continue
        prefix = one[:, active[0]:active[-1]+1]
        variants = []
        for gap in range(2, 12):
            end = edge[0]-gap
            start = end-prefix.shape[1]
            if start >= 0:
                variant = tail.copy()
                variant[:, :edge[0]-1] = 0
                variant[:, start:end] = prefix
                variants.append(variant)
        if variants:
            spacing[int(n)] = normalize(np.stack(variants))
    return Bank(normalize(digits), normalize(unit), synthetic, spacing, nssr)

def _load_bank(z, prefix="", nssr=None):
    digits, unit, syn = (z[prefix + k] for k in ("digits", "unit", "synthetic"))
    if (digits.shape != (16, HEIGHT, NUMBER) or unit.shape != (HEIGHT, UNIT)
            or syn.shape != (16,) or syn.dtype != bool or syn[:10].any()
            or digits.dtype != np.uint8 or unit.dtype != np.uint8
            or np.any(digits.std(axis=(1, 2)) < 1) or unit.std() < 1):
        raise ValueError("整值模板格式错误")
    return make_bank(digits, unit, syn, nssr)

def load(path: Path) -> Bank | None:
    try:
        with np.load(path, allow_pickle=False) as z:
            if z["version"].item() != VERSION:
                return None
            extra = _load_bank(z, "nssr_") if "nssr_digits" in z else None
            return _load_bank(z, nssr=extra)
    except (OSError, ValueError, KeyError, EOFError, BadZipFile, TypeError):
        return None

_ANGLES = np.arange(72)[:, None] * (2*np.pi / 72)
_RADII = np.r_[np.linspace(0.89, 0.93, 5), np.linspace(0.96, 1.04, 11)]
_X, _Y = np.cos(_ANGLES)*_RADII, np.sin(_ANGLES)*_RADII

def _ring_samples(shape, dial, dx, dy):
    h, w = shape[:2]
    x = np.rint(dial.cx + dx).astype(int)
    y = np.rint(dial.cy + dy).astype(int)
    ok = ((x >= 0) & (y >= 0) & (x < w) & (y < h)).all(axis=1)
    return x[ok], y[ok]

def ring_contrast(rgb, dial) -> float:
    # 天空可能更亮，只与内侧比较。越界方向按未命中计。
    if dial.r < 12:
        return 0.
    x, y = _ring_samples(rgb.shape, dial, _X*dial.r, _Y*dial.r)
    white = rgb[y, x].min(axis=2)
    delta = white[:, 5:].max(axis=1) - np.median(white[:, :5], axis=1)
    return float(np.count_nonzero(delta >= 24) / len(_ANGLES))

def ring_peaks(rgb, dial):
    empty = np.empty((0, 2))
    if dial.r < 12:
        return empty
    radius = np.linspace(.84, 1.16, 41) * dial.r
    x, y = _ring_samples(rgb.shape, dial, np.cos(_ANGLES)*radius, np.sin(_ANGLES)*radius)
    if len(x) < 42:
        return empty
    white = rgb[y, x].min(axis=2).astype(float)
    index = white.argmax(axis=1)
    contrast = white.max(axis=1) - np.median(white[:, :4], axis=1)
    rows = np.flatnonzero((contrast >= 24) & (index > 3) & (index < 40))
    return np.column_stack((x[rows, index[rows]], y[rows, index[rows]])).astype(float)

def _unit_map(strip, unit):
    # 搜索单位左边界相对盘心 -32..0，顶部 +34..+50。积分图计算窗口方差。
    a = strip[:, NUMBER:]
    windows = sliding_window_view(a, (HEIGHT, UNIT))
    corr = np.einsum("ijkl,kl->ij", windows, unit)

    def sums(v):
        ii = np.pad(v.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        return ii[HEIGHT:, UNIT:] - ii[HEIGHT:, :-UNIT] - ii[:-HEIGHT, UNIT:] + ii[:-HEIGHT, :-UNIT]

    norm = np.sqrt(np.maximum(sums(a*a) - sums(a)**2 / unit.size, 1))
    return np.clip(corr / norm, -1, 1)

def label_strip(rgb, dial, scale=1.):
    s = dial.r / (NSSR_RADIUS if dial.nssr else NSS_RADIUS) * scale
    left, top = round(dial.cx - 84*s), round(dial.cy + 34*s)
    right, bottom = round(dial.cx + 66*s), round(dial.cy + 84*s)
    h, w = rgb.shape[:2]
    if left < 0 or top < 0 or right > w or bottom > h:
        return None
    crop = Image.fromarray(rgb[top:bottom, left:right])
    strip = np.asarray(crop.resize((150, 50), Image.Resampling.BICUBIC),
                       dtype=np.float32).min(axis=2)
    if dial.nssr:
        # 去掉半透明盘面透出的树和天空，保留浅色文字的抗锯齿边缘。
        y, x = np.ogrid[:50, :150]
        strip[(x-84)**2 + (y+34)**2 > (.93*NSSR_RADIUS)**2] = 0
        white = max(float(np.percentile(strip, 95)), 100.)
        strip = np.clip((strip / white - .45) * 510, 0, 255)
    return strip, (left, top, right, bottom), s

def _match_at_scale(rgb, dial, bank, ring, scale):
    sample = label_strip(rgb, dial, scale)
    if sample is None:
        return None
    strip, (left, top, right, bottom), s = sample
    units = _unit_map(strip, bank.unit)
    y, x = np.unravel_index(units.argmax(), units.shape)
    unit = float(units[y, x])
    if unit < UNIT_MIN:
        return None
    # 比较同一锚点附近的完整读数，避免 15 只取左边的 1 或右边的 5。
    dy, dx = np.where(units >= max(UNIT_MIN, unit - 0.10))
    nearby = (abs(dy-y) <= 1) & (abs(dx-x) <= 1)
    windows = sliding_window_view(strip, (HEIGHT, NUMBER))
    patches = normalize(windows[dy[nearby], dx[nearby]])
    scores = np.einsum("ijk,ljk->il", patches, bank.digits).max(axis=0)
    region = strip[y:y+HEIGHT, x:x+NUMBER]
    leading = np.count_nonzero(region[3:-3, :24] > np.percentile(region, [35, 95]).mean()) >= 30
    # 两个窄 1 靠得很近时，前 24 列只能看到十位的横笔。
    if leading or scores.max() < SCORE_MIN:
        for value, variants in bank.spacing.items():
            alt = np.einsum("ijk,ljk->il", patches, variants).max()
            scores[value] = max(scores[value], alt)
    second, first = map(int, np.argsort(scores)[-2:])
    score, gap = min(1., float(scores[first])), float(scores[first]-scores[second])
    # NSSR 的 m 相对盘心右移时，十位可能被遮住。仍按双位数处理。
    extra = first < 10 and (leading or (dial.nssr and x >= 17))
    reason = ("leading_ink" if extra else "low_score" if score < SCORE_MIN
              else "small_gap" if gap < GAP_MIN else "")
    box = (left + round(int(x)*s), top + round(int(y)*s),
           min(right, left + round((int(x)+NUMBER+UNIT)*s)),
           min(bottom, top + round((int(y)+HEIGHT)*s)))
    return Match(box, ring, unit, None if reason else first, score, second,
                 gap, bool(bank.synthetic[first]), reason)

def inspect(rgb, dial, bank: Bank) -> Match | None:
    """None 表示无可靠风盘。单位在但数字不可靠时仍保留方向测量机会。"""
    ring = ring_contrast(rgb, dial)
    if ring < 0.75:
        return None
    if dial.nssr:
        if bank.nssr is None:
            return None
        bank = bank.nssr
    best = _match_at_scale(rgb, dial, bank, ring, 1.0)
    if best is None or best.unit < 0.86:
        for scale in (0.96, 1.04):
            other = _match_at_scale(rgb, dial, bank, ring, scale)
            if other and (best is None or other.unit > best.unit):
                best = other
    return best
