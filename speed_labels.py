"""基于白环对比度和 m/s 锚点的整值匹配。"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image
from wind_geometry import sample

VERSION, HEIGHT, NUMBER, UNIT = 1, 34, 52, 66
UNIT_MIN, SCORE_MIN, GAP_MIN, NSSR_RADIUS, NSS_RADIUS = 0.70, 0.72, 0.04, 100., 115.2

@dataclass(frozen=True)
class Bank:
    digits: np.ndarray
    unit: np.ndarray
    synthetic: np.ndarray
    spacing: dict[int, np.ndarray]
    nssr: Bank | None = None
    words: np.ndarray | None = None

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
    joint: bool = False

def normalize(a, weight=None):
    z = a.astype(np.float32)
    z -= z.mean(axis=(-2, -1), keepdims=True)
    if weight is not None: z *= weight
    return z / np.maximum(np.linalg.norm(z, axis=(-2, -1), keepdims=True), 1e-6)

# 使用同一坐标系比较数字和单位。两位数向右移动，窄字形 1 和 11 要单独居中。
_UNIT_OFFSET = np.where(np.arange(16) < 10, -20, -11)
_UNIT_OFFSET[[1, 11]] -= 3
_WORD_WEIGHT = np.where(np.arange(72) < 34, 1., .46).astype(np.float32)

def _words(digits, unit, nssr):
    words = np.zeros((16, HEIGHT, 144), np.uint8)
    for i, off in enumerate(_UNIT_OFFSET + int(nssr)):
        x = 78 + off
        words[i, :, x-NUMBER:x+UNIT] = np.hstack((digits[i], unit))
    return normalize(words[:, 1:33:2, ::2], _WORD_WEIGHT)

# 整行与分字模式共用十位残留检查，合成双位数由调用方再用单字确认。
def _result(bank, box, ring, unit, scores, pair, leading, joint=False):
    alt, n = pair
    score, gap = float(scores[n]), float(scores[n]-scores[alt])
    if not joint: score = min(1., score)
    if n < 10 and leading: reason = "leading_ink"
    elif (score <= .74 if joint else score < SCORE_MIN): reason = "low_score"
    elif (gap <= .025 if joint else gap < GAP_MIN): reason = "small_gap"
    else: reason = ""
    return Match(box, ring, unit, None if reason else n, score, alt, gap, bool(bank.synthetic[n]), reason, joint)

def joint_match(rgb, dial, bank, ring):
    """在白环坐标下联合识别整行，并在最佳位移处单独检查单位。"""
    bank = bank.nssr if dial.nssr else bank
    if bank is None or bank.words is None: return None
    x, y, s = dial.cx, dial.cy, dial.r / (NSSR_RADIUS if dial.nssr else NSS_RADIUS)
    cols, rows = np.arange(-84, 72), np.arange(-3, 37) + (46 if dial.nssr else 42)
    x0, y0, x1, y1 = int(x - 85*s)-2, int(y + rows[0]*s)-2, int(x + 72*s)+3, int(y + rows[-1]*s)+3
    if x0 < 0 or y0 < 0 or x1 > rgb.shape[1] or y1 > rgb.shape[0]: return None
    white = rgb[y0:y1, x0:x1].min(axis=2).astype(np.float32)
    patch = sample(white, x-x0+cols[None, :]*s, y-y0+rows[:, None]*s)
    patch = np.clip((patch-112)/118, 0, 1)
    patch[cols[None, :]**2 + rows[:, None]**2 > (.93*dial.r/s)**2] = 0
    windows = sliding_window_view(patch, (32, 144))
    scores = np.einsum("ijkl,nkl->ijn", normalize(windows[:, :, ::2, ::2], _WORD_WEIGHT), bank.words)
    best = scores.max(axis=(0, 1))
    alt, n = map(int, np.argsort(best)[-2:])
    iy, ix = np.unravel_index(scores[:, :, n].argmax(), scores.shape[:2])
    ux, top = ix + 78 + _UNIT_OFFSET[n] + int(dial.nssr), iy - 1
    if top < 0 or top+HEIGHT > len(patch) or ux+UNIT > len(cols): return None
    unit = float(np.sum(normalize(patch[top:top+HEIGHT, ux:ux+UNIT]) * bank.unit))
    if unit < UNIT_MIN: return None
    left, up = x + (cols[ux]-NUMBER)*s, y + rows[top]*s
    box = (round(left), round(up), round(left+(NUMBER+UNIT)*s), round(up+HEIGHT*s))
    # 左侧有未解释的十位笔画时，禁止当作单字锁定（尤其是被遮挡的 10）。
    prefix = patch[top+3:top+HEIGHT-3, ux-NUMBER:ux-NUMBER+24]
    leading = np.count_nonzero(prefix > .5) >= 30 or (dial.nssr and ux >= 69)
    return _result(bank, box, ring, unit, best, (alt, n), leading, True)

def make_bank(digits, unit, synthetic, nssr=None, *, is_nssr=False):
    spacing, one = {}, digits[1]
    active = np.flatnonzero((one > 128).any(axis=0))
    for n in np.flatnonzero(synthetic):
        tail = digits[n-10]
        edge = np.flatnonzero((tail > 128).any(axis=0))
        if not len(edge) or not len(active): continue
        prefix = one[:, active[0]:active[-1]+1]
        ends = edge[0] - np.arange(2, 12)
        ends = ends[ends >= prefix.shape[1]]
        if not len(ends): continue
        words = np.repeat(tail[None], len(ends), axis=0)
        words[:, :, :edge[0]-1] = 0
        for word, stop in zip(words, ends): word[:, stop-prefix.shape[1]:stop] = prefix
        spacing[int(n)] = normalize(words)
    return Bank(normalize(digits), normalize(unit), synthetic, spacing, nssr, _words(digits, unit, is_nssr))

def _load_bank(z, prefix="", nssr=None):
    digits, unit, syn = (z[prefix + k] for k in ("digits", "unit", "synthetic"))
    if (digits.shape != (16, HEIGHT, NUMBER) or unit.shape != (HEIGHT, UNIT)
            or syn.shape != (16,) or syn.dtype != bool or syn[:10].any()
            or digits.dtype != np.uint8 or unit.dtype != np.uint8
            or np.any(digits.std(axis=(1, 2)) < 1) or unit.std() < 1): raise ValueError("整值模板格式错误")
    return make_bank(digits, unit, syn, nssr, is_nssr=bool(prefix))

def load(path: Path) -> Bank | None:
    try:
        with np.load(path, allow_pickle=False) as z:
            if z["version"].item() != VERSION: return None
            extra = _load_bank(z, "nssr_") if "nssr_digits" in z else None
            return _load_bank(z, nssr=extra)
    except (OSError, ValueError, KeyError, EOFError, BadZipFile, TypeError): return None

_ANGLES = np.arange(72)[:, None] * (2*np.pi / 72)
_RADII = np.r_[np.linspace(0.89, 0.93, 5), np.linspace(0.96, 1.04, 11)]
_X, _Y = np.cos(_ANGLES)*_RADII, np.sin(_ANGLES)*_RADII

def _ring_samples(shape, dial, dx, dy):
    h, w = shape[:2]
    x, y = np.rint(dial.cx + dx).astype(int), np.rint(dial.cy + dy).astype(int)
    ok = ((x >= 0) & (y >= 0) & (x < w) & (y < h)).all(axis=1)
    return x[ok], y[ok]

def ring_contrast(rgb, dial) -> float:
    if dial.r < 12: return 0.
    x, y = _ring_samples(rgb.shape, dial, _X*dial.r, _Y*dial.r)
    white = rgb[y, x].min(axis=2)
    delta = white[:, 5:].max(axis=1) - np.median(white[:, :5], axis=1)
    return float(np.count_nonzero(delta >= 24) / len(_ANGLES))

def ring_peaks(rgb, dial):
    empty = np.empty((0, 2))
    if dial.r < 12: return empty
    radius = np.linspace(.84, 1.16, 41) * dial.r
    x, y = _ring_samples(rgb.shape, dial, np.cos(_ANGLES)*radius, np.sin(_ANGLES)*radius)
    if len(x) < 42: return empty
    white = rgb[y, x].min(axis=2).astype(float)
    index, contrast = white.argmax(axis=1), white.max(axis=1) - np.median(white[:, :4], axis=1)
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
    if left < 0 or top < 0 or right > w or bottom > h: return None
    crop = Image.fromarray(rgb[top:bottom, left:right])
    strip = np.asarray(crop.resize((150, 50), Image.Resampling.BICUBIC), dtype=np.float32).min(axis=2)
    if dial.nssr:
        # 去掉半透明盘面透出的树和天空，保留浅色文字的抗锯齿边缘。
        y, x = np.ogrid[:50, :150]
        strip[(x-84)**2 + (y+34)**2 > (.93*NSSR_RADIUS)**2] = 0
        white = max(float(np.percentile(strip, 95)), 100.)
        strip = np.clip((strip / white - .45) * 510, 0, 255)
    return strip, (left, top, right, bottom), s

def _match_at_scale(rgb, dial, bank, ring, scale):
    sample = label_strip(rgb, dial, scale)
    if sample is None: return None
    strip, (left, top, right, bottom), s = sample
    units = _unit_map(strip, bank.unit)
    y, x = np.unravel_index(units.argmax(), units.shape)
    unit = float(units[y, x])
    if unit < UNIT_MIN: return None
    # 比较同一锚点附近的完整读数，避免 15 只取左边的 1 或右边的 5。
    dy, dx = np.where(units >= max(UNIT_MIN, unit - 0.10))
    nearby, windows = (abs(dy-y) <= 1) & (abs(dx-x) <= 1), sliding_window_view(strip, (HEIGHT, NUMBER))
    patches = normalize(windows[dy[nearby], dx[nearby]])
    scores, region = np.einsum("ijk,ljk->il", patches, bank.digits).max(axis=0), strip[y:y+HEIGHT, x:x+NUMBER]
    leading = np.count_nonzero(region[3:-3, :24] > np.percentile(region, [35, 95]).mean()) >= 30
    # 两个窄 1 靠得很近时，前 24 列只能看到十位的横笔。
    if leading or scores.max() < SCORE_MIN:
        for value, variants in bank.spacing.items():
            alt = np.einsum("ijk,ljk->il", patches, variants).max()
            scores[value] = max(scores[value], alt)
    pair = tuple(map(int, np.argsort(scores)[-2:]))
    box = (left + round(int(x)*s), top + round(int(y)*s), min(right, left + round((int(x)+NUMBER+UNIT)*s)),
           min(bottom, top + round((int(y)+HEIGHT)*s)))
    return _result(bank, box, ring, unit, scores, pair, leading or (dial.nssr and x >= 17))

def inspect(rgb, dial, bank: Bank) -> Match | None:
    """None 表示无可靠风盘。单位在但数字不可靠时仍保留方向测量机会。"""
    ring = ring_contrast(rgb, dial)
    if ring < 0.75: return None
    if dial.nssr: bank = bank.nssr
    if bank is None: return None
    best = _match_at_scale(rgb, dial, bank, ring, 1.)
    if best and best.unit >= .86: return best
    trials = (best, *(_match_at_scale(rgb, dial, bank, ring, s) for s in (.96, 1.04)))
    return max(filter(None, trials), key=lambda m:m.unit, default=None)
