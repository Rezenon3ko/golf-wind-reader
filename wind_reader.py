"""NSSR / NSS 高尔夫风盘识别。瞄准方向为 0°，顺时针为正，坐标以图像左上为原点。"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np
from PIL import Image

import speed_labels as L

ARROW_HUES = ((165.0, 205.0, 0.45, 0.55),
              (38.0, 80.0, 0.50, 0.70),
              (290.0, 350.0, 0.40, 0.45))

WIND_COLORS = ((1, 5, "青", (178.0, 194.0), 0.70, 0.72),
               (6, 10, "黄", (50.0, 68.0), 0.70, 0.68),
               (11, 15, "品红", (308.0, 336.0), 0.40, 0.62))

Band = tuple[float, float, float, float]
_BANDS = {(*h, s, v): (lo, hi, name) for lo, hi, name, h, s, v in WIND_COLORS}
# 色档和候选统一用 NSS 的键，NSSR 只在像素分割时换成自己的阈值。
_NSSR_MASKS = dict(zip(_BANDS, ((174., 196., .50, .70), (59., 85., .55, .70),
                                (305., 340., .40, .65))))

@dataclass
class Config:
    panel_r_frac: float = 0.0600
    disc_panel_ratio: float = 0.522
    k_default: float = 0.82

CONFIG = Config()
SUPERSAMPLE = 2
MAX_WIND = 15
KIND_GAUGE = "gauge3d"
DEFAULT_K = CONFIG.k_default
CYAN_H = (158.0, 218.0)
CYAN_S = 0.15
CYAN_V = 0.42
TOPFACE_V = 0.80
GLYPH_MIN_AREA_FRAC = 0.15
DISC_MASK_PAD = 1.45
GRASS_GMARGIN = 15
GRASS_GMIN = 95
WHITE_V = 0.68
WHITE_S = 0.38

@dataclass
class OcrState:
    bank: dict = field(default_factory=dict)
    nssr: dict = field(default_factory=dict)
    glyph_ranks: dict = field(default_factory=dict, repr=False)

_DEFAULT_OCR = OcrState()

def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    # 连续的单通道数组可直接做逐像素比较，避免对数万个长度为 3 的小数组做归约。
    a = np.moveaxis(rgb, -1, 0).astype(np.float32, order="C")
    a /= 255.
    r, g, b = a
    mx = np.maximum(np.maximum(r, g), b)
    d = mx - np.minimum(np.minimum(r, g), b)
    safe = np.where(d > 1e-6, d, 1.)
    h = np.where(mx == r, (g - b) / safe,
                 np.where(mx == g, (b - r) / safe + 2.0, (r - g) / safe + 4.0))
    # 三个扇区分别在 [-1, 1]、[1, 3]、[3, 5]，只有负值需要回绕。
    h = np.where(h < 0., h + 6., h) * 60.
    h[h >= 360.] = 0.
    s = np.divide(d, mx, out=np.zeros_like(mx), where=mx > 1e-6)
    return np.stack([h, s, mx], axis=2).astype(np.float32, copy=False)

@dataclass
class Component:
    area: int
    x0: int
    y0: int
    x1: int
    y1: int
    cx: float
    cy: float
    pixels: np.ndarray | None = None

    def enclosed(self, shape):
        return self.x0 > 0 and self.y0 > 0 and self.x1 < shape[1]-1 and self.y1 < shape[0]-1

    @property
    def size(self):
        return max(self.w, self.h)

    @property
    def aspect(self):
        return self.size / min(self.w, self.h)

    @property
    def roi(self):
        return np.s_[self.y0:self.y1 + 1, self.x0:self.x1 + 1]

    @property
    def w(self) -> int:
        return self.x1 - self.x0 + 1

    @property
    def h(self) -> int:
        return self.y1 - self.y0 + 1

def label_components(mask: np.ndarray, keep_pixels: bool = False,
                     min_area: int = 1, *, pixel_limit: float = math.inf) -> list[Component]:
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return []
    # 水平游程采用半开区间，端点相接也算八邻域。按原图行序保留并列的团块和像素。
    edges = np.flatnonzero(np.diff(m, axis=1, prepend=False, append=False))
    starts, ends = edges[::2], edges[1::2]
    stride = m.shape[1] + 1
    ry, rx0 = np.divmod(starts, stride)
    rx1 = ends % stride
    parent = list(range(len(ry)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # 行尾有独立的结束位置。把游程平移到上一行，一次搜索所有相邻区间。
    left = np.searchsorted(ends, starts - stride)
    right = np.searchsorted(starts, ends - stride, side="right")
    for cur, (a, b) in enumerate(zip(left, right)):
        for prev in range(a, b):
            x, y = find(cur), find(prev)
            parent[max(x, y)] = min(x, y)
    roots = np.array([find(i) for i in range(len(ry))])
    lengths = (rx1 - rx0).astype(np.float64)
    order = np.argsort(roots, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(roots[order])) + 1)
    out: list[Component] = []
    for g in groups:
        area = int(lengths[g].sum())
        if area < min_area:
            continue
        x0, x1 = int(rx0[g].min()), int(rx1[g].max()) - 1
        y0, y1 = int(ry[g[0]]), int(ry[g[-1]])
        cx = float(((rx0[g] + rx1[g] - 1) / 2.0 * lengths[g]).sum() / area)
        cy = float((ry[g] * lengths[g]).sum() / area)
        pixels = None
        # 仍保留超大背景块的统计量和排序，不为必定被排除的块展开整幅坐标。
        if keep_pixels and area <= pixel_limit:
            pixels = np.empty((area, 2), dtype=float)
            counts = rx1[g] - rx0[g]
            pixels[:, 0] = np.arange(area) + np.repeat(rx1[g] - counts.cumsum(), counts)
            pixels[:, 1] = np.repeat(ry[g], counts)
        out.append(Component(area, x0, y0, x1, y1, cx, cy, pixels))
    out.sort(key=lambda c: -c.area)
    return out

def fit_circle_ls(pts: np.ndarray) -> tuple[float, float, float]:
    x, y = pts[:, 0], pts[:, 1]
    A = np.stack([x, y, np.ones_like(x)], axis=1)
    sol, *_ = np.linalg.lstsq(A, x ** 2 + y ** 2, rcond=None)
    cx, cy = sol[0] / 2.0, sol[1] / 2.0
    return cx, cy, math.sqrt(max(sol[2] + cx * cx + cy * cy, 1e-9))

def _fit_ellipse(pts):
    x, y = pts.T
    A = np.column_stack((x*x, y*y, x, y, np.ones_like(x)))
    # 四点采样需要完整的右奇异向量才能得到零空间。
    try:
        al, be, D, E, F = np.linalg.svd(A, full_matrices=len(pts) == 4)[2][-1]
    except np.linalg.LinAlgError:
        return None
    if abs(al) < 1e-12 or abs(be) < 1e-12 or al*be <= 0:
        return None
    cx, cy = -D / (2*al), -E / (2*be)
    s = al*cx*cx + be*cy*cy - F
    if not s or (len(pts) != 4 and abs(s) < 1e-12) or al/s <= 0 or be/s <= 0:
        return None
    return cx, cy, 1/math.sqrt(al/s), 1/math.sqrt(be/s)

def _ellipse_error(pts, cx, cy, a, b):
    x, y = pts.T
    return np.abs(np.sqrt(((x-cx)/a)**2 + ((y-cy)/b)**2) - 1)

def fit_ellipse_axis_aligned(pts: np.ndarray, iters: int = 6) -> dict | None:
    if len(pts) < 12 or iters < 1:
        return None
    idx = np.arange(len(pts))
    for _ in range(iters):
        ellipse = _fit_ellipse(pts[idx])
        if ellipse is None:
            return None
        cx, cy, a, b = ellipse
        res = _ellipse_error(pts, *ellipse)
        thr = max(0.01, float(np.percentile(res[idx], 60)) * 1.5)
        nxt = np.nonzero(res < thr)[0]
        if len(nxt) < 12:
            break
        idx = nxt
    return dict(cx=float(cx), cy=float(cy), a=float(a), b=float(b),
                k=float(min(a, b) / max(a, b)), n=int(len(idx)),
                rms=float(np.sqrt((res[idx] ** 2).mean())),
                major_is_x=bool(a >= b))

def _bin_white(crop) -> np.ndarray:
    a = np.asarray(crop.convert("RGB"), dtype=np.int16)
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = (mx - mn) / np.maximum(mx, 1)
    bg, hi = float(np.median(mx)), float(mx.max())
    thr = max(bg + 0.35 * (hi - bg), bg + 25.0)
    return (mx > thr) & (sat < 0.40)

def _open_mask(mask, r=1):
    if r <= 0 or not mask.size:
        return mask
    # 方形腐蚀再膨胀，图外始终补零。
    def windows(a, axis):
        pad = ((r, r), (0, 0)) if axis == 0 else ((0, 0), (r, r))
        return np.lib.stride_tricks.sliding_window_view(np.pad(a, pad), 2*r+1, axis=axis)
    for reduce in (np.all, np.any):
        for axis in (0, 1):
            mask = reduce(windows(mask, axis), axis=-1)
    return mask

def _drop_small_blobs(mask, frac=GLYPH_MIN_AREA_FRAC) -> np.ndarray:
    comps = label_components(mask, min_area=2)
    if len(comps) < 2:
        return mask
    biggest = comps[0].area
    keep = np.zeros_like(mask)
    for c in comps:
        if c.area >= frac * biggest:
            keep[c.roi] |= mask[c.roi]
    return keep

def _clean_white_mask(mask) -> np.ndarray:
    return _drop_small_blobs(_open_mask(mask))

HOLE_MIN_AREA_FRAC = 0.01
HOLE_MIN_AREA_PX = 8
HOLE_PENALTY = 0.10

def _hole_count(mask, min_area=None) -> int:
    m = np.asarray(mask, dtype=bool)
    if min_area is None:
        min_area = max(HOLE_MIN_AREA_PX, int(HOLE_MIN_AREA_FRAC * int(m.sum())))
    comps = label_components(~m, min_area=min_area)
    return sum(c.enclosed(m.shape) for c in comps)

_HOLES_CACHE: dict[bytes, int] = {}

def _template_holes(t) -> int:
    key = t.tobytes()
    n = _HOLES_CACHE.get(key)
    if n is None:
        n = _hole_count(t > 0.5)
        _HOLES_CACHE[key] = n
    return n

def _bounds(shape, cx, cy, a, b=None, *, extra=0):
    """中心和半宽高转为裁切框。extra=1 包含右、下边缘的像素。"""
    h, w = shape[:2]
    b = a if b is None else b
    return (int(max(cx-a, 0)), int(max(cy-b, 0)),
            int(min(cx+a+extra, w)), int(min(cy+b+extra, h)))

def _ellipse_region(box, cx, cy, a, b):
    x0, y0, x1, y1 = box
    y, x = np.ogrid[y0:y1, x0:x1]
    return np.s_[y0:y1, x0:x1], ((x-cx)/a)**2 + ((y-cy)/b)**2 <= 1

def _disc_ellipse(dial, shape, ss=1., box=(0, 0, 0, 0), pad=DISC_MASK_PAD):
    ratio = NSSR_DISC_RATIO if dial.nssr else CONFIG.disc_panel_ratio
    a = ratio * dial.r * pad * ss
    b = a * dial.k
    cx = (dial.cx - box[0]) * ss
    offset = NSSR_DISC_Y if dial.nssr else .30*ratio
    cy = (dial.cy - offset*dial.r - box[1]) * ss
    out = np.zeros(shape, dtype=bool)
    bounds = _bounds(shape, cx, cy, a, b, extra=1)
    if bounds[2] > bounds[0] and bounds[3] > bounds[1]:
        roi, inside = _ellipse_region(bounds, cx, cy, max(a, 1e-6), max(b, 1e-6))
        out[roi] = inside
    return out

def _disc_geometry(rgb, dial) -> tuple | None:
    r = dial.r
    if dial.nssr:
        ratio, offset = NSSR_DISC_RATIO, NSSR_DISC_Y
        box = _bounds(rgb.shape, dial.cx, dial.cy-offset*r, .68*r, .55*r)
        green = (100, 145, .40, .62)
    else:
        ratio, offset = CONFIG.disc_panel_ratio, .22
        box = _bounds(rgb.shape, dial.cx, dial.cy, 1.45*r)
        green = (70, 115, .42, .50)
    x0, y0, x1, y1 = box
    if x1 - x0 < 40 or y1 - y0 < 40:
        return None
    vivid = arrow_mask_band(rgb_to_hsv(rgb[y0:y1, x0:x1]), green)
    comps = label_components(vivid, min_area=max(120, int(0.05 * r * r)))
    if not comps:
        return None
    m = np.zeros_like(vivid)
    roi = comps[0].roi
    m[roi] = vivid[roi]
    # 填孔不改变每列的上下边界，但会影响面积门限。
    filled = m.sum() + sum(c.area for c in label_components(~m) if c.enclosed(m.shape))
    if filled < 0.15 * (ratio * r) ** 2 * math.pi:
        return None
    cols = np.flatnonzero(m.any(axis=0))
    top, bot = m.argmax(axis=0), len(m)-1-m[::-1].argmax(axis=0)
    P = np.column_stack((np.tile(cols, 2), np.r_[top[cols], bot[cols]])).astype(float)
    cur, fit = P, None
    for _ in range(4):
        fit = fit_ellipse_axis_aligned(cur, iters=3)
        if fit is None or len(cur) < 20:
            break
        a, b = fit["a"], fit["b"]
        res = _ellipse_error(P, fit["cx"], fit["cy"], max(a, 1e-6), max(b, 1e-6))
        keep = res <= np.quantile(res, 0.75)
        if keep.sum() < 20:
            break
        cur = P[keep]
    if fit is None:
        return None
    cx, cy = float(fit["cx"]) + x0, float(fit["cy"]) + y0
    a, b = float(fit["a"]), float(fit["b"])
    if (a < b or abs(a - ratio*r) > .05*r
            or abs(cx - dial.cx) > .08*r or abs(cy - (dial.cy - offset*r)) > .08*r):
        return None
    return cx, cy, a, b

def _disc_k(g):
    if g is not None:
        k = float(g[3] / max(g[2], 1e-6))
        if .55 <= k <= 1:
            return k

def measure_disc_k(rgb: np.ndarray, dial: Dial) -> float | None:
    return _disc_k(_disc_geometry(rgb, dial))

def arrow_mask(hsv: np.ndarray) -> np.ndarray:
    return np.logical_or.reduce([arrow_mask_band(hsv, b) for b in ARROW_HUES])

def wind_color(speed: float | None) -> Band | None:
    if speed is not None:
        n = round(abs(float(speed)))
        return next((b for b, (lo, hi, _) in _BANDS.items() if lo <= n <= hi), None)

def arrow_mask_band(hsv: np.ndarray, band: Band) -> np.ndarray:
    h0, h1, smin, vmin = band
    H, S, V = np.moveaxis(hsv, -1, 0)
    return (H >= h0) & (H <= h1) & (S >= smin) & (V >= vmin)

def _grass_mask(rgb, r_margin=30, b_margin=50, v_min=150) -> np.ndarray:
    R, G, B = np.moveaxis(rgb, -1, 0)
    green = G.astype(np.int16)
    return (green - R > r_margin) & (green - B > b_margin) & (green > v_min)

def wind_range(band: Band) -> tuple[int, int]:
    return _BANDS.get(tuple(band), (1, MAX_WIND))[:2]

def band_name(band: Band | None) -> str:
    return _BANDS.get(tuple(band) if band is not None else None, ("",))[-1]

def _dial_box(dial, shape, pad_frac=0.35) -> tuple[int, int, int, int]:
    pad = dial.r * pad_frac
    return (int(max(dial.cx - dial.r - pad, 0)), int(max(dial.cy - dial.r - pad, 0)),
            int(min(dial.cx + dial.r + pad, shape[1])),
            int(min(dial.cy + dial.r + pad, shape[0])))

def _in_shaft(x, y, cx, cy, r, k):
    return (x - cx)**2 + ((y - cy + .34*r) / max(k, .55))**2 <= (.18*r)**2

def _covers_shaft(points, cx, cy, r, k):
    return np.count_nonzero(_in_shaft(*points.T, cx, cy, r, k)) >= .01*r*r

def detect_arrow_band(rgb: np.ndarray, dial: Dial,
                      min_px: int = 100,
                      relax: float = 0.0) -> Band | None:
    x0, y0, x1, y1 = _dial_box(dial, rgb.shape)
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None
    crop = rgb[y0:y1, x0:x1]
    y, x = np.ogrid[:y1-y0, :x1-x0]
    core = _in_shaft(x, y, dial.cx-x0, dial.cy-y0, dial.r, dial.k)
    hsv = rgb_to_hsv(crop[core][:, None, :])
    bands = _NSSR_MASKS.values() if dial.nssr else _BANDS
    counts = [arrow_mask_band(hsv, _relax_band(b, relax, relax)).sum() for b in bands]
    if max(counts) >= max(12, min_px * (dial.r / 115.2)**2):
        return tuple(_BANDS)[np.argmax(counts)]

def _relax_band(band, ds=0.30, dv=0.30) -> Band:
    lo, hi, s, v = band
    return lo, hi, max(.10, s-ds), max(.35, v-dv)

GAUGE_PRIOR = (0.8802, 0.1296, 0.0600)
GAUGE_PRIOR_LEFT = (1.0 - GAUGE_PRIOR[0], GAUGE_PRIOR[1], GAUGE_PRIOR[2])
GAUGE_PRIORS = (("右", GAUGE_PRIOR), ("左", GAUGE_PRIOR_LEFT))
# 1080p 下白环中心 (1690, 158)，半径约 116.7。绿色顶面中心比白环高 33 px。
NSSR_PRIOR = (1690/1920, 158/1080, 116.7/1920)
NSSR_DISC_RATIO, NSSR_DISC_Y, NSSR_K = .565, .286, .79
GAUGE_ZONE_TOL_X = 0.06
GAUGE_ZONE_TOL_Y = 0.10
GAUGE_RING_MIN = 0.75
MASK_EDGE_DENSITY_MAX = 0.05

@dataclass
class Dial:
    kind: str
    cx: float
    cy: float
    r: float
    k: float = DEFAULT_K
    anchored_by: str = ""
    disc: tuple | None = None
    nssr: bool = False

    @property
    def game(self):
        return "nssr" if self.nssr else "nss"

def prior_dials(rgb, side=None, *, nssr=True):
    h, w = rgb.shape[:2]
    for name, (fx, fy, fr) in GAUGE_PRIORS:
        if side is not None and side != name:
            continue
        if nssr:
            fx, fy, fr = NSSR_PRIOR
            if name == "左":
                fx = 1 - fx
            d = Dial(KIND_GAUGE, fx*w-.5, fy*h-.5, fr*w, NSSR_K,
                     "NSSR-" + name, nssr=True)
            # 小偏移也可能通过白环覆盖检查，却会使居中的双位数被误判成单字。
            aligned = align_ring(rgb, d)
            if aligned and max(abs(aligned.cx-d.cx), abs(aligned.cy-d.cy),
                               abs(aligned.r-d.r)) > .012*d.r:
                d = aligned
            yield d
        else:
            yield Dial(KIND_GAUGE, fx*w, fy*h, fr*w, anchored_by="unit-" + name)

def align_ring(rgb, d):
    """白环偏离预设位置时，去除异常采样点后再拟合一次。"""
    points = L.ring_peaks(rgb, d)
    if len(points) < 42:
        return None
    cx, cy, r = fit_circle_ls(points)
    residual = abs(np.hypot(points[:, 0]-cx, points[:, 1]-cy) - r)
    good = points[residual <= .035*d.r]
    if len(good) >= 40:
        cx, cy, r = fit_circle_ls(good)
        if math.hypot(cx-d.cx, cy-d.cy) <= d.r*.13 and .92 < r/d.r < 1.08:
            return replace(d, cx=cx, cy=cy, r=r, disc=None)

def _ring_coverage(pts, cx, cy, nbins=72) -> float:
    ang = np.degrees(np.arctan2(pts[:, 0] - cx, -(pts[:, 1] - cy))) % 360.0
    return len(np.unique((ang / (360.0 / nbins)).astype(int) % nbins)) / nbins

def _in_gauge_zone(cx, cy, shape, side=None) -> bool:
    h, w = shape[:2]
    for name, (fx, fy, _fr) in GAUGE_PRIORS:
        if side is not None and name != side:
            continue
        if (abs(cx - fx * w) <= GAUGE_ZONE_TOL_X * w
                and abs(cy - fy * h) <= GAUGE_ZONE_TOL_Y * h):
            return True
    return False

def _fit_disc_ransac(pts, tol, iters=600, seed=0) -> dict | None:
    if len(pts) < 20:
        return None
    rng = np.random.default_rng(seed)
    n = len(pts)
    best = None
    for _ in range(iters):
        m = _fit_ellipse(pts[rng.choice(n, size=4, replace=False)])
        if m is None:
            continue
        cx, cy, a, b = m
        if not (0.35 <= b / a <= 1.0):
            continue
        d = _ellipse_error(pts, cx, cy, a, b) * min(a, b)
        inl = int((d < tol).sum())
        if best is None or inl > best[0]:
            best = (inl, cx, cy, a, b)
    if best is None or best[0] < 20:
        return None
    inl, cx, cy, a, b = best
    rms = float(tol)
    for _ in range(4):
        d = _ellipse_error(pts, cx, cy, a, b) * min(a, b)
        sel = d < tol
        if sel.sum() < 12:
            break
        fit = fit_ellipse_axis_aligned(pts[sel], iters=3)
        if not fit:
            break
        cx, cy, a, b = fit["cx"], fit["cy"], fit["a"], fit["b"]
        inl = int(sel.sum())
        err = _ellipse_error(pts[sel], cx, cy, a, b) * min(a, b)
        rms = float(np.sqrt((err**2).mean()))
    return dict(cx=cx, cy=cy, a=a, b=b, k=min(a, b)/max(a, b), n=inl,
                rms=rms, major_is_x=bool(a >= b))

def _fit_top(comp):
    x, y = comp.pixels.T
    cols, index = np.unique(x, return_inverse=True)
    if len(cols) < 20:
        return None
    top = np.full(len(cols), np.inf)
    np.minimum.at(top, index, y)
    pts = np.column_stack((cols, top))
    trim = max(1, int(.04 * len(pts)))
    if len(pts) - 2*trim >= 20:
        pts = pts[trim:-trim]
    return _fit_disc_ransac(pts, tol=max(1.5, .014 * max(comp.w, comp.h)))

def _fit_disc_local(rgb, cx, cy, half, arrow=None) -> dict | None:
    x0, y0, x1, y1 = _bounds(rgb.shape, cx, cy, max(half, 60))
    if x1 - x0 < 40 or y1 - y0 < 40:
        return None
    win = rgb[y0:y1, x0:x1]
    vivid = _grass_mask(win)
    if arrow is not None:
        vivid = vivid | arrow[y0:y1, x0:x1]
    min_a = max(60, int(0.00012 * rgb.shape[0] * rgb.shape[1]))
    comps = label_components(vivid, keep_pixels=True, min_area=min_a)
    if not comps:
        return None
    fit = _fit_top(comps[0])
    if fit is None or not (0.62 <= fit["k"] <= 1.0):
        return None
    fit["cx"] += x0
    fit["cy"] += y0
    return fit

def _disc_has_arrow(arrow, fit: dict, min_px=120) -> bool:
    a, b = fit["a"] * 1.35, fit["b"] * 1.45
    cx, cy = fit["cx"], fit["cy"]
    box = _bounds(arrow.shape, cx, cy, a, b)
    if box[2]-box[0] < 2 or box[3]-box[1] < 2:
        return False
    roi, inside = _ellipse_region(box, cx, cy, a, b)
    return bool((arrow[roi] & inside).sum() >= min_px)

def _arrow_blobs(mask, *, keep_pixels=False):
    return label_components(mask, keep_pixels, min_area=max(40, int(.00015 * mask.size)),
                            pixel_limit=.05 * mask.size)

def _find_dial_by_arrow_color(rgb, hsv, arrow, verbose=False, side=None) -> Dial | None:
    img_h, img_w = rgb.shape[:2]
    am = arrow.copy()
    am[: int(0.03 * img_h), :] = False
    cands = []
    for c in _arrow_blobs(am, keep_pixels=True):
        if (c.area > .05*arrow.size or not .020*img_w <= c.size <= .095*img_w
                or c.aspect > 2.8 or not _solid(c)
                or not _in_gauge_zone(c.cx, c.cy, rgb.shape, side)):
            continue
        x0, y0, x1, y1 = _bounds(rgb.shape, int(c.cx), int(c.cy), int(c.size*1.1))
        if _grass_mask(rgb[y0:y1, x0:x1]).sum() >= .8*c.area:
            cands.append(c)
    if not cands:
        return None
    c = max(cands, key=lambda c: _cand_score(c, hsv, rgb))
    panel_r = CONFIG.panel_r_frac * img_w
    disc_a = panel_r * CONFIG.disc_panel_ratio
    d = Dial(KIND_GAUGE, c.cx, c.cy + .30*disc_a, panel_r, anchored_by="arrow")
    if verbose:
        print(f"[定位] 箭头锚点：团块({c.cx:.0f},{c.cy:.0f}) {c.w}×{c.h} "
              f"-> 半径用先验 {panel_r:.0f}（0.060×{img_w}）")
    return d

def _fitted_dial(fit, shape, side, anchor):
    if fit is None or not .74 <= fit["k"] <= .94:
        return None
    r = fit["a"] / CONFIG.disc_panel_ratio
    prior = CONFIG.panel_r_frac * shape[1]
    cy = float(fit["cy"]) + .30 * r * CONFIG.disc_panel_ratio
    if .72*prior <= r <= 1.32*prior and _in_gauge_zone(fit["cx"], cy, shape, side):
        return Dial(KIND_GAUGE, fit["cx"], cy, r, float(fit["k"]), anchor)

def _find_dial_by_disc(rgb, arrow, verbose=False, side=None) -> Dial | None:
    grass = _grass_mask(rgb) | arrow
    img_h, img_w = rgb.shape[:2]
    best = None
    max_area = int(.30*img_w) * int(.30*img_h)
    for comp in label_components(grass, True, min_area=300, pixel_limit=max_area)[:20]:
        if (comp.area < .0012*img_h*img_w or comp.w > .30*img_w
                or comp.h > .30*img_h or comp.aspect > 2):
            continue
        fit = _fit_top(comp)
        d = _fitted_dial(fit, rgb.shape, side, "disc")
        if not d or not .02*img_w <= fit["a"] <= .30*img_w:
            continue
        if abs(2*fit["a"] - comp.w) / comp.w > .25 or not _disc_has_arrow(arrow, fit):
            continue
        score = 1 / (1 + fit["rms"]) - abs(d.cx / img_w - .75)*.2
        if best is None or score > best[0]:
            best = (score, fit, d)
    if best is None:
        return None
    _, fit, d = best
    if verbose:
        print(f"[定位] 草地圆盘法：{2*fit['a']:.0f}×{2*fit['b']:.0f} k={fit['k']:.3f} "
              f"-> 中心=({d.cx:.0f},{d.cy:.0f}) r={d.r:.0f}")
    return d

def _find_dial_by_arrow(rgb, arrow, verbose=False, side=None) -> Dial | None:
    r = CONFIG.panel_r_frac * rgb.shape[1]
    for c in _arrow_blobs(arrow)[:6]:
        if (c.area > .04*arrow.size or c.size < 14 or c.aspect > 5
                or not _in_gauge_zone(c.cx, c.cy, rgb.shape, side)):
            continue
        cy = c.cy + .3*r*CONFIG.disc_panel_ratio
        fit = _fit_disc_local(rgb, c.cx, cy, int(r*1.6), arrow)
        d = _fitted_dial(fit, rgb.shape, side, "arrow+disc")
        if not d:
            continue
        if verbose:
            print(f"[定位] 箭头+圆盘：k={fit['k']:.3f} -> 中心=({d.cx:.0f},{d.cy:.0f})")
        return d
    return None

def _find_dial_by_prior(rgb, verbose=False, side=None) -> Dial | None:
    # 即使白环对比度很高，圆心也可能偏移。小于半径 2% 的差异保持预设位置，避免像素取整抖动。
    for d in prior_dials(rgb, side, nssr=False):
        aligned = align_ring(rgb, d)
        if aligned is not None and max(abs(aligned.cx-d.cx), abs(aligned.cy-d.cy),
                                       abs(aligned.r-d.r)) > .02*d.r:
            if gauge_verified(rgb, aligned, verbose):
                return aligned
        if gauge_verified(rgb, d, verbose):
            return d
    return None

def _gauge_ring_cover(rgb, cx, cy, r, nbins=72, band=4) -> float:
    x0, y0, x1, y1 = _bounds(rgb.shape, cx, cy, int(r*1.2), extra=1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return 0.0
    # 每个方向只计一次，采样位置与原逐点的 round 一致。
    angles = [2*math.pi*i/nbins for i in range(nbins)]
    radii = [scale*r+dr for scale in (.90, .94, .98, 1.02) for dr in range(-band, band+1)]
    x = np.rint(cx-x0 + np.outer(list(map(math.cos, angles)), radii)).astype(int)
    y = np.rint(cy-y0 - np.outer(list(map(math.sin, angles)), radii)).astype(int)
    h, w = y1-y0, x1-x0
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    # 只检查环上的采样点，亮度和饱和度仍按原 HSV 阈值判断。
    rgb_ring = rgb[y.clip(0, h-1)+y0, x.clip(0, w-1)+x0]
    hi = rgb_ring.max(axis=2)
    white = (hi > .62*255) & (rgb_ring.min(axis=2) > .60*hi)
    return float((inside & white).any(axis=1).mean())

def _nssr_verified(rgb, dial):
    # 无风时绿盘消失。白环和 m/s 的三个字形仍能区分两个游戏。
    return L.ring_contrast(rgb, dial) >= GAUGE_RING_MIN and _unit_text(rgb, dial) is not None

def gauge_verified(rgb: np.ndarray, dial: Dial, verbose: bool = False) -> bool:
    if dial.nssr:
        return _nssr_verified(rgb, dial)
    cover = _gauge_ring_cover(rgb, dial.cx, dial.cy, dial.r)
    if cover < GAUGE_RING_MIN:
        reason = f"白环覆盖 {cover:.2f} < {GAUGE_RING_MIN}"
    elif L.ring_contrast(rgb, dial) < .45:
        reason = "白环与面板的局部对比不足"
    elif not _find_text_lines(rgb, dial):
        reason = f"白环覆盖 {cover:.2f} 但盘内找不到 Nm/s 那一行"
    else:
        return True
    if verbose:
        print(f"[跳过] {reason}")
    return False

def _mask_fragmented(*masks):
    return any(np.diff(m, axis=1).mean() > MASK_EDGE_DENSITY_MAX
               for m in masks if m.size and m.shape[1] >= 2)

def _search_masks(rgb, hsv=None):
    """分块换色，只保留整帧布尔掩膜。跨块的连通域仍在整图上计算。"""
    white = np.empty(rgb.shape[:2], dtype=bool)
    cyan = np.empty_like(white)
    for y in range(0, len(rgb), 32):
        rows = slice(y, y + 32)
        tile = rgb_to_hsv(rgb[rows]) if hsv is None else hsv[rows]
        white[rows] = (tile[..., 2] > WHITE_V) & (tile[..., 1] < WHITE_S)
        cyan[rows] = arrow_mask(tile)
    return white, cyan

def find_dials(rgb: np.ndarray, hsv: np.ndarray | None = None,
               verbose: bool = False, side: str | None = None, *,
               prior_only: bool = False, game: str = "nss") -> list[Dial]:
    if game == "nssr":
        for d in prior_dials(rgb, side):
            if _nssr_verified(rgb, d):
                _calibrate_disc(rgb, d, verbose)
                return [d]
        return []
    if game != "nss":
        raise ValueError(game)
    # 两款游戏都允许逐帧按预设位置找回风盘。只有整帧搜索需要限频。
    d0 = _find_dial_by_prior(rgb, verbose, side)
    if d0 is not None:
        _calibrate_disc(rgb, d0, verbose)
        return [d0]
    if prior_only:
        return []
    img_h, img_w = rgb.shape[:2]
    white, cyan = _search_masks(rgb, hsv)
    if _mask_fragmented(white, cyan):
        if verbose:
            print("[跳过] 掩膜过于碎片化（这帧不像游戏画面）→ 不做整帧搜索")
        return []
    dials: list[Dial] = []
    limit = .35 * min(img_h, img_w)
    for comp in label_components(white, True, min_area=30, pixel_limit=.02*white.size):
        w, h = comp.w, comp.h
        if (comp.area > .02*white.size or min(w, h) < 16 or comp.size > limit
                or comp.aspect > 1.6 or not .03 <= comp.area/(w*h) <= .5):
            continue
        px = comp.pixels
        cx, cy, r = comp.x0 + w / 2.0, comp.y0 + h / 2.0, max(w, h) / 2.0
        d = np.sqrt((px[:, 0] - cx) ** 2 + (px[:, 1] - cy) ** 2)
        ring_pts = px[(d > 0.6 * r) & (d < 1.15 * r)]
        if len(ring_pts) >= 24:
            cx, cy, r = fit_circle_ls(ring_pts)
        if not 12 <= r <= limit or not _in_gauge_zone(cx, cy, rgb.shape, side):
            continue
        cov = _ring_coverage(ring_pts, cx, cy)
        if cov < 0.78:
            continue
        rr = max(r - 2.0, r * 0.88)
        x0, y0, x1, y1 = _bounds(rgb.shape, cx, cy, rr)
        if min(x1-x0, y1-y0) < 2:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        inside = (xx-cx)**2 + (yy-cy)**2 <= rr*rr
        grass = _grass_mask(rgb[y0:y1, x0:x1], GRASS_GMARGIN, GRASS_GMARGIN, GRASS_GMIN)
        n_cyan = (cyan[y0:y1, x0:x1] & inside).sum()
        n_grass = (grass & inside).sum()
        disc_area = float(inside.sum())
        if n_cyan < 24 and n_grass < 0.08 * disc_area:
            continue
        big = r >= 0.045 * min(img_h, img_w)
        if not (big and n_grass > 0.05 * disc_area and n_grass > 200):
            if verbose:
                print(f"[跳过] 非 3D 大盘（r={r:.1f} 草地={n_grass}）")
            continue
        dials.append(Dial(KIND_GAUGE, cx, cy, r, anchored_by="ring"))
        if verbose:
            print(f"[定位] {KIND_GAUGE} 中心=({cx:.1f},{cy:.1f}) r={r:.1f} "
                  f"环覆盖={cov:.2f} 青色={n_cyan} 草地={n_grass}")
    merged: list[Dial] = []
    for d in sorted(dials, key=lambda z: -z.r):
        if any(math.hypot(d.cx - m.cx, d.cy - m.cy) < 0.6 * max(d.r, m.r) for m in merged):
            continue
        merged.append(d)

    def in_frame(d: Dial) -> bool:
        return (d.cx - d.r >= -0.05 * d.r and d.cx + d.r <= img_w + 0.05 * d.r
                and d.cy - d.r >= -0.05 * d.r and d.cy + d.r <= img_h + 0.05 * d.r)

    for d in merged:
        fit = _fit_disc_local(rgb, d.cx, d.cy, int(d.r * 1.6), cyan)
        if (fit and .80 <= fit["k"] <= .88 and fit.get("rms", 9) < .6
                and fit.get("n", 0) >= 40
                and .72 <= (fit["a"] / CONFIG.disc_panel_ratio) / max(d.r, 1) <= 1.30):
            d.k = float(fit["k"])
    good = [d for d in merged if in_frame(d) and gauge_verified(rgb, d, verbose)]
    if not good:
        d = (_find_dial_by_arrow_color(rgb, hsv, cyan, verbose, side)
             or _find_dial_by_disc(rgb, cyan, verbose, side)
             or _find_dial_by_arrow(rgb, cyan, verbose, side))
        if d and in_frame(d) and gauge_verified(rgb, d, verbose):
            good.append(d)
    for d in good:
        _calibrate_disc(rgb, d, verbose)
    return good

def _calibrate_disc(rgb, dial, verbose=False) -> None:
    g = _disc_geometry(rgb, dial)
    k = _disc_k(g)
    if k is None or (dial.nssr and abs(k - NSSR_K) > .04):
        return
    if verbose and abs(k - dial.k) > 0.005:
        print(f"[定位] 盘面实测 k={k:.3f}（原 {dial.k:.3f}） 中心=({g[0]:.0f},{g[1]:.0f})")
    dial.disc, dial.k = g, k

@dataclass(frozen=True)
class AngleComparison:
    legacy: float
    axis: float | None
    gap: float | None
    used: str
    reason: str
    aspect: float
    length_r: float
    end_vote: float
    peak_vote: float
    axis_conf: float
    weighted: bool = False

@dataclass
class ArrowReading:
    phi: float
    conf: float = 0.0
    phi_samples: dict = field(default_factory=dict)
    n_pixels: int = 0
    tip: tuple = (0.0, 0.0)
    tail: tuple = (0.0, 0.0)
    source: str = ""
    comparison: AngleComparison | None = None
    relaxed: bool = False

@lru_cache(maxsize=2)
def _arrow_templates(nssr=False):
    grid = np.linspace(-.56, .56, 41, dtype=np.float32)
    x, y = (a.ravel() for a in np.meshgrid(grid, grid))
    a = np.radians(np.arange(360, dtype=np.float32)[:, None])
    along = x*np.sin(a) - y*np.cos(a)
    across = np.abs(x*np.cos(a) + y*np.sin(a))
    half, shoulder, width = (.395, .005, .085) if nssr else (.43, .085, .10)
    shaft = np.minimum(np.minimum(along + half, shoulder - along), width - across)
    head = np.minimum(along - shoulder, (half - along)*.67 - across)
    outlines = np.clip(.5 + np.maximum(shaft, head)/.035, 0, 1)
    return x, y, outlines

def _match_arrow_outline(mask, valid, dial, cx, cy, r):
    """同色背景与箭头粘连时，搜索平移量和角度，拒绝多峰结果。"""
    x, y, outlines = _arrow_templates(dial.nssr)
    center_y, half = (.39, .395) if dial.nssr else (.42, .43)
    offsets = np.mgrid[-3:4, -3:4].reshape(2, -1) * .018
    dx = x + offsets[0, :, None]
    dy = y*dial.k + offsets[1, :, None] - center_y
    xx = np.rint(cx + dx*r).astype(int)
    yy = np.rint(cy + dy*r).astype(int)
    h, w = mask.shape
    inside = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
    xx, yy = xx.clip(0, w-1), yy.clip(0, h-1)
    foreground = mask[yy, xx]
    turf_y, turf_r = (NSSR_DISC_Y, .54) if dial.nssr else (.20, .49)
    turf = dx**2 + ((dy + turf_y)/dial.k)**2 <= turf_r**2
    weight = np.where(turf, 1., np.where(foreground, .04, .60)).astype(np.float32)
    weight *= inside & valid[yy, xx]
    observed = weight * foreground
    scores = 2*(outlines @ observed.T) / (observed.sum(1) + outlines @ weight.T + 1e-6)
    direction = scores.max(axis=1)
    best = int(direction.argmax())
    peak = float(direction[best])
    delta = (np.arange(360) - best + 180) % 360 - 180
    margin = peak - float(direction[np.abs(delta) >= 35].max())
    if peak < .78 or margin < .04:
        return None
    votes = np.maximum(direction - (peak - .025), 0.)**2
    theta = float((best + delta @ votes / votes.sum()) % 360)
    shift = offsets[:, scores[best].argmax()]
    center = np.array([dial.cx, dial.cy - center_y*dial.r]) + dial.r * shift
    angle = math.radians(theta)
    radius = half*dial.r * np.array([math.sin(angle), -dial.k*math.cos(angle)])
    return ArrowReading(phi=true_to_apparent(theta, dial.k), conf=min(peak, margin/.12),
                        source="轮廓匹配", tip=tuple(center+radius), tail=tuple(center-radius),
                        n_pixels=round(mask.sum()*(dial.r/r)**2),
                        phi_samples={"outline": peak, "margin": margin})

def _arrow_distance_sq(x, y, cx, cy, r, k):
    dy = y - np.clip(y, cy-.42*r, cy-.20*r)
    return (x-cx)**2 + (dy/max(k, .55))**2

def _background_overlap(mask, cx, cy, r, k, *, relaxed=False):
    y, x = np.nonzero(mask)
    if not relaxed and len(x) > .27*k*r*r:
        return True
    if len(x) and (abs(x.mean() - cx) > .07*r or y.mean() < cy-.46*r):
        return True
    outside = _arrow_distance_sq(x, y, cx, cy, r, k) > (.53*r)**2
    return np.count_nonzero(outside) > .0015*r*r

def _remove_detached_rim(mask, cx, r):
    kept = np.zeros_like(mask)
    for c in label_components(mask, keep_pixels=True, min_area=30):
        if c.x0 <= cx + .46*r and c.x1 >= cx - .46*r:
            x, y = c.pixels.astype(int).T
            kept[y, x] = True
    return kept

def _bbox_gap(a, b) -> float:
    dx = max(a.x0 - b.x1, b.x0 - a.x1, 0)
    dy = max(a.y0 - b.y1, b.y0 - a.y1, 0)
    return math.hypot(dx, dy)

def _merge_fragments(comps: list["Component"], main, rr,
                     min_frac=0.05, gap_frac=0.10) -> np.ndarray:
    keep, gap_max = [main], max(6.0, gap_frac * rr)
    changed = True
    while changed:
        changed = False
        for c in comps:
            if any(c is k for k in keep) or c.area < min_frac * main.area:
                continue
            if any(_bbox_gap(k, c) <= gap_max for k in keep):
                keep.append(c)
                changed = True
    return np.vstack([c.pixels for c in keep])

def _width_profile(P, axis, nb=24):
    c = P.mean(axis=0)
    d = P - c
    t, p = d @ axis, d @ np.array([-axis[1], axis[0]])
    lo, hi = float(t.min()), float(t.max())
    edges = np.linspace(lo, hi, nb + 1)
    bins = np.searchsorted(edges[1:], t, side="right")
    lower = np.full(nb + 1, np.inf)
    upper = np.full(nb + 1, -np.inf)
    np.minimum.at(lower, bins, p)
    np.maximum.at(upper, bins, p)
    w = np.maximum(upper[:nb] - lower[:nb], 0.0)
    return t, w, c

def _orient_by_width_jump(P, axis_mod180, stats=None):
    a = math.radians(axis_mod180)
    axis = np.array([math.cos(a), math.sin(a)])
    t, w, c = _width_profile(P, axis)
    nb = len(w)
    if nb < 6 or w.max() <= 0:
        return None
    wmax, i_max = float(w.max()), int(w.argmax())
    mid = (nb - 1) / 2.0
    end_vote = peak_vote = 0.0
    p = (P - c) @ np.array([-axis[1], axis[0]])
    lo_t, hi_t = float(t.min()), float(t.max())
    span = max(hi_t - lo_t, 1e-9)
    lo_sel, hi_sel = t <= lo_t + 0.10 * span, t >= hi_t - 0.10 * span
    w_lo, w_hi = float(np.ptp(p[lo_sel])), float(np.ptp(p[hi_sel]))
    if w_lo > 0 and w_hi > 0 and abs(w_lo - w_hi) > 0.06 * wmax:
        end_vote = (w_hi - w_lo) / max(w_lo, w_hi)
    if not end_vote:
        left, right = w[3:nb//2].max(), w[nb//2:-3].max()
        if abs(left - right) < .10 * wmax:
            return None
    d_peak = mid - i_max
    if abs(d_peak) > 0.08 * nb:
        peak_vote = math.copysign(min(1.0, abs(d_peak) / (0.25 * nb)), d_peak)
    if stats is not None:
        stats.update(length=span, aspect=span / wmax, end_vote=end_vote, peak_vote=peak_vote)
    wsum = abs(end_vote) + abs(peak_vote)
    if not wsum:
        return None
    score = end_vote + peak_vote
    if score == 0:
        score = 1.0 if i_max < mid else -1.0
    d = -axis if score > 0 else axis
    phi = (90.0 + math.degrees(math.atan2(d[1], d[0]))) % 360.0
    return phi, abs(score) / (wsum + 1e-9)

def _ends(P, phi, frac):
    a = math.radians((phi - 90.0) % 360)
    t = (P - P.mean(axis=0)) @ np.array([math.cos(a), math.sin(a)])
    lo, hi = float(t.min()), float(t.max())
    return P[t.argmax()], P[t <= lo + (hi-lo)*frac], hi-lo

def _tip_tail_points(P, phi):
    tip, tail, _ = _ends(P, phi, .15)
    return tuple(map(float, tip)), tuple(map(float, (tail if len(tail) else P).mean(axis=0)))

def _tip_tail_direction(P, axis_mod180):
    result = _orient_by_width_jump(P, axis_mod180)
    if result is None:
        return None
    tip, tail, span = _ends(P, result[0], .18)
    if span < 4 or len(tail) < 2:
        return None
    v = tip - tail.mean(axis=0)
    if np.hypot(*v) >= 4:
        return math.degrees(math.atan2(v[0], -v[1])) % 360, result[1]

def estimate_direction(P: np.ndarray):
    d = _tip_tail_direction(P, _principal_axis(P)) if len(P) >= 40 else None
    if d is None:
        return 0.0, {}
    return d[0], {"pca": round(d[0], 2), "conf": round(float(d[1]), 3)}

def _principal_axis(P) -> float:
    x, y = (P - P.mean(axis=0)).T
    diff = float((x*x).sum()) - float((y*y).sum())
    return .5 * math.degrees(math.atan2(2 * float((x*y).sum()), diff)) % 180

def estimate_direction_ground(P: np.ndarray, k: float):
    if len(P) < 40:
        return 0., {}
    return estimate_direction(np.column_stack((P[:, 0], P[:, 1] / max(k, 1e-6))))

def _ground_vote(points, axis):
    stats = {}
    vote = _orient_by_width_jump(points, axis, stats)
    return (vote[0], float(vote[1]), stats) if vote else (None, 0., stats)

def _nssr_vote(ground, angle, radius, *, tip_tail=False):
    """新版肩部几乎在正中央。比较肩部两侧的平均宽度，避免尖尾投票翻转。"""
    a = math.radians(angle)
    axis = np.array([math.cos(a), math.sin(a)])
    t, widths, _ = _width_profile(ground, axis)
    length, width = float(np.ptp(t)), float(widths.max())
    if not (.61*radius <= length <= .94*radius and .35*radius <= width <= .68*radius):
        return None, 0., {}
    # 避开中心两格和易受 JPEG 影响的端点。宽的一半是三角形，窄的一半是箭杆。
    left, right = widths[5:11].mean(), widths[13:19].mean()
    peak = float((left - right) / width)
    end = float((widths[-2:].mean() - widths[:2].mean()) / width)
    stats = dict(length=length, aspect=length/width, end_vote=end, peak_vote=peak)
    if abs(peak) < .22 or (abs(end) > .12 and peak*end < 0):
        return None, 0., stats
    if peak > 0:
        t, axis = -t, -axis
    if tip_tail:
        # 用尖端一小段的中心替代单个极值像素，减少压缩毛边带来的角度抖动。
        tip = ground[t >= t.max() - .06*length].mean(axis=0)
        tail = ground[t <= t.min() + .23*length].mean(axis=0)
        axis = tip - tail
    theta = math.degrees(math.atan2(axis[0], -axis[1])) % 360
    return theta, min(1., abs(peak)/.4), stats

def _nssr_direction(points, dial, k=None):
    k = dial.k if k is None else k
    ground = points / [1., k]
    theta, conf, _ = _nssr_vote(ground, _principal_axis(ground), dial.r, tip_tail=True)
    if theta is None:
        return 0., {}
    return true_to_apparent(theta, k), {"tip_tail": round(theta, 2), "conf": conf}

def estimate_ground_axis(points: np.ndarray, k: float):
    if len(points) < 40 or not 0 < k <= 1 or not np.isfinite(points).all():
        return None, 0.0, {}
    ground = points / np.array([1.0, k])
    return _ground_vote(ground, _principal_axis(ground))

def _weighted_ground_axis(points, hsv, valid, origin: tuple, ss, dial, band: tuple):
    if not 0 < dial.k <= 1:
        return None, 0., {}
    x, y = (np.rint((points - origin) * ss).astype(int) // ss).T
    h, s, v = hsv[::ss, ::ss].transpose(2, 0, 1)
    seed = np.zeros_like(h, dtype=bool)
    seed[y, x] = True
    # 在种子附近按原始分辨率加权，避免插值像素重复投票。
    near = seed.copy()
    radius = max(1, round(.10 * dial.r))
    covered = 0
    while covered < radius:
        step = min(covered + 1, radius - covered)
        for axis in (near, near.T):
            axis[step:] |= axis[:-step]
            axis[:-step] |= axis[step:]
        covered += step
    near &= valid[::ss, ::ss]
    yy, xx = np.nonzero(near)
    h, s, v = h[near], s[near], v[near]
    h0, h1, smin, _ = band
    hue = np.abs((2*h - h0 - h1) / (h1 - h0))
    core = (hue <= 1) & (s >= smin)
    if (core & seed[near]).sum() < max(40, .35 * seed.sum()):
        return None, 0., {}
    bright = np.percentile(v[core], 90)
    if bright < .35:
        return None, 0., {}
    weights = np.clip((1.8 - hue) / 1.4, 0, 1)
    weights *= np.clip(.5 + (s - smin) / .45, 0, 1)
    weights *= np.clip((v / bright - .62) / .38, 0, 1)
    strong = weights > .5
    if strong.sum() < 40:
        return None, 0., {}
    yy = yy / dial.k
    weights /= weights.sum()
    dx, dy = xx - weights @ xx, yy - weights @ yy
    xy = weights @ (dx * dy)
    diff = weights @ (dx * dx - dy * dy)
    axis = .5 * math.degrees(math.atan2(2 * xy, diff)) % 180
    ground = np.column_stack((xx[strong], yy[strong]))
    if dial.nssr:
        return _nssr_vote(ground, axis, dial.r)
    return _ground_vote(ground, axis)

def compare_direction(points: np.ndarray, dial: Dial, phi: float, conf: float,
                      mode: str, fallback: str = "", *, weighted=None) -> AngleComparison:
    legacy = apparent_to_true(phi, dial.k)
    axis, axis_conf, stats = (estimate_ground_axis(points, dial.k)
                              if weighted is None else weighted)
    gap = _ang_gap(legacy, axis) if axis is not None else None
    aspect = stats.get("aspect", 0.0)
    length = stats.get("length", 0.0) / max(dial.r, 1.0)
    end, peak = stats.get("end_vote", 0.0), stats.get("peak_vote", 0.0)
    if axis is None:
        reason = "no_axis"
    elif gap > 5.0:
        reason = "disagree"
    elif not 0.65 <= length <= 1.20 or not (1.25 if dial.nssr else 1.45) <= aspect <= 3.5:
        reason = "shape"
    elif min(conf, axis_conf) < 0.60 or not peak or end * peak < 0:
        reason = "votes"
    else:
        reason = fallback
    used = "axis" if mode == "axis" and not reason else "legacy"
    return AngleComparison(legacy, axis, gap, used, reason, aspect, length, end, peak,
                           axis_conf, weighted is not None)

def _ang_gap(a, b) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)

def _pick_elongated(mask, rr, min_elong=1.5, min_solid=0.0):
    best, score = None, 0.
    for c in label_components(mask, True, min_area=max(30, int(.004*math.pi*rr*rr))):
        solid = c.area / (c.w*c.h)
        if c.area < .006*math.pi*rr*rr or solid < min_solid:
            continue
        X = c.pixels - c.pixels.mean(axis=0)
        lo, hi = np.linalg.eigvalsh(X.T @ X / len(X))
        if lo > 1e-9 and hi/lo >= min_elong:
            value = min(float(hi/lo), 4.) * solid * c.area
            if value > score:
                best, score = c.pixels, value
    return best

def _arrow_region(dial, box, ss):
    return _region_mask(dial.cx, dial.cy, dial.r, dial.k, dial.nssr, box, ss)

@lru_cache(maxsize=2)
def _region_mask(cx, cy, radius, k, nssr, box, ss):
    # 只缓存与盘面几何有关的只读掩膜，不保留画面或上一帧的箭头。
    dial = Dial(KIND_GAUGE, cx, cy, radius, k, nssr=nssr)
    x0, y0, x1, y1 = box
    shape = ((y1-y0)*ss, (x1-x0)*ss)
    x, y = (dial.cx-x0)*ss, (dial.cy-y0)*ss
    r = dial.r*ss*.97
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    valid = _disc_ellipse(dial, shape, ss, box)
    valid &= (xx-x)**2 + (yy-y)**2 <= r*r
    valid.flags.writeable = False
    return valid, x, y, r

def _resize_arrow(rgb, box, ss, roi=None):
    x0, y0, x1, y1 = box
    crop = rgb[y0:y1, x0:x1]
    if roi is not None:
        # 插值前裁到盘面附近，按原图整数像素对齐，保留 Lanczos 的 3 像素支撑区。
        ys, xs = roi
        left, top = max(0, xs.start//ss-3), max(0, ys.start//ss-3)
        right, bottom = math.ceil(xs.stop/ss)+3, math.ceil(ys.stop/ss)+3
        crop = crop[top:bottom, left:right]
    im = Image.fromarray(crop)
    arr = np.asarray(im.resize((im.width*ss, im.height*ss), Image.LANCZOS))
    if roi is None:
        return arr
    return arr[ys.start-top*ss:ys.stop-top*ss, xs.start-left*ss:xs.stop-left*ss]

def measure_arrow_generic(rgb: np.ndarray, dial: Dial, k: float | None = None,
                          supersample: int = 2) -> ArrowReading | None:
    ss = max(1, int(supersample or 2))
    box = _dial_box(dial, rgb.shape)
    valid, cxs, cys, rr = _arrow_region(dial, box, ss)
    h, s, v = rgb_to_hsv(_resize_arrow(rgb, box, ss)).transpose(2, 0, 1)
    grass = ((h >= 95) & (h <= 150) if dial.nssr else (h >= 70) & (h <= 115)) & (s >= .45)
    strong = (s >= .60) | ((h >= 300) & (h <= 345) & (s >= .40))
    generic = valid & strong & (v >= .45) & ~grass
    if _background_overlap(generic, cxs, cys, dial.r*ss, dial.k):
        return None
    P = _pick_elongated(generic, rr, min_elong=2.0, min_solid=0.35)
    if P is None or len(P) < 60 * ss * ss or not _covers_shaft(P, cxs, cys, dial.r*ss, dial.k):
        return None
    P = P/ss + box[:2]
    k = dial.k if k is None else k
    if dial.nssr:
        phi, samples = _nssr_direction(P, dial, k)
    else:
        theta, samples = estimate_direction_ground(P, k)
        phi = true_to_apparent(theta, k)
    if not samples:
        return None
    return ArrowReading(phi, float(samples.get("conf", 1.)), samples, round(len(P)/ss**2),
                        *_tip_tail_points(P, phi), source="通用掩膜")

def measure_arrow(rgb: np.ndarray, hsv: np.ndarray, dial: Dial,
                  supersample: int = 6,
                  band: Band | None = None,
                  *, angle_mode: str = "legacy", fallback: str = "",
                  retry_relaxed: bool = False) -> ArrowReading | None:
    box = _dial_box(dial, rgb.shape)
    if box[2] - box[0] < 10 or box[3] - box[1] < 10:
        return None
    ss = max(1, int(supersample or 4))
    valid, cxs, cys, rr = _arrow_region(dial, box, ss)
    if dial.nssr:
        band = _NSSR_MASKS.get(band, band)
    if band is not None:
        # 只对盘内区域转换 HSV。点集仍以原图像素坐标返回。
        ys = np.flatnonzero(valid.any(axis=1))
        xs = np.flatnonzero(valid.any(axis=0))
        if not len(ys) or not len(xs):
            return None
        roi = np.s_[ys[0]:ys[-1]+1, xs[0]:xs[-1]+1]
        hb = rgb_to_hsv(_resize_arrow(rgb, box, ss, roi))
        local_x, local_y = cxs-xs[0], cys-ys[0]
        geometry = local_x, local_y, dial.r*ss, dial.k
    else:
        hb = rgb_to_hsv(_resize_arrow(rgb, box, ss))
        clip = arrow_mask(hb)
        if not clip.any() and hsv is not None:
            clip = ((hb[..., 0] > CYAN_H[0]) & (hb[..., 0] < CYAN_H[1]) &
                    (hb[..., 1] > CYAN_S) & (hb[..., 2] > CYAN_V))
        clip &= valid
        topf = clip & (hb[..., 2] >= max(TOPFACE_V, 0.62))

    def pick(mask):
        comps = label_components(mask, keep_pixels=True, min_area=30)
        if band is not None:
            # 连通域仅在盘内扫描，测角前还原到原来的超采样坐标系。
            for c in comps:
                c.pixels += (xs[0], ys[0])
        center = (c for c in comps if _covers_shaft(c.pixels, cxs, cys, dial.r*ss, dial.k))
        if band is not None:
            main = next(center, None)
        else:
            cands = (c for c in center if c.size <= 1.6*rr and c.area >= .004*math.pi*rr*rr
                     and _solid(c))
            main = max(cands, key=lambda c: _cand_score(c, hb), default=None)
        if main is None or main.area < 0.008 * math.pi * rr * rr:
            return None
        pixels = _merge_fragments(comps, main, rr) if band is not None else main.pixels
        return pixels/ss + box[:2]

    src = "剪影"
    attempts = [band, _relax_band(band)] if band and retry_relaxed else [band]
    for color in attempts:
        relaxed = color != band
        if color is not None:
            axis_valid = valid[roi]
            mask = arrow_mask_band(hb, color) & axis_valid
            if _background_overlap(mask, *geometry, relaxed=relaxed):
                kept = _remove_detached_rim(mask, local_x, dial.r*ss)
                axis_valid = axis_valid & (~mask | kept)
                if _background_overlap(kept, *geometry, relaxed=relaxed):
                    match = _match_arrow_outline(kept, valid[roi], dial, local_x, local_y, dial.r*ss)
                    if match:
                        match.relaxed = relaxed
                    return match
                mask = kept
            clip = mask
        points = pick(clip)
        if points is None or len(points) < 60:
            continue
        if color is None and dial.kind == KIND_GAUGE:
            P_top = pick(topf)
            if P_top is not None and len(P_top) >= 60:
                points, src = P_top, "顶面"
        if dial.nssr:
            phi, samples = _nssr_direction(points, dial)
        else:
            phi, samples = estimate_direction(points)
        if samples:
            break
    else:
        return None
    conf = float(samples.get("conf", 1.0))
    comparison = None
    if angle_mode in ("shadow", "axis"):
        weighted = None
        if band is not None:
            origin = (box[0] + xs[0]/ss, box[1] + ys[0]/ss)
            weighted = _weighted_ground_axis(points, hb, axis_valid, origin, ss, dial, band)
        comparison = compare_direction(points, dial, phi, conf, angle_mode,
                                       fallback if band is not None else "wide", weighted=weighted)
        if comparison.used == "axis":
            phi = true_to_apparent(comparison.axis, dial.k)
            conf = min(conf, comparison.axis_conf)
    return ArrowReading(phi, conf, samples, round(len(points)/ss**2),
                        *_tip_tail_points(points, phi), source=src, comparison=comparison, relaxed=relaxed)

def _solid(c, fill_min=0.25) -> bool:
    return c.area >= fill_min * float(max(c.w * c.h, 1))

def _cand_score(c, hsv, rgb=None) -> float:
    if c.pixels is None or not len(c.pixels):
        return 0.0
    x, y = c.pixels.astype(int).T
    saturation = hsv[y, x, 1] if hsv is not None else rgb_to_hsv(rgb[y, x][:, None])[:, 0, 1]
    return float(np.median(saturation)) * min(c.area / (c.w*c.h), 1.)

def _column_runs(mask) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(mask.any(axis=0), prepend=False, append=False))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))

def _unit_text(rgb, dial):
    """固定画布上验证 m/s。即使数字被遮住也能用箭头提供色档。"""
    sample = L.label_strip(rgb, dial)
    if sample is None:
        return None
    strip, (left, top, _, _), s = sample
    if not dial.nssr:
        # NSS 的外环会擦过裁片边缘，只保留面板内部。按文字亮度适配录制增益。
        y, x = np.ogrid[:50, :150]
        # 标准文字行上方可能透出高亮天空，不能让它把 m、斜杠和 s 连起来。
        strip[:7] = 0
        strip[(x-84)**2 + (y+34)**2 > (.91*L.NSS_RADIUS)**2] = 0
    peak = float(strip.max())
    levels = (110,) if dial.nssr else (.72*peak, .80*peak)
    for level in levels:
        mask = strip > level
        runs = [(a, b) for a, b in _column_runs(mask) if b-a >= 3]
        if len(runs) < 3:
            continue
        (mx, end), (slash, stop), (sx, right) = runs[-3:]
        if not (60 <= mx <= 81 and 19 <= end-mx <= 27 and 12 <= stop-slash <= 20
                and 12 <= right-sx <= 20 and 56 <= right-mx <= 64):
            continue
        y = np.flatnonzero(mask[:, slash:stop].any(axis=1))
        offset = 15 if dial.nssr else 11
        if abs(y[0] - offset) > 4 or not 23 <= y[-1]-y[0] <= 30:
            continue
        if not dial.nssr:
            # 以斜杠中线为基准，固定保留两位数字的完整宽度。
            x0 = mx-L.NUMBER-2
            y0 = (int(y[0])+int(y[-1])+1-L.HEIGHT)//2
            box = (left+round(x0*s), top+round(y0*s),
                   left+round((x0+L.NUMBER+L.UNIT)*s), top+round((y0+L.HEIGHT)*s))
            return strip, runs[:-3], mx, box
        box = (left + round((mx-L.NUMBER-2)*s), top + round((int(y[0])-3)*s),
               left + round((right+2)*s), top + round((int(y[-1])+4)*s))
        return strip, runs[:-3], mx, box
    return None

def _nssr_glyph(strip, a, b):
    # 密集的 8 在单字裁切框内白色占多数，沿用整行的阈值，避免把笔画当背景。
    sub = strip[:, a:b] > 110
    rows = np.flatnonzero(sub.sum(axis=1) >= 2)
    if len(rows) < 21 or not 8 <= b-a <= 25:
        return None
    sub = sub[rows[0]:rows[-1]+1]
    im = Image.fromarray(sub.astype(np.uint8)*255).resize(_GLYPH_SIZE, Image.BILINEAR)
    return (np.asarray(im) > 110).astype(np.float32)

def _nssr_speed(rgb, dial, state, allow, best_effort, res):
    text = _unit_text(rgb, dial)
    if text is None or not state.nssr:
        return res
    strip, runs, mx, box = text
    res["box"] = list(box)
    # 数字和单位作为整体居中。m 移到右边时，不能把残留的个位当成完整风速。
    if len(runs) not in (1, 2) or (len(runs) == 1 and mx >= 71):
        return res
    digits, conf, ambiguous = "", 1., False
    for a, b in runs:
        g = _nssr_glyph(strip, a, b)
        if g is None:
            return res
        _, score, digit, margin, uncertain = _cached_rank(g, state, nssr=True)
        if uncertain or score < .72:
            return res
        ambiguous |= score < .82 or margin < .05
        conf = min(conf, float(score))
        digits += digit
    if not digits or (len(runs) == 2 and digits[0] != "1"):
        return res
    value = int(digits)
    if not allow(value):
        res["reject"] = dict(value=value, conf=conf, box=res["box"])
    elif not ambiguous or (best_effort and value > 0):
        res.update(value=value, raw="tpl:" + digits, conf=conf, ok=True, weak=ambiguous)
    return res

def _find_text_lines(rgb, dial, max_lines=1) -> list[tuple[int, int, int, int]]:
    text = _unit_text(rgb, dial)
    return [text[-1]] if text is not None and max_lines > 0 else []

def ocr_speed(rgb: np.ndarray, dial: Dial, state: OcrState | None = None,
              allow=None, best_effort: bool = False,
              boxes: list | None = None, normalize_label: bool = False) -> dict:
    state = state or _DEFAULT_OCR
    ok_val = allow or (lambda v: 0 <= v <= MAX_WIND)
    res = dict(value=None, raw="", conf=0.0, box=None, ok=False, reject=None)
    if dial.nssr:
        return _nssr_speed(rgb, dial, state, ok_val, best_effort, res)
    for roi in (boxes if boxes is not None else _find_text_lines(rgb, dial)):
        x0, y0, x1, y1 = roi
        res["box"] = [x0, y0, x1, y1]
        crop = Image.fromarray(rgb[y0:y1, x0:x1])
        if normalize_label and crop.height < L.HEIGHT:
            crop = crop.resize((L.NUMBER + L.UNIT, L.HEIGHT), Image.Resampling.BICUBIC)
        elif crop.height < L.HEIGHT * .8:
            # 低分辨率下先恢复数字行高度，再二值化，以免细笔画粘连或被消掉。
            width = max(1, round(crop.width * L.HEIGHT / crop.height))
            crop = crop.resize((width, L.HEIGHT), Image.Resampling.BICUBIC)
        tm = match_glyphs(crop, state=state, accept=ok_val, best_effort=best_effort)
        if tm is None:
            bad = match_glyphs(crop, state=state)
            if bad is not None:
                res["reject"] = dict(value=int(bad[0]), conf=float(bad[1]), box=res["box"])
            continue
        val = int(tm[0])
        if ok_val(val) and tm[1] >= (0.45 if best_effort else 0.60):
            res.update(value=val, raw=f"tpl:{tm[0]}", conf=tm[1], ok=True)
            return res
    return res

_GLYPH_SIZE = (32, 48)

def _line_band(mask) -> tuple[int, int]:
    rows = mask.sum(axis=1)
    if rows.max() <= 0:
        return 0, mask.shape[0]
    idx = np.nonzero(rows >= max(1.0, 0.25 * float(rows.max())))[0]
    return int(idx[0]), int(idx[-1]) + 1

def _trim_glyph_edges(mask, min_support=2) -> np.ndarray:
    a = np.asarray(mask, dtype=bool)
    # 每轮先裁首边再裁尾边，两轴都至少留 5 像素。
    for _ in range(2):
        while len(a) > 5:
            left, right = a[0].sum() < min_support, a[-1].sum() < min_support
            if not (left or right):
                break
            a = a[int(left):-1 if right and len(a)-left > 5 else None]
        a = a.T
    return a

def _glyph_norm(crop, band=None) -> np.ndarray | None:
    m = _bin_white(crop)
    h = m.shape[0]
    y0, y1 = band if band else (0, h)
    y0, y1 = max(0, min(int(y0), h - 1)), max(1, min(int(y1), h))
    sub = m[y0:y1]
    for trim in (True, False):
        xs = np.nonzero(sub)[1]
        if len(xs) < 12:
            return None
        sub = sub[:, xs.min():xs.max()+1]
        if trim:
            sub = _trim_glyph_edges(sub)
    im = Image.fromarray((sub * 255).astype(np.uint8)).resize(
        _GLYPH_SIZE, Image.BILINEAR)
    return (np.asarray(im) > 110).astype(np.float32)

def _glyph_sim(a, b) -> float:
    inter = np.logical_and(a > 0.5, b > 0.5).sum()
    union = np.logical_or(a > 0.5, b > 0.5).sum()
    iou = inter / union if union else 0.0
    aa, bb = a.ravel() - a.mean(), b.ravel() - b.mean()
    denom = (np.linalg.norm(aa) * np.linalg.norm(bb))
    ncc = float(aa @ bb / denom) if denom > 1e-6 else 0.0
    return 0.5 * iou + 0.5 * max(ncc, 0.0)

SOFT_MATCH_EXACT_WEIGHT = 0.5

@lru_cache(maxsize=1024)
def _dilate(shape, data):
    a = np.frombuffer(data, dtype=bool).reshape(shape)
    out = a.copy()
    for m, src in ((out, a), (out.T, a.T)):
        m[1:] |= src[:-1]
        m[:-1] |= src[1:]
    return out

def _glyph_sim_soft(a, b) -> float:
    exact = _glyph_sim(a, b)
    ab, bb = a > 0.5, b > 0.5
    if not ab.any() or not bb.any():
        return exact
    tolerant = 0.5 * (
        (ab & _dilate(bb.shape, bb.tobytes())).sum() / ab.sum()
        + (bb & _dilate(ab.shape, ab.tobytes())).sum() / bb.sum()
    )
    return (SOFT_MATCH_EXACT_WEIGHT * exact
            + (1.0 - SOFT_MATCH_EXACT_WEIGHT) * float(tolerant))

def load_glyph_bank(path: str, state: OcrState | None = None) -> int:
    state = state or _DEFAULT_OCR
    state.glyph_ranks.clear()
    try:
        with np.load(path, allow_pickle=False) as z:
            state.bank = {k: list(z[k]) for k in z.files if k.isdigit()}
            state.nssr = {k[5:]: list(z[k]) for k in z.files if k.startswith("nssr_")}
            if not state.nssr and set(z.files) == set("0123456789") and all(
                    z[k].shape == (1, 48, 32) for k in z.files):
                state.nssr = state.bank
    except Exception:
        state.bank, state.nssr = {}, {}
    return sum(len(v) for v in state.bank.values())

def glyph_bank_digits(state: OcrState | None = None) -> str:
    return "".join(sorted((state or _DEFAULT_OCR).bank))

def _run_variants(mask, runs, cuts=3):
    yield runs
    if not runs:
        return
    # 只尝试分割首块，在中间 70% 的列内依次找低谷。
    a, b = runs[0]
    w = b-a
    if w < 12 or w <= 1.15*mask[:, a:b].any(axis=1).sum():
        return
    col = mask[:, a:b].sum(axis=0)
    lo, hi = int(.15*w), int(.85*w)
    limit = max(2., .35*float(np.median(col[lo:hi])))
    for k in sorted(range(lo, hi), key=col.__getitem__)[:cuts]:
        if col[k] <= limit:
            yield [(a, a+k), (a+k, b), *runs[1:]]

def _glyph_windows(crop, max_digits=2, two_start=3, one_start=2, mask=None):
    m = mask if mask is not None else _bin_white(crop)
    if m.sum() < 20:
        return []
    out = []
    runs = _column_runs(m)
    # NSS 完整单位有三列，斜杠最高，m 最宽。排除单位后再尝试切分数字。
    if len(runs) in (4, 5):
        (a, b), (c, d), (e, f) = runs[-3:]
        height = m[:, c:d].any(axis=1).sum()
        if (b-a > max(d-c, f-e) and 1.9*height <= f-a <= 2.7*height
                and max(m[:, a:b].any(axis=1).sum(), m[:, e:f].any(axis=1).sum()) < .9*height):
            runs = runs[:-3]
    for rs in _run_variants(m, runs):
        for n, cap in ((min(max_digits, 2), two_start), (1, one_start)):
            for i in range(min(len(rs), cap)-n+1):
                win = rs[i:i+n]
                if win not in out:
                    out.append(win)
    return out

def _span_tainted(win, tainted, slack=2):
    return any(a-slack <= tb and ta <= b+slack for a, b in win for ta, tb in tainted)

def _rank_glyph(g, bank):
    holes = _hole_count(g > .5)
    scores = {}
    raw_best = (0., "")
    for digit, templates in bank.items():
        for template in templates:
            diff = abs(holes - _template_holes(template))
            raw = _glyph_sim_soft(g, template)
            raw_best = max(raw_best, (raw, digit))
            score = raw - HOLE_PENALTY*min(diff, 2)
            if score >= 0 and score > scores.get(digit, (-1, 0))[0]:
                scores[digit] = score, diff
    ranked = sorted(((s, d, diff) for d, (s, diff) in scores.items()), reverse=True)
    best, digit, diff = ranked[0] if ranked else (0., "", 0)
    margin = best - (ranked[1][0] if len(ranked) > 1 else 0.)
    # 5/6/8 的孔数和形状冲突时，整窗都不能用于保底识别。
    uncertain = digit in {"5", "6", "8"} and (
        (holes and diff and margin < .12) or
        (raw_best[1] in {"5", "6", "8"} and raw_best[1] != digit))
    return {d: s for s, d, _ in ranked}, best, digit, margin, uncertain

def _cached_rank(g, state, *, nssr=False):
    # 只复用相同游戏、相同二值字形的模板排名，颜色和箭头仍逐帧核对。
    key = nssr, g.tobytes()
    ranks = state.glyph_ranks
    if key not in ranks:
        if len(ranks) >= 64:
            ranks.pop(next(iter(ranks)))
        ranks[key] = _rank_glyph(g, state.nssr if nssr else state.bank)
    return ranks[key]

def match_glyphs(crop: Image.Image,
                 state: OcrState | None = None,
                 accept=None,
                 best_effort: bool = False) -> tuple[str, float] | None:
    state = state if state is not None and state.bank else _DEFAULT_OCR
    if not state.bank:
        return None
    m = _clean_white_mask(_bin_white(crop))
    band = _line_band(m)
    fallback, tainted = None, []

    @lru_cache(None)
    def rank(a, b):
        g = _glyph_norm(crop.crop((a, 0, b, crop.height)), band)
        return None if g is None else _cached_rank(g, state)

    for win in _glyph_windows(crop, mask=m):
        out, worst, parts = "", 1.0, []
        ambig = uncertain = False
        for a, b in win:
            result = rank(a, b)
            if result is None:
                break
            scores, best, digit, margin, uncertain = result
            parts.append(scores)
            if uncertain or best < .60 or margin < (.06 if best >= .80 else .10):
                ambig = best >= .60
                break
            out += digit
            worst = min(worst, best)
        else:
            if (accept is None or accept(int(out))) and not _span_tainted(win, tainted):
                return out, worst
        if (ambig and out) or uncertain:
            tainted.extend(win)
        if (best_effort and not uncertain and len(parts) == len(win)
                and (len(win) > 1 or not _span_tainted(win, tainted))):
            values = range(10, MAX_WIND + 1) if len(win) == 2 else range(10)
            for value in values:
                if accept is not None and not accept(value):
                    continue
                digits = str(value)
                scores = [part.get(ch, -1) for ch, part in zip(digits, parts)]
                if len(scores) == 2 and scores[0] < 0.60:
                    continue
                score = min(scores)
                if score >= 0.45 and (fallback is None or score > fallback[0]):
                    fallback = (score, digits)
    return fallback[::-1] if fallback else None

COMPASS16 = ["正前", "右前", "右前", "右前", "正右", "右后", "右后", "右后",
             "正后", "左后", "左后", "左后", "正左", "左前", "左前", "左前"]

def compass_name(theta: float) -> str:
    idx = int(round((theta % 360.0) / 22.5)) % 16
    return COMPASS16[idx]

def signed_angle(theta: float) -> float:
    a = (theta + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a

def apparent_to_true(phi: float, k: float) -> float:
    p = math.radians(phi % 360.0)
    return math.degrees(math.atan2(math.sin(p)*k, math.cos(p))) % 360.

def true_to_apparent(theta: float, k: float) -> float:
    t = math.radians(theta % 360.0)
    return math.degrees(math.atan2(math.sin(t), k * math.cos(t))) % 360.0

def wind_metrics(speed: float | None, theta: float | None) -> dict:
    if theta is None:
        out: dict = dict(theta_deg=None, theta_signed_deg=None, side="—",
                         compass="—", cos=None, sin=None, dir_unknown=True)
        if speed is not None:
            out["speed"] = speed
        return out
    t = math.radians(theta)
    cos_v, sin_v = math.cos(t), math.sin(t)
    # 显示精度下的 359.99° 就是 0°。分量仍用上面未取整的实测角度计算。
    displayed = round(theta, 1) % 360.
    out = dict(theta_deg=displayed, theta_signed_deg=round(signed_angle(displayed), 1),
               side="右" if 0 < theta < 180 else ("左" if theta > 180 else "—"),
               compass=compass_name(theta), cos=round(cos_v, 4), sin=round(sin_v, 4))
    if speed is not None:
        out["speed"] = speed
        for key, scale, zero, pos, neg in (
                ("lateral", sin_v, "无侧风", "向右", "向左"),
                ("longitudinal", cos_v, "无顺逆风", "顺风", "逆风")):
            value = round(speed * scale, 2)
            direction = zero if value == 0 else (pos if value > 0 else neg)
            out[key], out[key + "_abs"] = value, abs(value)
            out[key + "_dir"] = direction
            out[key + "_text"] = f"{abs(value):.2f} m/s {direction}"
    return out

@dataclass
class FrameReading:
    ok: bool = False
    no_wind: bool = False
    speed: float | None = None
    read_mode: str = "none"
    band_source: str = "none"
    speed_note: str = ""
    speed_range: tuple | None = None
    cands: list = field(default_factory=list)
    message: str = ""
    dial: Dial | None = None
    arrow: ArrowReading | None = None
    phi: float | None = None
    k: float | None = None
    theta: float | None = None
    wind: dict = field(default_factory=dict)
    ocr: dict | None = None
    arrow_band: tuple | None = None

def _combine_label(label: L.Match, glyph: dict, strict_band) -> dict:
    value, other = label.value, glyph.get("value")
    reason, confidence = label.reason, label.score
    weak = confidence < .88 or label.unit < .85
    if value is not None and other is not None and value != other:
        value, reason = None, "ocr_conflict"
    elif value is not None and label.synthetic and other != value:
        value, reason = None, "synthetic_unconfirmed"
    elif value is None and (other or 0) >= 10 and reason != "leading_ink":
        value, weak, confidence = other, True, glyph["conf"]
    elif value is not None and label.synthetic:
        confidence = min(confidence, glyph["conf"])
    if value is not None and strict_band is not None and wind_color(value) != strict_band:
        value, reason = None, "band_conflict"
    if value == 0 and weak:
        value, reason = None, "uncertain_zero"
    return dict(value=value, conf=confidence, weak=weak, ok=value is not None,
                raw=f"label:{label.value}", glyph=other, reason=reason,
                box=list(label.box), reject=glyph.get("reject"))

def read_wind(rgb: np.ndarray, dial: Dial, *, speed: float | None = None,
              supersample: int | None = None,
              hsv: np.ndarray | None = None,
              ocr_state: OcrState | None = None,
              do_ocr: bool = True, label: L.Match | None = None,
              angle_mode: str = "legacy") -> FrameReading:
    """读取单帧。弱读数和候选交给调用方做跨帧确认。"""
    fr = FrameReading(dial=dial)
    ss = max(1, int(supersample or SUPERSAMPLE))
    weak = False
    hint = strict = boxes = None

    def try_speed(color, recheck=False):
        lo, hi = wind_range(color) if color else (1, MAX_WIND)
        allow = (lambda v: lo <= v <= hi) if color else None
        attempts = (False, True) if color and not recheck else (recheck,)
        for effort in attempts:
            result = ocr_speed(rgb, dial, state=ocr_state, boxes=boxes,
                               allow=allow, best_effort=effort)
            value = result.get("value")
            if value is not None:
                fr.cands.append([int(value), float(result.get("conf") or 0), not effort,
                                 band_name(color)])
                return result, effort
        return result, False

    if speed is None and do_ocr:
        strict = detect_arrow_band(rgb, dial)
        hint = strict or detect_arrow_band(rgb, dial, min_px=60, relax=.30)
        if label is not None or dial.nssr:
            # NSSR 只切一次完整数字。颜色独立核对，不能用它改写切字结果。
            boxes = [label.box] if label else None
            glyph = ocr_speed(rgb, dial, state=ocr_state, boxes=boxes, normalize_label=True,
                              best_effort=label is None and strict is not None)
            fr.ocr = _combine_label(label, glyph, strict) if label else glyph
            speed = fr.ocr["value"]
            if speed is not None:
                weak = fr.ocr["weak"]
                fr.cands.append([speed, fr.ocr["conf"], not weak, band_name(hint)])
                if strict and wind_color(speed) != strict:
                    fr.ocr.update(value=None, ok=False, reason="band_conflict")
                    speed, weak = None, False
        else:
            # 其他色档只提供诊断候选，不能锁定。
            boxes = _find_text_lines(rgb, dial)
            for color in ([strict, None] if strict else [None]):
                result, weak = try_speed(color)
                speed = result.get("value")
                if fr.ocr is None or speed is not None:
                    fr.ocr = result
                if speed is not None:
                    break
            if speed is None:
                for color in _BANDS:
                    if color != hint:
                        try_speed(color)
    fr.speed = None if speed is None else float(speed)
    fr.speed_note = "?" if weak else ""
    if strict and fr.speed is not None and abs(fr.speed) < 1e-9:
        fr.speed = None
    if fr.speed is not None:
        fr.read_mode = "weak" if weak else ("label" if label is not None else "strict")
        if abs(fr.speed) < 1e-9:
            fr.ok, fr.no_wind, fr.speed = True, True, 0.
            fr.message = "风速 0 m/s —— 无风，按规则跳过计算"
            return fr
    band = wind_color(fr.speed) if fr.speed is not None else hint
    arrow = measure_arrow(rgb, hsv, dial, supersample=ss, band=band, angle_mode=angle_mode,
                          retry_relaxed=True)
    if arrow and not arrow.relaxed and band and band == strict:
        fr.band_source = "strict"
    if arrow is None and band and do_ocr:
        for color in _BANDS:
            if color == band:
                continue
            arrow = measure_arrow(rgb, hsv, dial, supersample=ss, band=color, angle_mode=angle_mode)
            if arrow is None:
                continue
            result = {} if label is not None else try_speed(color, recheck=True)[0]
            fr.band_source = "strict" if color == strict else "relaxed"
            fr.read_mode, band = "recheck", color
            if result.get("value") is not None:
                fr.ocr, fr.speed, fr.speed_note = result, float(result["value"]), "?"
            else:
                fr.speed, fr.speed_note = None, ""
            break
    fr.arrow_band = band if arrow else None
    if arrow is None:
        arrow = measure_arrow_generic(rgb, dial, supersample=ss)
    if arrow is None:
        fr.message = ("风速对应的彩色箭头未找到（可能数字读错或不在瞄准界面）"
                      if band else "风盘内未找到风箭头")
        return fr
    k = dial.k
    theta = apparent_to_true(arrow.phi, k)
    fr.ok, fr.arrow, fr.phi, fr.k, fr.theta = True, arrow, arrow.phi, k, theta
    if fr.band_source == "none":
        fr.band_source = "relaxed" if fr.arrow_band else "generic"
    fr.wind = wind_metrics(fr.speed, theta)
    if fr.speed is None:
        if band is not None:
            fr.read_mode = "range"
            fr.speed_range = wind_range(band)
            fr.message = (f"数字未读出：风速按 {band_name(band)}档 "
                          f"{fr.speed_range[0]}-{fr.speed_range[1]} m/s 显示，方向照给")
        else:
            fr.message = "风速与箭头颜色都没读出：只给方向（风速显示 ? m/s）"
    return fr
