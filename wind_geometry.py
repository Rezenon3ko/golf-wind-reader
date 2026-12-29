"""风盘白环定位和箭头七边拟合。坐标原点在左上，角度从正前方顺时针计算。"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np

def sample(a, x, y):
    """对灰度或颜色置信度图做双线性采样。"""
    x, y = x.clip(0, a.shape[1] - 1.001), y.clip(0, a.shape[0] - 1.001)
    i, j = x.astype(np.int32), y.astype(np.int32)
    p, q = x - i, y - j
    return (1 - q) * ((1 - p) * a[j, i] + p * a[j, i + 1]) + q * ((1 - p) * a[j + 1, i] + p * a[j + 1, i + 1])

# 顶点按箭尖、肩部和箭尾依次排列，局部坐标为前向与右向。
def geometry(d):
    tip, neck, shaft, head, back = d
    return np.array([(tip, 0), (neck, head), (neck, shaft), (-back, shaft), (-back, -shaft), (neck, -shaft), (neck, -head)], float)

def edges(poly):
    a = poly[SIDES]
    v = poly[(SIDES+1)%7] - a
    return a + v*FRACTIONS, v[:, ::-1]*[1, -1] / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)

N = (23, 7, 23, 11, 23, 7, 23)
SIDES, FRACTIONS = np.repeat(np.arange(7), N), np.concatenate([np.linspace(0.10, 0.90, n) for n in N])[:, None]
_BASE = np.array([50, 9, 11, 26, 50])
_ORIGIN = edges(geometry(_BASE))[0]
BASIS = np.stack([edges(geometry(_BASE+row))[0] - _ORIGIN for row in np.eye(5)], -1)
PRIORS = (np.array([50., 9., 11.5, 26., 50.]), np.array([46.5, 0., 10., 30., 46.5]))
_rim_points, _rim_normals = edges(geometry(PRIORS[1]))
_WHITE = (_rim_points + 3.5*_rim_normals).T

@lru_cache(maxsize=2)
def probes(nssr):
    pts, norm = edges(geometry(PRIORS[nssr]))
    a = np.deg2rad(np.arange(0, 360, 4))[:, None]
    c, s = np.cos(a), np.sin(a)

    def project(sign):
        t, u = (pts + sign * 5 * norm)[::2].T
        return t * s + u * c, -t * c + u * s
    return (*project(-1), *project(1))

def opponent(rgb, group, nssr):
    r, g, b = rgb.astype(np.float32).transpose(2, 0, 1)
    low, high, other = ((r, g, b), (b, g, r), (g, r, b))[group]
    # 用连续色差给边缘加权。NSS 的暗色侧壁不属于箭头顶面。
    chrom = np.minimum(high, other) - low
    if nssr: return np.clip((chrom - 22) / (64 if group == 2 else 110), 0, 1)
    return np.clip((chrom - 33) / (50 if group == 2 else 104), 0, 1) * np.clip((high - 147) / 62, 0, 1)

@dataclass(frozen=True)
class Pose:
    theta: float
    guide: float | None
    guide_name: str
    confidence: float
    support: float
    margin: float
    pixels: int
    @property
    def gap(self): return None if self.guide is None else abs((self.theta - self.guide + 180) % 360 - 180)

_SECTIONS, _OFFSETS = np.r_[-42:3, 16:37].astype(float), np.arange(-34, 35, dtype=float)

# 只拟合穿过箭杆中心的连续截面，剔除与同色背景相连的部分。
def _centerline(a, x, y, scale, k, start):
    """从粗方向出发找每排穿过中心的连续色块，不把同色背景计入整块主轴。"""
    s, c, t, u = np.sin(start), np.cos(start), _SECTIONS[:, None], _OFFSETS[None, :]
    rows, half = sample(a, x + scale*(s*t+c*u), y + scale*k*(s*u-c*t)), len(_OFFSETS)//2
    # 从中心往两侧找首个颜色断点，整排都满的截面不参与拟合。
    mask = rows < .56
    left, right = half - mask[:, half::-1].argmax(1), half + mask[:, half:].argmax(1)
    valid = (left < half) & (right > half) & (right-left >= 9)
    idx = np.flatnonzero(valid)
    if len(idx) < 26: return None

    def boundary(edge, direction):
        i = edge[idx]
        low, high = rows[idx, i], rows[idx, i+direction]
        return i + direction * (.56-low) / np.maximum(high-low, 1.e-6)
    mid, pos = (boundary(left, 1)+boundary(right, -1))*.5 - half, _SECTIONS[idx]
    weight = np.ones_like(pos)
    for _ in range(3):
        weight /= weight.sum()
        dx, dy = pos - weight @ pos, mid - weight @ mid
        var = weight @ (dx * dx)
        if var < 90.: return None
        slope = (weight @ (dx * dy)) / var
        residual = np.abs(dy - slope*dx)
        weight = 1/(1+(residual/.85)**2)
    if np.count_nonzero(residual < 1.25) < 24 or abs(slope) > .3: return None
    return float(np.degrees(start + np.arctan(slope)) % 360)

def fit(rgb, dial, group):
    """先用七边内外色差判正反，再沿各边法线迭代求连续角度。"""
    cx, cy, r, k, nssr = dial.cx, dial.cy, dial.r, dial.k, dial.nssr
    if r < 32 or not .4 <= k <= 1: return None
    scale = r / (116.7 if nssr else 115.2)
    cy -= scale * (46.0 if nssr else 49.0)
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = round(cx - 79 * scale), round(cy - 69 * scale), round(cx + 79 * scale), round(cy + 69 * scale)
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h: return None
    x, y = cx - x0, cy - y0
    crop = rgb[y0:y1, x0:x1]
    a = opponent(crop, group, nssr)
    result = _fit_edges(crop, a, x, y, scale, k, nssr)
    if result is not None or nssr: return result
    # 部分 NSS 布局的箭头靠近盘面中心。只对成片、整体上下偏移的颜色重估高度。
    v, u = np.nonzero(a > .5)
    near = v[(u-x)**2 + ((v-y)/k)**2 < (63*scale)**2]
    if 700*scale**2 <= len(near) <= 3000*scale**2:
        center = float(near.mean())
        if 9*scale < abs(center-y) < 25*scale: return _fit_edges(crop, a, x, center, scale, k, nssr)
    return None

def _fit_edges(crop, a, x, y, scale, k, nssr):
    ix, iy, ox, oy = probes(nssr)
    inside, outside = sample(a, x + scale * ix, y + scale * k * iy), sample(a, x + scale * ox, y + scale * k * oy)
    if not nssr:
        reliable = ox * ox + (oy - 26 / k) ** 2 < 59**2
        outside = outside * np.where(reliable, 1.0, 0.42)
    response = (inside - outside).mean(1)
    j = int(response.argmax())
    peak, far = response[j], abs((np.arange(len(response)) - j + 45) % 90 - 45) > 8
    margin = float(peak - np.max(response[far]))
    if peak < .31 or (nssr and margin < .085): return None
    start = np.deg2rad(j * 4.)
    if margin < .085:
        # 两端难分时分别拟合最强、次强和反向，仍有竞争方向则放弃本帧。
        runner = int(np.argmax(np.where(far, response, -np.inf)))
        seeds = (i*4 + d for i in {j, runner, (j+45)%90} for d in (-8, 0, 8))
        trials = [refine(a, x, y, scale, k, np.deg2rad(s), PRIORS[0], peak) for s in seeds]
        support, theta = max(((q, t) for t, q in trials if t is not None), default=(0., None))
        if support <= .49: return None
        margin = support - max((q for t, q in trials if t is not None and abs((t-theta+180)%360-180) > 35), default=0.)
        if margin <= .10: return None
    else:
        theta, support = refine(a, x, y, scale, k, start, PRIORS[nssr], peak)
        if theta is None: return None
    guide = _white_edge(crop, a, x, y, scale, k, start, peak) if nssr else None
    guide_name = "白边" if guide is not None else "截面中心线"
    if guide is None: guide = _centerline(a, x, y, scale, k, start)
    else:
        delta = (theta-guide+180)%360-180
        if abs(delta) > 4: return None
        theta = float((guide + np.clip(.65*scale**2, .15, .65)*delta)%360)
    confidence = float(min(1., peak/.53, support/.50, margin/.15))
    return Pose(theta, guide, guide_name, confidence, support, margin, int((a > .5).sum()))

def _white_edge(crop, a, x, y, scale, k, start, peak):
    crop = crop.astype(np.float32)
    luminance = crop[:, :, 0] * 0.299 + crop[:, :, 1] * 0.587 + crop[:, :, 2] * 0.114
    # 只认沿箭杆和箭头分布的白边，排除风盘圆环、天空和残留的白色像素。
    white = (luminance > 212) & (crop.min(2) > 140)
    t, u = _WHITE
    s, c = np.sin(start), np.cos(start)
    hits = sample(white, x + scale*(t*s+u*c), y + scale*k*(u*s-t*c))
    if np.count_nonzero(hits > .35) < len(hits) * .25: return None
    rim, wall = np.maximum(a, np.clip((luminance - 174) / 52, 0, 1)), 1.65 * scale
    outer, _ = refine(rim, x, y + wall, scale, k, start, np.array([55.0, -3.0, 15.0, 40.0, 51.0]), peak, wall)
    return outer
# 固定的法线搜索位置、权重与正则项只建一次，迭代只更新位置和角度。

_REG = np.array([0., .3, .4, .35, .32, .35, .4])
_RIDGE, _EYE3 = np.diag(_REG+1.e-6), np.eye(3)*1.e-6

def _kernel(span):
    steps = np.arange(-span, span+1, dtype=float)
    mids = steps[:-1] + .5
    return steps, mids, np.exp(-1.5*(mids/span)**2)

_KERNELS = {n:_kernel(n) for n in (3, 4, 5, 6, 8, 9, 10)}

def refine(a, x, y, scale, k, start, prior, peak, wall=0.):
    origin = np.array([start, 0., *prior])
    state = origin.copy()
    for span in (10, 8, 6, 5, 4, 3) if peak < 0.66 else (9, 6, 4, 3):
        pos, normal = edges(geometry(state[2:]))
        t, u = pos.T
        nt, nu = normal.T
        c, s = np.cos(state[0]), np.sin(state[0])
        offsets, d, kernel = _KERNELS[span]
        f, b = t[:, None] + nt[:, None] * offsets, u[:, None] + nu[:, None] * offsets + state[1]
        ys = y + scale * k * (s * b - c * f)
        if wall: ys += wall * np.sign(s * nu - c * nt)[:, None]
        scan = sample(a, x + scale * (s * f + c * b), ys)
        weights = np.maximum(scan[:, :-1] - scan[:, 1:], 0.) * kernel
        mass = weights.sum(1)
        diff, support = (weights @ d) / (mass + 1e-7), np.maximum(0, scan[:, :2].mean(1) - scan[:, -2:].mean(1))
        weight = mass * support / (1 + (2 * diff / span) ** 2)
        jac = np.column_stack((nu * t - nt * (u + state[1]), nu, np.einsum("ij,ijk->ik", normal, BASIS)))
        trans = jac.T * weight
        state += np.linalg.solve(trans @ jac + _RIDGE, trans @ diff - _REG * (state - origin))
    value = float(np.rad2deg(state[0]) % 360)
    if support.mean() < 0.32 or abs(state[0] - origin[0]) > 0.25: value = None
    return value, float(np.mean(support / (1 + (diff / 1.8) ** 2)))

A = np.arange(80) * np.pi / 40
C, S = np.cos(A), np.sin(A)
B = np.column_stack((C, S, np.ones(len(A))))

# 沿 80 条射线先粗后细，联合估计白环中心与半径。
def register(rgb, x, y, r, nssr):
    """沿 80 条射线找白环内沿。两轮加权拟合同时求盘心和半径。"""
    h, w = rgb.shape[:2]
    if r < 40 or x < 1.15 * r or x > w - 1.15 * r or y < r * 0.95 or y > h - r: return
    size = r / (116.7 if nssr else 115.2)
    rim = (1.9 if nssr else 1.5) * size
    inner = r - rim
    for reach, n in ((0.24, 59), (0.052, 15)):
        d = np.linspace(-reach, reach, n) * r
        rad = inner + d[None, :]
        u = np.rint(x + C[:, None] * rad).astype(int).clip(0, w - 1)
        v = np.rint(y + S[:, None] * rad).astype(int).clip(0, h - 1)
        profile = rgb[v, u].min(2).astype(np.float32)
        rise = profile[:, 2:] - profile[:, :-2]
        sig = np.maximum(0, rise - 25) * np.clip((profile[:, 2:] - 146) / 68, 0, 1)
        peak = sig.argmax(1)
        mask = abs(np.arange(n - 2)[None, :] - peak[:, None]) <= 2
        weights = sig * mask
        offset, conf = (weights @ d[1:-1]) / (weights.sum(1) + 1e-7), np.clip(sig.max(1) / 95, 0.0, 1.0)
        if conf.sum() < 34: return
        residual = np.zeros_like(conf)
        for tol in (22, 6, 2) if n == 59 else (2, 1):
            trust = conf / (1 + (residual / (tol * size)) ** 2)
            mat = B.T * trust
            step = np.linalg.solve(mat @ B + _EYE3, mat @ offset)
            residual = offset - B @ step
        x, y, inner = x+step[0], y+step[1], inner+step[2]
    hits = np.count_nonzero((abs(residual) < 1.5*size) & (conf > .32))
    if hits >= 52 and .88 < inner/r < 1.10:
        return float(x), float(y), float(inner+rim), hits/len(A)
