"""合成剪影、彩色箭头及转向序列回归，无需本地素材或 OBS。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import wind_reader as W


def ground_axis(points, k):
    """反投影后取整块的主轴，宽度投票仅决定正反，不使用最远像素。"""
    return W.estimate_ground_axis(points, k)[0]


def synthetic(theta, wall, k):
    # 半像素网格上的理想箭头，杆长 68、宽 18，头长 36、宽 46。
    y, x = np.mgrid[-66:67:0.5, -66:67:0.5]
    a = np.radians(theta)
    front = x*np.sin(a) - y*np.cos(a)/k
    lateral = np.abs(x*np.cos(a) + y*np.sin(a)/k)
    shaft = (front >= -52) & (front <= 16) & (lateral <= 9)
    tip = (front >= 16) & (front <= 52) & (lateral <= (52-front)*23/36)
    top = shaft | tip
    mask = top.copy()
    for j in range(1, 2*wall + 1):
        mask[j:] |= top[:-j]
    return np.column_stack((x[mask], y[mask]))


def raster(theta, wall, k, speed=7, *, textured=False):
    """半像素网格采样后缩到 1080p 等效风盘局部，包含抗锯齿边缘。"""
    pixels = synthetic(theta, wall, k)
    im = np.empty((600, 600, 3), dtype=np.uint8)
    im[:] = (65, 190, 48)
    x, y = (2*pixels + [300, 250]).astype(int).T
    color = np.array((0, 216, 240) if speed < 6 else (240, 235, 0) if speed <= 10 else (240, 76, 170))
    im[y, x] = color
    if textured:
        # 同一几何模型，侧壁亮度为顶面的 72%，顶面沿箭身每 13 px 一条明暗纹。
        im[y, x] = color * .72
        top = synthetic(theta, 0, k)
        x, y = (2*top + [300, 250]).astype(int).T
        a = np.radians(theta)
        t = top[:, 0]*np.sin(a) - top[:, 1]*np.cos(a)/k
        im[y, x] = color * (.94 + .06*np.cos(2*np.pi*t[:, None]/13))
    return np.asarray(Image.fromarray(im).resize((300, 300), Image.Resampling.LANCZOS))


def angle_cases(images=False, k=0.82):
    dial = W.Dial(W.KIND_GAUGE, 150, 150, 115.2, k)
    for theta in range(0, 360, 15):
        for wall in (0, 2, 4, 6, 8):
            if images:
                rgb = raster(theta, wall, k)
                arrow = W.measure_arrow(rgb, None, dial, W.SUPERSAMPLE, W.wind_color(7),
                                        angle_mode="axis")
                if arrow is None:
                    raise ValueError(f"未读出 {theta=} {wall=}")
                pair = arrow.comparison
                selected = W.apparent_to_true(arrow.phi, k)
            else:
                pts = synthetic(theta, wall, k)
                phi, info = W.estimate_direction(pts)
                pair = W.compare_direction(pts, dial, phi, info["conf"], "axis")
                selected = pair.axis if pair.used == "axis" else pair.legacy
            yield theta, wall, pair, selected


def turn_response(mode):
    """从首次收到目标图算起，返回显示进入目标 ±3° 的帧号（从 1 开始）。"""
    import obs_live_wind_reader as O

    rec = object.__new__(O.Recognizer)
    rec._reset_angle_state()
    dial = W.Dial(W.KIND_GAUGE, 150, 150, 115.2, 0.82)
    for target in range(-15, 346, 30):
        rgb = raster(target % 360, 4, dial.k)
        fr = W.read_wind(rgb, dial, speed=7, do_ocr=False, angle_mode=mode)
        if not fr.ok or fr.theta is None:
            raise ValueError(f"{mode} 未读出 {target}°")
        # 同一张静止图的原始读数相同，每拍都通过实际反向保护和平滑逻辑。
        first = None
        for i in range(1, O.TURN_RUN + 3):
            shown = rec._steady_theta(rec._flip_guard(fr.theta, fr.arrow.conf))
            if first is None and W._ang_gap(shown, target) <= 3:
                first = i
        if target >= 0:
            yield first


def run():
    import obs_live_wind_reader as O

    for images in (False, True):
        print("含分割的合成图" if images else "理想点集")
        cases = list(angle_cases(images))
        for name, results in (
            ("原法", [pair.legacy for _, _, pair, _ in cases]),
            ("主轴候选", [pair.axis for _, _, pair, _ in cases]),
            ("axis 输出", [output for _, _, _, output in cases]),
        ):
            errors = [W._ang_gap(value, case[0]) for value, case in zip(results, cases)
                      if value is not None]
            print(name, "有效", len(errors), "偏差>90°", sum(e > 90 for e in errors),
                  "平均绝对误差", round(float(np.mean(errors)), 3),
                  "P50/P95/max", np.round(np.percentile(errors, [50, 95, 100]), 3))
        print("回退", sum(pair.used == "legacy" for _, _, pair, _ in cases))
    for mode in ("legacy", "shadow", "axis"):
        frames = list(turn_response(mode))
        print(mode, "12 次 30° 转向到达帧", frames, "采样频率", O.FPS, "Hz")


if __name__ == "__main__":
    run()
