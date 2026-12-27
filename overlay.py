#!/usr/bin/env python3
"""NSS 高尔夫悬浮窗。识别线程通过队列向 Tk 主线程发送状态、读数和风速候选。"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
from collections import deque
from contextlib import suppress
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryFile
from types import SimpleNamespace

from PIL import Image

import obs_live_wind_reader as O
from obs_live_wind_reader import _num
from version import __version__ as APP_VERSION

LOG_DIR_NAME = "NSS日志"

def _program_dir() -> str:
    if not getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(__file__))
    exe = Path(sys.executable).absolute()
    return str(next((p.parent for p in exe.parents if p.suffix == ".app"), exe.parent))

@lru_cache(maxsize=1)
def _artifact_dir() -> str:
    base = Path(_program_dir())
    for folder in (base / LOG_DIR_NAME, base, Path.home()):
        with suppress(OSError):
            folder.mkdir(parents=True, exist_ok=True)
            with TemporaryFile(dir=folder):
                return str(folder)
    return str(Path.home())

def _migrate_old_artifacts():
    dest, base = Path(_artifact_dir()), Path(_program_dir())
    if dest == base:
        return
    with suppress(OSError):
        for p in base.iterdir():
            if p.name.startswith(("nss-overlay.log", "nss-fail-")):
                with suppress(OSError):
                    if not (dest / p.name).exists():
                        p.replace(dest / p.name)

BG, FG, DIM, ERR = "#15171c", "#f2f4f7", "#8b93a1", "#ff6b6b"
ENT_BG, BTN_BG = "#0e1014", "#232833"
WARN, ACCENT = "#ffd166", "#7fd1ff"
PICK_SIZE, PICK_PAD, PICK_PER_ROW = 16, 8, 5
PICK_BTN_PADX, PICK_BTN_PADY = 7, 2
PAD, GAP = 0, 10
ARROWS8 = "↑↗→↘↓↙←↖"
LAT_ARROW = {"向右": "→", "向左": "←"}
LON_ARROW = {"顺风": "↑", "逆风": "↓"}
SPEED_COLORS = ((5, "#2fd6e8"), (10, "#ffd23f"), (15, "#ff6ec7"))

def speed_color(speed: float) -> str:
    for top, col in SPEED_COLORS:
        if speed <= top:
            return col if speed > 0 else DIM
    return FG

def wind_arrow(theta: float) -> str:
    if theta is None:
        return "·"
    return ARROWS8[int((theta % 360.0) / 45.0 + 0.5) % 8]

HOLD_BAD = O._frames(1.5)
HOLD_SEC = 2.5
POLL_MS = 16
LOG_ROLL = 512 * 1024
LOG_LINE_MAX = 320
DUMP_BUDGET = 2 * 1024 * 1024
DUMP_MAX_W = 1280
DUMP_Q = 80

def ui_font(size: int, bold: bool = True):
    family = "PingFang SC" if sys.platform == "darwin" else "Microsoft YaHei"
    return (family, size, "bold" if bold else "normal")

HEAD_SIZE = 24
ERROR_SIZE = HEAD_SIZE - 6
ERR_MIN_SIZE = 12
MIN_SCALE, MAX_SCALE = .5, 4.
ALPHA_MIN = 0.05
SCALE_STEP = 1.1
LOCK_MARK = "※"
SAMPLES = (("→  15 m/s", "+179.9°", "→ 13.55", "↑ 13.55"),
           ("→  11-15 m/s", "+179.9°", "", ""),
           ("→  15 m/s " + LOCK_MARK, "+179.9°", "→ 13.55", "↑ 13.55"),
           ("·  0 m/s（无风）", "", "", ""))

class Reader(threading.Thread):
    _DUMPS = 0

    def __init__(self, out: deque, stop: threading.Event):
        super().__init__(daemon=True)
        self.out, self.stop = out, stop
        self.rec = None
        self._last_msg, self._last_msg_t = "", 0.0
        self.last_ok = None
        self.bad = 0
        self.next_difference = self.next_angle_log = self.next_beat = 0.
        self.beat_start = None
        self.beat_count = 0

    def run(self) -> None:
        src, backoff = None, 3.
        clock = O.FrameClock()
        _migrate_old_artifacts()
        self._log(f"启动：v{APP_VERSION} / {sys.platform} / Python {sys.version.split()[0]} / "
                  f"{O.FPS:g} 次每秒 / 日志 {os.path.join(_artifact_dir(), 'nss-overlay.log')}")
        self._prune_dumps()
        while not self.stop.is_set():
            if src is None:
                try:
                    if self.rec is None:
                        self.rec = O.Recognizer(SimpleNamespace(verbose=False))
                        self._log(f"识别模式 {self.rec.mode} 测角模式 {self.rec.angle_mode}")
                    src = O.make_source()
                    self.beat_start, self.beat_count, self.next_beat = None, 0, 0.
                    backoff = 3.
                    self._log(f"已连接：{src.note}")
                    self.out.append(dict(kind="status", text=f"已连接：{src.source}，等待画面…"))
                except Exception as exc:
                    if self.rec is None:
                        self._report(f"初始化失败：{exc}")
                    else:
                        self._report(f"连接 OBS 失败：{exc}", connection=True)
                    src = None
            if src is not None:
                delay = clock.delay(time.monotonic())
                if delay > 0 and self.stop.wait(delay):
                    break
                try:
                    if self._one_frame(src, self.rec, time.monotonic()):
                        continue
                except Exception as exc:
                    self._report(f"识别线程异常：{exc}")
                    self.stop.wait(1.)
                    continue
                with suppress(Exception):
                    src.close()
                src = None
            self.stop.wait(backoff)
            backoff = min(2*backoff, 30.)
        if src is not None:
            with suppress(Exception):
                src.close()

    @staticmethod
    def _conn_hint(full: str) -> str:
        low = full.lower()
        if "password" in low or "auth" in low:
            return "连不上 OBS：请核对 WebSocket 密码"
        if "10061" in low or "refused" in low or "完全连不上" in full:
            return "连不上 OBS：确认 OBS 已开、并启用了 WebSocket 服务器"
        first = full.splitlines()[0].replace("连接 OBS 失败：", "").strip()
        return Reader._brief(first, 46)

    def _report(self, msg, connection=False):
        now = time.time()
        if not connection:
            if msg == self._last_msg and now - self._last_msg_t < 10:
                return
            self._last_msg, self._last_msg_t = msg, now
        print("\n" + msg)
        self._log(msg)
        self.out.append(dict(kind="error", text=self._conn_hint(msg) if connection else self._brief(msg)))

    @staticmethod
    def _brief(text: str, limit: int = 60) -> str:
        one = " ".join(str(text).split())
        return one if len(one) <= limit else one[:limit] + "…"

    def _one_frame(self, src, rec, t0: float) -> bool:
        rgb = src.read(reuse=True)
        t_read = time.monotonic() - t0
        if rgb is None:
            rec._wind_gone()
            msg = src.status_message()
            self._log(msg)
            self.out.append({"kind": "status", "text": self._brief(msg)})
            return not src.dead
        try:
            t1 = time.monotonic()
            st = rec.recognize(rgb)
            t_rec = time.monotonic() - t1
        except Exception as exc:
            self._report(f"识别出错：{exc}")
            with suppress(Exception):
                rec.reset()
            return True
        now = time.monotonic()
        self.beat_count += 1
        if st.get("label_diff") and now >= self.next_difference:
            self.next_difference = now + 2.0
            self._log("旁路结果不同 " + self._evidence(st))
        arrow = st.get("arrow")
        comparison = getattr(arrow, "comparison", None)
        if comparison and comparison.reason and now >= self.next_angle_log:
            self.next_angle_log = now + 2.0
            self._log(f"测角保留原值 {comparison.reason} {arrow.n_pixels}px "
                      f"长宽比={comparison.aspect:.2f} 长度/r={comparison.length_r:.2f} "
                      f"端宽票={comparison.end_vote:.2f} 峰值票={comparison.peak_vote:.2f} "
                      + self._angle_evidence(comparison))
        if now >= self.next_beat:
            self.next_beat = now + 10.0
            try:
                rate = self.beat_count / (now - self.beat_start) if self.beat_start is not None else None
                self.beat_start, self.beat_count = now, 0
                self._heartbeat(src, st, t_read, t_rec, rate)
            except Exception as exc:
                self._log(f"体检行拼装失败：{exc!r}")
        if st.get("lock_event"):
            self._log(f"风速锁定：{st['lock_event']}")
        ocr = st.get("ocr") or {}
        rej = ocr.get("reject")
        failure = st.get("dial") is not None and (not st.get("ok") or ocr.get("reason"))
        if rej:
            self._log(f"读数越界已丢弃：读成 {rej['value']} m/s（置信 {rej['conf']:.2f}，框 {rej['box']}）")
        elif not failure and st.get("lock_mismatch"):
            self._log(f"锁定与独立读数不一致：{st['lock_mismatch']}")
        if rej or failure or st.get("lock_mismatch"):
            self._dump(rgb, st)
        if st.get("ok"):
            self.last_ok, self.bad = now, 0
        else:
            self.bad += 1
            if self.last_ok is not None and (self.bad < HOLD_BAD or now-self.last_ok < HOLD_SEC):
                return True
        st["kind"] = "result"
        self.out.append(st)
        return True

    def _heartbeat(self, src, st, t_read, t_rec, rate):
        tq, td = getattr(src, "last_timing", (0., 0.))
        d, arrow, speed = st.get("dial"), st.get("arrow"), st.get("speed")
        where = "没定位到风盘"
        if d is not None:
            where = f"风盘({d.cx:.0f},{d.cy:.0f}) r={d.r:.0f} k={_num(d.k, '.3f')}"
            if getattr(arrow, "source", ""):
                where += f" 掩膜={arrow.source}({arrow.n_pixels}px)"
            rng, cands = st.get("speed_range"), st.get("cands") or []
            value = O.speed_text(st, "未读出")
            where += " 判定=" + (f"{rng[0]}-{rng[1]}(区间)" if rng else value)
            if len(cands) > 1 or any(not c[2] for c in cands):
                where += " 候选=" + O.candidates_text(cands, 4, "/")
            where += " 锁定=" + (_num(speed) if st.get("speed_locked") else "未")
            if st.get("lock_mismatch"):
                where += f" 独立={st['lock_mismatch']}"
        where += " " + self._evidence(st)
        box = (st.get("ocr") or {}).get("box")
        if box:
            where += f" 数字框{box}"
        self._log(f"取帧 {t_read*1000:.0f}ms（请求 {tq*1000:.0f} / 解码 {td*1000:.0f}）"
                  f" | 识别 {t_rec*1000:.0f}ms | 实际 {_num(rate, '.2f')} 次/秒 | 风速 {_num(speed)} "
                  f"θ={_num(st.get('theta'), '.1f')} | {where}")

    @staticmethod
    def _angle_evidence(comparison) -> str:
        method = "加权主轴" if comparison.weighted else "主轴"
        return (f"原法={comparison.legacy:.2f} {method}={_num(comparison.axis, '.2f')} "
                f"差={_num(comparison.gap, '.2f')} 采用={comparison.used}")

    @staticmethod
    def _evidence(st: dict) -> str:
        text = (f"原始={_num(st.get('raw_speed'))} θ={_num(st.get('raw_theta'), '.1f')} "
                f"{st.get('read_mode', 'none')}/{st.get('band_source', 'none')}")
        arrow = st.get("arrow")
        comparison = getattr(arrow, "comparison", None)
        if comparison:
            text += " " + Reader._angle_evidence(comparison)
        elif getattr(arrow, "source", "") == "轮廓匹配":
            text += (f" 轮廓={arrow.phi_samples['outline']:.3f}"
                     f" 方向分差={arrow.phi_samples['margin']:.3f}")
        match = st.get("label")
        if match is not None:
            text += (f" 整值={_num(match.value)} 环={match.ring:.2f} 单位={match.unit:.2f}"
                     f" 数字={match.score:.2f} 差={match.gap:.2f}")
        reason = (st.get("ocr") or {}).get("reason") or getattr(match, "reason", "")
        return text + (f" 原因={reason}" if reason else "")

    @staticmethod
    def _dump(rgb, st: dict):
        if Reader._DUMPS >= 6:
            return
        Reader._DUMPS += 1
        with suppress(Exception):
            base = os.path.join(_artifact_dir(), f"nss-fail-{Reader._DUMPS}")
            p = base + ".jpg"
            im = Image.fromarray(rgb)
            dial = st.get("dial")
            if dial is not None:
                bounds = O.W._dial_box(dial, rgb.shape)
                im.crop(bounds).save(base + "-dial.png")
                meta = {key: st.get(key) for key in ("reader_mode", "speed", "raw_speed",
                        "raw_theta", "read_mode", "band_source", "speed_locked", "ocr")}
                arrow = st.get("arrow")
                if arrow is not None:
                    meta["angle_mode"] = st.get("angle_mode")
                    for key in ("n_pixels", "relaxed", "source", "phi_samples"):
                        meta[key] = getattr(arrow, key)
                    if arrow.comparison:
                        meta["comparison"] = asdict(arrow.comparison)
                meta.update(box=bounds, cx=dial.cx, cy=dial.cy, r=dial.r, k=dial.k,
                            label=asdict(st["label"]) if st.get("label") is not None else None)
                with open(base + ".json", "w", encoding="utf-8") as f:
                    json.dump(meta, f, ensure_ascii=False, default=float)
            preview = im
            if im.width > DUMP_MAX_W:
                h = max(1, int(im.height * DUMP_MAX_W / im.width))
                preview = im.resize((DUMP_MAX_W, h), Image.BILINEAR)
            preview.save(p, quality=DUMP_Q)
            box = (st.get("ocr") or {}).get("box")
            if box:
                crop = im.crop(box)
                crop.resize((crop.width*4, crop.height*4), Image.NEAREST).save(base + "-box.png")
            Reader._prune_dumps()
            Reader._log(f"已存诊断图 {p}（数字框 {box}）")

    @staticmethod
    def _log(line: str):
        with suppress(Exception):
            path = Path(_artifact_dir()) / "nss-overlay.log"
            if len(line) > LOG_LINE_MAX:
                line = line[:LOG_LINE_MAX] + f"…（原 {len(line)} 字符）"
            if path.exists() and path.stat().st_size > LOG_ROLL:
                try:
                    path.replace(path.with_suffix(".log.1"))
                except OSError:
                    path.write_bytes(b"")
            with path.open("a", encoding="utf-8") as fh:
                fh.write(f"{time.strftime('%H:%M:%S')}  {line}\n")

    @staticmethod
    def _prune_dumps():
        items = []
        with suppress(OSError):
            for path in Path(_artifact_dir()).glob("nss-fail-*"):
                with suppress(OSError):
                    stat = path.stat()
                    items.append((stat.st_mtime, stat.st_size, path))
        total = sum(size for _, size, _ in items)
        for _, size, path in sorted(items):
            if total <= DUMP_BUDGET:
                break
            with suppress(OSError):
                path.unlink()
                total -= size

class Overlay:
    COEF_DIGITS = 4

    def __init__(self, args):
        # 界面只显示最新状态，拖动窗口或打开菜单时也不积压旧读数。
        self.q = deque(maxlen=1)
        self.stop = threading.Event()
        self.ok = False
        self._render_err, self._render_err_t = "", 0.0
        self.root = tk.Tk()
        self.root.title("风向")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        with suppress(Exception):
            self.root.attributes("-alpha", max(ALPHA_MIN, min(1.0, float(args.alpha))))
        self.root.configure(bg=BG)
        self.font = self._font_at(HEAD_SIZE)

        def row(pady):
            frame = tk.Frame(self.root, bg=BG)
            frame.pack(padx=PAD, pady=pady)
            return frame

        def label(frame, text="", color=DIM, gap=GAP):
            widget = tk.Label(frame, text=text, font=self.font, bg=BG, fg=color)
            widget.pack(side="left", padx=(gap, 0))
            return widget

        self.head, self.row, self.calc = row((6, 0)), row((0, 8)), row((0, 8))
        self.l_wind, self.l_ang = label(self.head, "·  --", FG, 0), label(self.head, color=FG)
        self.l_lat, self.l_lon = label(self.row, gap=0), label(self.row)
        self.l_mul = label(self.calc, "*", gap=0)
        self.coef = tk.StringVar(value="1")
        self.ent = tk.Entry(self.calc, textvariable=self.coef, width=4, justify="center",
                            font=self.font, bg=ENT_BG, fg=FG, insertbackground=FG,
                            relief="flat", bd=0, highlightthickness=0,
                            validate="key",
                            validatecommand=(self.root.register(self._coef_ok), "%P"))
        self.ent.pack(side="left", padx=(GAP, 0))
        self.l_eq, self.l_prod = label(self.calc, "="), label(self.calc, "—")
        self.lat_now: float | None = None
        self.coef.trace_add("write", lambda *_: self._calc())
        self.ent.bind("<Button-1>", self._focus_ent)
        self.ent.bind("<FocusIn>", lambda e: self.ent.selection_range(0, "end"))
        self.ent.bind("<Return>", lambda e: self.root.focus_set())
        # 用最宽的样例定初始尺寸，锁定标记和区间切换不会让窗口跳动。
        self.win_w, self.win_h = 200, 60
        self.lines = self.head, self.row, self.calc
        labs = self.l_wind, self.l_ang, self.l_lat, self.l_lon
        self.labels = (*labs, self.l_mul, self.l_eq, self.l_prod)
        for sample in SAMPLES:
            for lab, txt in zip(labs, sample):
                lab.config(text=txt)
            self.root.update_idletasks()
            width = max(row.winfo_reqwidth() for row in self.lines) + 2*PAD
            self.win_w = max(self.win_w, width)
            self.win_h = max(self.win_h, self.root.winfo_reqheight())
        self.cur_w, self.cur_h = self.base_w, self.base_h = self.win_w, self.win_h
        self.scale, self.pad, self.gap = 1., PAD, GAP
        for lab in labs:
            lab.config(text="·  --" if lab is self.l_wind else "")
        self._dx = self._dy = self._grip_from = None
        widgets = (self.root, *self.lines, *self.labels)
        for w in widgets:
            w.bind("<Button-1>", self._press)
            w.bind("<B1-Motion>", self._drag)
            for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                w.bind(seq, self._wheel)
        for w in (*widgets, self.ent):
            for seq in ("<Button-3>", "<Button-2>"):
                w.bind(seq, self._popup)
        self.menu = tk.Menu(self.root, tearoff=0)
        self.menu.add_command(label=f"NSS风向识别 v{APP_VERSION}", state="disabled")
        self.menu.add_separator()
        self.menu.add_command(label="放大", command=lambda: self._zoom(SCALE_STEP))
        self.menu.add_command(label="缩小", command=lambda: self._zoom(1.0 / SCALE_STEP))
        self.menu.add_command(label="恢复默认大小", command=lambda: self._set_scale(1.0))
        self.menu.add_separator()
        self.menu.add_command(label="退出", command=self.quit)
        self._menu_at = None
        self._quitting = False
        self.grip = tk.Label(self.root, text="◣", font=self._font_at(10), bg=BG, fg=DIM)
        for cur in ("size_ne_sw", "bottom_left_corner", "sizing"):
            try:
                self.grip.config(cursor=cur)
                break
            except Exception:
                continue
        self.grip.place(x=0, rely=1.0, anchor="sw")
        for w in (self.root, self.grip):
            w.bind("<ButtonRelease-1>", self._release)
        sw, sh = self._screen()
        self._position(self.win_w, sw-self.win_w-40, min(120, sh-self.win_h))
        self.pick = self._pick_key = None
        self._alpha = args.alpha
        self.reader = Reader(self.q, self.stop)
        self.reader.start()
        self.root.after(POLL_MS, self._poll)

    def _screen(self):
        return self.root.winfo_screenwidth(), self.root.winfo_screenheight()

    def _position(self, width, x, y):
        self.cur_w, self.cur_h = width, self.win_h
        self.root.geometry(f"{width}x{self.cur_h}+{max(0, x)}+{max(0, y)}")

    def _press(self, e):
        x, y = self.root.winfo_x(), self.root.winfo_y()
        self._dx = self._dy = None
        if e.widget is self.grip:
            self._grip_from = x+self.cur_w, y
            with suppress(Exception):
                self.grip.grab_set()
        elif e.widget is not self.ent:
            self._dx, self._dy = e.x_root-x, e.y_root-y

    def _drag(self, e):
        if self._grip_from is not None:
            right, top = self._grip_from
            w, h = max(40, right-e.x_root), max(24, e.y_root-top)
            self._set_scale(max(w/self.base_w, h/self.base_h))
        elif self._dx is not None:
            self.root.geometry(f"+{e.x_root-self._dx}+{e.y_root-self._dy}")

    def _release(self, e):
        if self._grip_from is not None:
            self._grip_from = None
            with suppress(Exception):
                self.grip.grab_release()

    def _focus_ent(self, e=None):
        with suppress(Exception):
            self.root.after(1, self.ent.focus_force)

    def _zoom(self, factor: float):
        self._set_scale(self.scale * float(factor))

    def _wheel(self, e):
        delta = getattr(e, "delta", 0) or (120 if getattr(e, "num", 0) == 4 else -120)
        self._zoom(SCALE_STEP if delta > 0 else 1.0 / SCALE_STEP)

    def _set_scale(self, s: float, anchor: str = "right"):
        s = max(MIN_SCALE, min(MAX_SCALE, float(s)))
        if abs(s - self.scale) < 1e-3:
            return
        self.scale = s
        self.font = self._font_at(max(8, round(HEAD_SIZE*s)))
        self.pad, self.gap = max(0, round(PAD*s)), max(2, round(GAP*s))
        self.head.pack_configure(padx=self.pad, pady=(max(1, round(6*s)), 0))
        for row in (self.row, self.calc):
            row.pack_configure(padx=self.pad, pady=(0, max(1, round(8*s))))
        for w in (*self.labels, self.ent):
            w.config(font=self.font)
            if w not in (self.l_wind, self.l_lat):
                w.pack_configure(padx=(self.gap, 0))
        with suppress(Exception):
            self.grip.config(font=self._font_at(min(16, max(8, round(10*s)))))
        self.win_w, self.win_h = max(120, round(self.base_w*s)), max(40, round(self.base_h*s))
        sw, sh = self._screen()
        x = self.root.winfo_x() + (self.cur_w-self.win_w if anchor == "right" else 0)
        y = self.root.winfo_y()
        self._position(self.win_w, min(x, sw-self.win_w), min(y, sh-self.win_h))

    def _calc(self):
        k = self._coef_value()
        if k is None or self.lat_now is None:
            self.l_prod.config(text="—", fg=DIM)
            return
        v = abs(self.lat_now) * k
        self.l_prod.config(text=f"{v:.2f}", fg=speed_color(abs(v)))

    def _coef_value(self) -> float | None:
        s = self.coef.get().strip()
        if not s or not (s.isascii() and s.isdigit()):
            return None
        return int(s) / (10 ** (len(s) - 1))

    def _coef_ok(self, proposed: str) -> bool:
        return proposed == "" or (
            proposed.isascii() and proposed.isdigit()
            and len(proposed) <= self.COEF_DIGITS)

    def _popup(self, e):
        self._menu_at = (e.x_root, e.y_root,
                         self.menu.winfo_reqwidth(), self.menu.winfo_reqheight())
        try:
            self.menu.tk_popup(e.x_root, e.y_root)
        finally:
            self.menu.grab_release()

    def _poll(self):
        latest = self.q.pop() if self.q else None
        if latest is not None:
            try:
                self._render(latest)
            except Exception as exc:
                now = time.time()
                if f"{exc!r}" != self._render_err or now - self._render_err_t > 10.0:
                    self._render_err, self._render_err_t = f"{exc!r}", now
                    Reader._log(f"窗口渲染出错（跳过这一帧，继续刷新）：{exc!r}")
        self.root.after(POLL_MS, self._poll)

    def _render(self, st: dict):
        kind = st.get("kind")
        if kind in ("error", "status"):
            self.ok = False
            self._choice_popup(None)
            self._line1(st["text"], ERR if kind == "error" else DIM)
            return
        self._choice_popup(st.get("choice_options") if st.get("need_choice") else None,
                           st.get("choice_hint") or "")
        self.ok = bool(st.get("ok") or st.get("no_wind"))
        if st.get("no_wind") or not self.ok:
            text = "·  0 m/s（无风）" if self.ok else st.get("message", "识别中…")
            self._line1(text, DIM)
            return
        self._resize(self.win_w)
        for w in (self.l_ang, self.l_lon):
            w.pack_configure(padx=(self.gap, 0))
        wind = st["wind"]
        ang = wind.get("theta_signed_deg", wind.get("theta_deg"))
        speed = st.get("speed")
        text = O.speed_text(st) + " m/s"
        if speed is not None and st.get("speed_locked"):
            text += f" {LOCK_MARK}"
        self.l_wind.config(text=f"{wind_arrow(wind['theta_deg'])}  {text}", font=self.font,
                           fg=DIM if speed is None else speed_color(speed))
        self.l_ang.config(text="—" if ang is None else f"{ang:+.1f}°", font=self.font)
        for lab, key, arrows, empty in ((self.l_lat, "lateral", LAT_ARROW, "—"),
                                        (self.l_lon, "longitudinal", LON_ARROW, "")):
            value = wind.get(key + "_abs")
            if value is None:
                lab.config(text=empty, fg=DIM, font=self.font)
            else:
                arrow = arrows.get(wind[key + "_dir"], "·")
                lab.config(text=f"{arrow}  {value:.2f}", fg=speed_color(value), font=self.font)
        self.lat_now = wind.get("lateral_abs")
        self._calc()

    def _choice_popup(self, options, hint: str = ""):
        if not options:
            if self.pick is not None:
                self.pick.withdraw()
            self._pick_key = None
            return
        key = tuple((int(v), round(float(c), 2)) for v, c, _ in options) + (hint,)
        if self.pick is None:
            self._build_pick()
        if key != self._pick_key:
            pfont = self._font_at(max(10, round(PICK_SIZE * self.scale)))
            head = hint or "风速拿不准"
            if not head.endswith(("？", "?", "：")):
                head += "，选一个："
            self._pick_title.config(text=head, font=pfont)
            for r in self._pick_body.winfo_children():
                r.destroy()
            for i, (v, _, _) in enumerate(options):
                if i % PICK_PER_ROW == 0:
                    row = tk.Frame(self._pick_body, bg=BG)
                    row.pack(pady=(0, 3))
                fg = speed_color(v)
                b = tk.Label(row, text=str(int(v)), font=pfont,
                             bg=BTN_BG, fg=fg, bd=1, relief="solid",
                             padx=PICK_BTN_PADX, pady=PICK_BTN_PADY, cursor="hand2")
                b.bind("<Button-1>", lambda e, v=v: self._choose(v))
                b.bind("<Enter>", lambda e, w=b: w.config(bg=ACCENT, fg=BG))
                b.bind("<Leave>", lambda e, w=b, c=fg: w.config(bg=BTN_BG, fg=c))
                b.pack(side="left", padx=(0, 6))
            self._pick_key = key
        self.pick.deiconify()
        self.pick.lift()
        with suppress(Exception):
            self.pick.attributes("-topmost", True)
        self._place_pick()

    def _build_pick(self):
        p = tk.Toplevel(self.root)
        p.overrideredirect(True)
        p.configure(bg=BG)
        with suppress(Exception):
            p.attributes("-topmost", True)
            p.attributes("-alpha", max(0.88, min(1.0, float(self._alpha) + 0.34)))
        self._pick_title = tk.Label(p, bg=BG, fg=WARN)
        self._pick_title.pack(pady=(PICK_PAD, 4))
        self._pick_body = tk.Frame(p, bg=BG)
        self._pick_body.pack()
        self.pick = p
        p.withdraw()

    def _place_pick(self):
        self.pick.update_idletasks()
        w = max(self.pick.winfo_reqwidth(), self.win_w)
        h = self.pick.winfo_reqheight()
        sw, sh = self._screen()
        x = max(0, min(self.root.winfo_x(), sw - w - 8))
        y = self.root.winfo_y() + self.cur_h + 4
        if y + h > sh - 8:
            y = max(0, self.root.winfo_y() - h - 4)
        self.pick.geometry(f"{w}x{h}+{x}+{y}")

    def _choose(self, value):
        rec = getattr(self.reader, "rec", None)
        if rec is not None:
            try:
                rec.choose(value)
                Reader._log(f"玩家选了风速 {int(value)} m/s")
            except Exception as exc:
                Reader._log(f"备选风速递交失败：{exc!r}")
        self._choice_popup(None)

    def _line1(self, text: str, color: str):
        font, line1, line2, w = self._fit_error(text)
        self.lat_now = None
        self._calc()
        self.l_wind.config(text=line1, fg=color, font=font)
        self.l_lat.config(text=line2, fg=color, font=font)
        for lab in (self.l_ang, self.l_lon):
            lab.config(text="")
            lab.pack_configure(padx=0)
        self.l_lat.pack_configure(padx=0)
        self._resize(w)

    def _fit_error(self, text):
        # 先缩字号，再放宽两行提示框，最后才截断。
        pad = 2*self.pad + 8
        small = max(9, round(ERR_MIN_SIZE*self.scale))
        large = max(9, round(ERROR_SIZE*self.scale))
        for size in range(large, small-1, -max(1, round(2*self.scale))):
            font = self._font_at(size)
            lines = self._two_lines(text, font, self.win_w-pad)
            if max(map(font.measure, lines)) + pad <= self.win_w:
                return font, *lines, self.win_w
        font = self._font_at(small)
        cap = max(self.win_w, int(self.root.winfo_screenwidth()*.90))
        first, rest = self._two_lines(text, font, cap-pad)
        last = self._take(rest, font, cap-pad, "…")
        need = max(font.measure(first), font.measure(last)) + pad
        return font, first, last, min(cap, max(self.win_w, need))

    @lru_cache(maxsize=128)
    def _font_at(self, size):
        family, _, weight = ui_font(size)
        return tkfont.Font(root=self.root, family=family, size=size, weight=weight)

    def _two_lines(self, text: str, font, width: int) -> tuple[str, str]:
        if font.measure(text) <= width:
            return text, ""
        mid = len(text) // 2
        cands = [i for i, ch in enumerate(text)
                 if ch in "（(：:，,、；; " and abs(i - mid) <= 10]
        cands.append(len(self._take(text, font, width)) or 1)
        cuts = [i for i in cands if 0 < i < len(text)]
        best = min(cuts, default=cands[-1],
                   key=lambda i: max(font.measure(text[:i]), font.measure(text[i:])))
        return text[:best], text[best:]

    @staticmethod
    def _take(text, font, width, suffix=""):
        if font.measure(text) <= width:
            return text
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if font.measure(text[:mid] + suffix) <= width:
                lo = mid
            else:
                hi = mid - 1
        return text[:lo] + suffix

    def _resize(self, w: int):
        sw = self.root.winfo_screenwidth()
        w = int(min(max(w, self.win_w), sw - 20))
        x = min(self.root.winfo_x()+self.cur_w-w, sw-w)
        self._position(w, x, self.root.winfo_y())

    def quit(self) -> None:
        if self._quitting:
            return
        self._quitting = True
        self.stop.set()
        rects = self._dead_rects()
        with suppress(Exception):
            self.menu.unpost()
            self.root.update()
            self.menu.destroy()
            self.root.attributes("-topmost", False)
            self.root.withdraw()
            self.root.update()
        self._erase(rects)
        self.root.after(150, self._finish)

    def _finish(self):
        rects = self._dead_rects()
        with suppress(Exception):
            self.root.destroy()
        self._erase(rects)

    def _dead_rects(self) -> list[tuple[int, int, int, int]]:
        raw = []
        if self._menu_at:
            raw.append(self._menu_at)
        with suppress(Exception):
            raw.append((self.root.winfo_rootx(), self.root.winfo_rooty(), self.cur_w, self.win_h))
        m = 10
        return [(x - m, y - m, w + 2 * m, h + 2 * m) for x, y, w, h in raw]

    @staticmethod
    def _erase(rects: list[tuple[int, int, int, int]]):
        if sys.platform != "win32":
            return
        with suppress(Exception):
            import ctypes
            from ctypes import wintypes
            u = ctypes.windll.user32
            u.WindowFromPoint.restype = wintypes.HWND
            u.WindowFromPoint.argtypes = [wintypes.POINT]
            u.GetAncestor.restype = wintypes.HWND
            u.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
            u.InvalidateRect.argtypes = [wintypes.HWND, ctypes.c_void_p, wintypes.BOOL]
            GA_ROOT = 2
            targets = set()
            for x, y, w, h in rects:
                if w <= 0 or h <= 0:
                    continue
                for px, py in ((x + w // 2, y + h // 2), (x + 2, y + 2),
                               (x + w - 3, y + h - 3), (x + w // 2, y + 2),
                               (x + w // 2, y + h - 3)):
                    hw = u.WindowFromPoint(wintypes.POINT(int(px), int(py)))
                    if hw:
                        targets.add(u.GetAncestor(hw, GA_ROOT) or hw)
            for hw in (targets or {0}):
                u.InvalidateRect(hw, None, True)

    def run(self) -> None:
        self.root.mainloop()

def _alpha_arg(v: str) -> float:
    try:
        a = float(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"透明度得是数字：{v!r}")
    if not (ALPHA_MIN <= a <= 1.0):
        raise argparse.ArgumentTypeError(f"透明度 {a:g} 超出 {ALPHA_MIN}~1（默认 0.5）")
    return a

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="NSS 高尔夫风向 —— 桌面悬浮窗")
    p.add_argument("--self-test", action="store_true", help="离线检查截图解码、备用定位和两份模板")
    p.add_argument("--alpha", type=_alpha_arg, default=0.5,
                   help=f"窗口不透明度 {ALPHA_MIN}~1，默认 0.5")
    return p

def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        try:
            O.check_runtime()
        except Exception as exc:
            print(f"自检失败：{exc}", file=sys.stderr)
            return 1
        print(f"NSS风向识别 {APP_VERSION} 自检通过")
        return 0
    Overlay(args).run()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
