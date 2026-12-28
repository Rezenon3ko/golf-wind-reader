#!/usr/bin/env python3
"""高尔夫置顶读数窗口。识别线程通过队列向 Tk 主线程发送状态、读数和风速候选。"""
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
from version import APP_NAME, __version__ as APP_VERSION

LOG_DIR_NAME = f"{APP_NAME}日志"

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
RULE = "#343944"
PICK_PER_ROW = 5
ARROWS8 = "↑↗→↘↓↙←↖"
LAT_ARROW = {"向右": "→", "向左": "←"}
LON_ARROW = {"顺风": "↑", "逆风": "↓"}
SPEED_COLORS = ((5, "#2fd6e8"), (10, "#ffd23f"), (15, "#ff6ec7"))
NSSR_COLORS = ((5, "#36e5f5"), (10, "#cbf32e"), (15, "#ff62c5"))

def speed_color(speed: float, game=None) -> str:
    for top, col in (NSSR_COLORS if game == "nssr" else SPEED_COLORS):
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

MIN_SCALE, MAX_SCALE = .5, 4.
ALPHA_MIN = 0.05
SCALE_STEP = 1.1
LOCK_MARK = "※"

class Reader(threading.Thread):
    _DUMPS = 0

    def __init__(self, out: deque, stop: threading.Event, game: str):
        super().__init__(daemon=True)
        self.out, self.stop = out, stop
        self.rec = None
        self.game = game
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
        self._log(f"启动：{APP_NAME} v{APP_VERSION} / {sys.platform} / Python {sys.version.split()[0]} / "
                  f"{O.FPS:g} 次每秒 / 日志 {os.path.join(_artifact_dir(), 'nss-overlay.log')}")
        self._prune_dumps()
        while not self.stop.is_set():
            if src is None:
                try:
                    if self.rec is None:
                        self.rec = O.Recognizer(SimpleNamespace(verbose=False, game=self.game))
                        self._log(f"游戏 {O.GAMES[self.game]} 识别模式 {self.rec.mode} 测角模式 {self.rec.angle_mode}")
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
                meta = {key: st.get(key) for key in ("game", "reader_mode", "speed", "raw_speed",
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

def _position_window(win, x=None, y=120):
    """启动时两扇窗口都靠右上角，按各自实际宽度留出相同的右边距。"""
    win.update_idletasks()
    w, h = win.winfo_reqwidth(), win.winfo_reqheight()
    sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
    if x is None:
        x = sw - w - 40
    x = max(0, min(x, sw - w - 12))
    y = max(0, min(y, sh - h - 56))
    win.geometry(f"+{x}+{y}")


def choose_game(root):
    """选定前不启动取帧线程。关闭窗口或按 Esc 取消启动。"""
    choice = None
    win = tk.Toplevel(root)
    win.withdraw()
    win.title(APP_NAME)
    win.resizable(False, False)
    win.configure(bg=BG, padx=24, pady=20)

    def select(game):
        nonlocal choice
        choice = game
        win.destroy()

    tk.Label(win, text="选择游戏", font=ui_font(17), bg=BG, fg=FG).grid(
        row=0, columnspan=2, pady=(0, 14))
    for i, (key, name) in enumerate(O.GAMES.items()):
        button = tk.Button(win, text=name, font=ui_font(15), width=9, pady=6,
                           command=lambda game=key: select(game))
        button.grid(row=1, column=i, padx=6, sticky="ew")
        win.bind(str(i + 1), lambda event, game=key: select(game))
    tk.Label(win, text="按 1 选 NSS  ·  按 2 选 NSSR  ·  Esc 退出",
             font=ui_font(11, False), bg=BG, fg=DIM).grid(row=2, columnspan=2, pady=(14, 0))
    win.bind("<Escape>", lambda event: win.destroy())
    _position_window(win)
    win.deiconify()
    win.focus_set()
    root.wait_window(win)
    return choice


class Overlay:
    COEF_DIGITS = 4

    def __init__(self, args, root):
        # 界面只显示最新状态，拖动窗口或打开菜单时也不积压旧读数。
        self.q = deque(maxlen=1)
        self.stop = threading.Event()
        self._render_err, self._render_err_t = "", 0.0
        self.root = root
        self.reader = Reader(self.q, self.stop, args.game)
        root.title(f"{APP_NAME} · {O.GAMES[args.game]}")
        root.resizable(False, False)
        root.configure(bg=BG)
        root.attributes("-topmost", True)
        with suppress(tk.TclError):
            root.attributes("-alpha", args.alpha)
        root.protocol("WM_DELETE_WINDOW", self.quit)
        if sys.platform == "darwin":
            root.bind("<Command-w>", lambda e: self.quit())
            root.createcommand("tk::mac::Quit", self.quit)

        def label(parent, text="", color=FG):
            return tk.Label(parent, text=text, bg=BG, fg=color, padx=0, pady=0, bd=0)

        self.table = tk.Frame(root, bg=BG)
        self.table.pack()
        self.captions, self.values = [], []
        for i, title in enumerate(("风速", "夹角", "横向风", "纵向风")):
            row, col = divmod(i, 2)
            caption = label(self.table, title, DIM)
            value = label(self.table, "—")
            caption.grid(row=2*row, column=col)
            value.grid(row=2*row + 1, column=col, sticky="ew")
            self.captions.append(caption)
            self.values.append(value)
        self.l_wind, self.l_ang, self.l_lat, self.l_lon = self.values
        self.status = label(self.table)
        self.status.configure(justify="center")
        self.rule = tk.Frame(root, bg=RULE, height=1)
        self.rule.pack(fill="x")
        self.calc = tk.Frame(root, bg=BG)
        self.calc.pack()
        self.l_mul = label(self.calc, "横向风 ×", DIM)
        self.coef = tk.StringVar(root, value="1")
        self.ent = tk.Entry(self.calc, textvariable=self.coef, width=self.COEF_DIGITS,
                            justify="center", bg=ENT_BG, fg=FG, insertbackground=FG,
                            relief="flat", bd=0, highlightthickness=1,
                            highlightbackground=RULE, highlightcolor=ACCENT,
                            validate="key", validatecommand=(root.register(self._coef_ok), "%P"))
        self.l_eq, self.l_prod = label(self.calc, "=", DIM), label(self.calc, "—", DIM)
        self.coef_preview = label(self.ent)
        self.coef_preview.configure(bg=ENT_BG, cursor="xterm")
        self.coef_preview.bind("<Button-1>", self._edit_coef)
        self.lat_now: float | None = None
        self.coef.trace_add("write", lambda *_: self._coef_changed())
        self.ent.bind("<FocusIn>", self._edit_coef)
        self.ent.bind("<FocusOut>", self._show_coef)
        self.ent.bind("<Return>", lambda e: root.focus_set())
        self._coef_changed()
        self._show_coef()

        # 候选嵌入读数窗口，移动、最小化和关闭时随主窗口一起处理。
        self.pick = tk.Frame(root, bg=BG)
        self._pick_title = label(self.pick, color=WARN)
        self._pick_title.pack()
        self._pick_body = tk.Frame(self.pick, bg=BG)
        self._pick_body.pack()
        self._pick_key = None
        self.grips = {}
        for side, mark, corner, cursors in (
                (-1, "◣", "sw", ("size_ne_sw", "bottom_left_corner")),
                (1, "◢", "se", ("size_nw_se", "bottom_right_corner"))):
            grip = tk.Label(root, text=mark, bg=BG, fg=DIM, bd=0, padx=2, pady=1)
            for cursor in (*cursors, "sizing"):
                with suppress(tk.TclError):
                    grip.config(cursor=cursor)
                    break
            grip.place(relx=0 if side < 0 else 1, rely=1, anchor=corner)
            self.grips[grip] = side
        self._dx = self._dy = self._grip_from = None
        # 顶层绑定也会收到子控件的事件，每次滚动、拖动只处理一次。
        root.bind("<Button-1>", self._press)
        root.bind("<B1-Motion>", self._drag)
        root.bind("<ButtonRelease-1>", self._release)
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            root.bind(seq, self._wheel)
        for seq in ("<Button-3>", "<Button-2>"):
            root.bind(seq, self._popup)
        self.menu = tk.Menu(root, tearoff=0)
        self.menu.add_command(label=f"{APP_NAME} v{APP_VERSION} · {O.GAMES[args.game]}", state="disabled")
        self.menu.add_separator()
        self.menu.add_command(label="放大", command=lambda: self._zoom(SCALE_STEP))
        self.menu.add_command(label="缩小", command=lambda: self._zoom(1.0 / SCALE_STEP))
        self.menu.add_command(label="恢复默认大小", command=lambda: self._set_scale(1.0))
        self.menu.add_separator()
        self.menu.add_command(label="退出", command=self.quit)
        self._menu_at = None
        self._quitting = False
        self.scale = 1.
        self._layout()
        self._status("正在连接 OBS…", DIM)
        _position_window(root)
        root.deiconify()
        self.reader.start()
        root.after(POLL_MS, self._poll)

    def _layout(self):
        # 按最宽的有效读数预留空间。位数、锁定标志和提示变化时，窗口和输入框保持原位。
        s = self.scale

        def px(n):
            return max(1, round(n*s))

        small = self._font_at(max(9, px(12)), False)
        self.font = self._font_at(px(21))
        number = self._font_at(px(18))
        col = max(px(148), *(self.font.measure(t) + px(10) for t in
                              ("↘  11-15 m/s", "↘  15 m/s " + LOCK_MARK, "+180.0°")))
        self.table.pack_configure(padx=px(14), pady=px(14))
        for i in (0, 1):
            self.table.columnconfigure(i, minsize=col)
        for i, (caption, value) in enumerate(zip(self.captions, self.values)):
            caption.configure(font=small)
            caption.grid_configure(pady=(px(10) if i >= 2 else 0, px(1)))
            value.configure(font=self.font if i < 2 else number, width=1)
        self.status.configure(font=self._font_at(max(9, px(14))), wraplength=2*col-px(12))
        self.rule.pack_configure(padx=px(20))
        self.calc.pack_configure(pady=px(12))
        for i, w in enumerate((self.l_mul, self.ent, self.l_eq, self.l_prod)):
            w.configure(font=number if i in (1, 3) else self._font_at(px(14), False))
            w.grid(row=0, column=i, padx=px(5), sticky="ew")
        self.ent.grid_configure(ipadx=px(7), ipady=px(2))
        self.coef_preview.configure(font=number)
        self.l_prod.configure(width=1)
        self.calc.columnconfigure(3, minsize=number.measure("888.88") + 2*px(5) + px(4))
        for grip in self.grips:
            grip.config(font=self._font_at(min(16, max(8, px(10)))))
        self._pick_title.configure(font=small, wraplength=2*col-px(8))
        self._pick_title.pack_configure(pady=(0, px(7)))
        self._pick_font = self._font_at(max(10, px(16)))
        for button in self._pick_body.winfo_children():
            button.configure(font=self._pick_font)

    def _press(self, e):
        self._dx = self._dy = None
        if e.widget in self.grips:
            self._grip_from = SimpleNamespace(
                grip=e.widget, side=self.grips[e.widget], scale=self.scale,
                mouse_x=e.x_root, mouse_y=e.y_root,
                x=self.root.winfo_x(), y=self.root.winfo_y(),
                w=self.root.winfo_width(), h=self.root.winfo_height())
            e.widget.grab_set()
        elif e.widget is not self.ent:
            if self.root.focus_get() is self.ent:
                self.root.focus_set()
            self._dx = e.x_root - self.root.winfo_x()
            self._dy = e.y_root - self.root.winfo_y()

    def _drag(self, e):
        start = self._grip_from
        if start is not None:
            # 将位移投影到按下时的窗口对角线，水平、垂直和斜向拖动都可双向缩放。
            dx = start.side * (e.x_root - start.mouse_x)
            dy = e.y_root - start.mouse_y
            change = (dx * start.w + dy * start.h) / (start.w**2 + start.h**2)
            self._set_scale(start.scale * (1 + change))
        elif self._dx is not None:
            self.root.geometry(f"+{e.x_root-self._dx}+{e.y_root-self._dy}")

    def _release(self, e):
        if self._grip_from is not None:
            self._grip_from.grip.grab_release()
            self._grip_from = None

    def _zoom(self, factor: float):
        self._set_scale(self.scale * float(factor))

    def _wheel(self, e):
        delta = getattr(e, "delta", 0) or (120 if getattr(e, "num", 0) == 4 else -120)
        self._zoom(SCALE_STEP if delta > 0 else 1.0 / SCALE_STEP)

    def _set_scale(self, s: float):
        s = max(MIN_SCALE, min(MAX_SCALE, float(s)))
        if abs(s - self.scale) < 1e-3:
            return
        start = self._grip_from
        if start is None:
            x, y, width = self.root.winfo_x(), self.root.winfo_y(), self.root.winfo_width()
        else:
            x, y, width = start.x, start.y, start.w
        self.scale = s
        self._layout()
        self.root.update_idletasks()
        # 拖动时固定对侧边缘，滚轮缩放仍固定右边。
        if start is None or start.side < 0:
            x += width - self.root.winfo_reqwidth()
        _position_window(self.root, x, y)

    def _edit_coef(self, event):
        self.coef_preview.place_forget()
        self.ent.focus_set()
        self.ent.selection_range(0, "end")
        return "break"

    def _show_coef(self, event=None):
        self.coef_preview.place(relwidth=1, relheight=1)

    def _coef_changed(self):
        # 编辑时沿用纯数字快捷输入，离开输入框后显示实际乘数。
        digits = self.coef.get()
        self.coef_preview.config(text=digits if len(digits) < 2 else digits[0] + "." + digits[1:])
        self._calc()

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
        if not self._quitting:
            self.root.after(POLL_MS, self._poll)

    def _render(self, st: dict):
        kind = st.get("kind")
        if kind in ("error", "status"):
            self._choice_popup(None)
            self._status(st["text"], ERR if kind == "error" else DIM)
            return
        self._choice_popup(st.get("choice_options") if st.get("need_choice") else None,
                           st.get("choice_hint") or "")
        if st.get("no_wind") or not st.get("ok"):
            text = "0 m/s（无风）" if st.get("no_wind") else st.get("message", "识别中…")
            self._status(text, DIM)
            return
        self.status.place_forget()
        wind = st["wind"]
        ang = wind.get("theta_signed_deg", wind.get("theta_deg"))
        speed = st.get("speed")
        text = O.speed_text(st) + " m/s"
        if speed is not None and st.get("speed_locked"):
            text += f" {LOCK_MARK}"
        self.l_wind.config(text=f"{wind_arrow(wind['theta_deg'])}  {text}",
                           fg=DIM if speed is None else speed_color(speed, self.reader.game))
        self.l_ang.config(text="—" if ang is None else f"{ang:+.1f}°")
        for lab, key, arrows in ((self.l_lat, "lateral", LAT_ARROW),
                                 (self.l_lon, "longitudinal", LON_ARROW)):
            value = wind.get(key + "_abs")
            if value is None:
                lab.config(text="—", fg=DIM)
            else:
                arrow = arrows.get(wind[key + "_dir"], "·")
                lab.config(text=f"{arrow}  {value:.2f}", fg=speed_color(value))
        self.lat_now = wind.get("lateral_abs")
        self._calc()

    def _status(self, text, color):
        self.lat_now = None
        self._calc()
        self.status.config(text=text, fg=color)
        self.status.place(relwidth=1, relheight=1)

    def _choice_popup(self, options, hint: str = ""):
        # 置信度变化不重建按钮，避免鼠标按下时选项被替换。
        key = (tuple(int(v) for v, _, _ in options), hint) if options else None
        if key == self._pick_key:
            return
        self._pick_key = key
        if not key:
            self.pick.pack_forget()
            return
        self._pick_title.config(text=hint or "请选择实际风速（m/s）")
        for button in self._pick_body.winfo_children():
            button.destroy()
        for i, value in enumerate(key[0]):
            fg = speed_color(value, self.reader.game)
            b = tk.Label(self._pick_body, text=str(value), font=self._pick_font,
                         bg=BTN_BG, fg=fg, width=3, pady=3, cursor="hand2")
            b.bind("<Button-1>", lambda e, v=value: self._choose(v))
            b.bind("<Enter>", lambda e, w=b: w.config(bg=ACCENT, fg=BG))
            b.bind("<Leave>", lambda e, w=b, c=fg: w.config(bg=BTN_BG, fg=c))
            b.grid(row=i//PICK_PER_ROW, column=i%PICK_PER_ROW, padx=3, pady=2)
        self.pick.pack(pady=(0, 10))
        _position_window(self.root, self.root.winfo_x(), self.root.winfo_y())

    def _choose(self, value):
        rec = self.reader.rec
        if rec is not None:
            try:
                rec.choose(value)
                Reader._log(f"玩家选了风速 {int(value)} m/s")
            except Exception as exc:
                Reader._log(f"备选风速递交失败：{exc!r}")
        self._choice_popup(None)
        return "break"

    @lru_cache(maxsize=128)
    def _font_at(self, size, bold=True):
        family, _, weight = ui_font(size, bold)
        return tkfont.Font(root=self.root, family=family, size=size, weight=weight)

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
            raw.append((self.root.winfo_rootx(), self.root.winfo_rooty(), self.root.winfo_width(), self.root.winfo_height()))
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
        raise argparse.ArgumentTypeError(f"透明度 {a:g} 超出 {ALPHA_MIN}~1（默认 1）")
    return a

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=f"{APP_NAME} · 高尔夫风向置顶读数窗口")
    O.add_game_option(p)
    p.add_argument("--self-test", action="store_true", help="离线检查截图解码、备用定位和两份模板")
    p.add_argument("--alpha", type=_alpha_arg, default=1.0,
                   help=f"窗口不透明度 {ALPHA_MIN}~1，默认 1")
    return p

def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        try:
            O.check_runtime()
        except Exception as exc:
            print(f"自检失败：{exc}", file=sys.stderr)
            return 1
        print(f"{APP_NAME} {APP_VERSION} 自检通过")
        return 0
    root = tk.Tk()
    root.tk.call("tk", "appname", APP_NAME)
    root.withdraw()
    if args.game is None:
        args.game = choose_game(root)
        if args.game is None:
            root.destroy()
            return 0
    Overlay(args, root).run()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
