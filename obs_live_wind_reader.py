#!/usr/bin/env python3
"""从 OBS 取帧，管理风速锁定与角度平滑。用 -t 测试单帧，-v 输出定位细节。"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import socket
import sys
import time
from contextlib import suppress
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

import wind_reader as W
import speed_labels as L

def _safe_stdio() -> None:
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8", errors="replace"))
            continue
        with suppress(Exception):
            stream.reconfigure(errors="replace")

_safe_stdio()

def _setting(name, default, low, high):
    try:
        value = type(default)(os.getenv(name, ""))
        return max(low, min(high, value))
    except ValueError:
        return default

FPS = _setting("NSS_FPS", 4.0, 1., 6.)
QUALITY_ENV = "NSS_JPG_QUALITY"
QUALITY = _setting(QUALITY_ENV, 90, 50, 100)

def _frames(seconds):
    return max(1, round(seconds * FPS))

OBS_HOST = "127.0.0.1"
REQ_TIMEOUT = 3
WIDTH, HEIGHT = 1920, 1080
CAPTURE_INPUT_KINDS = (
    "dshow_input", "av_capture_input",
    "v4l2_input", "decklink-input", "blackmagic_device", "game_capture",
    "window_capture", "monitor_capture", "display_capture", "screen_capture",
    "xshm_input", "pipewire-screen-capture-source", "pipewire-desktop-capture-source")

AUDIO_INPUT_PREFIXES = ("wasapi_", "coreaudio_", "pulse_", "alsa_")

def _is_audio_input(kind: str) -> bool:
    k = (kind or "").lower()
    return k.startswith(AUDIO_INPUT_PREFIXES) or "audio" in k

DEFAULT_SOURCES = ("视频采集设备", "采集卡设备", "Video Capture Device", "視訊擷取裝置")

def _glyph_bank_path() -> str:
    here = Path(__file__).absolute().parent
    for folder in (here, getattr(sys, "_MEIPASS", ""), here.parent / "Resources"):
        if folder and (Path(folder) / "glyph_bank.npz").exists():
            return str(Path(folder) / "glyph_bank.npz")
    return str(here / "glyph_bank.npz")

GLYPH_BANK = _glyph_bank_path()
RELOCATE_S, RECONNECT_FAILS = 1.5, 3
RELOCATE_BAD = _frames(3.0)
HYST = 0.05
WIND_MEASURE_S = 3.0
LOCK_MIN_VOTES = max(2, _frames(0.5))
LOCK_EARLY_VOTES, LOCK_EARLY_SPAN_S = 4, .6
LOCK_EARLY_CONF, LOCK_EARLY_RATIO = .82, .80
MEASURE_GAP_S = 2.5
WIND_UNLOCK_S = 30.0
LOCK_BREAK_RUN = _frames(3.0)
CHOICE_CONF, CHOICE_RATIO = .80, .65
CHOICE_MAX, CHOICE_TIMEOUT_S = 5, 5.
LOCK_VALUE_RUN = _frames(3.0)
LOCK_VALUE_CONF = 0.82
FLIP_CONF = 0.6
FLIP_RUN = _frames(1.5)
SMOOTH_A = 1.0 - (1.0 - 0.25) ** (2.0 / FPS)
SMOOTH_JUMP = 5.0 * (2.0 / FPS)
TURN_RUN = _frames(1.0)
SMOOTH_STEP = 0.7

def _obs_ws_config_paths() -> list[str]:
    home = Path.home()
    if sys.platform == "darwin":
        base = home / "Library/Application Support"
    elif sys.platform.startswith("win"):
        base = Path(os.getenv("APPDATA") or home / "AppData/Roaming")
    else:
        base = Path(os.getenv("XDG_CONFIG_HOME") or home / ".config")
    return [str(d / "obs-studio/plugin_config/obs-websocket/config.json")
            for d in (base, Path.cwd() / "config", home)]

def _obs_ws_defaults() -> dict:
    cfg = {"host": os.getenv("NSS_OBS_HOST") or OBS_HOST,
           "port": 4455, "password": "", "from": "默认值"}
    for path in _obs_ws_config_paths():
        try:
            with open(path, encoding="utf-8") as fh:
                j = json.load(fh)
        except Exception:
            continue
        with suppress(TypeError, ValueError):
            cfg["port"] = int(j.get("server_port") or cfg["port"])
        raw = str(j.get("server_password") or j.get("auth_password")
                  or j.get("password") or "")
        cfg["password"] = raw
        with suppress(ValueError):
            cfg["password"] = base64.b64decode(raw, validate=True).decode()
        cfg["from"] = path
        break
    with suppress(KeyError, ValueError):
        cfg["port"] = int(os.environ["NSS_OBS_PORT"])
        cfg["from"] = "环境变量 NSS_OBS_PORT"
    cfg["password"] = os.getenv("NSS_OBS_PASSWORD") or cfg["password"]
    return cfg

def _probe_port(host: str, port: int) -> str:
    try:
        with socket.create_connection((host, port), timeout=1.5):
            return f"TCP {host}:{port} 能连上，握手失败，请检查 OBS WebSocket 身份验证和密码"
    except (OSError, OverflowError):
        return f"TCP {host}:{port} 完全连不上，请检查 OBS WebSocket 开关和 NSS_OBS_PORT"

def _allow_local_direct() -> None:
    for key in ("no_proxy", "NO_PROXY"):
        cur = os.getenv(key, "").replace(" ", "").split(",")
        hosts = dict.fromkeys([*cur, "127.0.0.1", "localhost", "::1"])
        os.environ[key] = ",".join(filter(None, hosts))

def _connect_client(host: str, port: int, password: str):
    import obsws_python as obs
    class _Client(obs.ReqClient):
        def __init__(self, **kw):
            try:
                super().__init__(**kw)
            except Exception:
                with suppress(Exception):
                    self.base_client.ws.close()
                raise
    return _Client(host=host, port=port, password=password, timeout=REQ_TIMEOUT)

class ObsWebSocketSource:
    name = "obs"

    def __init__(self, source: str | None = None, host: str = OBS_HOST, port: int | None = None,
                 password: str | None = None, width: int = WIDTH, height: int = HEIGHT,
                 fmt: str = "jpg", quality: int = QUALITY):
        self.want_source = source
        self.host, self.port, self.password = host, port, password
        self.width, self.height, self.fmt, self.quality = width, height, fmt, quality
        self.last_error = self.note = ""
        self.last_timing = (0., 0.)
        self.cli = None
        self._connect()

    def _connect(self):
        cfg = _obs_ws_defaults()
        port = cfg["port"] if self.port is None else self.port
        password = cfg["password"] if self.password is None else self.password
        cfg_from = cfg.get("from", "默认值")
        self.close()
        _allow_local_direct()
        try:
            self.cli = _connect_client(self.host, port, password)
        except ImportError as exc:
            raise RuntimeError(
                "websocket 取帧需要 obsws-python：pip install obsws-python") from exc
        except Exception as exc:
            low = str(exc).lower()
            hint = ""
            if "password" in low or "auth" in low:
                hint = "\n  在 OBS → 工具 → WebSocket 服务器设置中核对密码，设置 NSS_OBS_PASSWORD 后重启。"
            elif any(s in low for s in ("refused", "10061", "timed out", "timeout",
                                        "unreachable", "no route", "operation not permitted")):
                hint = "\n  启动 OBS，启用 WebSocket 服务器。跨机器或虚拟机请设置 NSS_OBS_HOST。"
            raise RuntimeError(f"连不上 OBS WebSocket（{self.host}:{port}）：{exc}\n"
                               f"  {_probe_port(self.host, port)}{hint}") from exc
        try:
            inputs = self._inputs()
            self.source = self._pick_source(self.want_source, inputs)
            kind = next((i["kind"] for i in inputs if i["name"] == self.source), "")
            self.note = (f"OBS 源「{self.source}」{f'({kind})' if kind else ''} -> "
                         f"{self.width}×{self.height} {self.fmt.upper()} q={self.quality}"
                         f"（{self.host}:{port}，{'已带密码' if password else '无密码'}"
                         f"，配置来自 {cfg_from}）")
            print(f"[取帧] {self.note}")
        except Exception:
            self.close()
            raise
        self.fails, self.dead = 0, False

    @staticmethod
    def _pick_source(source: str | None, inputs: list[dict]) -> str:
        kinds = {i["name"]: i.get("kind", "") for i in inputs}
        if not inputs:
            return source or DEFAULT_SOURCES[0]
        if source:
            if source not in kinds and len(inputs) == 1:
                only = next(iter(kinds))
                if not _is_audio_input(kinds[only]):
                    print(f"[提示] 没有「{source}」，改用唯一的源「{only}」")
                source = only
            if _is_audio_input(kinds.get(source)):
                raise RuntimeError(f"OBS 源「{source}」是音频源（{kinds[source]}），请指定游戏画面的视频源。")
            if source not in kinds:
                print(f"[提示] OBS 里没有名为「{source}」的源，现有：")
                for name, kind in kinds.items():
                    print(f"        - {name} ({kind})")
            return source

        videos = [n for n, k in kinds.items() if not _is_audio_input(k)]
        if not videos:
            names = "、".join(f"{n}({k})" for n, k in kinds.items())
            raise RuntimeError(f"OBS 里只有音频源：{names}。请把游戏画面源加到当前场景。")
        caps = [n for n in videos if (kinds[n] or "").startswith(CAPTURE_INPUT_KINDS)]
        for name in DEFAULT_SOURCES:
            if name in (caps or videos):
                return name
        if len(caps) > 1:
            print("[提示] 发现多个视频源，取第一个：" + "、".join(caps))
        elif not caps:
            print(f"[提示] 没认出视频采集源，改用第一个非音频源「{videos[0]}」，现有：")
            for name in videos:
                print(f"        - {name} ({kinds[name]})")
        return (caps or videos)[0]

    def _inputs(self):
        try:
            return [dict(name=i["inputName"], kind=i.get("inputKind", ""))
                    for i in self.cli.get_input_list().inputs if i.get("inputName")]
        except Exception:
            return []

    def read(self):
        t0 = time.time()
        try:
            r = self.cli.get_source_screenshot(
                self.source, self.fmt, self.width, self.height, self.quality)
        except Exception as exc:
            self._fail(f"{exc}")
            return None
        t_req = time.time() - t0
        try:
            data = getattr(r, "image_data", "") or ""
            if not isinstance(data, str):
                raise TypeError(f"image_data 类型异常：{type(data).__name__}")
            if data.startswith("data:"):
                data = data.split(",", 1)[-1]
            t1 = time.time()
            with Image.open(io.BytesIO(base64.b64decode(data))) as im:
                arr = np.asarray(im.convert("RGB"))
        except Exception:
            self._fail("画面解码失败（JPEG 数据异常）")
            return None
        self.last_timing = t_req, time.time() - t1
        self.fails = 0
        return arr

    def _fail(self, why: str):
        self.last_error = why
        self.fails += 1
        if self.fails >= RECONNECT_FAILS:
            self.dead = True
        print(f"\n⚠ 取帧失败（第 {self.fails} 次）：{why}")
        time.sleep(0.2)

    def status_message(self) -> str:
        why = (self.last_error or "OBS 没给出原因").replace("\n", " ")
        return f"取不到画面：{why}"

    def close(self) -> None:
        cli, self.cli = self.cli, None
        with suppress(Exception):
            cli.disconnect()

def make_source(source: str | None = None):
    cfg = _obs_ws_defaults()
    return ObsWebSocketSource(source, cfg["host"], cfg["port"], cfg["password"],
                              WIDTH, HEIGHT, quality=QUALITY)

class Recognizer:
    mode = "legacy"
    angle_mode = "legacy"
    labels = None

    def __init__(self, args):
        self.args = args
        angle_mode = os.getenv("NSS_ANGLE_MODE", "shadow").strip().lower()
        if angle_mode in ("shadow", "axis"):
            self.angle_mode = angle_mode
        mode = os.getenv("NSS_READER_MODE", "shadow").strip().lower()
        if mode in ("shadow", "hybrid"):
            self.labels = L.load(os.path.join(os.path.dirname(GLYPH_BANK), "speed_labels.npz"))
            if self.labels is not None:
                self.mode = mode
            else:
                print("[识别] 整值库缺失或损坏，回退 legacy")
        self.dial = self.shape = self.side = self.dial_t = None
        self.last_locate_t = 0.
        self.no_wind = False
        self.bad = self.zero_run = 0
        self.lock_event = ""
        self._unlock()
        self.ocr = W.OcrState()
        n = W.load_glyph_bank(GLYPH_BANK, state=self.ocr)
        if not n:
            raise RuntimeError(f"字形模板库没载入（文件缺失或损坏）：{GLYPH_BANK}")
        print(f"[字形] 已载入模板库 {GLYPH_BANK}（{n} 个模板，数字 "
              f"{W.glyph_bank_digits(state=self.ocr)}）")

    def locate(self, rgb) -> bool:
        dials = W.find_dials(rgb, verbose=self.args.verbose, side=self.side)
        if not dials:
            return False
        d = dials[0]
        self.dial = d
        self.shape = rgb.shape[:2]
        if self.args.verbose:
            print(f"\n[定位] 风盘 中心=({d.cx:.0f},{d.cy:.0f}) r={d.r:.0f} k={d.k:.3f}"
                  f" 侧别={'右' if d.cx >= rgb.shape[1] / 2.0 else '左'}")
        return True

    def reset(self) -> None:
        self._break_streaks()
        self.dial, self.shape, self.bad = None, None, 0
        self._reset_angle_state()

    def _reset_angle_state(self):
        self.last_theta = self.ema = self.shown = None
        self.flip_run = self.turn_run = 0
        self.last_dir = {}

    def _break_streaks(self):
        self.zero_run = self.break_run = self.value_run = 0
        self.value_seen = None

    def _update_lock(self, fr):
        now = time.time()
        if self._choice is not None:
            self.locked = float(self._choice)
            self._break_streaks()
            self.lock_event = f"风速按玩家的选择锁定 {self.locked:g} m/s"
            self._clear_choice()
            return
        self._expand_choice_if_timeout(now)
        # 只有数字与独立严格色档相符才能投锁定票。弱读数只进备选列表。
        band = fr.arrow_band if getattr(fr, "band_source", None) == "strict" else None
        value = round(fr.speed) if fr.speed is not None and fr.speed > 0 else None
        eligible = (value is not None and not getattr(fr, "speed_note", "")
                    and getattr(fr, "read_mode", None) in ("strict", "label")
                    and band is not None and band == W.wind_color(fr.speed))
        conf = float((fr.ocr or {}).get("conf") or 0.)
        if self.locked is None:
            if self.choice_options is None:
                self._vote(now, value, conf, eligible, getattr(fr, "speed_range", None))
            return

        locked = W.wind_color(self.locked)
        self.lock_mismatch = ""
        if band is not None and band != locked:
            self.value_run, self.value_seen = 0, None
            self.break_run += 1
            self.lock_mismatch = (f"锁定 {self.locked:g} m/s（{W.band_name(locked)}档），"
                                  f"但这一拍的箭头是 {W.band_name(band)}档"
                                  f"（数字读出 {fr.speed if fr.speed is not None else '—'}）")
            if self.break_run >= LOCK_BREAK_RUN:
                self.lock_event = (f"独立读数连续 {self.break_run} 拍落在另一档"
                                   f"（锁定 {self.locked:g} → 现在箭头是 {W.band_name(band)}档）"
                                   f"⇒ 判定换洞，解锁重测")
                self._unlock()
            return

        self.break_run = 0
        if not eligible or abs(fr.speed - self.locked) <= 1e-9 or conf < LOCK_VALUE_CONF:
            self.value_run, self.value_seen = 0, None
            return
        self.value_run = self.value_run + 1 if value == self.value_seen else 1
        self.value_seen = value
        self.lock_mismatch = f"锁定 {self.locked:g} m/s，但连续 {self.value_run} 拍独立读到 {value} m/s（同档）"
        if self.value_run >= LOCK_VALUE_RUN and self.choice_options is None:
            self.choice_options = [[int(self.locked), 0., 0], [value, 0., 0]]
            self.ask_since = now
            self.choice_hint = f"锁定 {self.locked:g}，读数一直 {value} —— 选哪个？"

    def _vote(self, now, value, conf, eligible, speed_range):
        if self.measure_t0 is None:
            self.measure_t0 = now
        if value is not None:
            for table in ((self.candidates, self.votes) if eligible else (self.candidates,)):
                slot = table.setdefault(value, [0, 0.])
                slot[0] += 1
                slot[1] += conf
            if eligible:
                self.vote_span.setdefault(value, [now, now])[1] = now
        full = now - self.measure_t0 >= WIND_MEASURE_S
        ranked = sorted(self.votes.items(), key=lambda kv: (-kv[1][1], -kv[1][0]))
        if ranked:
            v, (n, score) = ranked[0]
            second = ranked[1][1][1] if len(ranked) > 1 else 0.
            ratio = score / max(score + second, 1e-9)
            start, end = self.vote_span.get(v, (0., 0.))
            if full:
                ready = score/n >= CHOICE_CONF and ratio >= CHOICE_RATIO
            else:
                ready = (n >= LOCK_EARLY_VOTES and end-start >= LOCK_EARLY_SPAN_S
                         and score/n >= LOCK_EARLY_CONF and ratio >= LOCK_EARLY_RATIO)
            if n >= LOCK_MIN_VOTES and ready:
                self.locked = float(v)
                event = "锁定" if full else "早锁"
                self.lock_event = f"风速{event} {v} m/s（{n} 张严格票，平均分 {score/n:.2f}）"
                return
        if not full:
            return
        options = sorted(self.candidates.items(), key=lambda kv: -kv[1][1])
        values = [[k, round(total/n, 2), n] for k, (n, total) in options]
        if speed_range:
            lo, hi = speed_range
            values.extend([k, 0., 0] for k in range(lo, hi+1) if k not in self.candidates)
        if values:
            self.choice_options = values[:CHOICE_MAX]
            self.ask_since = now
            self.choice_hint = "风速拿不准" if options else "数字没读出，请确认风速"

    def _expand_choice_if_timeout(self, now: float):
        if self.choice_options is None or self.choice_all:
            return
        if now - (self.ask_since if self.ask_since is not None else now) < CHOICE_TIMEOUT_S:
            return
        self.choice_options = [[v, 0.0, 0] for v in range(1, W.MAX_WIND + 1)]
        self.choice_all = True
        self.choice_hint = "拿不准，全部档位都列出来了"

    def choose(self, value) -> None:
        self._choice = int(round(float(value)))

    def _clear_choice(self):
        self._choice = self.choice_options = self.ask_since = None
        self.choice_hint, self.choice_all = "", False

    def _clear_votes(self):
        self.votes, self.vote_span, self.candidates = {}, {}, {}
        self.measure_t0 = self.value_seen = None
        self.value_run = 0
        self._clear_choice()

    def _unlock(self):
        self.locked = None
        self.break_run = 0
        self.lock_mismatch = ""
        self._clear_votes()
        self._reset_angle_state()

    def _wind_gone(self):
        now = time.time()
        self._break_streaks()
        if self.dial_t is None:
            self.dial_t = now
            return
        gone = now - self.dial_t
        if self.locked is None and gone > MEASURE_GAP_S and self.measure_t0 is not None:
            self._clear_votes()
        if gone <= WIND_UNLOCK_S:
            return
        self.dial_t = now
        if self.locked is not None:
            self.lock_event = (f"风向盘消失 {gone:.0f}s（>{WIND_UNLOCK_S:g}s）"
                               f"⇒ 判定进入下一洞，解锁风速")
        self._unlock()

    def _probe_label(self, rgb, d):
        label = L.inspect(rgb, d, self.labels)
        if label is not None:
            return d, label
        points = L.ring_peaks(rgb, d)
        if len(points) >= 42:
            cx, cy, r = W.fit_circle_ls(points)
            residual = abs(np.hypot(points[:, 0]-cx, points[:, 1]-cy) - r)
            good = points[residual <= 0.035*d.r]
            if len(good) >= 40:
                cx, cy, r = W.fit_circle_ls(good)
                if (math.hypot(cx-d.cx, cy-d.cy) <= d.r*0.13 and 0.92 < r/d.r < 1.08):
                    aligned = replace(d, cx=cx, cy=cy, r=r, disc=None)
                    label = L.inspect(rgb, aligned, self.labels)
                    if label is not None:
                        return aligned, label
        return d, None

    def _inspect_label(self, rgb):
        h, w = rgb.shape[:2]
        if self.dial is not None and self.shape == (h, w):
            return self._probe_label(rgb, self.dial)
        for side, (fx, fy, fr) in W.GAUGE_PRIORS:
            if self.side is not None and self.side != side:
                continue
            d = W.Dial(W.KIND_GAUGE, fx*w, fy*h, fr*w, anchored_by="unit-" + side)
            d, label = self._probe_label(rgb, d)
            if label is not None:
                return d, label
        return None, None

    def recognize(self, rgb) -> dict:
        t0 = time.time()
        d, label = self._inspect_label(rgb) if self.labels is not None else (None, None)
        if self.mode == "hybrid" and label is not None and d is not self.dial:
            W._calibrate_disc(rgb, d)
            self.dial, self.shape = d, rgb.shape[:2]
        result = self._recognize(rgb, label if self.mode == "hybrid" else None)
        result.update(reader_mode=self.mode, angle_mode=self.angle_mode, lock_event=self.lock_event,
                      speed_locked=self.locked is not None and not result.get("no_wind"))
        if self.mode == "shadow":
            result["label"] = label
            result["label_diff"] = ((label is not None) != (result.get("dial") is not None)
                                    or (label is not None and label.value != result.get("raw_speed")))
        result["latency_ms"] = (time.time() - t0) * 1000.0
        return result

    def _miss(self, reason=""):
        if reason:
            self.bad += 1
            if self.bad >= RELOCATE_BAD:
                self.dial, self.side, self.bad = None, None, 0
                self.ema = self.shown = None
                if self.args.verbose:
                    print(f"\n[定位] {reason} → 丢弃缓存，重新定位")
        self._wind_gone()
        return dict(ok=False, message="未找到风盘")

    def _recognize(self, rgb, label) -> dict:
        self.lock_event = self.lock_mismatch = ""
        if self.dial is None or self.shape != rgb.shape[:2]:
            now = time.time()
            if now - self.last_locate_t < RELOCATE_S:
                return self._miss()
            self.last_locate_t = now
            if not self.locate(rgb):
                return self._miss()
            if self.mode == "hybrid":
                label = L.inspect(rgb, self.dial, self.labels)
        d = self.dial
        verified = label is not None if self.mode == "hybrid" else W.gauge_verified(rgb, d)
        if not verified:
            return self._miss("风盘对不上")
        self.dial_t = time.time()
        fr = W.read_wind(rgb, d, ocr_state=self.ocr, label=label, angle_mode=self.angle_mode)
        if fr.ok:
            self.bad = 0
            if self.side is None and fr.speed is not None:
                self.side = "右" if d.cx >= rgb.shape[1]/2 else "左"
        else:
            self._miss("连续读不出来")
        raw = dict(raw_speed=fr.speed, raw_theta=fr.theta, ocr=fr.ocr, label=label,
                   read_mode=fr.read_mode, band_source=fr.band_source, dial=d)
        self.no_wind = fr.no_wind
        if fr.no_wind:
            self.value_run, self.value_seen, self.break_run = 0, None, 0
            self.zero_run += 1
            if self.zero_run == 2:
                if self.locked is not None:
                    self.lock_event = f"连续两帧无风，解锁原风速 {self.locked:g} m/s"
                self._unlock()
            return dict(raw, ok=True, no_wind=True, speed=0., message=fr.message)
        self.zero_run = 0
        if not fr.ok:
            return dict(raw, ok=False, message=fr.message or "风速未识别（等待下一次读取）",
                        speed=fr.speed)
        self._update_lock(fr)
        if self.locked is not None:
            fr.speed, fr.speed_note, fr.speed_range = self.locked, "", None
        elif self.choice_options:
            fr.speed = float(self.choice_options[0][0])
            fr.speed_note, fr.speed_range = "?", None
        theta = self._flip_guard(fr.theta, fr.arrow.conf if fr.arrow else 1.0)
        theta = self._steady_theta(theta)
        wind = W.wind_metrics(fr.speed, theta)
        self._hold_dir(wind)
        return dict(raw, ok=True, speed=fr.speed, phi=fr.phi, k=fr.k, theta=theta, wind=wind,
                    arrow=fr.arrow, arrow_band=fr.arrow_band, cands=fr.cands,
                    speed_note=fr.speed_note, speed_range=fr.speed_range,
                    lock_mismatch=self.lock_mismatch, need_choice=bool(self.choice_options),
                    choice_options=self.choice_options or [], choice_hint=self.choice_hint)

    def _steady_theta(self, theta: float) -> float:
        if self.ema is None:
            self.ema = self.shown = theta
            return theta
        delta = (theta - self.ema + 180.) % 360. - 180.
        jump = abs(delta) > SMOOTH_JUMP
        self.turn_run = self.turn_run + 1 if jump else 0
        if self.turn_run >= TURN_RUN:
            self.ema = self.shown = theta
            return theta
        if jump:
            return self.shown
        self.ema = (self.ema + SMOOTH_A * delta) % 360.
        if W._ang_gap(self.ema, self.shown) > SMOOTH_STEP:
            self.shown = self.ema
        return self.shown

    def _hold_dir(self, wind: dict):
        for key in ("lateral", "longitudinal"):
            val = wind.get(key + "_abs")
            if val is None:
                continue
            direction = key + "_dir"
            if val < HYST and direction in self.last_dir:
                wind[direction] = self.last_dir[direction]
            self.last_dir[direction] = wind[direction]
            wind[key + "_text"] = f"{val:.2f} m/s {wind[direction]}"

    def _flip_guard(self, theta: float, conf: float) -> float:
        prev = self.last_theta
        if prev is not None and conf < FLIP_CONF and W._ang_gap(theta, prev) > 120:
            self.flip_run += 1
            if self.flip_run < FLIP_RUN:
                theta = (theta + 180.) % 360.
        else:
            self.flip_run = 0
        self.last_theta = theta
        return theta

def _num(v, fmt: str = "g", dash: str = "—") -> str:
    try:
        return format(float(v), fmt)
    except (TypeError, ValueError):
        return dash

def _deg(v) -> str:
    return "—" if v is None else f"{float(v):.1f}°"

def candidates_text(cands, limit, sep):
    return sep.join(f"{v}{'' if strong else '~'}({_num(s, '.2f')},{n or '无档'})"
                    for v, s, strong, n in cands[:limit])

def speed_text(st, unknown="?"):
    speed, rng = st.get("speed"), st.get("speed_range")
    if speed is None:
        return f"{rng[0]}-{rng[1]}" if rng else unknown
    return f"{speed:g}" + ("?" if st.get("speed_note") else "")

def line_for(st: dict) -> str:
    if st.get("no_wind"):
        return "风速 0 m/s —— 无风，跳过计算（等风速变化）"
    if not st.get("ok"):
        sp = st.get("speed")
        tail = f"（风速 {sp:g} m/s）" if sp is not None else ""
        return f"{st.get('message', '识别中…')}{tail}"
    w = st["wind"]
    angle = f"夹角 {_deg(w.get('theta_deg'))}"
    if st.get("speed") is None and st.get("speed_range"):
        return f"风速 {speed_text(st)} m/s（数字未读出，按箭头颜色档显示）| {angle} | 横向/纵向算不了"
    if "lateral_abs" not in w:
        return f"{angle} | 横向/纵向算不了（风速未定）"
    return (f"风 {_num(w.get('speed'))} m/s | {angle} | 横向 {w['lateral_abs']:.2f} {w['lateral_dir']} | "
            f"纵向 {w['longitudinal_abs']:.2f} {w['longitudinal_dir']}")

def print_test_report(st: dict, rgb) -> None:
    sep = "=" * 60
    print(f"\n{sep}\n单次识别测试（-t / --test）\n{sep}\n帧尺寸  {rgb.shape[1]}×{rgb.shape[0]}")
    d = st.get("dial")
    if d:
        print(f"风盘  中心=({d.cx:.0f},{d.cy:.0f})  半径={d.r:.0f}px  k={d.k:.3f}")
    if st.get("no_wind") or not st.get("ok"):
        print("结果 ", line_for(st))
        ocr = st.get("ocr") or {}
        if ocr.get("raw"):
            print(f"读数字  {ocr['raw']}  选框={ocr.get('box')}")
        if not d and not st.get("ok"):
            print("请切到瞄准画面，确保左上角或右上角有风盘，再试一次。")
    else:
        w = st["wind"]
        speed = speed_text(st, "")
        suffix = "（按箭头颜色档显示）" if st.get("speed_range") else ""
        print("风速 ", f"{speed} m/s{suffix}" if speed else "未读出（方向照给）")
        if st.get("cands"):
            print("数字候选 ", candidates_text(st["cands"], 5, "  "))
        c = getattr(st.get("arrow"), "comparison", None)
        if c:
            print(f"测角对照  原法 {_deg(c.legacy)} 主轴 {_deg(c.axis)} "
                  f"差 {_deg(c.gap)} 采用 {c.used} {c.reason}")
        print(f"画面夹角 φ  {st['phi']:.1f}°（俯视压缩 k={st['k']:.3f}）")
        print(f"风向夹角 θ  {_deg(w.get('theta_deg'))}  {w.get('compass', '—')}"
              f"（cos={_num(w.get('cos'), '.4f')}  sin={_num(w.get('sin'), '.4f')}）")
        if "lateral_abs" in w:
            print(f"横向风速  {w['lateral_text']}\n纵向风速  {w['longitudinal_text']}")
        else:
            print("风速未定，横向和纵向分量未知")
        print(f"耗时  {st.get('latency_ms', 0):.0f} ms")
    print(sep)

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OBS 直播风向识别，默认持续抓帧",
        epilog='示例  python3 obs_live_wind_reader.py -t --obs-source "视频采集设备"')
    p.add_argument("-t", "--test", action="store_true", help="识别一帧，打印详情并退出")
    p.add_argument("-v", "--verbose", action="store_true", help="打印定位、耗时等细节")
    p.add_argument("--obs-source", help="OBS 源名（默认按采集设备类型自动识别）")
    return p

def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        src = make_source(args.obs_source)
    except Exception as exc:
        print(f"✗ 取帧失败：{exc}")
        print("  排查：OBS → 工具 → WebSocket 服务器设置 → 勾选「启用 WebSocket 服务器」")
        print("        （端口/密码自动读 OBS 配置；源可自动识别，或用 --obs-source 指定）")
        return 2
    rec = Recognizer(args)
    if args.test:
        print("[测试] 抓取一帧…")
        for _ in range(5):
            rgb = src.read()
            if rgb is not None:
                break
            time.sleep(0.3)
        src.close()
        if rgb is None:
            print(f"✗ 抓不到画面：{src.last_error or 'OBS 没给出原因'}")
            print("  排查：OBS 里该源在不在当前场景、有没有输出画面")
            return 2
        st = rec.recognize(rgb)
        print_test_report(st, rgb)
        return 0 if st.get("ok") else 3
    min_dt = 1.0 / FPS
    print(f"[识别] 按 {FPS:g} 次/秒  （Ctrl-C 退出）")
    frames = ok_frames = 0
    t_start = last_print = last_rec = time.time()
    try:
        while True:
            now = time.time()
            wait = last_rec + min_dt - now
            if wait > 0:
                time.sleep(min(wait, .02))
                continue
            last_rec = now
            rgb = src.read()
            if rgb is None:
                rec._wind_gone()
                if src.dead:
                    src.close()
                    while True:
                        try:
                            src = make_source(args.obs_source)
                            break
                        except Exception as exc:
                            print(f"\n⚠ 重连失败：{exc}（3 秒后再试，Ctrl-C 退出）")
                            time.sleep(3.0)
                    continue
                time.sleep(0.02)
                continue
            frames += 1
            st = rec.recognize(rgb)
            if args.verbose:
                print(f"\n[帧{frames}] 耗时={st.get('latency_ms', 0):.0f}ms")
            ok_frames += bool(st.get("ok"))
            if now - last_print >= 0.2:
                last_print = now
                fps = frames / max(now - t_start, 1e-6)
                print(f"\r[{fps:5.1f} 次/秒] {line_for(st)}", end=" "*6, flush=True)
    except KeyboardInterrupt:
        print()
    finally:
        src.close()
        dt = max(time.time() - t_start, 1e-6)
        print(f"\n[汇总] 取帧 {frames} 帧 / 识别 {frames} 次（成功 {ok_frames} 次）/ "
              f"平均 {frames / dt:.1f} 次每秒 / 用时 {dt:.1f}s")
        sys.stdout.flush()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
