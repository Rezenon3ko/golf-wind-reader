#!/usr/bin/env python3
"""从 OBS 取帧，管理风速锁定与角度平滑。用 -t 测试单帧，-v 输出定位细节。"""
from __future__ import annotations
import argparse, base64, io, json, os, socket, sys, time
from contextlib import suppress
from pathlib import Path
from statistics import median
import numpy as np
from PIL import Image

try: from pybase64 import b64decode as _decode_screenshot
except ImportError: _decode_screenshot = base64.b64decode
try: import simplejpeg
except ImportError: simplejpeg = None  # 旧源码环境可继续用 Pillow 取帧。
import wind_reader as W
import speed_labels as L
from version import APP_NAME

def _safe_stdio() -> None:
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8", errors="replace"))
            continue
        with suppress(Exception): stream.reconfigure(errors="replace")

_safe_stdio()

def _setting(name, default, low, high):
    try: return max(low, min(high, type(default)(os.getenv(name, ""))))
    except ValueError: return default

FPS, QUALITY_ENV = _setting("NSS_FPS", 10.0, 1., 10.), "NSS_JPG_QUALITY"
QUALITY = _setting(QUALITY_ENV, 90, 50, 100)

def _frames(seconds): return max(1, round(seconds * FPS))

class FrameClock:
    """按单调时钟定时。前一帧处理结束后才请求下一帧，卡顿后不补发。"""
    def __init__(self, fps=FPS): self.period, self.deadline = 1. / fps, None

    def delay(self, now):
        if self.deadline is None or now - self.deadline > self.period / 4: self.deadline = now
        delay = max(0., self.deadline - now)
        self.deadline += self.period
        return delay

OBS_HOST, REQ_TIMEOUT, WIDTH, HEIGHT = "127.0.0.1", 3, 1920, 1080
CAPTURE_INPUT_KINDS = ("dshow_input", "av_capture_input",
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
        if folder and (Path(folder) / "glyph_bank.npz").exists(): return str(Path(folder) / "glyph_bank.npz")
    return str(here / "glyph_bank.npz")

GLYPH_BANK = _glyph_bank_path()
RELOCATE_S, RECONNECT_FAILS, CONFIRM_SECONDS = 1.5, 3, 3.
CONFIRM_FRAMES = _frames(CONFIRM_SECONDS)
LOCK_VALUE_RUN = LOCK_BREAK_RUN = CONFIRM_FRAMES
BASELINE_FPS, HYST = 6., 0.05
WIND_MEASURE_S, LOCK_MIN_VOTES = 3.0, max(2, _frames(0.5))
LOCK_EARLY_VOTES, LOCK_EARLY_SPAN_S, LOCK_EARLY_CONF, LOCK_EARLY_RATIO, MEASURE_GAP_S = 4, .6, .82, .80, 2.5
WIND_UNLOCK_S, CHOICE_CONF, CHOICE_RATIO, CHOICE_MAX, CHOICE_TIMEOUT_S = 30.0, .80, .65, 5, 5.
LOCK_VALUE_CONF, FLIP_CONF, FLIP_RUN, SMOOTH_A = 0.82, 0.6, _frames(1.5), 1.0 - (1.0 - 0.25) ** (2.0 / FPS)
SMOOTH_JUMP, TURN_RUN = 10.0 / min(FPS, BASELINE_FPS), max(2, _frames(1.0))
FINE_RANGE = .7       # 这个范围内用两种测角的相对变化区分微调和抖动
FINE_NOISE = .065     # 小于显示的 0.1° 步长，过滤静止时的压缩噪声
FINE_AGREEMENT, TRACK_MAX_STEP, TRACK_MAX_GAP = .22, 45., 2.
STILL_SPAN = .4       # 辅助角短时间内的最大摆幅
STILL_RELEASE = .13   # 连续移动超过此值后恢复跟随

def _sustained(count, start, now):
    """正常帧率下确认 3 秒。OBS 慢帧时，至少保留原 6 Hz 所需的连续证据。"""
    return count >= CONFIRM_FRAMES or (count >= CONFIRM_SECONDS * BASELINE_FPS
        and now - start >= CONFIRM_SECONDS - 1. / BASELINE_FPS)

def check_runtime() -> None:
    """实际运行 JPEG 解码和备用定位，避免成品遗漏二进制模块或延迟导入。"""
    if simplejpeg is None and getattr(sys, "frozen", False): raise RuntimeError("未打包 JPEG 快速解码器")
    sample = io.BytesIO()
    Image.fromarray(np.arange(12*16*3, dtype=np.uint8).reshape(12, 16, 3)).save(sample, "JPEG")
    encoded = base64.b64encode(sample.getvalue())
    if _decode_screenshot(memoryview(encoded)) != sample.getvalue(): raise RuntimeError("截图 Base64 解码自检失败")
    decoder = _FrameDecoder()
    actual = decoder.decode(sample.getvalue())
    with Image.open(sample) as image:
        if not np.array_equal(actual, np.asarray(image)): raise RuntimeError("JPEG 解码结果与原版不一致")
    if simplejpeg is not None and not np.shares_memory(actual, decoder.pixels):
        raise RuntimeError("JPEG 解码缓冲区自检失败")
    t = np.linspace(0., 2*np.pi, 60, endpoint=False)
    points = np.column_stack((80 + 60*np.cos(t), 80 + 48*np.sin(t)))
    fit = W._fit_disc_ransac(points, tol=1.5, iters=12)
    if fit is None or abs(fit["k"] - .8) > .01: raise RuntimeError("备用风盘定位自检失败")
    state = _load_glyphs()
    count = sum(map(len, state.bank.values()))
    if count != 10 or state.nssr is not state.bank or W.glyph_bank_digits(state) != "0123456789":
        raise RuntimeError("NSS 和 NSSR 必须共用 0–9 各一个字形的模板库")
    for digit, (glyph,) in state.bank.items():
        _, _, best, _, uncertain = W._rank_glyph(glyph, state.bank)
        if best != digit or uncertain: raise RuntimeError(f"字形 {digit} 自检失败")
    labels = _load_labels()
    if labels is None or labels.nssr is None: raise RuntimeError("整值库自检失败")
    # 实际运行新方案的数值求解和模板加载，及早发现打包依赖遗漏。
    for is_nssr, bank in ((False, labels), (True, labels.nssr)):
        if bank.words is None or bank.words.shape != (16, 16, 72): raise RuntimeError("整行模板自检失败")
        d = W.Dial(W.KIND_GAUGE, 150, 150, 116.7 if is_nssr else 115.2,
                   W.NSSR_K if is_nssr else W.DEFAULT_K, nssr=is_nssr)
        y, x = np.ogrid[:300, :300]
        u, v = abs(y - (104 if is_nssr else 101)) / d.k, x - 150
        neck, half = 0 if is_nssr else 9, 46 if is_nssr else 50
        shaft, head = (v >= -half) & (v < neck) & (u < 11), (v >= neck) & (u < .67*(half-v))
        rgb = np.zeros((300, 300, 3), np.uint8)
        rgb[shaft | head] = (50, 225, 245)
        result = W.read_wind(rgb, d, speed=3, do_ocr=False, angle_mode="contour")
        if not result.ok or result.arrow.pose is None or W._ang_gap(result.theta, 90.) > 1.:
            raise RuntimeError("七边拟合自检失败")

def _obs_ws_config_paths() -> list[str]:
    home = Path.home()
    if sys.platform == "darwin": base = home / "Library/Application Support"
    elif sys.platform.startswith("win"): base = Path(os.getenv("APPDATA") or home / "AppData/Roaming")
    else: base = Path(os.getenv("XDG_CONFIG_HOME") or home / ".config")
    return [str(d / "obs-studio/plugin_config/obs-websocket/config.json")
            for d in (base, Path.cwd() / "config", home)]

def _obs_ws_defaults() -> dict:
    cfg = {"host": os.getenv("NSS_OBS_HOST") or OBS_HOST, "port": 4455, "password": "", "from": "默认值"}
    for path in _obs_ws_config_paths():
        try: j = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError): continue
        if not isinstance(j, dict): continue
        with suppress(TypeError, ValueError): cfg["port"] = int(j.get("server_port") or cfg["port"])
        raw = str(j.get("server_password") or j.get("auth_password") or j.get("password") or "")
        cfg["password"] = raw
        with suppress(ValueError): cfg["password"] = base64.b64decode(raw, validate=True).decode()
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
    except (OSError, OverflowError): return f"TCP {host}:{port} 完全连不上，请检查 OBS WebSocket 开关和 NSS_OBS_PORT"

def _allow_local_direct() -> None:
    for key in ("no_proxy", "NO_PROXY"):
        cur = os.getenv(key, "").replace(" ", "").split(",")
        hosts = dict.fromkeys([*cur, "127.0.0.1", "localhost", "::1"])
        os.environ[key] = ",".join(filter(None, hosts))

def _use_native_utf8(ws) -> None:
    # obsws-python 通过 WebSocket.recv() 读取文本，组帧后必经 bytes.decode("utf-8")。
    # 仅省去本连接在 decode 前重复的逐字节 Python 扫描。关闭帧校验保持原样。
    frames = getattr(ws, "cont_frame", None)
    if hasattr(frames, "skip_utf8_validation"): frames.skip_utf8_validation = True

def _connect_client(host: str, port: int, password: str):
    import obsws_python as obs

    class _Client(obs.ReqClient):
        def __init__(self, **kw):
            try:
                super().__init__(**kw)
                _use_native_utf8(self.base_client.ws)
            except Exception:
                with suppress(Exception): self.base_client.ws.close()
                raise
    return _Client(host=host, port=port, password=password, timeout=REQ_TIMEOUT)

class _FrameDecoder:
    # 同步消费才能复用缓冲区，下一次 decode 会覆盖上一帧。
    """每个取帧线程独立持有一块 RGB 缓冲区，结果只在下一次 decode 前有效。"""
    pixels = None

    def decode(self, data):
        with Image.open(io.BytesIO(data)) as im:
            # 先通过 Pillow 的尺寸检查。非标准截图沿用原路径。
            if (simplejpeg is not None and im.format == "JPEG" and im.mode == "RGB"
                    and im.width * im.height <= WIDTH * HEIGHT):
                shape = im.height, im.width, 3
                if self.pixels is None or self.pixels.shape != shape: self.pixels = np.empty(shape, dtype=np.uint8)
                try:
                    # 禁用有损的快速逆变换和色度上采样，保持与 Pillow 的原像素一致。
                    return simplejpeg.decode_jpeg(data, colorspace="RGB", fastdct=False,
                                                  fastupsample=False, buffer=self.pixels)
                except ValueError: pass
            return np.asarray(im if im.mode == "RGB" else im.convert("RGB"))

class ObsWebSocketSource:
    name = "obs"

    def __init__(self, source=None, host=None, port=None, password=None, width=WIDTH, height=HEIGHT, fmt="jpg", quality=QUALITY):
        self.want_source, self.host, self.port, self.password = source, host, port, password
        self.width, self.height, self.fmt, self.quality = width, height, fmt, quality
        self.last_error = self.note = ""
        self.last_timing = (0., 0.)
        self._decoder, self.cli = _FrameDecoder(), None
        self._connect()

    def _connect(self):
        cfg = _obs_ws_defaults()
        self.host = self.host or cfg["host"]
        port = cfg["port"] if self.port is None else self.port
        password = cfg["password"] if self.password is None else self.password
        self.close()
        _allow_local_direct()
        try: self.cli = _connect_client(self.host, port, password)
        except ImportError as exc:
            raise RuntimeError("websocket 取帧需要 obsws-python：pip install obsws-python") from exc
        except Exception as exc:
            low, hint = str(exc).lower(), ""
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
                         f"（{self.host}:{port}，{'已带密码' if password else '无密码'}，配置来自 {cfg['from']}）")
            print(f"[取帧] {self.note}")
        except Exception:
            self.close()
            raise
        self.fails, self.dead = 0, False
    @staticmethod
    def _pick_source(source, inputs):
        if not inputs: return source or DEFAULT_SOURCES[0]
        kinds = {i["name"]:i.get("kind") or "" for i in inputs}
        detail = "、".join(f"{n}({k})" for n, k in kinds.items())
        if source:
            if source not in kinds and len(inputs) == 1:
                print(f"[提示] 未找到「{source}」，使用唯一的源「{inputs[0]['name']}」")
                source = inputs[0]["name"]
            if _is_audio_input(kinds.get(source)): raise RuntimeError(f"OBS 源「{source}」是音频源，请指定游戏画面。")
            if source not in kinds: print(f"[提示] OBS 里没有「{source}」，现有 {detail}")
            return source
        videos = [n for n, k in kinds.items() if not _is_audio_input(k)]
        if not videos: raise RuntimeError(f"OBS 里只有音频源：{detail}。请把游戏画面源加到当前场景。")
        caps = [n for n in videos if kinds[n].startswith(CAPTURE_INPUT_KINDS)]
        for name in DEFAULT_SOURCES:
            if name in (caps or videos): return name
        if len(caps) > 1: print("[提示] 发现多个视频源，取第一个：" + "、".join(caps))
        if not caps: print(f"[提示] 使用第一个非音频源「{videos[0]}」，现有 {detail}")
        return (caps or videos)[0]

    def _inputs(self):
        try:
            return [dict(name=i["inputName"], kind=i.get("inputKind", ""))
                    for i in self.cli.get_input_list().inputs if i.get("inputName")]
        except Exception: return []

    def _screenshot(self):
        if not hasattr(self.cli, "send"):
            return self.cli.get_source_screenshot(self.source, self.fmt, self.width, self.height, self.quality).image_data
        # 原始字典避免 SDK 为每帧创建一个含大块 Base64 的临时类。
        args = dict(sourceName=self.source, imageFormat=self.fmt, imageWidth=self.width,
                    imageHeight=self.height, imageCompressionQuality=self.quality)
        return self.cli.send("GetSourceScreenshot", args, raw=True).get("imageData", "")

    def read(self, *, reuse=False):
        """默认返回独立帧。同步识别可选择复用，须在下一次 read 前用完该帧。"""
        t0 = time.time()
        try: data = self._screenshot()
        except Exception as exc: return self._fail(str(exc))
        t1 = time.time()
        try:
            start = data.index(",")+1 if data.startswith("data:") else 0
            encoded = memoryview(data.encode("ascii"))[start:]
            del data
            rgb = (self._decoder if reuse else _FrameDecoder()).decode(_decode_screenshot(encoded))
        except Exception: return self._fail("画面解码失败（JPEG 数据异常）")
        self.last_timing, self.fails = (t1-t0, time.time()-t1), 0
        return rgb

    def _fail(self, why: str):
        self.last_error = why
        self.fails += 1
        if self.fails >= RECONNECT_FAILS: self.dead = True
        print(f"\n⚠ 取帧失败（第 {self.fails} 次）：{why}")
        time.sleep(0.2)

    def status_message(self) -> str:
        why = (self.last_error or "OBS 没给出原因").replace("\n", " ")
        return f"取不到画面：{why}"

    def close(self) -> None:
        cli, self.cli = self.cli, None
        with suppress(Exception): cli.disconnect()

def make_source(source=None): return ObsWebSocketSource(source)

def frames(src, rec, clock, wait):
    # 终端和窗口按相同时钟取帧。失败也必须推进丢盘计时，断线后的重连由调用方负责。
    try:
        while not wait(clock.delay(time.monotonic())):
            t0 = time.monotonic()
            rgb = src.read(reuse=True)
            if rgb is None: rec._wind_gone()
            yield rgb, time.monotonic()-t0
            if rgb is None and src.dead: return
    finally:
        with suppress(Exception): src.close()

def _load_labels(): return L.load(Path(GLYPH_BANK).with_name("speed_labels.npz"))

def _load_glyphs():
    state = W.OcrState()
    if not W.load_glyph_bank(GLYPH_BANK, state): raise RuntimeError(f"字形模板库缺失或损坏：{GLYPH_BANK}")
    return state

GAMES = {"nss": "NSS", "nssr": "NSSR"}

def add_game_option(parser): parser.add_argument("--game", type=str.lower, choices=GAMES, help="指定游戏，省略时在启动时选择")

class Recognizer:
    game, mode = "nss", "legacy"
    angle_mode, labels = "legacy", None

    def __init__(self, args):
        self.args, self.game = args, getattr(args, "game", None) or "nss"
        if self.game not in GAMES: raise ValueError(self.game)
        angle_mode = os.getenv("NSS_ANGLE_MODE", "contour").strip().lower()
        if angle_mode in ("shadow", "axis", "contour"): self.angle_mode = angle_mode
        mode = os.getenv("NSS_READER_MODE", "panel").strip().lower()
        if mode in ("shadow", "hybrid", "panel"):
            self.labels = _load_labels()
            if self.labels is not None: self.mode = mode
            else: print("[识别] 整值库缺失或损坏，回退 legacy")
        self.dial = self.shape = self.side = self.dial_t = None
        self.last_locate_t, self.no_wind = 0., False
        self.bad = self.zero_run = 0
        self.lock_event = ""
        self._unlock()
        self.ocr = _load_glyphs()
        print(f"[字形] 已载入 {GLYPH_BANK}（{sum(map(len,self.ocr.bank.values()))} 个模板，数字 {W.glyph_bank_digits(self.ocr)}）")

    def locate(self, rgb, *, prior_only=False) -> bool:
        dials = W.find_dials(rgb, verbose=self.args.verbose, side=self.side, prior_only=prior_only, game=self.game)
        if not dials: return False
        d = dials[0]
        self.dial, self.shape = d, rgb.shape[:2]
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
        self._clear_turn()
        self.last_dir = {}

    def _clear_turn(self):
        self.pairs, self.still = [], None
        self.preview_speed = self.pending_speed = self.pending_turn = self.fine_candidate = self.other_anchor = None
        self.flip_run = self.turn_run = 0

    def _break_streaks(self):
        self.zero_run = self.break_run = self.value_run = 0
        self.value_seen = None

    def _preview_speed(self, fr):
        # 只去掉未锁定、同色档的弱读数毛刺。原始候选和锁定投票不受影响。
        value, previous = fr.speed, self.preview_speed
        if (fr.speed_note and value and previous and value != previous
                and value != self.pending_speed and W.wind_color(value) == W.wind_color(previous)):
            self.pending_speed = value
            return previous
        self.preview_speed, self.pending_speed = value, None
        return value

    # 只给独立色档一致的严格读数投票。手动值始终优先于后续投票。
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
            if self.choice_options is None: self._vote(now, value, conf, eligible, getattr(fr, "speed_range", None))
            return
        locked, self.lock_mismatch = W.wind_color(self.locked), ""
        if band is not None and band != locked:
            self.value_run, self.value_seen = 0, None
            if not self.break_run: self.break_since = now
            self.break_run += 1
            self.lock_mismatch = (f"锁定 {self.locked:g} m/s（{W.band_name(locked)}档），箭头为"
                                  f"{W.band_name(band)}档，数字 {_num(fr.speed)}")
            if _sustained(self.break_run, self.break_since, now):
                self.lock_event = f"连续 {self.break_run} 拍读到{W.band_name(band)}档，解除 {self.locked:g} m/s 锁定"
                self._unlock()
            return
        self.break_run = 0
        if not eligible or abs(fr.speed - self.locked) <= 1e-9 or conf < LOCK_VALUE_CONF:
            self.value_run, self.value_seen = 0, None
            return
        if value != self.value_seen: self.value_run, self.value_seen, self.value_since = 0, value, now
        self.value_run += 1
        self.lock_mismatch = f"锁定 {self.locked:g} m/s，但连续 {self.value_run} 拍独立读到 {value} m/s（同档）"
        if _sustained(self.value_run, self.value_since, now) and self.choice_options is None:
            self._ask(now, [[int(self.locked), 0., 0], [value, 0., 0]], f"锁定 {self.locked:g}，读数一直 {value} —— 选哪个？")
    def _ask(self, now, values, hint):
        self.choice_options, self.ask_since, self.choice_hint = values, now, hint

    def _vote(self, now, value, conf, eligible, speed_range):
        if self.measure_t0 is None: self.measure_t0 = now
        if value is not None:
            for table in ((self.candidates, self.votes) if eligible else (self.candidates,)):
                n, total = table.get(value, (0, 0.))
                table[value] = [n+1, total+conf]
            if eligible: self.vote_span.setdefault(value, [now, now])[1] = now
        full = now - self.measure_t0 >= WIND_MEASURE_S
        ranked = sorted(self.votes.items(), key=lambda kv: (-kv[1][1], -kv[1][0]))
        if ranked:
            v, (n, score) = ranked[0]
            second = ranked[1][1][1] if len(ranked) > 1 else 0.
            ratio = score / max(score + second, 1e-9)
            start, end = self.vote_span.get(v, (0., 0.))
            early = n >= LOCK_EARLY_VOTES and end-start >= LOCK_EARLY_SPAN_S
            floor, share = (CHOICE_CONF, CHOICE_RATIO) if full else (LOCK_EARLY_CONF, LOCK_EARLY_RATIO)
            if n >= LOCK_MIN_VOTES and (full or early) and score/n >= floor and ratio >= share:
                self.locked, event = float(v), "锁定" if full else "早锁"
                self.lock_event = f"风速{event} {v} m/s（{n} 张严格票，平均分 {score/n:.2f}）"
                return
        if not full: return
        options = sorted(self.candidates.items(), key=lambda kv: -kv[1][1])
        values = [[k, round(total/n, 2), n] for k, (n, total) in options]
        if speed_range:
            lo, hi = speed_range
            values.extend([k, 0., 0] for k in range(lo, hi+1) if k not in self.candidates)
        if values: self._ask(now, values[:CHOICE_MAX], "风速拿不准" if options else "数字没读出，请确认风速")

    def _expand_choice_if_timeout(self, now: float):
        if self.choice_options is None or self.choice_all: return
        if now - (self.ask_since if self.ask_since is not None else now) < CHOICE_TIMEOUT_S: return
        self.choice_options, self.choice_all = [[v, 0.0, 0] for v in range(1, W.MAX_WIND + 1)], True
        self.choice_hint = "拿不准，全部档位都列出来了"
    def choose(self, value) -> None: self._choice = int(round(float(value)))

    def _clear_choice(self):
        self._choice = self.choice_options = self.ask_since = None
        self.choice_hint, self.choice_all = "", False

    def _clear_votes(self):
        self.votes, self.vote_span, self.candidates = {}, {}, {}
        self.measure_t0 = self.value_seen = None
        self.value_run = 0
        self._clear_choice()

    def _unlock(self):
        self.locked, self.break_run = None, 0
        self.lock_mismatch = ""
        self._clear_votes()
        self._reset_angle_state()

    def _wind_gone(self):
        now = time.time()
        self._break_streaks()
        self._clear_turn()
        if self.dial_t is None:
            self.dial_t = now
            return
        gone = now - self.dial_t
        if self.locked is None and gone > MEASURE_GAP_S and self.measure_t0 is not None: self._clear_votes()
        if gone <= WIND_UNLOCK_S: return
        self.dial_t = now
        if self.locked is not None: self.lock_event = (f"风向盘消失 {gone:.0f}s（>{WIND_UNLOCK_S:g}s）" f"⇒ 判定进入下一洞，解锁风速")
        self._unlock()

    def _inspect_label(self, rgb):
        if self.labels is None: return None, None
        if self.mode == "panel": return W.register_panel(rgb, self.labels, self.game, self.side)
        cached = self.dial if self.shape == rgb.shape[:2] else None
        choices = (cached,) if cached else W.prior_dials(rgb, self.side, nssr=self.game == "nssr")
        for d in choices:
            if label := L.inspect(rgb, d, self.labels): return d, label
            if cached or not d.nssr:
                aligned = W.align_ring(rgb, d)
                if aligned and (label := L.inspect(rgb, aligned, self.labels)): return aligned, label
        return cached, None

    def recognize(self, rgb):
        t0 = time.time()
        d, label = self._inspect_label(rgb)
        if label and self.mode in ("panel", "hybrid"):
            if self.mode == "panel": self.side = "右" if d.cx >= rgb.shape[1]/2 else "左"
            elif d is not self.dial: W._calibrate_disc(rgb, d)
            self.dial, self.shape = d, rgb.shape[:2]
        result = self._recognize(rgb, None if self.mode == "shadow" else label)
        if self.mode == "shadow":
            actual = result.get("dial")
            if actual and (not d or (actual.cx, actual.cy, actual.r) != (d.cx, d.cy, d.r)):
                label = L.inspect(rgb, actual, self.labels)
            result["label"] = label
            result["label_diff"] = bool(actual) != bool(label) or bool(label and label.value != result.get("raw_speed"))
        result.update(game=self.game, reader_mode=self.mode, angle_mode=self.angle_mode, lock_event=self.lock_event,
                      speed_locked=self.locked is not None and not result.get("no_wind"), latency_ms=(time.time()-t0)*1000)
        return result

    def _miss(self, reason=""):
        if reason:
            now = time.time()
            if not self.bad: self.bad_since = now
            self.bad += 1
            if _sustained(self.bad, self.bad_since, now):
                self.dial, self.side, self.bad = None, None, 0
                self._reset_angle_state()
                if self.args.verbose: print(f"\n[定位] {reason} → 丢弃缓存，重新定位")
        self._wind_gone()
        return dict(ok=False, message="未找到风盘")

    def _recognize(self, rgb, label) -> dict:
        self.lock_event = self.lock_mismatch = ""
        cached = self.dial is not None and self.shape == rgb.shape[:2]
        if not cached:
            now = time.time()
            # 只限制整帧搜索的频率。风盘重新出现时，两个角落每帧都可验证。
            prior_only = now - self.last_locate_t < RELOCATE_S
            if not prior_only: self.last_locate_t = now
            if not self.locate(rgb, prior_only=prior_only): return self._miss()
            if self.mode == "hybrid": label = L.inspect(rgb, self.dial, self.labels)
        d = self.dial
        # 新定位的风盘已经逐项验证。缓存失效时只复查两个角落，不等整帧搜索冷却。
        if self.mode == "hybrid":
            if label is None: return self._miss("风盘对不上")
        elif cached and label is None and not W.gauge_verified(rgb, d):
            nearby = W.find_dials(rgb, prior_only=True, game=self.game)
            if not nearby: return self._miss("风盘对不上")
            self.dial = d = nearby[0]
            self.side = None
        self.dial_t = time.time()
        fr = W.read_wind(rgb, d, ocr_state=self.ocr, label=label, angle_mode=self.angle_mode)
        if fr.ok:
            self.bad = 0
            if self.side is None and fr.speed is not None: self.side = "右" if d.cx >= rgb.shape[1]/2 else "左"
        else: self._miss("连续读不出来")
        raw = dict(raw_speed=fr.speed, raw_theta=fr.theta, ocr=fr.ocr, label=label,
                   read_mode=fr.read_mode, band_source=fr.band_source, dial=d)
        self.no_wind = fr.no_wind
        if fr.no_wind:
            self.value_run, self.value_seen, self.break_run = 0, None, 0
            self._clear_turn()
            self.zero_run += 1
            if self.zero_run == 2:
                if self.locked is not None: self.lock_event = f"连续两帧无风，解锁原风速 {self.locked:g} m/s"
                self._unlock()
            return dict(raw, ok=True, no_wind=True, speed=0., message=fr.message)
        self.zero_run = 0
        if not fr.ok: return dict(raw, ok=False, message=fr.message or "风速未识别（等待下一次读取）", speed=fr.speed)
        self._update_lock(fr)
        if self.locked is not None: fr.speed, fr.speed_note, fr.speed_range = self.locked, "", None
        elif self.choice_options:
            fr.speed = float(self.choice_options[0][0])
            fr.speed_note, fr.speed_range = "?", None
        else: fr.speed = self._preview_speed(fr)
        theta = self._flip_guard(fr.theta, fr.arrow.conf if fr.arrow else 1.)
        other, trusted = None, False
        if self._angle_confirmed(fr, max_gap=5.):
            c = fr.arrow.pose or fr.arrow.comparison
            other = c.guide if fr.arrow.pose else c.legacy if c.used == "axis" else c.axis
            trusted = c.gap <= TRACK_MAX_GAP
        theta = self._steady_theta(theta, trusted=trusted, other=other)
        wind = W.wind_metrics(fr.speed, theta)
        self._hold_dir(wind, trusted=trusted)
        return dict(raw, ok=True, speed=fr.speed, phi=fr.phi, k=fr.k, theta=theta, wind=wind,
                    arrow=fr.arrow, arrow_band=fr.arrow_band, cands=fr.cands,
                    speed_note=fr.speed_note, speed_range=fr.speed_range,
                    lock_mismatch=self.lock_mismatch, need_choice=bool(self.choice_options),
                    choice_options=self.choice_options or [], choice_hint=self.choice_hint)
    @staticmethod
    def _angle_confirmed(fr: W.FrameReading, max_gap=TRACK_MAX_GAP) -> bool:
        arrow = fr.arrow
        if not arrow or arrow.relaxed or fr.band_source != "strict" or arrow.conf < .85: return False
        if arrow.pose: return arrow.pose.gap is not None and arrow.pose.gap <= max_gap
        c = arrow.comparison
        return bool(c and c.weighted and not c.reason and c.axis_conf >= .8
                    and c.gap is not None and c.gap <= max_gap)

    # 静止时比较两路的相对位移，不把辅助角固定偏差带入最终读数。
    def _filter_pair(self, theta, other):
        """只在辅助测角稳定、两路变化不一致时抑制尖峰。用环形差值处理跨零。"""
        pairs = self.pairs
        if other is None or (pairs and W._ang_gap(other, pairs[-1][1]) > STILL_SPAN):
            pairs.clear()
            self.still = None
        if other is None: return theta
        pairs.append((theta, other))
        del pairs[:-11]
        if len(pairs) < 2: return theta
        recent = pairs[-5:]
        primary = [W.signed_angle(t - theta) for t, _ in recent]
        guide, span = [W.signed_angle(a - other) for _, a in recent], max(primary) - min(primary)
        spread, axis = max(guide) - min(guide), (other + median(guide[-3:])) % 360.
        if self.still is not None:
            base, anchor = self.still
            # 两路重新稳定后，允许一次 0.1° 的小幅调整解除保持。
            release = FINE_NOISE if max(span, spread) < .1 else STILL_RELEASE
            if spread > STILL_SPAN or W._ang_gap(axis, anchor) > release:
                self.still = None
                pairs[:] = pairs[-1:]
                return theta
            # 初始几帧可能都偏向一侧。多数样本持续偏离时才校正，避免锁死首帧误差。
            if len(pairs) == 11:
                offsets = sorted(W.signed_angle(t - base) for t, _ in pairs)
                if offsets[3] > .25 or offsets[-4] < -.25:
                    base = (base + offsets[5]) % 360.
                    self.still = base, anchor
            return base
        if spread > STILL_SPAN: return theta
        # 对于小幅往返，观察两次反向，再区分静止噪声与有意微调。
        steps = [b-a for a, b in zip(primary, primary[1:])]
        reversals = sum(x*y < 0 for x, y in zip(steps, steps[1:]))
        if span > spread + .3:
            if len(pairs) < 3: return self.shown
            theta = (theta + median(primary)) % 360.
            self.still = theta, axis
        elif max(span, spread) <= .25 and reversals >= 2:
            theta = self.shown
            self.still = theta, axis
        return theta

    def _fine_theta(self, step, other, candidate, trusted):
        if other is not None and self.other_anchor is not None:
            second = W.signed_angle(other - self.other_anchor)
            if (step * second > 0 and abs(step) >= .02 and abs(second) >= .04
                    and abs(step - second) <= FINE_AGREEMENT):
                change = (step + second) * .5
                if abs(change) >= FINE_NOISE: return (self.shown + change) % 360.
        # 只有单路支持时复核两帧。接近噪声或置信度低时多看一帧。
        # 比较基准始终是已显示角度，慢转不会逐帧被吞掉。
        if abs(step) >= FINE_NOISE:
            last, count = candidate or (0., 0)
            count = count + 1 if last * step > 0 and abs(last - step) <= FINE_RANGE/2 else 1
            if count >= (3 if not trusted or abs(step) < .14 else 2):
                return (self.shown + (last + step) * .5) % 360.
            self.fine_candidate = step, count
        return None

    # 可信的大幅转向需两帧同向确认，其余情况保留原防抖阈值。
    def _steady_theta(self, theta: float, *, trusted=False, other=None) -> float:
        """清晰的转向直接跟随实测角度。可疑大跳需复核，静止时仍平滑。"""
        theta = self._filter_pair(theta, other)
        if not trusted: other = None
        if self.ema is None:
            self.other_anchor = other
            self.ema = self.shown = theta
            return theta
        previous, self.pending_turn = self.pending_turn, None
        candidate, self.fine_candidate, delta = self.fine_candidate, None, W.signed_angle(theta - self.ema)
        step = W.signed_angle(theta - self.shown)
        if not trusted: self.other_anchor = None
        if abs(step) <= FINE_RANGE:
            self.turn_run, self.ema = 0, self.shown
            theta = self._fine_theta(step, other, candidate, trusted)
            if theta is None: return self.shown
        elif trusted:
            self.turn_run = 0
            if abs(step) > TRACK_MAX_STEP:
                self.pending_turn, self.other_anchor = theta, None
                if previous is None: return self.shown
                first, second = W.signed_angle(previous - self.shown), W.signed_angle(theta - previous)
                if abs(second) > TRACK_MAX_STEP and abs(second-first) > .35*abs(first): return self.shown
                self.pending_turn = None
        elif abs(delta) > SMOOTH_JUMP:
            # 颜色或轮廓不可靠时保留原来的连续确认规则。
            self.turn_run += 1
            if self.turn_run < TURN_RUN: return self.shown
        else:
            self.turn_run, self.ema = 0, (self.ema + SMOOTH_A * delta) % 360.
            if W._ang_gap(self.ema, self.shown) >= .2: self.shown = self.ema
            return self.shown
        self.other_anchor = other
        self.ema = self.shown = theta
        return theta

    def _hold_dir(self, wind: dict, *, trusted=False):
        for key in ("lateral", "longitudinal"):
            val = wind.get(key + "_abs")
            if val is None: continue
            direction = key + "_dir"
            if val < HYST and not trusted and direction in self.last_dir:
                wind[direction] = self.last_dir[direction]
            self.last_dir[direction] = wind[direction]
            wind[key + "_text"] = f"{val:.2f} m/s {wind[direction]}"

    def _flip_guard(self, theta: float, conf: float) -> float:
        # 未通过确认的异常帧不能作为下一帧判断尖尾的基准。
        prev = self.shown if self.shown is not None else self.last_theta
        if prev is not None and conf < FLIP_CONF and W._ang_gap(theta, prev) > 120:
            self.flip_run += 1
            if self.flip_run < FLIP_RUN: theta = (theta + 180.) % 360.
        else: self.flip_run = 0
        self.last_theta = theta
        return theta

def _num(v, fmt: str = "g", dash: str = "—") -> str:
    try: return format(float(v), fmt)
    except (TypeError, ValueError): return dash

def _deg(v) -> str: return "—" if v is None else f"{float(v):.1f}°"

def candidates_text(cands, limit, sep):
    return sep.join(f"{v}{'' if strong else '~'}({_num(s, '.2f')},{n or '无档'})"
                    for v, s, strong, n in cands[:limit])

def speed_text(st, unknown="?"):
    speed, rng = st.get("speed"), st.get("speed_range")
    if speed is None: return f"{rng[0]}-{rng[1]}" if rng else unknown
    return f"{speed:g}" + ("?" if st.get("speed_note") else "")

def line_for(st: dict) -> str:
    if st.get("no_wind"): return "风速 0 m/s —— 无风，跳过计算（等风速变化）"
    if not st.get("ok"):
        sp = st.get("speed")
        tail = f"（风速 {sp:g} m/s）" if sp is not None else ""
        return f"{st.get('message', '识别中…')}{tail}"
    w = st["wind"]
    angle = f"夹角 {_deg(w.get('theta_deg'))}"
    if st.get("speed") is None and st.get("speed_range"):
        return f"风速 {speed_text(st)} m/s（数字未读出，按箭头颜色档显示）| {angle} | 横向/纵向算不了"
    if "lateral_abs" not in w: return f"{angle} | 横向/纵向算不了（风速未定）"
    return (f"风 {_num(w.get('speed'))} m/s | {angle} | 横向 {w['lateral_abs']:.2f} {w['lateral_dir']} | "
            f"纵向 {w['longitudinal_abs']:.2f} {w['longitudinal_dir']}")

def print_test_report(st: dict, rgb) -> None:
    sep = "=" * 60
    print(f"\n{sep}\n单次识别测试（-t / --test）\n{sep}\n帧尺寸  {rgb.shape[1]}×{rgb.shape[0]}")
    d = st.get("dial")
    if d: print(f"风盘  中心=({d.cx:.0f},{d.cy:.0f})  半径={d.r:.0f}px  k={d.k:.3f}")
    if st.get("no_wind") or not st.get("ok"):
        print("结果 ", line_for(st))
        ocr = st.get("ocr") or {}
        if ocr.get("raw"): print(f"读数字  {ocr['raw']}  选框={ocr.get('box')}")
        if not d and not st.get("ok"): print("请切到瞄准画面，确保左上角或右上角有风盘，再试一次。")
    else:
        w, speed = st["wind"], speed_text(st, "")
        suffix = "（按箭头颜色档显示）" if st.get("speed_range") else ""
        print("风速 ", f"{speed} m/s{suffix}" if speed else "未读出（方向照给）")
        if st.get("cands"): print("数字候选 ", candidates_text(st["cands"], 5, "  "))
        pose = getattr(st.get("arrow"), "pose", None)
        if pose: print(f"七边拟合 {_deg(pose.theta)}  {pose.guide_name} {_deg(pose.guide)}  差 {_deg(pose.gap)}")
        c = getattr(st.get("arrow"), "comparison", None)
        if c: print(f"测角对照  原法 {_deg(c.legacy)} 主轴 {_deg(c.axis)} " f"差 {_deg(c.gap)} 采用 {c.used} {c.reason}")
        print(f"画面夹角 φ  {st['phi']:.1f}°（俯视压缩 k={st['k']:.3f}）")
        print(f"风向夹角 θ  {_deg(w.get('theta_deg'))}  {w.get('compass', '—')}"
              f"（cos={_num(w.get('cos'), '.4f')}  sin={_num(w.get('sin'), '.4f')}）")
        if "lateral_abs" in w: print(f"横向风速  {w['lateral_text']}\n纵向风速  {w['longitudinal_text']}")
        else: print("风速未定，横向和纵向分量未知")
        print(f"耗时  {st.get('latency_ms', 0):.0f} ms")
    print(sep)

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=f"{APP_NAME} · OBS 直播风向识别，默认持续抓帧",
        epilog='示例  python3 obs_live_wind_reader.py --game nss -t --obs-source "视频采集设备"')
    add_game_option(p)
    p.add_argument("-t", "--test", action="store_true", help="识别一帧，打印详情并退出")
    p.add_argument("-v", "--verbose", action="store_true", help="打印定位、耗时等细节")
    p.add_argument("--obs-source", help="OBS 源名（默认按采集设备类型自动识别）")
    return p

def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.game:
        if not sys.stdin or not sys.stdin.isatty(): parser.error("请用 --game nss 或 --game nssr 指定游戏")
        while args.game not in GAMES:
            try: choice = input("选择游戏 [1] NSS  [2] NSSR （回车退出）> ").strip().lower()
            except (EOFError, KeyboardInterrupt): return 0
            if not choice: return 0
            args.game = {"1": "nss", "2": "nssr"}.get(choice, choice)
    try: src = make_source(args.obs_source)
    except Exception as exc:
        print(f"✗ 取帧失败：{exc}，请检查 OBS WebSocket 服务器开关及 --obs-source")
        return 2
    rec = Recognizer(args)
    if args.test:
        print("[测试] 抓取一帧…")
        for _ in range(5):
            rgb = src.read()
            if rgb is not None: break
            time.sleep(0.3)
        src.close()
        if rgb is None:
            print(f"✗ 抓不到画面：{src.last_error or 'OBS 没给出原因'}")
            print("  排查：OBS 里该源在不在当前场景、有没有输出画面")
            return 2
        st = rec.recognize(rgb)
        print("游戏", GAMES.get(st.get("game"), "未定位"))
        print_test_report(st, rgb)
        return 0 if st.get("ok") else 3
    clock = FrameClock()
    print(f"[识别] 按 {FPS:g} 次/秒  （Ctrl-C 退出）")
    count = success = 0
    started = last = time.monotonic()
    try:
        while True:
            for rgb, _ in frames(src, rec, clock, time.sleep):
                if rgb is None:
                    if not src.dead: time.sleep(.02)
                    continue
                count += 1
                st = rec.recognize(rgb)
                success += bool(st.get("ok"))
                if args.verbose: print(f"\n[帧{count}] 耗时={st['latency_ms']:.0f}ms")
                now = time.monotonic()
                if now-last >= .2:
                    last, rate = now, count/max(now-started, 1e-6)
                    print(f"\r[{rate:5.1f} 次/秒] {GAMES[rec.game]}  {line_for(st)}", end=" "*6, flush=True)
            src = None
            while src is None:
                try: src = make_source(args.obs_source)
                except Exception as exc:
                    print(f"\n⚠ 重连失败：{exc}（3 秒后再试，Ctrl-C 退出）")
                    time.sleep(3.)
    except KeyboardInterrupt: print()
    finally:
        dt = max(time.monotonic()-started, 1e-6)
        print(f"\n[汇总] 取帧 {count} 帧 / 识别 {count} 次（成功 {success} 次） / 平均 {count/dt:.1f} 次每秒 / 用时 {dt:.1f}s", flush=True)
    return 0

if __name__ == "__main__": raise SystemExit(main())
