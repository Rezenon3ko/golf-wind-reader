"""对真实 .app / .exe 做本地回归。模拟 OBS 只在测试端使用 websockets。"""
import base64
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

from PIL import Image
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.benchmark_background import background
from test_p0_p1 import scene
from version import __version__


def encoded(data):
    return base64.b64encode(data).decode()


def screenshot(speed):
    rgb = scene(speed)
    if speed == 7:
        # 黄箭头和同色背景相连。第二组帧用清晰箭头，覆盖常规测角。
        rgb[59:175, 1610:1770] = background(90, speed, "same", 1)[69:185, 70:230]
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + encoded(buf.getvalue())


def mock_obs(ws):
    def send(op, **data):
        ws.send(json.dumps(dict(op=op, d=data)))

    send(0, rpcVersion=1, obsWebSocketVersion="5.0.0",
         authentication=dict(salt="salt", challenge="challenge"))
    ident = json.loads(ws.recv(timeout=5))
    secret = encoded(hashlib.sha256(b"fixturesalt").digest())
    expected = encoded(hashlib.sha256((secret + "challenge").encode()).digest())
    if ident["op"] != 1 or ident["d"].get("authentication") != expected:
        raise ValueError("OBS 认证失败")
    send(2, negotiatedRpcVersion=1)
    frames = [screenshot(7), screenshot(9)]
    count = 0
    try:
        for request in ws:
            data = json.loads(request)["d"]
            kind = data["requestType"]
            if kind == "GetInputList":
                response = dict(inputs=[dict(inputName="桌面音频", inputKind="wasapi_output_capture"),
                                        dict(inputName="采集卡", inputKind="dshow_input")])
            elif kind == "GetSourceScreenshot" and data["requestData"]["sourceName"] == "采集卡":
                # 先锁定 7，再切到同色档的 9，触发不一致诊断。
                response = dict(imageData=frames[int(count >= 8)])
                count += 1
            else:
                raise ValueError(data)
            send(7, requestId=data["requestId"], requestType=kind,
                 requestStatus=dict(result=True, code=100), responseData=response)
    except ConnectionClosed:
        pass


def verify(proc, folder, reader, angle):
    log = folder / "nss-overlay.log"
    deadline = time.monotonic() + 35
    while True:
        text = log.read_text(encoding="utf-8") if log.exists() else ""
        if proc.poll() is not None or time.monotonic() > deadline:
            raise RuntimeError(f"应用退出或超时 ({proc.returncode})\n{text}")
        if "已存诊断图" in text:
            break
        time.sleep(.1)
    print(text)
    direction = re.search(r"风速 7 θ=([\d.]+)", text)
    if not direction or abs(float(direction[1]) - 90) > 5:
        raise RuntimeError("同色背景下的风速或风向不正确")
    required = [f"启动：v{__version__} /", "OBS 源「采集卡」", "风速锁定"]
    if not all(key in text for key in required) or any(key in text for key in
            ["识别线程异常", "窗口渲染出错", "初始化失败", "体检行拼装失败"]):
        raise RuntimeError("启动、识别或界面检查失败")
    meta = json.loads((folder / "nss-fail-1.json").read_text(encoding="utf-8"))
    if not (meta["speed_locked"] and meta["speed"] == 7 and meta["raw_speed"] == 9
            and abs(meta["raw_theta"] - 90) < 2
            and meta["reader_mode"] == reader and meta["angle_mode"] == angle
            and bool(meta["label"]) == (reader != "legacy")
            and bool(meta.get("comparison")) == (angle != "legacy")):
        raise ValueError(meta)
    for suffix in (".jpg", "-box.png", "-dial.png"):
        with Image.open(folder / ("nss-fail-1" + suffix)) as im:
            im.load()


def run(bundle, home, port, reader, angle):
    dst = home / bundle.name
    if bundle.is_dir():
        shutil.copytree(bundle, dst, symlinks=True)
        exe = dst / "Contents/MacOS" / dst.stem
    else:
        exe = shutil.copy2(bundle, dst)
    env = {k: v for k, v in os.environ.items() if not k.startswith("NSS_")}
    env.update({key: str(home) for key in ("HOME", "USERPROFILE", "APPDATA", "XDG_CONFIG_HOME",
                                          "TEMP", "TMP", "TMPDIR")})
    env.update(NSS_OBS_HOST="127.0.0.1", NSS_OBS_PORT=str(port), NSS_FPS="4")
    if reader != "shadow":
        env.update(NSS_READER_MODE=reader, NSS_ANGLE_MODE=angle)
    root = home / "Library/Application Support" if sys.platform == "darwin" else home
    cfg = root / "obs-studio/plugin_config/obs-websocket/config.json"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(json.dumps(dict(server_password=encoded(b"fixture"))), encoding="utf-8")
    proc = subprocess.Popen([str(exe)], cwd=home, env=env)
    try:
        verify(proc, home / "NSS日志", reader, angle)
    finally:
        if proc.poll() is None:
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], check=True)
            else:
                proc.terminate()
        proc.wait(timeout=10)


@contextmanager
def test_directory():
    home = Path(tempfile.mkdtemp(prefix="NSS 测试 "))
    try:
        yield home
    finally:
        # taskkill 返回后，单文件子进程的 exe 和解压目录可能还在释放。
        deadline = time.monotonic() + 10
        while True:
            try:
                shutil.rmtree(home)
                break
            except OSError as exc:
                if getattr(exc, "winerror", None) not in (5, 32, 145) or time.monotonic() >= deadline:
                    raise
                time.sleep(.2)


if __name__ == "__main__":
    with serve(mock_obs, "127.0.0.1", 0, compression=None) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for reader, angle in (("shadow", "shadow"), ("hybrid", "axis"), ("legacy", "legacy")):
                with test_directory() as home:
                    run(Path(sys.argv[1]).resolve(), home, server.socket.getsockname()[1],
                        reader, angle)
        finally:
            server.shutdown()
            thread.join(timeout=5)
    print("OBS、风速、风向和诊断图检查通过")
