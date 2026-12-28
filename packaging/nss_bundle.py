"""两端共用的 PyInstaller 收集规则。仅影响独立应用，开发环境保留完整依赖。"""
import os
from pathlib import Path
from runpy import run_path

PACKAGING = Path(__file__).resolve().parent
ROOT = PACKAGING.parent
_metadata = run_path(str(ROOT / "version.py"))
VERSION = _metadata["__version__"]
DEFAULT_NAME = _metadata["APP_NAME"]
NAME = os.environ.get("NSS_APP_NAME") or DEFAULT_NAME
if NAME in (".", "..") or any(c in NAME for c in "/\\:"):
    raise ValueError("NSS_APP_NAME 只能是文件名")

# 只对打包的字节码去除文档字符串和断言，解释器标志与编译级别保持一致。
OPTIMIZE = 2
OPTIONS = [("O", None, "OPTION")] * OPTIMIZE


def analysis_options():
    return dict(
        scripts=[str(ROOT / "overlay.py")],
        pathex=[str(ROOT)],
        datas=[(str(ROOT / name), ".") for name in ("glyph_bank.npz", "speed_labels.npz")],
        hookspath=[str(PACKAGING / "hooks")],
        # 备用定位调用 default_rng，NumPy 的二进制扩展在首次使用时才导入 secrets。
        hiddenimports=["numpy.random", "numpy.linalg", "secrets"],
        excludes=[
            "matplotlib", "scipy", "pandas", "IPython", "pytest", "tkinter.test",
            "numpy.testing", "numpy.f2py", "numpy.distutils", "numpy.fft",
            "PIL.ImageCms", "PIL.ImageTk", "PIL.ImageQt", "PIL.ImageShow",
            "unittest", "doctest", "pydoc", "pydoc_data", "pdb", "idlelib",
            "asyncio", "multiprocessing", "concurrent.futures.process",
            # 两个 npz 都使用 Deflate，只需 zlib。
            "bz2", "lzma",
        ],
        optimize=OPTIMIZE,
    )


def icon(suffix):
    path = PACKAGING / ("app." + suffix)
    return str(path) if path.is_file() else None
