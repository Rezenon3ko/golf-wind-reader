# -*- mode: python ; coding: utf-8 -*-
"""Windows 便携单文件。版本资源使用与菜单和 macOS 相同的版本号。"""
import sys
sys.path.insert(0, SPECPATH)
from nss_bundle import NAME, OPTIONS, VERSION, analysis_options, icon
from PyInstaller.utils.win32 import versioninfo as vi

parts = tuple(map(int, VERSION.split(".")))
numbers = parts + (0,) * (4 - len(parts))
fields = dict(FileDescription=NAME, ProductName=NAME, OriginalFilename=NAME + ".exe",
              FileVersion=VERSION, ProductVersion=VERSION)
version = vi.VSVersionInfo(
    ffi=vi.FixedFileInfo(filevers=numbers, prodvers=numbers, flags=0, OS=0x40004, fileType=1),
    kids=[
        vi.StringFileInfo([vi.StringTable("080404B0", [
            vi.StringStruct(k, v) for k, v in fields.items()
        ])]),
        vi.VarFileInfo([vi.VarStruct("Translation", [0x0804, 1200])]),
    ],
)

a = Analysis(**analysis_options())
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, a.binaries, a.datas, OPTIONS, name=NAME,
          strip=False, upx=False, console=False, version=version, icon=icon("ico"))
