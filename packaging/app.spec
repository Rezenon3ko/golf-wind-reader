# -*- mode: python ; coding: utf-8 -*-
"""macOS 独立应用。NSS_APP_NAME 可为并排测试的副本指定名称。"""
import sys
sys.path.insert(0, SPECPATH)
from nss_bundle import DEFAULT_NAME, NAME, OPTIONS, VERSION, analysis_options, icon

a = Analysis(**analysis_options())
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, OPTIONS, exclude_binaries=True, name=NAME,
          console=False, strip=True, upx=False, icon=icon("icns"))

# 直接装入 .app，避免在 dist 下多生成一整份同名目录。
app = BUNDLE(
    exe, a.binaries, a.datas,
    name=NAME + ".app",
    icon=icon("icns"),
    bundle_identifier="com.rezenon3ko.nss-wind-reader" + ("" if NAME == DEFAULT_NAME else ".test"),
    version=VERSION,
    info_plist={
        "CFBundleShortVersionString": VERSION,
        "CFBundleVersion": VERSION,
        "CFBundleDisplayName": NAME,
        "NSHighResolutionCapable": True,
    },
)
