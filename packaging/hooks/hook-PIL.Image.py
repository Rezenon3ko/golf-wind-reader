# 覆盖默认的全格式扫描。OBS 取帧和诊断截图只用 JPEG、PNG。
# Pillow 对其他模块和本地库的直接依赖仍由 PyInstaller 解析。
hiddenimports = ["PIL.JpegImagePlugin", "PIL.PngImagePlugin"]
