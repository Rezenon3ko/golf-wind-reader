#!/bin/bash
# 按当前 Python 架构构建独立应用。可加 --dmg 生成磁盘映像。
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=".venv-build/bin/python"
OUT="${NSS_DIST_DIR:-dist}"
export PYINSTALLER_CONFIG_DIR="$PWD/build/pyi-cache"

echo "[1/3] 准备构建环境"
[ -x "$PYTHON" ] || python3 -m venv .venv-build
"$PYTHON" -m pip install --disable-pip-version-check --quiet -r packaging/requirements.txt
NAME=$("$PYTHON" -c 'import sys; sys.path.insert(0,"packaging"); from nss_bundle import NAME; print(NAME)')
APP="$OUT/$NAME.app"

echo "[2/3] 构建 $APP"
"$PYTHON" -m PyInstaller --noconfirm --clean --distpath "$OUT" packaging/app.spec

echo "[3/3] 检查应用签名和模板"
codesign --verify --deep --strict "$APP"
"$APP/Contents/MacOS/$NAME" --self-test
for bank in glyph_bank.npz speed_labels.npz; do
    cmp "$bank" "$APP/Contents/Resources/$bank"
done
du -sh "$APP"

if [ "${1:-}" = "--dmg" ]; then
    hdiutil create -volname "$NAME" -srcfolder "$APP" -ov -format UDZO "$OUT/$NAME.dmg"
    du -h "$OUT/$NAME.dmg"
fi
