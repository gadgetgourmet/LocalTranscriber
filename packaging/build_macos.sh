#!/usr/bin/env bash
set -euo pipefail

VERSION="${1:-0.1.0}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p build/macos installer_output

echo "Compiling ScreenCaptureKit helper (arm64-apple-macosx13.0)..."
swiftc -swift-version 5 -O -parse-as-library \
  -target arm64-apple-macosx13.0 \
  packaging/macos/SystemAudioCapture.swift \
  -o build/macos/LocalTranscriberAudioHelper
chmod +x build/macos/LocalTranscriberAudioHelper

echo "Generating macOS .icns icon..."
ICONSET="build/macos/LocalTranscriber.iconset"
rm -rf "$ICONSET"
mkdir -p "$ICONSET"
sips -z 16 16     assets/icon.png --out "$ICONSET/icon_16x16.png" >/dev/null
sips -z 32 32     assets/icon.png --out "$ICONSET/icon_16x16@2x.png" >/dev/null
sips -z 32 32     assets/icon.png --out "$ICONSET/icon_32x32.png" >/dev/null
sips -z 64 64     assets/icon.png --out "$ICONSET/icon_32x32@2x.png" >/dev/null
sips -z 128 128   assets/icon.png --out "$ICONSET/icon_128x128.png" >/dev/null
sips -z 256 256   assets/icon.png --out "$ICONSET/icon_128x128@2x.png" >/dev/null
sips -z 256 256   assets/icon.png --out "$ICONSET/icon_256x256.png" >/dev/null
cp assets/icon.png "$ICONSET/icon_256x256@2x.png"
iconutil -c icns "$ICONSET" -o build/macos/icon.icns

echo "Building LocalTranscriber.app with PyInstaller..."
export LOCAL_TRANSCRIBER_VERSION="$VERSION"
if [[ -x ".venv/bin/pyinstaller" ]]; then
  .venv/bin/pyinstaller packaging/local_transcriber_macos.spec --noconfirm --clean
else
  uv run pyinstaller packaging/local_transcriber_macos.spec --noconfirm --clean
fi

APP_PATH="dist/LocalTranscriber.app"
if [[ ! -d "$APP_PATH" ]]; then
  echo "Expected app bundle not found at $APP_PATH" >&2
  exit 1
fi

echo "Ad-hoc signing LocalTranscriber.app..."
codesign --force --deep --sign - "$APP_PATH"

echo "Running frozen macOS app smoke test..."
QT_QPA_PLATFORM=offscreen "$APP_PATH/Contents/MacOS/LocalTranscriber" --smoke-test

echo "Creating DMG installer..."
DMG_STAGE="build/macos/dmg_stage"
rm -rf "$DMG_STAGE"
mkdir -p "$DMG_STAGE"
cp -R "$APP_PATH" "$DMG_STAGE/"
ln -s /Applications "$DMG_STAGE/Applications"

DMG_OUT="installer_output/LocalTranscriber-${VERSION}-macOS-arm64.dmg"
rm -f "$DMG_OUT"
hdiutil create \
  -volname "LocalTranscriber" \
  -srcfolder "$DMG_STAGE" \
  -ov -format UDZO \
  "$DMG_OUT"

echo "Built macOS installer: $DMG_OUT"
