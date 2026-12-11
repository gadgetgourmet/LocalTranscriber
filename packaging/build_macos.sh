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

ENTITLEMENTS="packaging/macos/entitlements.plist"
SIGNING_IDENTITY="${APPLE_SIGNING_IDENTITY:-}"

if [[ -z "$SIGNING_IDENTITY" && "${REQUIRE_MACOS_SIGNING:-0}" == "1" ]]; then
  echo "ERROR: REQUIRE_MACOS_SIGNING=1 is set, but APPLE_SIGNING_IDENTITY is empty." >&2
  exit 1
fi

sign_macho_inside_out() {
  local app_bundle="$1"
  local identity="$2"
  local entitlements="$3"

  echo "Signing Mach-O binaries inside $app_bundle with Developer ID..."
  local macho_files=()
  while IFS= read -r -d '' file_path; do
    if file -b "$file_path" | grep -q "Mach-O"; then
      macho_files+=("$file_path")
    fi
  done < <(find "$app_bundle/Contents" -type f ! -path "*/_CodeSignature/*" -print0)

  # Sign deepest paths first so inner helpers/dylibs are signed before outer binaries.
  if [[ ${#macho_files[@]} -gt 0 ]]; then
    while IFS= read -r bin_path; do
      if file -b "$bin_path" | grep -q "executable"; then
        codesign --force --timestamp --options runtime \
          --entitlements "$entitlements" \
          --sign "$identity" \
          "$bin_path"
      else
        codesign --force --timestamp --options runtime \
          --sign "$identity" \
          "$bin_path"
      fi
    done < <(printf '%s\n' "${macho_files[@]}" | awk '{ print length($0), $0 }' | sort -rn | cut -d' ' -f2-)
  fi

  # Sign valid nested bundles (.framework, .app, .xpc) deepest first.
  local nested_bundles=()
  while IFS= read -r -d '' bundle_path; do
    if [[ -f "$bundle_path/Contents/Info.plist" || -f "$bundle_path/Resources/Info.plist" || -f "$bundle_path/Versions/Current/Resources/Info.plist" ]]; then
      nested_bundles+=("$bundle_path")
    fi
  done < <(find "$app_bundle/Contents" -type d \( -name "*.framework" -o -name "*.app" -o -name "*.xpc" \) -print0)

  if [[ ${#nested_bundles[@]} -gt 0 ]]; then
    while IFS= read -r bundle_path; do
      codesign --force --timestamp --options runtime \
        --entitlements "$entitlements" \
        --sign "$identity" \
        "$bundle_path"
    done < <(printf '%s\n' "${nested_bundles[@]}" | awk '{ print length($0), $0 }' | sort -rn | cut -d' ' -f2-)
  fi

  echo "Signing top-level app bundle $app_bundle..."
  codesign --force --timestamp --options runtime \
    --entitlements "$entitlements" \
    --sign "$identity" \
    "$app_bundle"

  echo "Verifying code signature on $app_bundle..."
  codesign --verify --deep --strict --verbose=2 "$app_bundle"
}

notarize_and_staple_dmg() {
  local dmg_path="$1"
  local auth_args=()

  if [[ -n "${APPLE_NOTARY_KEY_PATH:-}" && -n "${APPLE_NOTARY_KEY_ID:-}" && -n "${APPLE_NOTARY_ISSUER_ID:-}" ]]; then
    auth_args=(--key "$APPLE_NOTARY_KEY_PATH" --key-id "$APPLE_NOTARY_KEY_ID" --issuer "$APPLE_NOTARY_ISSUER_ID")
  elif [[ -n "${APPLE_ID:-}" && -n "${APPLE_APP_SPECIFIC_PASSWORD:-}" && -n "${APPLE_TEAM_ID:-}" ]]; then
    auth_args=(--apple-id "$APPLE_ID" --password "$APPLE_APP_SPECIFIC_PASSWORD" --team-id "$APPLE_TEAM_ID")
  elif [[ -n "${APPLE_NOTARY_PROFILE:-}" ]]; then
    auth_args=(--keychain-profile "$APPLE_NOTARY_PROFILE")
  else
    if [[ "${REQUIRE_MACOS_NOTARIZATION:-0}" == "1" ]]; then
      echo "ERROR: REQUIRE_MACOS_NOTARIZATION=1 is set, but no Apple notarization credentials were provided." >&2
      exit 1
    fi
    echo "Skipping notarization (no Apple notarization credentials configured)."
    return 0
  fi

  echo "Submitting $dmg_path to Apple notarization service..."
  local notary_json
  notary_json="$(mktemp)"
  trap 'rm -f "$notary_json"' RETURN

  set +e
  xcrun notarytool submit "$dmg_path" "${auth_args[@]}" --wait --output-format json > "$notary_json"
  local submit_rc=$?
  set -e

  cat "$notary_json"
  local submission_id status
  submission_id="$(python3 -c 'import json, sys; d=json.load(open(sys.argv[1])); print(d.get("id", ""))' "$notary_json" 2>/dev/null || true)"
  status="$(python3 -c 'import json, sys; d=json.load(open(sys.argv[1])); print(d.get("status", ""))' "$notary_json" 2>/dev/null || true)"

  if [[ $submit_rc -ne 0 || "$status" != "Accepted" ]]; then
    echo "ERROR: Apple notarization failed (exit=$submit_rc, status=${status:-unknown})." >&2
    if [[ -n "$submission_id" ]]; then
      echo "Fetching notarization log for submission $submission_id..." >&2
      xcrun notarytool log "$submission_id" "${auth_args[@]}" >&2 || true
    fi
    exit 1
  fi

  echo "Stapling notarization ticket to $dmg_path..."
  xcrun stapler staple "$dmg_path"
  xcrun stapler validate "$dmg_path"
  spctl -a -t open --context context:primary-signature -v "$dmg_path"
}

if [[ -n "$SIGNING_IDENTITY" ]]; then
  sign_macho_inside_out "$APP_PATH" "$SIGNING_IDENTITY" "$ENTITLEMENTS"
else
  echo "Ad-hoc signing LocalTranscriber.app (APPLE_SIGNING_IDENTITY not set)..."
  codesign --force --deep --sign - "$APP_PATH"
fi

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

if [[ -n "$SIGNING_IDENTITY" ]]; then
  echo "Signing DMG installer $DMG_OUT..."
  codesign --force --timestamp --sign "$SIGNING_IDENTITY" "$DMG_OUT"
  codesign --verify --verbose=2 "$DMG_OUT"
  notarize_and_staple_dmg "$DMG_OUT"
fi

echo "Built macOS installer: $DMG_OUT"
