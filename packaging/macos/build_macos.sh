#!/usr/bin/env bash
set -euo pipefail

VERSION="${1:-2.1.0}"
ARCH="$(uname -m)"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIST_DIR="${REPO_ROOT}/dist/installers"
STAGE_DIR="${REPO_ROOT}/dist/bundle/macos-${ARCH}"
APP_BUNDLE="${REPO_ROOT}/dist/bundle/ACDSO.app"

mkdir -p "${DIST_DIR}"

echo "[build_macos] Building native Rust launcher and staging bundle..."
(cd "${REPO_ROOT}" && cargo build --release -p acdso-launcher)

python3 -B "${REPO_ROOT}/packaging/build_bundle.py" \
  --output "${STAGE_DIR}" \
  --launcher "${REPO_ROOT}/target/release/acdso-launcher"

rm -rf "${APP_BUNDLE}"
mkdir -p "${APP_BUNDLE}/Contents/MacOS" "${APP_BUNDLE}/Contents/Resources"

cp -R "${STAGE_DIR}/." "${APP_BUNDLE}/Contents/MacOS/"
chmod +x "${APP_BUNDLE}/Contents/MacOS/acdso-launcher"

ICON_PNG="${REPO_ROOT}/packaging/assets/acdso-512.png"
if [ -f "${ICON_PNG}" ]; then
  cp "${ICON_PNG}" "${APP_BUNDLE}/Contents/Resources/acdso.png"
  if command -v sips >/dev/null 2>&1 && command -v iconutil >/dev/null 2>&1; then
    ICONSET_DIR="${REPO_ROOT}/dist/bundle/acdso.iconset"
    rm -rf "${ICONSET_DIR}"
    mkdir -p "${ICONSET_DIR}"
    for sz in 16 32 64 128 256 512; do
      sips -z "${sz}" "${sz}" "${ICON_PNG}" --out "${ICONSET_DIR}/icon_${sz}x${sz}.png" >/dev/null 2>&1 || true
    done
    iconutil -c icns "${ICONSET_DIR}" -o "${APP_BUNDLE}/Contents/Resources/acdso.icns" 2>/dev/null || true
    rm -rf "${ICONSET_DIR}"
  fi
fi

cat > "${APP_BUNDLE}/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleDisplayName</key>
  <string>ACDSO</string>
  <key>CFBundleExecutable</key>
  <string>acdso-launcher</string>
  <key>CFBundleIconFile</key>
  <string>acdso.icns</string>
  <key>CFBundleIdentifier</key>
  <string>io.github.oyesanyf.acdso</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>ACDSO</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>${VERSION}</string>
  <key>CFBundleVersion</key>
  <string>${VERSION}</string>
  <key>LSMinimumSystemVersion</key>
  <string>12.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
EOF

DMG_OUT="${DIST_DIR}/ACDSO-${VERSION}-macos-${ARCH}.dmg"
PKG_OUT="${DIST_DIR}/ACDSO-${VERSION}-macos-${ARCH}.pkg"

if command -v hdiutil >/dev/null 2>&1; then
  DMG_STAGE="${REPO_ROOT}/dist/bundle/dmg_root"
  rm -rf "${DMG_STAGE}" "${DMG_OUT}"
  mkdir -p "${DMG_STAGE}"
  cp -R "${APP_BUNDLE}" "${DMG_STAGE}/ACDSO.app"
  ln -s /Applications "${DMG_STAGE}/Applications"
  hdiutil create -volname "ACDSO ${VERSION}" -srcfolder "${DMG_STAGE}" -ov -format UDZO "${DMG_OUT}"
  echo "[build_macos] Built DMG: ${DMG_OUT}"
fi

if command -v pkgbuild >/dev/null 2>&1; then
  PKG_SCRIPTS="${REPO_ROOT}/dist/bundle/pkg_scripts"
  rm -rf "${PKG_SCRIPTS}" "${PKG_OUT}"
  mkdir -p "${PKG_SCRIPTS}"
  cat > "${PKG_SCRIPTS}/postinstall" <<'EOS'
#!/usr/bin/env bash
set -euo pipefail
LAUNCHER="/Applications/ACDSO.app/Contents/MacOS/acdso-launcher"
if [ -x "${LAUNCHER}" ] && [ "${ACDSO_SKIP_AUTO_INSTALL:-0}" != "1" ]; then
  "${LAUNCHER}" --bootstrap-deps || true
fi
exit 0
EOS
  chmod 0755 "${PKG_SCRIPTS}/postinstall"
  pkgbuild \
    --component "${APP_BUNDLE}" \
    --scripts "${PKG_SCRIPTS}" \
    --install-location "/Applications" \
    --identifier "io.github.oyesanyf.acdso" \
    --version "${VERSION}" \
    "${PKG_OUT}"
  echo "[build_macos] Built PKG: ${PKG_OUT}"
fi
