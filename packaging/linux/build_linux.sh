#!/usr/bin/env bash
set -euo pipefail

VERSION="${1:-2.1.0}"
ARCH="$(uname -m)"
DEB_ARCH="amd64"
if [ "${ARCH}" = "aarch64" ] || [ "${ARCH}" = "arm64" ]; then
  DEB_ARCH="arm64"
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIST_DIR="${REPO_ROOT}/dist/installers"
STAGE_DIR="${REPO_ROOT}/dist/bundle/linux-${ARCH}"
mkdir -p "${DIST_DIR}"

echo "[build_linux] Building native Rust launcher and staging bundle..."
(cd "${REPO_ROOT}" && cargo build --release -p acdso-launcher)

python3 -B "${REPO_ROOT}/packaging/build_bundle.py" \
  --output "${STAGE_DIR}" \
  --launcher "${REPO_ROOT}/target/release/acdso-launcher"

# 1. Always produce portable tarball
TAR_OUT="${DIST_DIR}/acdso-${VERSION}-linux-${ARCH}.tar.gz"
tar -czf "${TAR_OUT}" -C "${REPO_ROOT}/dist/bundle" "linux-${ARCH}"
echo "[build_linux] Built tarball: ${TAR_OUT}"

# 2. Debian .deb package (no PATH mutation; installs to /opt/acdso + .desktop launcher)
if command -v dpkg-deb >/dev/null 2>&1; then
  DEB_ROOT="${REPO_ROOT}/dist/bundle/deb_root"
  rm -rf "${DEB_ROOT}"
  mkdir -p "${DEB_ROOT}/DEBIAN" "${DEB_ROOT}/opt/acdso" "${DEB_ROOT}/usr/share/applications"
  cp -R "${STAGE_DIR}/." "${DEB_ROOT}/opt/acdso/"
  chmod 0755 "${DEB_ROOT}/opt/acdso/acdso-launcher"
  cp "${REPO_ROOT}/packaging/linux/acdso.desktop" "${DEB_ROOT}/usr/share/applications/acdso.desktop"

  cat > "${DEB_ROOT}/DEBIAN/control" <<EOF
Package: acdso
Version: ${VERSION}
Section: science
Priority: optional
Architecture: ${DEB_ARCH}
Maintainer: Femi Oyesanya <femi.oyesanya@patientpoint.com>
Description: ACDSO Hybrid Rust + Python Risk-Optimized AutoML Workbench
 Launches the ACDSO WebUI in the default browser via native acdso-launcher and
 automatically installs docs/requirements.txt packages into an isolated venv.
EOF

  cat > "${DEB_ROOT}/DEBIAN/postinst" <<'EOS'
#!/usr/bin/env bash
set -euo pipefail
if [ "${1:-configure}" = "configure" ] && [ "${ACDSO_SKIP_AUTO_INSTALL:-0}" != "1" ]; then
  if [ -x /opt/acdso/acdso-launcher ]; then
    /opt/acdso/acdso-launcher --bootstrap-deps || true
  fi
fi
exit 0
EOS
  chmod 0755 "${DEB_ROOT}/DEBIAN/postinst"

  DEB_OUT="${DIST_DIR}/acdso_${VERSION}_${DEB_ARCH}.deb"
  dpkg-deb --build --root-owner-group "${DEB_ROOT}" "${DEB_OUT}"
  echo "[build_linux] Built DEB: ${DEB_OUT}"
fi

# 3. RPM package when rpmbuild is available
if command -v rpmbuild >/dev/null 2>&1; then
  RPM_TOP="${REPO_ROOT}/dist/bundle/rpmbuild"
  rm -rf "${RPM_TOP}"
  mkdir -p "${RPM_TOP}"/{BUILD,RPMS,SOURCES,SPECS,SRPMS}
  cp "${TAR_OUT}" "${RPM_TOP}/SOURCES/acdso-${VERSION}.tar.gz"
  cat > "${RPM_TOP}/SPECS/acdso.spec" <<EOF
Name:           acdso
Version:        ${VERSION}
Release:        1%{?dist}
Summary:        ACDSO Hybrid Rust + Python Risk-Optimized AutoML Workbench
License:        MIT
Source0:        acdso-${VERSION}.tar.gz
AutoReqProv:    no

%description
ACDSO Risk-Optimized AutoML Workbench with native Rust launcher and browser WebUI.

%prep
%setup -q -n linux-${ARCH}

%install
mkdir -p %{buildroot}/opt/acdso %{buildroot}/usr/share/applications
cp -a . %{buildroot}/opt/acdso/
chmod 0755 %{buildroot}/opt/acdso/acdso-launcher
cp ${REPO_ROOT}/packaging/linux/acdso.desktop %{buildroot}/usr/share/applications/acdso.desktop

%files
/opt/acdso
/usr/share/applications/acdso.desktop

%post
if [ "${ACDSO_SKIP_AUTO_INSTALL:-0}" != "1" ] && [ -x /opt/acdso/acdso-launcher ]; then
  /opt/acdso/acdso-launcher --bootstrap-deps || true
fi
EOF
  rpmbuild --define "_topdir ${RPM_TOP}" -bb "${RPM_TOP}/SPECS/acdso.spec"
  find "${RPM_TOP}/RPMS" -name "*.rpm" -exec cp {} "${DIST_DIR}/" \;
  echo "[build_linux] Built RPM package(s) in ${DIST_DIR}"
fi

# 4. Portable AppDir (and AppImage if appimagetool is installed)
APPDIR="${REPO_ROOT}/dist/bundle/ACDSO.AppDir"
rm -rf "${APPDIR}"
mkdir -p "${APPDIR}/usr/bin"
cp -R "${STAGE_DIR}/." "${APPDIR}/usr/bin/"
chmod 0755 "${APPDIR}/usr/bin/acdso-launcher"
cat > "${APPDIR}/AppRun" <<'EOF'
#!/usr/bin/env bash
HERE="$(cd "$(dirname "$0")" && pwd)"
exec "${HERE}/usr/bin/acdso-launcher" "$@"
EOF
chmod 0755 "${APPDIR}/AppRun"
cp "${REPO_ROOT}/packaging/linux/acdso.desktop" "${APPDIR}/acdso.desktop"
sed -i 's|Exec=/opt/acdso/acdso-launcher|Exec=acdso-launcher|g' "${APPDIR}/acdso.desktop"

if command -v appimagetool >/dev/null 2>&1; then
  APPIMG_OUT="${DIST_DIR}/ACDSO-${VERSION}-linux-${ARCH}.AppImage"
  ARCH="${ARCH}" appimagetool "${APPDIR}" "${APPIMG_OUT}"
  echo "[build_linux] Built AppImage: ${APPIMG_OUT}"
fi
