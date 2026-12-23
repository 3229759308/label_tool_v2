#!/usr/bin/env bash
# Build reproducible Linux Lite or Full packages (.deb + portable tarball + optional AppImage)
# Run inside the Debian 12 (glibc 2.36) Docker container for maximal distro compatibility.
set -euo pipefail

TIER="${1:-lite}"
if [[ "${TIER}" != "lite" && "${TIER}" != "full" ]]; then
    echo "Usage: $0 <lite|full>" >&2
    exit 1
fi

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
VERSION="$(python3 -c "import tomllib, pathlib; print(tomllib.loads(pathlib.Path('${ROOT_DIR}/pyproject.toml').read_text())['project']['version'])")"
SPEC="${ROOT_DIR}/packaging/pyinstaller/armor_labeler_${TIER}.spec"
DIST_NAME="armor-labeler-${TIER}"
OUT_DIR="${ROOT_DIR}/release/linux-${TIER}"

mkdir -p "${OUT_DIR}"
echo "=== [1/4] Building PyInstaller bundle (${TIER}) ==="
pyinstaller --noconfirm --clean \
    --distpath "${ROOT_DIR}/dist" \
    --workpath "${ROOT_DIR}/build/${TIER}" \
    "${SPEC}"

BUNDLE_DIR="${ROOT_DIR}/dist/${DIST_NAME}"

echo "=== [2/4] Smoke-testing frozen binary (offscreen) ==="
QT_QPA_PLATFORM=offscreen "${BUNDLE_DIR}/${DIST_NAME}" --smoke-test

echo "=== [3/4] Creating portable .tar.gz archive ==="
TAR_PATH="${OUT_DIR}/Armor-Labeler-v${VERSION}-${TIER}-linux-x86_64.tar.gz"
tar -C "${ROOT_DIR}/dist" -czf "${TAR_PATH}" "${DIST_NAME}"

echo "=== [4/4] Building .deb package (Ubuntu 24/26 & Debian 12/13 native) ==="
DEB_ROOT="${ROOT_DIR}/build/deb-${TIER}"
rm -rf "${DEB_ROOT}"
mkdir -p \
    "${DEB_ROOT}/DEBIAN" \
    "${DEB_ROOT}/opt/armor-labeler-${TIER}" \
    "${DEB_ROOT}/usr/local/bin" \
    "${DEB_ROOT}/usr/share/applications" \
    "${DEB_ROOT}/usr/share/icons/hicolor/scalable/apps"

cp -a "${BUNDLE_DIR}/." "${DEB_ROOT}/opt/armor-labeler-${TIER}/"
ln -sf "/opt/armor-labeler-${TIER}/${DIST_NAME}" "${DEB_ROOT}/usr/local/bin/${DIST_NAME}"
cp "${ROOT_DIR}/packaging/linux/armor-labeler.desktop" "${DEB_ROOT}/usr/share/applications/${DIST_NAME}.desktop"
sed -i "s|Exec=armor-labeler|Exec=/opt/armor-labeler-${TIER}/${DIST_NAME}|g" "${DEB_ROOT}/usr/share/applications/${DIST_NAME}.desktop"
sed -i "s|Name=Armor Labeler v2|Name=Armor Labeler v2 (${TIER})|g" "${DEB_ROOT}/usr/share/applications/${DIST_NAME}.desktop"
cp "${ROOT_DIR}/packaging/linux/icon.svg" "${DEB_ROOT}/usr/share/icons/hicolor/scalable/apps/armor-labeler.svg"

cat > "${DEB_ROOT}/DEBIAN/control" <<EOF
Package: armor-labeler-${TIER}
Version: ${VERSION}
Section: graphics
Priority: optional
Architecture: amd64
Maintainer: RoboMaster Vision Team
Description: Armor Labeler v2 (${TIER} tier) - 4-corner & bbox annotation studio
 Built on Debian 12 (glibc 2.36) for Debian 12/13 and Ubuntu 24.04/26.04+.
EOF

DEB_PATH="${OUT_DIR}/armor-labeler-${TIER}_${VERSION}_amd64.deb"
dpkg-deb --build --root-owner-group "${DEB_ROOT}" "${DEB_PATH}"

(cd "${OUT_DIR}" && sha256sum *.tar.gz *.deb > SHA256SUMS)
echo "=== Done! Artifacts in ${OUT_DIR} ==="
ls -lh "${OUT_DIR}"
