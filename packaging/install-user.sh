#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

BIN_DIR="${HOME}/.local/bin"
DATA_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}/aetheris"
WORLDS_DIR="${DATA_DIR}/worlds"
APPS_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}/applications"
ICON_SVG_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}/icons/hicolor/scalable/apps"
ICON_PNG_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}/icons/hicolor/256x256/apps"

BIN_SRC="${ROOT_DIR}/target/release/aetheris"
if [[ ! -x "${BIN_SRC}" ]]; then
    echo "Release binary missing at ${BIN_SRC}. Building with cargo build --release --locked..."
    (cd "${ROOT_DIR}" && cargo build --release --locked)
fi

mkdir -p "${BIN_DIR}" "${WORLDS_DIR}" "${APPS_DIR}" "${ICON_SVG_DIR}" "${ICON_PNG_DIR}"

install -Dm644 "${ROOT_DIR}/LICENSE" "${DATA_DIR}/LICENSE"
install -m755 "${BIN_SRC}" "${BIN_DIR}/aetheris"
install -m644 "${SCRIPT_DIR}/aetheris.svg" "${ICON_SVG_DIR}/aetheris.svg"
if [[ -f "${SCRIPT_DIR}/aetheris.png" ]]; then
    install -m644 "${SCRIPT_DIR}/aetheris.png" "${ICON_PNG_DIR}/aetheris.png"
fi

cat > "${APPS_DIR}/aetheris.desktop" <<EOF
[Desktop Entry]
Name=Aetheris
GenericName=Voxel Engine & Sandbox
Comment=64-bit Rust + Vulkan 1.3 Voxel Engine
Exec=${BIN_DIR}/aetheris --menu
Icon=aetheris
Terminal=false
Type=Application
Categories=Game;3DGraphics;
Keywords=voxel;minecraft;vulkan;sandbox;engine;
StartupWMClass=aetheris
EOF
chmod 644 "${APPS_DIR}/aetheris.desktop"

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "${APPS_DIR}" || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
    gtk-update-icon-cache -q -t -f "${XDG_DATA_HOME:-${HOME}/.local/share}/icons/hicolor" || true
fi

echo "Installed Aetheris:"
echo "  Binary:   ${BIN_DIR}/aetheris"
echo "  Worlds:   ${WORLDS_DIR}"
echo "  Launcher: ${APPS_DIR}/aetheris.desktop"
