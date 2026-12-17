#!/bin/sh
# Downloadable launchers for the release page (run on Linux in CI):  sh packaging/launcher/make_downloads.sh <git-ref> <out-dir>
#   IBlabSeq-Launcher-macos.zip    "IBlabSeq Launcher.app" (first start installs uv + the launcher, then opens it)
#   IBlabSeq-Launcher-windows.zip  "IBlabSeq Launcher.cmd" (double-click: installs, adds desktop + Start menu shortcuts)
#   IBlabSeq-Launcher-linux.tar.gz "iblabseq-launcher.sh" (run once: installs, adds app menu + desktop entries)
set -e
REF="$1"; OUT="$2"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
TMP="$(mktemp -d)"
RAW="https://raw.githubusercontent.com/IvanBedzhov/labseq-app/$REF/packaging/launcher"
README="$TMP/README.txt"
sed -e "s|@RAW@|$RAW|g" -e "s|@REF@|$REF|g" "$HERE/README_launcher.txt" > "$README"

# macOS
APP="$TMP/mac/IBlabSeq Launcher.app"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$HERE/../icons/iblabseq.icns" "$APP/Contents/Resources/iblabseq.icns"
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>IBlabSeq Launcher</string>
<key>CFBundleDisplayName</key><string>IBlabSeq Launcher</string>
<key>CFBundleIdentifier</key><string>com.iblabseq.launcher</string>
<key>CFBundleExecutable</key><string>IBlabSeq Launcher</string>
<key>CFBundleIconFile</key><string>iblabseq.icns</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>1.0</string>
<key>LSUIElement</key><true/>
</dict></plist>
PLIST
cat > "$APP/Contents/MacOS/IBlabSeq Launcher" <<SH
#!/bin/sh
# First start: install uv and the launcher into ~/.labseq/launcher (about a minute), then open it.
DIR="\$HOME/.labseq/launcher"
export PATH="\$HOME/.local/bin:\$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:\$PATH"
if [ ! -x "\$DIR/start.sh" ] || ! command -v uv >/dev/null 2>&1; then
  osascript -e 'display notification "Setting up the first time (about a minute)…" with title "IBlabSeq Launcher"' >/dev/null 2>&1 || true
  mkdir -p "\$HOME/.labseq"
  curl -LsSf "$RAW/install.sh" | LABSEQ_REF="$REF" LABSEQ_INSTALL_ONLY=1 LABSEQ_NO_APP=1 sh > "\$HOME/.labseq/launcher-install.log" 2>&1
fi
exec "\$DIR/start.sh"
SH
chmod +x "$APP/Contents/MacOS/IBlabSeq Launcher"
cp "$README" "$TMP/mac/README.txt"
(cd "$TMP/mac" && zip -qry "$OUT/IBlabSeq-Launcher-macos.zip" "IBlabSeq Launcher.app" README.txt)

# Windows
mkdir -p "$TMP/win"
printf '@echo off\r\necho Installing the IBlabSeq Launcher (first time about a minute)...\r\nset LABSEQ_REF=%s\r\npowershell -NoProfile -ExecutionPolicy Bypass -Command "irm %s/install.ps1 | iex"\r\nif errorlevel 1 pause\r\n' "$REF" "$RAW" > "$TMP/win/IBlabSeq Launcher.cmd"
sed 's/$/\r/' "$README" > "$TMP/win/README.txt"
(cd "$TMP/win" && zip -qr "$OUT/IBlabSeq-Launcher-windows.zip" "IBlabSeq Launcher.cmd" README.txt)

# Linux
mkdir -p "$TMP/linux/IBlabSeq-Launcher"
printf '#!/bin/sh\n# Installs the IBlabSeq Launcher (app menu + desktop) and opens it.\ncurl -LsSf %s/install.sh | LABSEQ_REF=%s sh\n' "$RAW" "$REF" > "$TMP/linux/IBlabSeq-Launcher/iblabseq-launcher.sh"
chmod +x "$TMP/linux/IBlabSeq-Launcher/iblabseq-launcher.sh"
cp "$README" "$TMP/linux/IBlabSeq-Launcher/README.txt"
tar -C "$TMP/linux" -czf "$OUT/IBlabSeq-Launcher-linux.tar.gz" IBlabSeq-Launcher
rm -rf "$TMP"
ls -la "$OUT"/IBlabSeq-Launcher-*
