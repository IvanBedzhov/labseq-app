#!/bin/sh
# IBlabSeq Launcher for macOS and Linux. Paste into Terminal:
#   curl -LsSf https://raw.githubusercontent.com/IvanBedzhov/labseq-app/main/packaging/launcher/install.sh | sh
# It installs uv (Astral's Python installer, into your home folder) if needed, the launcher, and an
# "IBlabSeq Launcher" app (macOS: in your Applications folder; Linux: in the app menu and on the desktop).
# Nothing needs administrator rights. Remove: delete that app and the folder ~/.labseq/launcher.
set -e
REPO="IvanBedzhov/labseq-app"
REF="${LABSEQ_REF:-main}"
RAW="https://raw.githubusercontent.com/$REPO/$REF/packaging"
DIR="$HOME/.labseq/launcher"
mkdir -p "$DIR"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

echo "IBlabSeq Launcher: installing…"
if ! command -v uv >/dev/null 2>&1; then
  echo "  getting uv (Python installer from astral.sh)"
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
fi
for f in launcher/iblabseq_launcher.py launcher/sizes.json launcher/logo_icon.svg launcher/start.sh; do
  curl -fsSL "$RAW/$f" -o "$DIR/$(basename "$f")"
done
chmod +x "$DIR/start.sh"
echo "  getting Python 3.13 (once, about 20 MB)"
uv python install 3.13 >/dev/null 2>&1 || true
printf '%s\n' "$REF" > "$DIR/ref"

if [ -n "$LABSEQ_NO_APP" ]; then exit 0; fi  # called by the downloaded launcher app itself
case "$(uname -s)" in
  Darwin)
    APP="$HOME/Applications/IBlabSeq Launcher.app"
    mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
    curl -fsSL "$RAW/icons/iblabseq.icns" -o "$APP/Contents/Resources/iblabseq.icns"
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
    printf '#!/bin/sh\nexec "$HOME/.labseq/launcher/start.sh"\n' > "$APP/Contents/MacOS/IBlabSeq Launcher"
    chmod +x "$APP/Contents/MacOS/IBlabSeq Launcher"
    touch "$APP"
    echo "Installed: $APP (also findable with Spotlight: IBlabSeq Launcher)"
    [ -n "$LABSEQ_INSTALL_ONLY" ] || open "$APP"
    ;;
  *)
    curl -fsSL "$RAW/icons/iblabseq_512.png" -o "$DIR/iblabseq.png"
    DESK="[Desktop Entry]
Type=Application
Name=IBlabSeq Launcher
Comment=Start IBlabSeq (sequencing data analysis)
Exec=$DIR/start.sh
Icon=$DIR/iblabseq.png
Terminal=false
Categories=Science;Biology;"
    mkdir -p "$HOME/.local/share/applications"
    printf '%s\n' "$DESK" > "$HOME/.local/share/applications/iblabseq-launcher.desktop"
    chmod +x "$HOME/.local/share/applications/iblabseq-launcher.desktop"
    if [ -d "$HOME/Desktop" ]; then
      printf '%s\n' "$DESK" > "$HOME/Desktop/iblabseq-launcher.desktop"
      chmod +x "$HOME/Desktop/iblabseq-launcher.desktop"
      command -v gio >/dev/null 2>&1 && gio set "$HOME/Desktop/iblabseq-launcher.desktop" metadata::trusted true 2>/dev/null || true
    fi
    echo "Installed: IBlabSeq Launcher in the app menu and on the desktop"
    [ -n "$LABSEQ_INSTALL_ONLY" ] || (nohup "$DIR/start.sh" >/dev/null 2>&1 &)
    ;;
esac
