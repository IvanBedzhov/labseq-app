IBlabSeq Launcher
=================
A small launcher that always starts the newest IBlabSeq (or a version you pick), downloading only what
is needed. The first start takes about a minute and needs internet; later starts take seconds.

macOS
  1. Double-click the .zip; move "IBlabSeq Launcher.app" into your Applications folder.
  2. First time only: double-click it, close the warning, then System Settings > Privacy & Security >
     "Open Anyway" (the launcher is not signed by Apple). Or, instead of the download, paste in Terminal:
     curl -LsSf @RAW@/install.sh | LABSEQ_REF=@REF@ sh
     which makes the launcher on your Mac and needs no "Open Anyway".
  3. A notification says it is setting up; then the launcher window opens.

Windows
  1. Right-click the .zip > Extract All. Double-click "IBlabSeq Launcher.cmd".
     If SmartScreen warns: More info > Run anyway.
  2. It installs and opens the launcher, and adds "IBlabSeq Launcher" to the desktop and Start menu.
     Use that shortcut from then on.

Linux
  tar xzf IBlabSeq-Launcher-linux.tar.gz && ./IBlabSeq-Launcher/iblabseq-launcher.sh
  It adds "IBlabSeq Launcher" to the app menu and the desktop and opens it.

Everything goes into your home folder (~/.labseq and uv in ~/.local/bin); no administrator rights.
