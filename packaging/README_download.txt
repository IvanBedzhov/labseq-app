IBlabSeq, Bedzhov lab
=====================
Version {VERSION}, built {DATE} (commit {COMMIT})
Point-and-click analysis of processed sequencing data: bulk RNA-seq, ChIP-seq, CUT&RUN, ATAC-seq
and their integration. Runs on your own computer; your data never leaves it.


EASIER ON A MAC: THE IBLABSEQ LAUNCHER
-------------------------------------
If macOS will not open this app, use the launcher instead: open Terminal and paste
     curl -LsSf https://raw.githubusercontent.com/IvanBedzhov/labseq-app/main/packaging/launcher/install.sh | sh
It puts an "IBlabSeq Launcher" in your Applications folder that starts the newest IBlabSeq (no Apple
warning, because it is made on your own computer). Windows: see the README on GitHub for the one-line
PowerShell command.


STARTING THE APP
----------------
macOS (Apple silicon "M1/M2/M3/M4" = macos-arm64 download; older Intel Macs = macos-intel)
  1. Double-click the downloaded .zip if it is not unpacked yet. You get "IBlabSeq.app".
  2. Move IBlabSeq.app into your Applications folder (recommended). Do this BEFORE the first start:
     macOS approves the copy you open, so a copy moved afterwards needs approving again.
  3. The first time only: right-click (or Control-click) IBlabSeq.app and choose "Open", then "Open"
     again in the window that appears. The app is not notarised by Apple, so a plain double-click
     the first time says it "cannot be opened" or "could not be verified".
     If there is no "Open" button: open System Settings > Privacy & Security, scroll down to the
     line about IBlabSeq and click "Open Anyway", then confirm.
  4. Afterwards, double-click as usual. Your web browser opens the app after up to a minute.
     Double-clicking again while it runs just shows it again. It stops by itself shortly after
     you close its window or browser tab (save your project first).
  If nothing happens at all (no browser after a few minutes), macOS is still holding the app as
  "not approved". Open Terminal and run, for this app only:
       xattr -dr com.apple.quarantine /Applications/IBlabSeq.app
  then double-click it again.

Windows (windows-x64 download)
  1. Right-click the .zip and choose "Extract All...". Keep the extracted IBlabSeq folder together.
  2. Open the folder and double-click IBlabSeq.exe.
  3. The first time only, Windows SmartScreen may say "Windows protected your PC": click
     "More info", then "Run anyway".
  4. A black window shows the address; your web browser opens the app after up to a minute.
     Closing the black window quits the app.

Linux (linux-x64 download)
  1. Unpack:            tar -xzf IBlabSeq-*-linux-x64.tar.gz
  2. Make it runnable:  chmod +x IBlabSeq/IBlabSeq
  3. Start:             ./IBlabSeq/IBlabSeq
  4. Optional menu entry with the app icon: edit the paths in IBlabSeq/IBlabSeq.desktop and copy it to
     ~/.local/share/applications/
  For the "Browse..." buttons, install zenity (sudo apt install zenity) or kdialog.

If the browser does not open by itself, go to the address shown in the window (http://localhost:...).


WHERE THINGS ARE SAVED
----------------------
Projects:  saved where you choose with "Save project" (default: Documents/IBlabSeq).
Settings, caches and the log:  the ".labseq" folder in your home folder
  (macOS/Linux: ~/.labseq, Windows: C:\Users\<you>\.labseq).
Files you drag onto a path box are copied to .labseq/dropped.


EXAMPLES
--------
Every page has example data (mouse): RNA-seq on the Import page, ChIP-seq, CUT&RUN and ATAC-seq
(embryonic liver vs forebrain, ENCODE) on the chromatin Import pages, and a ready-made RNA + ATAC +
H3K27ac example on the Integrate page. Load one to try every analysis before using your own data.


SOMETHING WRONG?
----------------
In the app: sidebar > Help > "Check my installation" checks libraries, certificates and folders.
Then Help > "Report a problem": describe what happened, download the report (versions, checks and
the app's log, none of your data) and send it through the GitHub form or to the lab's
bioinformatics contact.
What's new in this version: sidebar > Help > What's new.

Source code and all versions: https://github.com/IvanBedzhov/labseq-app
