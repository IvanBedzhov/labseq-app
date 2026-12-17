"""Write labseq/_build.py with the build number, date, commit and channel (run by CI before PyInstaller).

    python packaging/stamp_build.py <build number> <commit> <channel>
"""
from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

number, commit, channel = (sys.argv[1:] + ["0", "", "beta"])[:3]
out = Path(__file__).resolve().parents[1] / "labseq" / "_build.py"
build = {"number": int(number), "date": datetime.now(UTC).strftime("%d %b %Y"), "commit": commit[:7],
         "channel": channel}
out.write_text(f'"""Written by packaging/stamp_build.py at build time."""\n\nBUILD = {build!r}\n')
print(f"{out}: {build}")
