# PyInstaller spec for the portable IBlabSeq app.  Build with:
#   pyinstaller packaging/labseq.spec --noconfirm
# Output: dist/IBlabSeq/ (folder app; on macOS also dist/IBlabSeq.app)
import re
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules, copy_metadata

datas, binaries, hiddenimports = [], [], []

_root = Path(SPECPATH).parent
_version = re.search(r'__version__ = "([^"]+)"', (_root / "labseq" / "__init__.py").read_text()).group(1)
_b = _root / "labseq" / "_build.py"
_build_no = (re.search(r"'number': (\d+)", _b.read_text()).group(1) if _b.exists() else "0")

for pkg in ("streamlit", "plotly", "gseapy", "pydeseq2", "formulaic", "formulaic_contrasts", "anndata", "h5py",
            "PyWGCNA", "pyvis", "seaborn", "reactome2py", "biomart", "pybigtools", "certifi"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

# Streamlit executes labseq/gui/streamlit_app.py from disk, and the example data is read from disk.
datas += collect_data_files("labseq", include_py_files=True)

for dist in ("streamlit", "pydeseq2", "gseapy", "anndata", "h5py", "plotly", "pandas", "numpy", "scipy",
             "scikit-learn", "matplotlib", "openpyxl", "labseq", "formulaic", "pyarrow", "PyWGCNA", "seaborn",
             "statsmodels", "reactome2py", "biomart", "rsrc", "pybigtools"):
    try:
        datas += copy_metadata(dist)
    except Exception:
        pass

hiddenimports += collect_submodules("labseq")  # every module, including ones added later
hiddenimports += [
    "labseq.modules.data_import", "labseq.modules.rnaseq_qc", "labseq.modules.rnaseq_de",
    "labseq.modules.enrich_ora", "labseq.modules.enrich_gsea", "labseq.modules.report_export",
    "labseq.modules.compare_de", "labseq.modules.gene_lists", "labseq.modules.figure_style",
    "labseq.modules.figure_builder", "labseq.views", "labseq.style", "labseq.labels",
    "labseq.app", "sklearn.decomposition", "openpyxl", "scipy.cluster.hierarchy", "scipy.spatial.distance",
    "scipy.stats", "PIL.TiffImagePlugin", "rsrc", "PyWGCNA.wgcna", "labseq.project",
    # PyInstaller only bundles the matplotlib backends named in matplotlib.use() ("Agg"), but SVG and
    # PDF export load these at save time; without them every SVG/PDF download fails in the portable app.
    "matplotlib.backends.backend_svg", "matplotlib.backends.backend_pdf", "matplotlib.backends.backend_ps",
]

a = Analysis(
    ["launcher.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "PyQt5", "PyQt6", "PySide2", "PySide6", "IPython", "jupyter", "notebook", "pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)

ICONS = Path(SPECPATH) / "icons"
icon = str(ICONS / ("iblabseq.icns" if sys.platform == "darwin" else "iblabseq.ico"))
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="IBlabSeq",
    console=True,  # the window shows the address and closing it quits the app
    icon=icon,
)
coll = COLLECT(exe, a.binaries, a.datas, name="IBlabSeq")

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="IBlabSeq.app",
        bundle_identifier="org.iblabseq.app",
        icon=str(ICONS / "iblabseq.icns"),
        version=_version,
        info_plist={"NSHighResolutionCapable": True, "LSBackgroundOnly": False,
                    "CFBundleShortVersionString": _version, "CFBundleVersion": _build_no},
    )
