# Writing a module

A module is one analysis page. It declares what it needs, reads inputs from the
shared `Workspace`, and stores its results back so other modules can use them.

```python
# labseq/modules/my_analysis.py
import streamlit as st

from labseq import ui
from labseq.core.registry import Module
from labseq.core.workspace import Workspace


class MyAnalysis(Module):
    def render(self, ws: Workspace) -> None:
        st.title("My analysis")
        if not ui.needs(ws, self):        # explains what is missing (e.g. "run DE first")
            return
        res = ui.pick_result(ws, "de", "Comparison", "my_de")   # a DEResult
        top = res.significant().head(20)
        st.dataframe(top)
        ws.put("my_kind", res.name, top)  # make results available to other modules


MODULE = MyAnalysis(
    id="my_analysis",
    name="My analysis",
    category="Gene sets & pathways",      # sidebar section; new names create new sections
    description="One line shown in the module library.",
    icon=":material/biotech:",
    requires=("de",),                     # data kinds: counts, samples, de, ora, gsea, …
    provides=("my_kind",),
)
```

Then add `"my_analysis"` to `BUILTIN` in `labseq/modules/__init__.py` (needed so
the portable build includes it).

## Conventions

- Keep the computation in `labseq/analysis/` as plain functions that take and return
  pandas objects, and test them in `tests/`. The module file only does the UI.
- Show figures with `ui.figure(ws, key, plotly_fig, static=lambda: matplotlib_fig, …)`:
  that gives SVG/PDF/PNG downloads and the *Add to report* button for free.
- Show tables with `ui.table_download(df, name, key)` for CSV/Excel downloads.
- Long computations: wrap in `with st.spinner(...)` and take `labseq.analysis.compute.LOCK`
  if they use worker processes.

## Modules from another package

A separate Python package can add modules without changing this repository:

```toml
[project.entry-points."labseq.modules"]
my_analysis = "my_package.my_module:MODULE"
```

Install it into the same environment and restart LabSeq.
