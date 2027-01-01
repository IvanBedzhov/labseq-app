"""The launcher describes each version from that version's packaging/launcher/sizes.json: every page group of the app
and every add-on must be there, and the texts must be looked at again for every new version."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import labseq
from labseq import addons, app

ROOT = Path(__file__).resolve().parents[1]
SIZES = json.loads((ROOT / "packaging" / "launcher" / "sizes.json").read_text())
GENERIC = {"Home", "Data", "Figures & report"}  # in every area


def _launcher():
    spec = importlib.util.spec_from_file_location("iblabseq_launcher", ROOT / "packaging" / "launcher" / "iblabseq_launcher.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_launcher_texts_are_for_this_version():
    assert SIZES["texts"]["version"] == labseq.__version__, (
        "New version: check the launcher texts (modules, coming, add-ons) in packaging/launcher/sizes.json, then set texts.version")


def test_every_page_group_has_launcher_text():
    mods = {m["id"]: m for m in SIZES["texts"]["modules"]}
    assert set(mods) == set(SIZES["modules"]), "every module with a size needs a text, and the other way round"
    areas = {"rna": app.GROUPS, "chromatin": app.CHROM_GROUPS, "methylation": app.METH_GROUPS, "singlecell": app.SC_GROUPS}
    for mid, groups in areas.items():
        covered = set(mods[mid]["groups"]) | set(mods["integrate"]["groups"])  # "Integration" pages belong to Integrate datasets
        missing = [g for g in groups if g not in GENERIC and g not in covered]
        assert not missing, f"launcher text of {mid} does not cover {missing}: add them to its groups and its description"
        assert mods[mid]["desc"].strip()


def test_every_addon_is_in_the_launcher():
    listed = {a["id"] for a in SIZES["texts"]["addons"]}
    assert set(addons.ADDONS) <= listed


def test_launcher_uses_the_texts_of_the_chosen_version():
    L = _launcher()
    new = L.texts(SIZES)
    assert new["modules"][3][2].startswith("Analysed .h5ad")
    old = L.texts({k: v for k, v in SIZES.items() if k != "texts"})  # versions up to 0.13.0
    assert old["modules"] == L.MODULES and "Processed .h5ad" in old["modules"][3][2]
    plan = L.download_plan(SIZES, True, [], False)
    assert [m["id"] for m in plan["modules"]] == [m["id"] for m in SIZES["texts"]["modules"]]
