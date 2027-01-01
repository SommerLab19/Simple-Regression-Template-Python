"""Führt jedes neue Notebook aus und stellt danach alle Regler auf ihre Extremwerte."""
import re
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

ROOT = Path(__file__).parent.parent
CHAPTERS = sorted(ROOT.glob("0[0-9]_*/*.ipynb"))

# Läuft im Notebook selbst: ruft die Funktion hinter jedem interact() mit allen Min/Max-Kombinationen auf
EXTREMES = """
import itertools as _it
import ipywidgets as _w
from ipywidgets.widgets import widget as _registry

def _limits(w):
    if isinstance(w, _w.FloatLogSlider):
        return [w.base ** w.min, w.base ** w.max]
    if isinstance(w, _w.IntRangeSlider):
        return [(w.min, w.max), (w.min, w.min), (w.max, w.max)]
    if hasattr(w, "options"):
        return list(w._options_values)
    return [w.min, w.max] if hasattr(w, "min") else [False, True]

_found = [w for w in list(_registry._instances.values()) if isinstance(w, _w.interactive)]
assert _found, "kein Regler gefunden"
for _i in _found:
    _names = [w._kwarg for w in _i.kwargs_widgets]
    for _values in _it.product(*map(_limits, _i.kwargs_widgets)):
        _i.f(**dict(zip(_names, _values)))
        plt.close("all")
"""


def run(path, extra=None):
    notebook = nbformat.read(path, as_version=4)
    if extra:
        notebook.cells.append(nbformat.v4.new_code_cell(extra))
    NotebookClient(notebook, timeout=300, kernel_name="python3",
                   resources={"metadata": {"path": str(path.parent)}}).execute()
    return notebook


def test_start_runs():
    run(ROOT / "00_Start.ipynb")


@pytest.mark.parametrize("path", [ROOT / "00_Start.ipynb", *CHAPTERS], ids=lambda p: p.stem)
def test_links_exist(path):
    for cell in nbformat.read(path, as_version=4).cells:
        if cell.cell_type == "markdown":
            for target in re.findall(r"\]\(([^)]+)\)", cell.source):
                assert (path.parent / target).exists(), target


@pytest.mark.parametrize("path", CHAPTERS, ids=lambda p: p.stem)
def test_chapter_runs_and_sliders_survive_extremes(path):
    notebook = run(path, EXTREMES)
    for cell in notebook.cells:
        for output in cell.get("outputs", []):
            assert output.get("name") != "stderr", output["text"]
