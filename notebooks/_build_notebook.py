"""Development helper: generates notebooks/TRACK_DNA.ipynb from the cell list below.
(The generated .ipynb is the deliverable; this file only keeps the notebook source tidy.)"""

import nbformat as nbf
from pathlib import Path

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


exec(open(Path(__file__).with_name("_cells.py"), encoding="utf-8").read())

import os
stop = os.environ.get("STOP_BEFORE")  # development only: build the notebook up to a heading
if stop:
    cut = [i for i, c in enumerate(cells) if c["source"].startswith(stop)]
    assert cut, f"STOP_BEFORE marker {stop!r} not found"
    cells = cells[:cut[0]]

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"display_name": "Python 3 (TRACK DNA)", "language": "python", "name": "python3"}
nb["metadata"]["language_info"] = {"name": "python"}
# Optional: reuse outputs of an executed notebook for code cells whose source is unchanged
# (lets us add markdown interpretations without executing - and re-testing - the model again).
source_nb = os.environ.get("COPY_OUTPUTS_FROM")
if source_nb:
    executed = nbf.read(Path(__file__).with_name(source_nb), as_version=4)
    done = [c for c in executed.cells if c.cell_type == "code"]
    position, copied = 0, 0
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        match = next((j for j in range(position, len(done)) if done[j].source == cell.source), None)
        assert match is not None, "code changed - execute the notebook instead: " + cell.source[:200]
        cell.outputs, cell.execution_count = done[match].outputs, done[match].execution_count
        position, copied = match + 1, copied + 1
    print(f"Copied outputs of {copied} code cells from {source_nb}")

nbf.write(nb, Path(__file__).with_name("TRACK_DNA.ipynb"))
print(f"Notebook written with {len(cells)} cells")
