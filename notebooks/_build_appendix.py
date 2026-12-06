"""Development helper: generates notebooks/TRACK_DNA_Academic_Appendix.ipynb from _appendix_cells.py.
(The generated .ipynb is the deliverable; this file only keeps the notebook source tidy.)
Execute afterwards with:
    jupyter nbconvert --to notebook --execute --inplace notebooks/TRACK_DNA_Academic_Appendix.ipynb"""

from pathlib import Path

import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


exec(open(Path(__file__).with_name("_appendix_cells.py"), encoding="utf-8").read())

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"display_name": "Python 3 (TRACK DNA)", "language": "python", "name": "python3"}
nb["metadata"]["language_info"] = {"name": "python"}
nbf.write(nb, Path(__file__).with_name("TRACK_DNA_Academic_Appendix.ipynb"))
print(f"Appendix notebook written with {len(cells)} cells")
