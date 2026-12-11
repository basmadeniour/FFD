"""Helpers: percent-format sources -> .ipynb, and a plain-script runner for quick tests."""
import sys, re
from pathlib import Path
import nbformat

def read_cells(paths):
    cells = []
    for p in paths:
        cur, kind = None, None
        for line in Path(p).read_text().splitlines():
            if line.startswith("# %%"):
                if cur is not None: cells.append((kind, "\n".join(cur).strip("\n")))
                kind = "markdown" if "[markdown]" in line else "code"; cur = []
            elif cur is not None:
                cur.append(line)
        if cur is not None: cells.append((kind, "\n".join(cur).strip("\n")))
    out = []
    for kind, src in cells:
        if kind == "markdown":
            src = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in src.splitlines())
        out.append((kind, src))
    return out

def build_notebook(paths, out):
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    for kind, src in read_cells(paths):
        nb.cells.append(nbformat.v4.new_markdown_cell(src) if kind == "markdown" else nbformat.v4.new_code_cell(src))
    nbformat.write(nb, out)
    return len(nb.cells)

def script_text(paths):
    return "\n\n".join(src for kind, src in read_cells(paths) if kind == "code")

if __name__ == "__main__":
    paths = sys.argv[2:]
    if sys.argv[1] == "script":
        print(script_text(paths))
    else:
        print(build_notebook(paths, sys.argv[1]), "cells")
