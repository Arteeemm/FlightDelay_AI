"""Выполняет ноутбуки и сохраняет их с результатами:  python tools/run_notebooks.py 02 03 04"""
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

NB = Path(__file__).resolve().parents[1] / "notebooks"
for key in sys.argv[1:]:
    path = next(NB.glob(f"{key}_*.ipynb"))
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=None, kernel_name="python3",
                   resources={"metadata": {"path": str(NB)}}).execute()
    nbformat.write(nb, path)
    print("executed", path.name, flush=True)
