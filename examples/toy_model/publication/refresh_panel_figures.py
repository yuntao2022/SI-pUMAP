#!/usr/bin/env python3
"""Re-export all four panels from the plotting notebook and saved embedding.

Run in the full project with NumPy, Matplotlib, and IPython installed.
This never trains a model or overwrites the dataset or saved embedding.
"""
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/toy_figure_matplotlib")
root = Path(__file__).resolve().parent.parent
os.chdir(root)
protected = [root / "data/toy_model_data.npz", root / "training/selected/embedding.npy"]
before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
path = root / "plot_toy_model.ipynb"
notebook = json.loads(path.read_text())
namespace = {"__name__": "__main__"}
for i, cell in enumerate(notebook["cells"]):
    if cell["cell_type"] != "code":
        continue
    exec(compile("".join(cell["source"]), f"{path.name}:cell_{i}", "exec"), namespace)
    if i == 1:
        namespace["display"] = lambda figure: None
after = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
assert before == after, "Dataset or embedding changed while plotting"
print("Dataset and saved embedding are unchanged.")
