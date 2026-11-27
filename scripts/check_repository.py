"""Validate this source package without training or model downloads."""
from pathlib import Path
import ast
import json
ROOT = Path(__file__).resolve().parents[1]
python_count = 0
for p in ROOT.rglob("*.py"):
    if any(x in p.parts for x in (".git", "__pycache__", ".venv")):
        continue
    ast.parse(p.read_text(encoding="utf-8-sig"), filename=str(p))
    python_count += 1
notebooks = 0
for p in ROOT.rglob("*.ipynb"):
    nb = json.loads(p.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4, str(p)
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            assert not cell.get("outputs"), str(p) + ": unexpected cached output"
    notebooks += 1
result = json.loads((ROOT / "results/metrics.json").read_text(encoding="utf-8"))
assert result.get("scope"), "Metric scope must be documented"
print(f"Verified {python_count} Python files, {notebooks} notebooks, and scoped results metadata.")
