import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "steam_recommender.ipynb"
MAGIC = "%%writefile "


def written_modules():
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    sources = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
    return {s.splitlines()[0][len(MAGIC):]: s.split("\n", 1)[1] for s in sources if s.startswith(MAGIC)}


def test_notebook_writes_every_module():
    package = {f"recommender/{p.name}" for p in (ROOT / "recommender").glob("*.py") if p.name != "__init__.py"}
    assert set(written_modules()) == package


def test_notebook_code_matches_package():
    # Running the notebook overwrites recommender/ with its Part 0 cells, so the two must not drift apart.
    for path, body in written_modules().items():
        assert body == (ROOT / path).read_text(), f"{path} differs from its cell in {NOTEBOOK.name}"
