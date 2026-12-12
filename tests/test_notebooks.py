import json

from training import build_notebooks


def test_notebooks_match_generator():
    """The .ipynb files are generated: edit training/build_notebooks.py, then rerun it."""
    for name, nb in build_notebooks.NOTEBOOKS.items():
        on_disk = json.loads((build_notebooks.OUT_DIR / name).read_text(encoding="utf-8"))
        assert on_disk == nb, f"{name} is stale: run python training/build_notebooks.py"


def test_notebook_code_compiles():
    for name, nb in build_notebooks.NOTEBOOKS.items():
        for i, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                src = "\n".join(line for line in src.splitlines() if not line.startswith("%"))
                compile(src, f"{name}[{i}]", "exec")
