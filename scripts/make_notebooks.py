"""Turn each guides/0N_*.py into notebooks/0N_*.ipynb.

The docstring becomes the first markdown cell, with the example's question as its title.
Top-level statements become code cells, split wherever the script has a blank line
between them, so the notebook follows the script's own paragraphs. A first code cell
moves into guides/, so the shared helper and the plots/ folder are found.

    uv run --no-project --with nbformat python scripts/make_notebooks.py
"""
import ast
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
SETUP = 'import os, sys\nos.chdir("../guides")  # the guides read _data.py and write plots/ here\nsys.path.insert(0, ".")\n# Set ASENSE_DATA first if your export is not in ../asense-dataset/data'


def cells(source: str) -> list:
    tree = ast.parse(source)
    lines = source.splitlines()
    doc = ast.get_docstring(tree) or ""
    title, _, rest = doc.partition("\n")
    out = [nbformat.v4.new_markdown_cell(f"# {title.strip()}\n{rest}".rstrip())]
    out.append(nbformat.v4.new_code_cell(SETUP))
    body = tree.body[1:] if doc else tree.body
    groups: list[list[ast.stmt]] = []
    for node in body:
        start = (node.decorator_list[0].lineno if getattr(node, "decorator_list", None) else node.lineno)
        prev_end = groups[-1][-1].end_lineno if groups else None
        # Comments right above a statement belong to it.
        while start > 1 and lines[start - 2].lstrip().startswith("#"):
            start -= 1
        node._start = start
        if prev_end is None or any(not lines[i].strip() for i in range(prev_end, start - 1)):
            groups.append([node])
        else:
            groups[-1].append(node)
    for g in groups:
        code = "\n".join(lines[g[0]._start - 1 : g[-1].end_lineno])
        out.append(nbformat.v4.new_code_cell(code))
    return out


def main() -> None:
    (ROOT / "notebooks").mkdir(exist_ok=True)
    for script in sorted((ROOT / "guides").glob("0*.py")):
        nb = nbformat.v4.new_notebook()
        nb.cells = cells(script.read_text())
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        target = ROOT / "notebooks" / f"{script.stem}.ipynb"
        nbformat.write(nb, target)
        print(f"{target.relative_to(ROOT)}: {len(nb.cells)} cells")


if __name__ == "__main__":
    main()
