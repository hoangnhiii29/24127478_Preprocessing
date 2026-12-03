"""Execute this project's notebooks without the Jupyter execution packages.

Only Python's standard library and the assignment's allowed plotting/data
libraries are used. Cells share one Python namespace and execute in order.
Rich outputs remain ordinary notebook JSON, readable by notebook viewers and
the project's static book builder. This is deliberately a Python-cell runner;
IPython magics, shell escapes, widgets and asynchronous cells are unsupported.
"""
from __future__ import annotations

import argparse
import ast
import base64
from contextlib import redirect_stderr, redirect_stdout
from contextvars import ContextVar
from dataclasses import dataclass
import io
import json
import linecache
import os
from pathlib import Path
import sys
import time
import traceback


# Applied before the CLI imports numerical libraries. Respect explicit caller
# settings; these environment variables also work with standard Python alone.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_variable, "2")


@dataclass(frozen=True)
class Markdown:
    """A small Markdown value understood by this runner and notebook viewers."""

    data: str

    def _repr_markdown_(self):
        return self.data

    def __str__(self):
        return self.data


_active_outputs = ContextVar("notebook_outputs", default=None)


def _mime_bundle(value):
    data = {"text/plain": str(value) if isinstance(value, Markdown) else repr(value)}
    for attribute, mime in (("_repr_markdown_", "text/markdown"),
                            ("_repr_html_", "text/html")):
        representation = getattr(value, attribute, None)
        if callable(representation):
            rendered = representation()
            if isinstance(rendered, str):
                data[mime] = rendered
    return data


def display(*values):
    """Capture rich values during execution; print them in ordinary Python."""
    outputs = _active_outputs.get()
    for value in values:
        if value is None:
            continue
        if outputs is None:
            print(value)
        else:
            outputs.append({"output_type": "display_data", "data": _mime_bundle(value),
                            "metadata": {}})


class _NotebookStream(io.TextIOBase):
    def __init__(self, outputs, name):
        self.outputs = outputs
        self.name = name

    @property
    def encoding(self):
        return "utf-8"

    def writable(self):
        return True

    def write(self, text):
        if not text:
            return 0
        if (self.outputs and self.outputs[-1].get("output_type") == "stream"
                and self.outputs[-1]["name"] == self.name):
            self.outputs[-1]["text"] += text
        else:
            self.outputs.append({"output_type": "stream", "name": self.name, "text": text})
        return len(text)

    def flush(self):
        pass


def _execute_python(source, filename, namespace):
    """Execute a cell and display its last expression as a notebook would."""
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    tree = ast.parse(source, filename=filename)
    last = tree.body[-1] if tree.body else None
    # A trailing semicolon explicitly suppresses automatic expression display.
    automatic_display = isinstance(last, ast.Expr) and not source.rstrip().endswith(";")
    if automatic_display:
        tree.body.pop()
    exec(compile(tree, filename, "exec", dont_inherit=True), namespace)
    if automatic_display:
        result = eval(compile(ast.Expression(last.value), filename, "eval", dont_inherit=True),
                      namespace)
        if result is not None:
            namespace["_"] = result
            display(result)


def run_notebook(path, output_path=None, max_cells=None):
    """Run Python cells, save their outputs and return an execution summary.

    On a cell failure, its traceback is saved and remaining cells are left
    unexecuted. All old code outputs are cleared first, including cells beyond
    ``max_cells``, so incomplete runs cannot retain misleading saved evidence.
    Source notebooks are overwritten unless an explicit output path is given.
    """
    path = Path(path).resolve()
    destination = Path(output_path).resolve() if output_path else path
    notebook = json.loads(path.read_text(encoding="utf-8-sig"))
    notebook.setdefault("metadata", {}).pop("ablation_refresh", None)

    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
            for key in ("execution_scope", "coverage_output_refresh", "ablation_refresh"):
                cell.setdefault("metadata", {}).pop(key, None)
    if max_cells is not None and max_cells < 1:
        raise ValueError("max_cells must be a positive integer.")

    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    original_show = plt.show
    original_path = sys.path[:]
    project_root = Path(__file__).resolve().parents[1]
    # Keep sibling imports available for other notebooks while resolving this
    # project's helpers independently of the caller's working directory.
    sys.path[:0] = [str(path.parent), str(project_root / "src"),
                    str(project_root / "scripts")]
    namespace = {"__name__": "__main__", "__file__": str(path),
                 "display": display, "Markdown": Markdown}
    executed, failed_cell = 0, None
    started = time.perf_counter()
    try:
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            if max_cells is not None and executed >= max_cells:
                break
            executed += 1
            cell["execution_count"] = executed
            outputs = cell["outputs"]
            token = _active_outputs.set(outputs)
            captured_figures = set()

            def capture_figures(*args, **kwargs):
                for number in plt.get_fignums():
                    buffer = io.BytesIO()
                    figure = plt.figure(number)
                    figure.savefig(buffer, format="png", bbox_inches="tight")
                    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
                    if encoded not in captured_figures:
                        outputs.append({"output_type": "display_data",
                                        "data": {"image/png": encoded,
                                                 "text/plain": repr(figure)},
                                        "metadata": {}})
                        captured_figures.add(encoded)

            plt.show = capture_figures
            print(f"{path.name}: code cell {executed} (document cell {index + 1})", flush=True)
            try:
                with redirect_stdout(_NotebookStream(outputs, "stdout")), \
                        redirect_stderr(_NotebookStream(outputs, "stderr")):
                    _execute_python("".join(cell.get("source", [])),
                                    f"{path.name}:cell-{index + 1}", namespace)
                    capture_figures()
            except Exception as error:
                outputs.append({"output_type": "error", "ename": type(error).__name__,
                                "evalue": str(error),
                                "traceback": traceback.format_exception(type(error), error,
                                                                        error.__traceback__)})
                failed_cell = index + 1
                break
            finally:
                _active_outputs.reset(token)
                plt.close("all")
    finally:
        plt.show = original_show
        sys.path[:] = original_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
                               encoding="utf-8")
    return {"notebook": str(destination), "executed_cells": executed,
            "failed_cell": failed_cell, "seconds": time.perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--output", type=Path, help="Save to a copy instead of replacing the source.")
    parser.add_argument("--max-cells", type=int, help="Execute only the first N code cells.")
    arguments = parser.parse_args()
    result = run_notebook(arguments.notebook, arguments.output, arguments.max_cells)
    print(json.dumps(result, ensure_ascii=False))
    if result["failed_cell"] is not None:
        raise SystemExit(1)


if __name__ == "__main__":
    # Notebook code imports this module by name; share the active output context
    # with the module that is already executing as the CLI entry point.
    sys.modules.setdefault("notebook_runtime", sys.modules[__name__])
    main()
