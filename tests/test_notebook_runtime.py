"""Integration checks for notebook execution with only allowed libraries."""
from __future__ import annotations

import base64
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from notebook_runtime import run_notebook


def notebook_cell(source):
    return {"cell_type": "code", "metadata": {}, "source": source.splitlines(True),
            "execution_count": 99,
            "outputs": [{"output_type": "stream", "name": "stdout", "text": "STALE"}]}


def write_notebook(path, sources):
    path.write_text(json.dumps({"nbformat": 4, "nbformat_minor": 5, "metadata": {},
                                "cells": [notebook_cell(source) for source in sources]}),
                    encoding="utf-8")


class NotebookRuntimeTests(unittest.TestCase):
    def test_shared_namespace_rich_outputs_and_pipeline_pickle_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.ipynb"
            output = Path(directory) / "executed.ipynb"
            write_notebook(source, [
                "from notebook_runtime import display, Markdown\n"
                "import pandas as pd\n"
                "import matplotlib.pyplot as plt\n"
                "import numpy as np\n"
                "import pickle\n"
                "from sklearn.pipeline import make_pipeline\n"
                "from sklearn.preprocessing import StandardScaler\n"
                "from sklearn.linear_model import LogisticRegression\n"
                "value = 17\n"
                "print('before table')\n"
                "display(pd.DataFrame({'value': [value]}))\n"
                "print('after table')\n"
                "display(Markdown('**Computed** result'))\n"
                "plt.plot([0, 1], [value, value + 1])\n"
                "plt.show()\nplt.close('all')\n",
                "assert value == 17\n"
                "model = make_pipeline(StandardScaler(), LogisticRegression())\n"
                "X = np.array([[0.], [1.], [2.], [3.]])\n"
                "model.fit(X, [0, 0, 1, 1])\n"
                "reloaded = pickle.loads(pickle.dumps(model))\n"
                "np.testing.assert_allclose(model.predict_proba(X), reloaded.predict_proba(X))\n"
                "value + 1\n",
            ])
            with redirect_stdout(io.StringIO()):
                result = run_notebook(source, output)
            self.assertIsNone(result["failed_cell"])
            self.assertEqual(result["executed_cells"], 2)
            saved = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual([cell["execution_count"] for cell in saved["cells"]], [1, 2])
            outputs = saved["cells"][0]["outputs"]
            self.assertEqual(outputs[0]["text"], "before table\n")
            self.assertIn("<table", outputs[1]["data"]["text/html"])
            self.assertEqual(outputs[2]["text"], "after table\n")
            self.assertEqual(outputs[3]["data"]["text/markdown"], "**Computed** result")
            figures = [item for item in outputs if "image/png" in item.get("data", {})]
            self.assertEqual(len(figures), 1)
            self.assertTrue(base64.b64decode(figures[0]["data"]["image/png"]).startswith(b"\x89PNG"))
            self.assertEqual(saved["cells"][1]["outputs"][-1]["data"]["text/plain"], "18")
            self.assertEqual(json.loads(source.read_text())["cells"][0]["execution_count"], 99)

    def test_failure_saves_traceback_and_clears_unexecuted_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "failure.ipynb"
            write_notebook(path, ["print('started')\nraise ValueError('stop here')\n",
                                  "raise AssertionError('must not execute')\n"])
            with redirect_stdout(io.StringIO()):
                result = run_notebook(path)
            self.assertEqual(result["failed_cell"], 1)
            saved = json.loads(path.read_text())
            error = saved["cells"][0]["outputs"][-1]
            self.assertEqual(error["ename"], "ValueError")
            self.assertIn("stop here", "".join(error["traceback"]))
            self.assertIsNone(saved["cells"][1]["execution_count"])
            self.assertEqual(saved["cells"][1]["outputs"], [])

    def test_partial_execution_removes_stale_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "partial.ipynb"
            write_notebook(path, ["answer = 42\nanswer;\n", "print('not executed')\n"])
            with redirect_stdout(io.StringIO()):
                result = run_notebook(path, max_cells=1)
            self.assertEqual(result["executed_cells"], 1)
            saved = json.loads(path.read_text())
            self.assertEqual(saved["cells"][0]["outputs"], [])
            self.assertEqual(saved["cells"][1]["outputs"], [])
            self.assertIsNone(saved["cells"][1]["execution_count"])

    def test_cli_uses_the_same_display_capture_context(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cli.ipynb"
            write_notebook(path, ["from notebook_runtime import display, Markdown\n"
                                  "display(Markdown('**CLI capture**'))\n"])
            process = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/notebook_runtime.py"),
                                      str(path)], text=True, capture_output=True, cwd=ROOT)
            self.assertEqual(process.returncode, 0, process.stderr)
            outputs = json.loads(path.read_text())["cells"][0]["outputs"]
            self.assertEqual(outputs[0]["data"]["text/markdown"], "**CLI capture**")

    def test_cli_resolves_project_helpers_from_root_and_book_working_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            book = Path(directory) / "book"
            book.mkdir()
            path = book / "imports.ipynb"
            for working_directory in (ROOT, ROOT / "book"):
                with self.subTest(cwd=working_directory):
                    write_notebook(path, ["import image_dataset\n"
                                          "from notebook_runtime import display, Markdown\n"
                                          "display(Markdown('**Helpers loaded**'))\n"])
                    process = subprocess.run(
                        [sys.executable, "-B", str(ROOT / "scripts/notebook_runtime.py"), str(path)],
                        text=True, capture_output=True, cwd=working_directory, timeout=60)
                    self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
                    outputs = json.loads(path.read_text())["cells"][0]["outputs"]
                    self.assertEqual(outputs[0]["data"]["text/markdown"], "**Helpers loaded**")


if __name__ == "__main__":
    unittest.main()
