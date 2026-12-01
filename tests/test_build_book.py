"""Check that the standard-library builder preserves report evidence."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_book import build_book, render_markdown, render_notebook


class StaticBookTests(unittest.TestCase):
    def test_saved_tables_images_source_and_navigation_survive_build(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "project"
            source.mkdir()
            (source / "book").mkdir()
            (source / "docs").mkdir()
            (source / "_toc.yml").write_text("format: jb-book\nroot: docs/intro\nchapters:\n  - file: book/results\n", encoding="utf-8")
            (source / "docs/intro.md").write_text("# Introduction\n\n[Results](results.ipynb)", encoding="utf-8")
            notebook = {"cells": [
                {"cell_type": "markdown", "source": ["# Analysis\n", "\n", "Measured result: $x^2$."]},
                {"cell_type": "code", "source": ["print('<raw>')"], "outputs": [
                    {"output_type": "stream", "text": "<raw>\n"},
                    {"output_type": "display_data", "data": {"text/html": "<table><tr><td>0.91</td></tr></table>"}},
                    {"output_type": "display_data", "data": {"image/png": "aW1hZ2U="}},
                ]},
            ]}
            (source / "book/results.ipynb").write_text(json.dumps(notebook), encoding="utf-8")
            target = Path(directory) / "html"
            self.assertEqual(build_book(source, target), 2)
            page = (target / "results.html").read_text(encoding="utf-8")
            self.assertIn("<td>0.91</td>", page)
            self.assertIn("data:image/png;base64,aW1hZ2U=", page)
            self.assertIn("&lt;raw&gt;", page)
            self.assertIn('href="intro.html"', page)
            self.assertIn("<msup>", page)
            self.assertIn('href="results.html"', (target / "index.html").read_text(encoding="utf-8"))
            self.assertTrue((target / ".nojekyll").exists())

    def test_runtime_error_is_rejected_instead_of_published_as_success(self):
        notebook = {"cells": [{"cell_type": "code", "source": "1/0", "outputs": [
            {"output_type": "error", "ename": "ZeroDivisionError", "evalue": "division by zero"},
        ]}]}
        with self.assertRaisesRegex(ValueError, "results.ipynb, cell 1: saved runtime error ZeroDivisionError"):
            render_notebook(notebook, "results.ipynb")

    def test_markdown_preserves_equations_code_and_comparison_table(self):
        result = render_markdown("# Compare\n\n| Method | F1 |\n| --- | --- |\n| **PCA** | `0.9` |\n\n$$\\frac{x_1}{n}$$\n\n```python\nx < 2\n```")
        self.assertIn("<table>", result)
        self.assertIn("<strong>PCA</strong>", result)
        self.assertIn("<mfrac>", result)
        self.assertIn("<msub>", result)
        self.assertIn("x &lt; 2", result)
        self.assertNotIn("<script", result)


if __name__ == "__main__":
    unittest.main()
