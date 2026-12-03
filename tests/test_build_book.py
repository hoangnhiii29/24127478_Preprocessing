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

    def test_linked_result_files_are_copied_and_links_rebased(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "project"
            (source / "book").mkdir(parents=True)
            evidence = source / "results" / "tabular"
            evidence.mkdir(parents=True)
            (source / "_toc.yml").write_text("root: book/intro\n", encoding="utf-8")
            (evidence / "scores.csv").write_text("method,f1\nselected,0.7774\n", encoding="utf-8")
            (evidence / "run_manifest.json").write_text('{"seed": 42}\n', encoding="utf-8")
            (source / "private.csv").write_text("not result evidence\n", encoding="utf-8")
            (source / "book" / "intro.md").write_text(
                "# Results\n\n[Scores](../results/tabular/scores.csv)\n\n"
                "[Manifest](../results/tabular/run_manifest.json)\n\n"
                "[External](https://example.com/scores.csv)\n\n"
                "[Outside results](../private.csv)\n", encoding="utf-8")
            target = Path(directory) / "html"
            self.assertEqual(build_book(source, target), 1)
            page = (target / "intro.html").read_text(encoding="utf-8")
            for name in ("scores.csv", "run_manifest.json"):
                self.assertIn(f'href="results/tabular/{name}"', page)
                self.assertEqual((target / "results" / "tabular" / name).read_bytes(),
                                 (evidence / name).read_bytes())
            self.assertIn('href="https://example.com/scores.csv"', page)
            self.assertIn('href="../private.csv"', page)
            self.assertFalse((target / "private.csv").exists())

    def test_missing_linked_result_is_rejected_before_writing_html(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "project"
            (source / "book").mkdir(parents=True)
            (source / "_toc.yml").write_text("root: book/intro\n", encoding="utf-8")
            (source / "book" / "intro.md").write_text(
                "# Results\n\n[Missing](../results/tabular/missing.csv)\n", encoding="utf-8")
            target = Path(directory) / "html"
            with self.assertRaisesRegex(FileNotFoundError, "Linked result file"):
                build_book(source, target)
            self.assertFalse(target.exists())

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
