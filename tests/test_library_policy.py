"""Keep submitted source and declared dependencies within the assignment list."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
ALLOWED_PACKAGES = {
    "numpy", "pandas", "matplotlib", "seaborn", "scikit-learn", "scipy",
    "statsmodels", "opencv-python", "pillow", "nltk", "spacy", "missingno",
    "imbalanced-learn", "tensorflow", "torch", "kagglehub", "kaggle",
    "datasets", "huggingface-hub",
}
ALLOWED_IMPORTS = {
    "numpy", "pandas", "matplotlib", "seaborn", "sklearn", "scipy",
    "statsmodels", "cv2", "PIL", "nltk", "spacy", "missingno", "imblearn",
    "tensorflow", "torch", "kagglehub", "kaggle", "datasets", "huggingface_hub",
}


class LibraryPolicyTests(unittest.TestCase):
    def test_requirements_declare_only_permitted_packages(self):
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            package = re.split(r"[<>=!~\[;\s]", line, maxsplit=1)[0].lower().replace("_", "-")
            with self.subTest(requirement=line):
                self.assertIn(package, ALLOWED_PACKAGES)

    def test_python_and_notebook_sources_import_only_permitted_modules(self):
        directories = [ROOT / "src", ROOT / "scripts", ROOT / "tests"]
        local_modules = {path.stem for directory in directories for path in directory.glob("*.py")}
        permitted = set(sys.stdlib_module_names) | ALLOWED_IMPORTS | local_modules
        sources = []
        for directory in directories:
            for path in directory.glob("*.py"):
                sources.append((str(path.relative_to(ROOT)), path.read_text(encoding="utf-8-sig")))
        for path in (ROOT / "book").glob("*.ipynb"):
            notebook = json.loads(path.read_text(encoding="utf-8"))
            for index, cell in enumerate(notebook["cells"]):
                if cell["cell_type"] == "code":
                    sources.append((f"{path.name}, cell {index + 1}", "".join(cell["source"])))
        for name, source in sources:
            with self.subTest(source=name):
                tree = ast.parse(source, filename=name)
                for node in ast.walk(tree):
                    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                            and node.func.attr == "format"
                            and isinstance(node.func.value, ast.Attribute)
                            and node.func.value.attr == "style"):
                        self.fail(f"{name}:{node.lineno} uses the optional Jinja2 Styler renderer")
                    if isinstance(node, ast.Import):
                        modules = [alias.name for alias in node.names]
                    elif isinstance(node, ast.ImportFrom) and node.level == 0:
                        modules = [node.module or ""]
                    else:
                        continue
                    for module in modules:
                        self.assertIn(module.split(".", 1)[0], permitted,
                                      f"{name}:{node.lineno} imports {module}")


if __name__ == "__main__":
    unittest.main()
