# Hotel Booking Demand & Intel Image Classification preprocessing

**Student:** Nguyen Hoang Nhi. **Student ID:** 24127478.

This project studies hotel booking cancellations with a completed EDA and a tabular
preprocessing chapter, plus initial inspection of the Intel image dataset.
[preprocessing.md](preprocessing.md) is the instructor's
specification; [EDA_SUMMARY.md](EDA_SUMMARY.md) records the completed EDA findings.
The tabular notebooks execute directly with four supporting Python modules;
the image chapter uses two helper modules.

## Environment and dataset

Use **Python 3.13.9** and the pinned packages in [requirements.txt](requirements.txt).
If the project environment already exists, activate it from the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
python --version
```

For a fresh checkout, install Python 3.13.9 and set up the pinned environment:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The source is [Hotel Booking Demand on Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand):
119,390 bookings, 32 columns, mixed numerical and categorical inputs, and binary
target `is_canceled`. Arrivals span July 2015 to August 2017. The
[dataset paper](https://doi.org/10.1016/j.dib.2018.11.126) explains the source.

Both tabular notebooks call `ensure_dataset` before loading data, so **Run All**
prepares the dataset on a fresh checkout. The helper preserves an existing
`data/raw/hotel_bookings.csv`; otherwise it downloads and validates the public Kaggle
copy. The first download requires internet access. If authentication is required,
download the CSV from the dataset page and place it at that path. Raw data stays
outside Git.

Optionally, prepare the dataset in advance from the repository root:

```powershell
python -c "from pathlib import Path; from book.preprocessing_core import ensure_dataset; print(ensure_dataset(Path.cwd()))"
```

The input used for the saved results has SHA-256
`7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06`.
Legitimate CSV copies can have different hashes because of line endings.

## Execute and build

Open [the EDA](book/01_EDA_tabular.ipynb) or
[the preprocessing chapter](book/02_preprocessing_tabular.ipynb) in Jupyter or a
notebook editor and select the `.venv` Python kernel. Run cells in order or use
**Run All**. To preserve saved EDA outputs during execution checks, use a temporary
copy in `book/`.

To execute the preprocessing notebook from PowerShell, activate `.venv` first so
the `python3` notebook kernel resolves the project Python. No notebook generation
step is needed:

```powershell
.\.venv\Scripts\Activate.ps1
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 book/02_preprocessing_tabular.ipynb
python -m unittest discover -s tests -v
jupyter-book build book
```

Execution recomputes experiments, saves notebook outputs, exports all 47 CSVs and
the manifest, and refits the model. The timeout is per cell. To render saved outputs,
run `jupyter-book build book` alone. [book/_config.yml](book/_config.yml) disables execution during builds;
[book/_toc.yml](book/_toc.yml) orders the introduction, tabular EDA/preprocessing,
and initial image inspection.
Open `book/_build/html/index.html` to review the resulting website.

## Intel image dataset initial inspection

Notebook [04_EDA_image.ipynb](book/04_EDA_image.ipynb) implements **Dataset Loading &
Initial Inspection** in English. The source is
[Intel Image Classification on Kaggle](https://www.kaggle.com/datasets/puneet6060/intel-image-classification),
identifier `puneet6060/intel-image-classification`, with dataset version 2 pinned for
reproducibility across runs. The
[kagglehub](https://github.com/Kaggle/kagglehub#download-dataset) library downloads
the data through Python; [Pillow](https://pillow.readthedocs.io/en/stable/) reads
and checks each image. Library versions are pinned in `requirements.txt` alongside
the existing dependencies.

After creating or activating the Python 3.13.9 environment as described above,
update the dependencies:

```powershell
python -m pip install -r requirements.txt
```

Open the notebook, select the `.venv` kernel, and choose **Restart Kernel & Run
All**. No manual ZIP download, data copying, or path editing is needed. The first
run requires Internet access and write permission in the project directory; the
notebook calls `kagglehub.dataset_download` through public access without calling
`login()` or requesting an API token. Once the local dataset is complete and
passes integrity checks, the notebook reuses it without downloading it again.
The payload is stored in `.cache/intel-image-classification/dataset-v2/`; the
adjacent `integrity.json` records file paths, sizes, and SHA-256 hashes from the
successful download. Subsequent runs verify the inventory and hashes and can run
offline while the data remains intact. This is a project cache rather than a
personal cache under the notebook author's account directory.
Paths are located from project markers using `pathlib.Path`, so the notebook can
run from the repository root or `book/`, including after cloning to another machine.

To execute and save outputs from the repository root in PowerShell with `.venv`
activated:

```powershell
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 book/04_EDA_image.ipynb
python -m unittest discover -s tests -p "test_image*.py" -v
jupyter-book build book
```

Alternatively, run from `book/` with the same environment activated:

```powershell
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 04_EDA_image.ipynb
```

`_toc.yml` includes the image chapter in the book. The current
`execute_notebooks: "off"` setting preserves the rendering of saved chapter
outputs; `jupyter-book build book` alone does not re-execute the notebook. Run the
image chapter execution command before building to publish updated results.
Each **Restart & Run All** initializes variables and recomputes statistics from
the actual images without relying on old outputs. Raw data and cache paths are
excluded by `.gitignore`; do not commit image data to GitHub.

If downloading fails, the notebook stops with an explanatory error instead of
generating substitute data or statistics. Check connectivity to Kaggle,
proxy/firewall settings, disk space, and write permission at the reported path,
then rerun. If Kaggle returns an access error, check that the source is still
public and that the network allows access; a manual ZIP download is unnecessary.
If the local dataset is incomplete or has changed, follow the recovery guidance
in the error message. Restore missing files from a trusted copy, or manually
preserve/move the damaged cache directory outside its managed location and rerun
so the notebook can download a new copy automatically. The notebook does not
automatically delete, move, or overwrite original data.

Count tables, metadata, corrupted-image reports, and the summary remain in Python
variables for further analysis. Unlabeled `seg_pred` images are counted separately;
the requirement of at least 5 classes and 5,000 labeled images applies only to
train/test and is evaluated from image-reading results. The sample grid uses a
fixed seed, with one train class per row and up to three readable images per class.
The notebook preserves original images and reads pixels one image at a time
without loading the entire dataset into RAM.

This chapter covers initial inspection only. In-depth image EDA, pHash duplicate
detection, resizing, color-space conversion, normalization, augmentation,
PCA/t-SNE, and model training will be implemented later.

Verified on **23 November 2026**, using Python 3.13.9 and the pinned dependencies:

| Test | Result |
| --- | --- |
| Fresh Run | The project cache did not exist; the notebook automatically downloaded dataset version 2 through `kagglehub`, executed all eight code cells, and saved outputs. |
| Restart & Run All | The complete notebook executed in a new kernel from the repository root and reused the valid cache. |
| Repeated Execution | Another new kernel ran from `book/`; `kagglehub.dataset_download` was blocked in both repeated runs. No additional download or duplicate payload was created; metadata, summary-table, and sample-list hashes matched the first run. |
| Jupyter Book | `jupyter-book build book` succeeded and generated `04_EDA_image.html` with tables and the image grid. Three existing heading warnings came from `01_EDA_tabular.ipynb`; the image chapter produced no build warnings. |

Observed results: **6 classes, 14,034 train images, 3,000 test images, 7,301
prediction images; 24,335 successfully decoded images, 0 corrupted image files**.
The 17,034 readable labeled images meet the initial dataset selection criteria.
These figures record the verification run; the notebook always recomputes them
from the data rather than using them as constants. The full project test suite
had **22 passed, 1 skipped**: Windows did not grant permission to create the
symlink fixture. Tests for corrupted images, missing/changed cache files, invalid
manifests, and reproducible sampling all passed. Local execution evidence is
stored in `.cache/verification/image/` (not committed).

## Code and retained results

| Source | Purpose |
| --- | --- |
| `book/preprocessing_core.py` | Feature schema, availability exclusions, dates, temporal splits, imputers, encoders, and sklearn pipelines. |
| `book/preprocessing_diagnostics.py` | Repeated MCAR/MICE reconstruction, outlier comparisons, and scaling diagnostics. |
| `book/preprocessing_selection.py` | Fold-contained statistical/tree selection, nested numerical RFECV, PCA, t-SNE, and UMAP. |
| `book/preprocessing_workflow.py` | Comparison loops, cross-validation, duplicate overlap, and VIF diagnostics. |
| `book/image_dataset.py` | Automatic Intel dataset download, nested split discovery, and local integrity verification. |
| `book/image_inspection.py` | Image counts, metadata, corruption reporting, sample selection, and initial summary. |
| `tests/test_preprocessing.py` | Regression checks for preprocessing and leakage safeguards. |
| `tests/test_image_inspection.py` | Regression checks for image dataset preparation and initial inspection. |
| `book/preprocessing_results/` | All 47 CSVs and `run_manifest.json`, including detailed results only summarized in notebook displays. |

The manifest records seeds, versions, source/helper hashes, cutoffs, and the selected
configuration. The fitted pipeline is regenerated at
`data/processed/hotel_cancellation_pipeline.joblib`. To load it, add `book/` to
`sys.path` and retain the recorded library versions and helper class import paths.
`prepare_predictors` accepts creation records without target/outcome fields;
`prepare_data` also builds evaluation metadata and labels. Target-encoding training
requires date metadata, never predictor dates.

`.venv/`, `.cache/`, Python caches, raw/processed data, and `book/_build/` remain
local and ignored. Source notebooks with saved outputs, helpers, tests, book
configuration, and experimental evidence belong in the source repository.

## Requirements and interpretation

Mandatory tabular comparisons include mean/median/mode, KNN 3/5/10, genuine MICE,
10% artificial MCAR masking and RMSE; IQR, Z-score, Isolation Forest and LOF grids,
DBSCAN, Jaccard and KS; Min-Max, Standard, Robust and Quantile scaling; five
encodings with VIF; statistical/model selection, numerical RFECV and five-fold F1;
PCA, t-SNE, and UMAP for this large source dataset. Both quantile output
distributions are retained, although the instructor permits either one. Levene's
test is discretionary. Explicit `[Nâng cao]` class resampling is optional and was
not implemented; the required advanced encoders remain included.

Chronological reconstruction, outcome-maturity purging, duplicate sensitivity,
repeated masks, normalized errors, ablations, dummy baselines, and tests are additional
safeguards. EDA recommendations guide comparisons; its Little-test result is
qualified as unreliable. VIF and PCA explained variance are reported separately.

The final pipeline uses validation selection followed by one frozen test
evaluation. This dataset has no initial snapshots or stable booking IDs. Date
reconstruction assumes arrival/lead-time consistency; mature-outcome cohorts, left
truncation, the arrival window, temporal shift, and repeated validation comparisons
limit prospective claims. Diagnostic subsamples are disclosed; full-snapshot
comparisons and the final refit use all eligible rows. Timing columns vary between
runs even when seeds and dependencies match.

## GitHub Pages

When ready to publish, choose **Settings → Pages → Source: GitHub Actions** in the
GitHub repository, then manually run **Deploy Jupyter Book** from its Actions tab.
The workflow in [.github/workflows/deploy-book.yml](.github/workflows/deploy-book.yml)
builds saved notebook outputs and deploys `book/_build/html` as a Pages artifact.
Generated HTML stays out of the source branch; the workflow runs only on manual
dispatch. Commit and push the reviewed sources before invoking it.

The complete assignment still requires the remaining image EDA and preprocessing
work, plus a published single Jupyter Book submitted as a GitHub Pages link on
Moodle. The initial image inspection does not complete those remaining deliverables.
