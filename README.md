# Hotel Booking Demand preprocessing

**Student:** Nguyen Hoang Nhi. **Student ID:** 24127478.

This project studies hotel booking cancellations with a completed EDA and a tabular
preprocessing chapter. [preprocessing.md](preprocessing.md) is the instructor's
specification; [EDA_SUMMARY.md](EDA_SUMMARY.md) records the completed EDA findings.
The notebooks execute directly with four supporting Python modules.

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
[book/_toc.yml](book/_toc.yml) orders the introduction, EDA, and preprocessing.
Open `book/_build/html/index.html` to review the resulting website.

## Code and retained results

| Source | Purpose |
| --- | --- |
| `book/preprocessing_core.py` | Feature schema, availability exclusions, dates, temporal splits, imputers, encoders, and sklearn pipelines. |
| `book/preprocessing_diagnostics.py` | Repeated MCAR/MICE reconstruction, outlier comparisons, and scaling diagnostics. |
| `book/preprocessing_selection.py` | Fold-contained statistical/tree selection, nested numerical RFECV, PCA, t-SNE, and UMAP. |
| `book/preprocessing_workflow.py` | Comparison loops, cross-validation, duplicate overlap, and VIF diagnostics. |
| `tests/test_preprocessing.py` | Regression checks for preprocessing and leakage safeguards. |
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

The complete assignment still requires one image or text branch and a published
single Jupyter Book, submitted as a GitHub Pages link on Moodle. This tabular
implementation does not claim those remaining deliverables are complete.
