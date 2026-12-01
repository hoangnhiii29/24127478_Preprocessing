# Hotel Booking Demand & Intel Image Classification preprocessing

**Student:** Nguyen Hoang Nhi. **Student ID:** 24127478.

This project studies hotel booking cancellations with a completed EDA and a tabular
preprocessing chapter, plus statistical EDA of the Intel image dataset.
The source notebooks are executed by a local Python runner and published by a
local static book builder. Both tools use Python's standard library.

## Repository layout

`book/` contains only source notebooks, including their saved outputs.
Reusable Python modules live in `src/`; execution and website-building tools live
in `scripts/`. Run the commands below from the repository root unless stated
otherwise.

```text
book/               Source notebooks (.ipynb only)
src/                Reusable preprocessing and image-inspection modules
scripts/            Notebook runner and static book builder
docs/               Introduction and supporting documentation
results/tabular/    Retained tabular CSV evidence and run manifest
results/image_eda/  Image EDA statistics, duplicate decisions, and run manifest
data/raw/           Local original datasets (ignored)
data/processed/     Generated datasets and fitted pipeline (ignored)
tests/              Regression tests
.github/workflows/  GitHub Pages workflow
_build/html/        Generated website (ignored)
_config.yml         Book title and author
_toc.yml            Introduction and notebook chapter order
README.md           Setup, execution, and project notes
requirements.txt    Pinned dependencies
.gitignore          Local data, cache, and build exclusions
```

The runner and notebook setup locate `src/` and `scripts/` from repository
markers. Shared modules keep their existing import names so the saved `pickle`
pipeline can still resolve its helper classes. Book configuration remains at the
repository root and references `docs/intro.md` and notebooks under `book/`.

## Environment and dataset

Use **Python 3.13.9** and the pinned packages in [requirements.txt](requirements.txt).
The direct third-party dependencies are limited to NumPy, pandas, Matplotlib,
seaborn, scikit-learn, SciPy, statsmodels, missingno, Pillow, and the permitted
Kaggle downloader `kagglehub`. Python standard-library modules are also used.
UMAP is implemented locally; notebook execution, displays, persistence, and HTML
building do not import additional third-party packages.

Allowed packages may install their own dependencies transitively (for example,
scikit-learn's internal dependencies). These are not independently declared or
imported by project code. Removing them from the environment would break the
allowed packages themselves. Create a fresh virtual environment to avoid retaining
unneeded packages from an older project environment.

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
python -c "from pathlib import Path; import sys; sys.path.insert(0, 'src'); from preprocessing_core import ensure_dataset; print(ensure_dataset(Path.cwd()))"
```

The input used for the saved results has SHA-256
`7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06`.
Legitimate CSV copies can have different hashes because of line endings.

## Execute and build

Execute the source notebooks from PowerShell with the project environment active:

```powershell
.\.venv\Scripts\Activate.ps1
python scripts/notebook_runtime.py book/01_EDA_tabular.ipynb
python scripts/notebook_runtime.py book/02_preprocessing_tabular.ipynb
python scripts/notebook_runtime.py book/04_EDA_image.ipynb
python -m unittest discover -s tests -v
python scripts/build_book.py
```

The runner executes code cells in order in a fresh shared namespace, captures
stdout, tables, Markdown, and Matplotlib plots, and saves notebook outputs. It
stops if a cell fails. The preprocessing chapter recomputes experiments, exports
the result CSVs and manifest, and refits the model. Numerical-library thread
counts are set before imports without a third-party thread-control library.

To render existing saved outputs without executing experiments, run
`python scripts/build_book.py` alone. The builder reads notebook JSON, the title in
[_config.yml](_config.yml), and the chapter order in
[_toc.yml](_toc.yml). It renders HTML tables, embedded images, Markdown,
and native MathML formulas, and refuses to publish saved runtime-error outputs.
It uses no external renderer, kernel, Markdown parser, or remote JavaScript/CSS.
The assignment explicitly permits choosing the static book-building tool; this
implementation keeps one book and its sources in the repository.
Open `_build/html/index.html` to review the resulting website.

Historical folder-reorganization checks on **1 December 2026**: **38 tests passed
and 1 symlink test was skipped** because Windows did not grant permission to
create links. All **34 code cells** passed syntax checks, and the setup cell of
each notebook executed successfully from both the repository root and `book/`
(six smoke runs saved outside the source notebooks). The static book built all
four chapters with valid navigation, and the existing fitted `pickle` pipeline
still loaded with helpers from `src/`. The original hotel CSV retained the SHA-256
recorded above; at that stage, all saved notebook outputs and retained result files
were unchanged.

RFECV policy verification on **1 December 2026** ran **55 tests: 54 passed and
1 Windows symlink test was skipped**. On the fixed **6,000-row training sample**,
the common outer-CV start moves from **15 July to 1 September 2015**, a delay of
**48 days**. All five outer training histories support five inner folds. The
first outer fold's inner validation windows contain **108, 101, 102, 111, and
101 rows**, with at least **25 observations per class** in every window. These
figures document the regression checks and fold-planning verification.

## Intel image dataset EDA

Notebook [04_EDA_image.ipynb](book/04_EDA_image.ipynb) implements **Dataset Loading,
Initial Inspection, and Statistical EDA** in English. The source is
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

Run the image notebook with the local runner shown below. No manual ZIP download,
data copying, or path editing is needed. The first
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
python scripts/notebook_runtime.py book/04_EDA_image.ipynb
python -m unittest discover -s tests -p "test_image*.py" -v
python scripts/build_book.py
```

Alternatively, run from `book/` with the same environment activated:

```powershell
python ../scripts/notebook_runtime.py 04_EDA_image.ipynb
```

`_toc.yml` includes the image chapter in the book. The builder renders saved
chapter outputs and does not re-execute the notebook. Run the image chapter
execution command before building to publish updated results.
Each runner invocation initializes variables and recomputes statistics from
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

The statistical EDA adds 64-bit pHash candidate detection, decoded-pixel SHA-256
confirmation, class proportions and the largest/smallest class ratio, complete
RGB histograms and Gaussian KDE, and per-image brightness/contrast boxplots.
Histogram and KDE calculations use all native-size pixels; KDE uses a fixed
bandwidth of 3 intensity units and has no boundary correction. Brightness and
contrast use mean and population standard deviation of the luminance proxy
`0.299 R + 0.587 G + 0.114 B`.

Duplicate decisions are retained in `results/image_eda/duplicate_manifest.csv`.
Use `training_keep` to select training observations. Exact-pixel copies and
explicitly reviewed near pairs can trigger exclusions; unconfirmed perceptual
matches carry review flags. Official test images are preserved, and confirmed
train copies of test images are excluded from the training view. The notebook
also records exclusions in the unlabeled prediction view and quarantines
confirmed training groups with contradictory labels. Original files are never
deleted or rewritten. CSV exports contain relative paths, and `run_manifest.json`
records dataset integrity, software versions, decisions, and result checksums.

The planned `05_preprocessing_image.ipynb` chapter will compare resizing,
color-space conversion, normalization, augmentation, PCA/t-SNE, and classifiers.
KS tests belong to its before/after-normalization comparisons; this EDA chapter
does not report them as completed.

The original image inventory contains **6 classes,
14,034 train images, 3,000 test images, 7,301
prediction images; 24,335 successfully decoded images, 0 corrupted image files**.
The 17,034 readable labeled images meet the initial dataset selection criteria.
The notebook recomputes counts and statistics from the verified data rather than
using these observations as constants. Tests cover corrupted images,
missing/changed cache files, invalid manifests, reproducible sampling,
duplicate-search completeness and split policies, and full-pixel statistics.
A symlink test may be skipped on Windows if creating symlinks is not permitted.

## Code and retained results

| Source | Purpose |
| --- | --- |
| `src/preprocessing_core.py` | Feature schema, availability exclusions, dates, temporal splits, imputers, encoders, and sklearn pipelines. |
| `src/preprocessing_diagnostics.py` | Repeated MCAR/MICE reconstruction, outlier comparisons, and scaling diagnostics. |
| `src/preprocessing_selection.py` | Fold-contained statistical/tree selection, nested numerical RFECV, PCA, t-SNE, and UMAP. |
| `src/preprocessing_workflow.py` | Comparison loops, cross-validation, duplicate overlap, and VIF diagnostics. |
| `src/manual_umap.py` | Local UMAP implementation using only approved numerical libraries. |
| `scripts/notebook_runtime.py` | Standard-library notebook execution and display capture, with Matplotlib for plots. |
| `scripts/build_book.py` | Standard-library static book renderer, saved tables/plots, and native MathML. |
| `src/image_dataset.py` | Automatic Intel dataset download, nested split discovery, and local integrity verification. |
| `src/image_inspection.py` | Image counts, metadata, corruption reporting, sample selection, and initial summary. |
| `src/image_duplicates.py` | pHash candidate search, decoded-pixel identity, and deterministic duplicate keep/exclude decisions. |
| `src/image_statistics.py` | Full-pixel RGB histograms/KDE and image-level brightness/contrast. |
| `tests/test_preprocessing.py` | Regression checks for preprocessing and leakage safeguards. |
| `tests/test_image_inspection.py` | Regression checks for image dataset preparation and initial inspection. |
| `tests/test_image_duplicates.py` | Duplicate-search completeness, collision handling, and split/label safeguards. |
| `tests/test_image_statistics.py` | Pixel-weighted summaries, full-count KDE, and image-level intensity checks. |
| `results/tabular/` | Exported result CSVs and `run_manifest.json`, retained as reproducible evidence separately from the source notebooks. |

The preprocessing notebook retains its summary tables and includes a full-results
appendix showing the exported result tables without row or column truncation,
with scientific notation for floating-point values. Commit the result CSVs and
`run_manifest.json` with the notebook so a fresh clone contains the detailed
evidence. Other generated files in the results directory remain ignored.

Running the preprocessing notebook recomputes its result CSVs and
`run_manifest.json` with the revised RFECV history policy. Source/helper hashes
use the current `src/` and `scripts/` layout. The EDA notebook retains its separately executed
outputs; rerunning preprocessing does not alter the EDA or raw dataset.

The manifest records seeds, versions, source/helper hashes, cutoffs, and the selected
configuration. The fitted pipeline is regenerated at
`data/processed/hotel_cancellation_pipeline.pkl`, using standard-library `pickle`.
To load it, add `src/` to
`sys.path` and retain the recorded library versions and helper class import paths.
`prepare_predictors` accepts creation records without target/outcome fields;
`prepare_data` also builds evaluation metadata and labels. Target-encoding training
requires date metadata, never predictor dates.

`.venv/`, `.cache/`, Python caches, raw/processed data, and `_build/` remain
local and ignored. Source notebooks with saved outputs, helpers, tests, book
configuration, and experimental evidence belong in the source repository.

## Requirements and interpretation

Mandatory tabular comparisons include mean/median/mode, KNN 3/5/10, genuine MICE,
10% artificial MCAR masking and RMSE; IQR, Z-score, Isolation Forest and LOF grids,
DBSCAN, Jaccard and KS; Min-Max, Standard, Robust and Quantile scaling; five
encodings with VIF; statistical/model selection, numerical RFECV and five-fold F1;
PCA, t-SNE, and UMAP for this large source dataset. UMAP remains included because
the rubric requests it for large datasets: `src/manual_umap.py` builds a fuzzy
nearest-neighbor graph and optimizes a low-dimensional embedding using approved
numerical libraries. Its sample size and implementation limitations are disclosed
in code and the notebook; embeddings are recomputed rather than reusing outputs
from a removed external implementation. Both quantile output
distributions are retained, although the instructor permits either one. Levene's
test is discretionary. Explicit `[Nâng cao]` class resampling is optional and was
not implemented; the required advanced encoders remain included.

Chronological reconstruction, outcome-maturity purging, duplicate sensitivity,
repeated masks, normalized errors, ablations, dummy baselines, and tests are additional
safeguards. EDA recommendations guide comparisons; its Little-test result is
qualified as unreliable. VIF and PCA explained variance are reported separately.

Numerical RFECV uses a predeclared history policy: at least 200 rows in each
inner training fold, 100 in each inner validation fold, and 20 observations per
class in both. Consecutive booking-date groups accumulate rows into roughly
balanced validation windows. The common five outer folds start only when every
mature outer training history supports the preferred **five inner folds**;
the outer planner delays the start to meet that requirement. All feature-selection
candidates and final pipeline CV share that schedule. The inner-fold helper and
sensitivity diagnostic can reduce split counts from 5 to 3, then 2 when needed;
every used fold must satisfy the same minima, and actual counts are reported.
Earlier mature observations remain training history. The scores therefore cover
the later period, rather than the initial startup phase. No keep-all fallback
is counted as a successful RFECV selection.

The thresholds are operational safeguards, not statistical guarantees. Class
labels check the declared support conditions; no model score chooses cutoffs.
`rfecv_policy.csv`, `rfecv_outer_audit.csv`, and `rfecv_inner_audit.csv` record the
policy, effective fold counts, date ranges, and class/row support. Numerical-only
outer-fold selections, selection frequencies, pairwise Jaccard, individual inner
F1 scores, and RFECV curves are exported separately. The descriptive
`selection_subset_jaccard.csv` compares methods fitted to the full sample;
it is not the across-outer-fold stability measure. A 200-row validation-minimum
sensitivity diagnostic uses the same fixed outer folds and records unsupported
histories explicitly; its scores do not select policies or the final pipeline.
The manifest records the thresholds and actual first outer validation date.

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
builds saved notebook outputs and deploys `_build/html` as a Pages artifact.
Generated HTML stays out of the source branch; the workflow runs only on manual
dispatch. Commit and push the reviewed sources before invoking it.

The complete assignment still requires the image preprocessing experiments,
review of unresolved perceptual matches, and a published single Jupyter Book
submitted as a GitHub Pages link on Moodle.
