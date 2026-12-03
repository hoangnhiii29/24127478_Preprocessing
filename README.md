# Hotel Booking Demand & Intel Image Classification preprocessing

**Student:** Nguyen Hoang Nhi. **Student ID:** 24127478.

This project studies hotel booking cancellations with a completed EDA and a tabular
preprocessing chapter, plus statistical EDA and controlled preprocessing of the Intel image dataset.
The source notebooks are executed by a local Python runner and published by a
local static book builder. Both tools use Python's standard library.

## Repository layout

`book/` contains the introduction and source notebooks, including their saved outputs.
Reusable Python modules live in `src/`; execution and website-building tools live
in `scripts/`. Run the commands below from the repository root unless stated
otherwise.

```text
book/               Introduction (intro.md) and source notebooks with saved outputs
src/                Reusable preprocessing and image-inspection modules
scripts/            Notebook runner and static book builder
results/tabular/    Retained tabular CSV evidence and run manifest
results/image_eda/  Image EDA statistics, duplicate decisions, and run manifest
results/image_preprocessing/  Image experiments, ablations, and run manifest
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
repository root and references `book/intro.md` and notebooks under `book/`.

## Environment and dataset

Use **Python 3.13.9** and the pinned packages in [requirements.txt](requirements.txt).
The direct third-party dependencies are limited to NumPy, pandas, Matplotlib,
seaborn, scikit-learn, imbalanced-learn, SciPy, statsmodels, missingno, Pillow, and the permitted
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
python scripts/notebook_runtime.py book/03_EDA_image.ipynb
python scripts/notebook_runtime.py book/04_preprocessing_image.ipynb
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

Notebook [03_EDA_image.ipynb](book/03_EDA_image.ipynb) implements **Dataset Loading,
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
python scripts/notebook_runtime.py book/03_EDA_image.ipynb
python -m unittest discover -s tests -p "test_image*.py" -v
python scripts/build_book.py
```

Alternatively, run from `book/` with the same environment activated:

```powershell
python ../scripts/notebook_runtime.py 03_EDA_image.ipynb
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

The following `04_preprocessing_image.ipynb` chapter compares resizing,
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

## Intel image preprocessing

Notebook [04_preprocessing_image.ipynb](book/04_preprocessing_image.ipynb) consumes
verified image EDA evidence and can run in a fresh process. Run image EDA first on
a fresh clone; missing or stale manifest/checksum evidence stops execution with
instructions to rerun EDA. Existing valid evidence is reused without executing EDA.

```powershell
python scripts/notebook_runtime.py book/04_preprocessing_image.ipynb
python -m unittest discover -s tests -p "test_image*.py" -v
python scripts/build_book.py
```

The chapter compares 32/64/128-pixel bicubic square resizing, RGB/GRAY/HSV/LAB,
Min-Max [0,1] and [-1,1], global and per-channel Z-score, and six deterministic
scene augmentations. Classifier comparisons use **one common training-only,
unwhitened PCA50 adapter followed by fixed Logistic Regression**, including the
baseline. This bounds the 128x128 resource cost; no extra common scaler erases the
normalization comparisons. The adapter and the fixed regularization convention
limit interpretation of normalization effects. PCA variance ratios across color
spaces also depend on encoding units and feature dimensions.

All pHash candidate links form conservative scene groups, including links through
unlabeled images. The fixed first StratifiedGroupKFold(5) fold separates 11,157 fit
and 2,790 validation observations from the 13,947 retained training images. These
groups are safeguards, not proof of complete scene separation. Fourteen retained
train images belong to candidate groups connected to test; their uncertainty is
flagged rather than silently changing the EDA keep policy. Selection uses validation
macro F1 and removal ablations. The selected configuration is frozen before refitting
on retained train and evaluating all 3,000 official test images once.

SSIM/PSNR compare native images with resized/native-size-reconstructed images on
the same pixel grid. SSIM uses Gaussian local statistics implemented with SciPy;
no unapproved scikit-image dependency is used. KS retains D and conventional
p-values from matched training-pixel samples; paired/spatial dependence and changed
units make its p-values descriptive, not evidence of classifier improvement.
Augmentation t-SNE uses one joint paired embedding. Augmentation adds one descendant
per training source; normalization statistics are fitted on originals only.

Optional full-rank PCA uses all retained train at **16x16 RGB**; exact 90/95/99%
thresholds apply to that compact feature space. Every original readable image is
projected after the model is frozen. Sobel, Prewitt and Canny use two settings each
on all retained train at64x64, with edge-density ANOVA and Bonferroni adjustment.

`results/image_preprocessing/` retains portable CSV evidence and a provenance
manifest. `.cache/image_preprocessing/` stores ignored derived pixel arrays.
`data/processed/intel_image_pipeline.pkl` contains transformations, fitted pixel
statistics, PCA and classifier; add `src/` to `sys.path` before loading the trusted
local artifact and pass a DataFrame with source `path` values to `pipeline.predict`.
Source images are preserved. Running all experiments can take several minutes and
uses disk cache plus memory for the current PCA fit; the full dataset is used for
classifier comparisons, while the t-SNE visualization explicitly samples training
pairs.

Historical image preprocessing verification on **2 December 2026**: all **16 code cells**
executed successfully on the real dataset (about 16.5 minutes), producing **14
figures** and **29 CSV tables**. The full suite ran **102 tests: 101 passed, 1
Windows symlink test skipped**. The static builder rendered all **5 chapters**.
A loaded fitted artifact reproduced the saved predictions on 30 actual test images.

The historical run selected **32x32 RGB, Min-Max [0,1], augmentation, PCA50 and
Logistic Regression**: validation macro F1 **0.5498**, official test macro F1
**0.5195** and accuracy **0.5357**. Combining individual factor winners did not
outperform this candidate. These are simple-classifier results under the declared
feature adapter, not a claim about state-of-the-art image recognition or a
significant improvement.

The final full execution on **4 December 2026** completed all **67 code cells**
across the four notebooks (**8 / 23 / 15 / 21**). The selected image configuration
is unchanged: validation macro F1 **0.5498**, official-test macro F1
**0.5196** (unrounded **0.5195547054390004**) and accuracy **0.5357** on
**3,000** test images. The retained test log records **168 tests: 167 passed and
1 Windows symlink test skipped**. These execution and test records are separate
from the final HTML build.

Notebook Markdown was reconciled with the saved CSVs after this execution.
`results/reproducibility/editorial_update.json` records the exact before/after
Markdown and README changes. The original `start_snapshot.json`, execution logs,
code cells, saved outputs, result CSVs and fitted artifacts remain intact.
Verify this separation without rerunning experiments:

```powershell
python results/reproducibility/verify_evidence.py
```

After the final book build, use the same checker with `--finalize` to write the
final provenance, then with `--staged` after staging to verify the exact Git bytes.
The checker retains the pre-run snapshot and verifies the declared editorial
changes separately; it does not replace the snapshot with post-run sources.

The byte-preserving Git policy retains CRLF where present. To check staged
whitespace without treating a CRLF terminator as a trailing space, use:

```powershell
git -c core.whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol diff --cached --check
```

The corrected component study uses a separate **32x32 LAB, Min-Max [0,1],
augmented** reference. Three contrasts remove normalization, LAB conversion, or
augmentation individually; two change only resolution to 64x64 or 128x128. All
six fixed configurations use the same five original scene-group folds, with
train-only normalization/PCA fitting and fixed Logistic Regression. First-fold
paired scene bootstrap intervals and five-fold signed differences accompany the
scores. These post-selection diagnostics do not reselect the final pipeline.

`ablation_summary.csv` now contains these six distinct configurations, with
`delta_from_reference` defined as candidate minus the declared full reference.
`combined_ablation_summary.csv` retains the original combined context: the
already-32x32 size reset and already-raw normalization removal are
`not_applicable`, with missing scores/deltas. The size reset is named
`size_reference_32`; resolution comparisons retain resizing. Identical aliases
are excluded from the measured selection tables rather than counted as zero
effects. Configuration reuse remains valid when all effective settings match.

To reproduce only this correction, without rerunning unrelated image diagnostics
or the official test:

```powershell
python scripts/run_image_ablation.py
```

This command verifies retained evidence, computes the six-configuration study,
updates the affected notebook tables and manifest, and verifies that the frozen
selection, final fitted artifact and official-test CSVs remain unchanged. A full
future notebook run includes the same study before exporting its evidence.

The correction was measured on **3 December 2026** with **30 fresh fits and
2,000 paired scene-group bootstrap draws**. All five first-fold intervals include
zero; component effects remain conditional on the declared reference and folds.
Targeted verification passed **20 related tests**, checked all **40 CSV checksums**,
recomputed the **30 saved prediction scores and 25 paired differences**, and built
all **5 chapters**. No full test-suite run was needed for this correction.

## Training-only stability and uncertainty supplements

The tabular chapter supplements its 6,000-row CV with all eligible observations
from the original 25,110-row, outcome-mature training snapshot. Thirty fits compare
six fixed scaling/company policies on the same five dated windows, purging labels
unavailable at each training cutoff. The selected policy has mean F1 **0.7774**,
versus **0.8160** for minimal and **0.8112** for default, and beats minimal in only
**1 of 5** windows. Its mean paired difference is **-0.0386**. The one-component
controls and support tables qualify this historical weakness without changing the
original mature-validation choice or frozen official-test evaluation. Six
`results/tabular/full_history_stability_*.csv` files retain scores, controls,
date/class support, and separate source/input/result checksum provenance.

The image chapter adds a post-selection audit of three fixed candidates: baseline
RGB, LAB, and augmented RGB, all at 32x32 with Min-Max [0,1], PCA50 and Logistic
Regression. Every candidate is freshly refitted on all five original scene-group folds,
including the first fold; any discrepancy from the retained core scores is reported.
A paired
scene-group bootstrap with 2,000 shared resamples gives descriptive 95% percentile
intervals for the two original-fold macro-F1 differences. Five-fold signed
differences, ranges and win counts separately describe refitting variation.
Bootstrap intervals condition on fitted models; overlapping folds and earlier
validation reuse prevent treating this supplement as an independent evaluation
of the complete search. Five `validation_stability_*.csv` / `validation_bootstrap.csv`
tables and their hashes are merged into the image manifest, preserving the original
result CSVs, selected configuration, final artifact and official-test metrics.

In the retained supplement, LAB wins **3 of 5** folds with mean paired macro-F1
difference **-0.000227**; augmentation wins **1 of 5** with mean difference
**+0.000047**. Both first-fold conditional 95% intervals include zero. These
results do not establish stable improvements. The fresh first-fold baseline has
macro F1 **0.543275**, versus **0.543937** in the original core tables; the report
keeps this distinction explicit rather than replacing the original measurements.

Both supplements run from their source notebooks using the execution commands
above. Their source, code cells, numerical outputs and interpretations are included
in the book; no new official-test evaluation is performed by either diagnostic.

Supplementary verification on **3 December 2026** executed the added diagnostics
on the real datasets: **30 tabular fits, 15 image fits and 2,000 paired bootstrap
resamples**. The isolated image audit took about **10.6 minutes**, including dataset
verification and image I/O. The suite ran **127 tests: 126 passed, 1 Windows symlink
test skipped**; the book built all **5 chapters**. Original official-test results
and both fitted final artifacts were preserved. This verification executed the
added diagnostic cells, rather than rerunning the original test evaluations.

## Code and retained results

| Source | Purpose |
| --- | --- |
| `src/preprocessing_core.py` | Feature schema, availability exclusions, dates, temporal splits, imputers, encoders, and sklearn pipelines. |
| `src/preprocessing_diagnostics.py` | Repeated MCAR/MICE reconstruction, outlier comparisons, and scaling diagnostics. |
| `src/duplicate_aware_lof.py` | Multiplicity-preserving k-distinct LOF, inclusive distance ties and neighborhood audits. |
| `src/preprocessing_selection.py` | Fold-contained statistical/tree selection, nested numerical RFECV, PCA, t-SNE, and UMAP. |
| `src/preprocessing_workflow.py` | Comparison loops, cross-validation, duplicate overlap, and VIF diagnostics. |
| `src/tabular_stability.py` | Full-history, outcome-purged walk-forward comparison with fixed scaling/company controls. |
| `src/tabular_resampling.py` | Train-only SMOTE/ADASYN/Random Under-sampling, fixed temporal audit and separate original-prevalence test comparisons. |
| `scripts/run_tabular_resampling.py` | Execute only the advanced class-resampling supplement while preserving the original final artifact/results. |
| `src/manual_umap.py` | Local UMAP implementation using only approved numerical libraries. |
| `scripts/notebook_runtime.py` | Standard-library notebook execution and display capture, with Matplotlib for plots. |
| `scripts/build_book.py` | Standard-library static book renderer, saved tables/plots, and native MathML. |
| `src/image_dataset.py` | Automatic Intel dataset download, nested split discovery, and local integrity verification. |
| `src/image_inspection.py` | Image counts, metadata, corruption reporting, sample selection, and initial summary. |
| `src/image_duplicates.py` | pHash candidate search, decoded-pixel identity, and deterministic duplicate keep/exclude decisions. |
| `src/image_statistics.py` | Full-pixel RGB histograms/KDE and image-level brightness/contrast. |
| `src/image_transforms.py` | Explicit color units, resize, training pixel normalization, deterministic augmentation. |
| `src/image_preprocessing_workflow.py` | Verified EDA handoff, conservative scene split, cached experiments, and frozen final pipeline. |
| `src/image_preprocessing_diagnostics.py` | SSIM/PSNR, KS, joint t-SNE, full PCA, and local-edge diagnostics. |
| `src/image_pca_embedding.py` | PCA-linked training-only t-SNE using the same full-PCA basis, source IDs, diagnostics and separate provenance. |
| `scripts/run_image_pca_embedding.py` | Execute only the PCA-linked image supplement and verify the retained full-PCA spectrum/projections. |
| `src/image_preprocessing_reporting.py` | Diagnostic plots, portable tables, and provenance exports. |
| `src/image_uncertainty.py` | Paired scene-group bootstrap intervals and supplemental evidence/provenance export. |
| `src/image_validation_audit.py` | Five-fold training-only refits of fixed image candidates, paired differences and computed interpretations. |
| `src/image_ablation.py` | Validated single-factor removals, resolution sensitivity, missing contrasts and computed ablation interpretations. |
| `scripts/run_image_ablation.py` | Selective ablation refresh preserving the frozen selection, final artifact and official-test results. |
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

## LOF diagnostics and comparison coverage

The tabular chapter retains sklearn LOF at k=10/20/50, the larger-neighborhood
references, and the unweighted unique-vector references. Duplicate coordinates
can cause degenerate density estimates, and cutting a shell of tied neighbors
can make scores depend on input order. Failed references remain in the audit.

The explicitly named `lof_kdistinct_10/20/50` variant counts **other distinct
coordinates** when choosing its radius and includes all boundary ties. Local
density/LOF averages still count every original booking, subtracting the query
once; scores map back to the same original sample before the 5% cutoff.
This preserves multiplicity but changes the neighborhood definition, so it is
not presented as an original sklearn result. The rationale follows Section 4 of
[Breunig et al. (2000)](https://cs.fit.edu/~pkc/ml/related/breunig00sigmod.pdf#page=3).

Distance tolerance is fixed at `atol=1e-12, rtol=1e-10`; score tolerance remains
`atol=1e-10, rtol=1e-8`. Every estimable setting undergoes **20 predeclared
permutations**. Positive reachability denominators, finite/stable scores and
unchanged removal labels are required for primary Jaccard, descriptive KS and
training-only removal comparisons. Tests use both sklearn on untied unique data
and an independent expanded-record calculation on duplicate/tied examples.

`lof_tie_audit.csv` and `lof_tie_per_row.csv` retain boundary-shell evidence;
`lof_order_stability.csv` relates those boundaries to score/label changes.
`mandatory_coverage.csv` has a requirement name plus only **status** and **reason**.
`complete_with_adjustment` identifies a validated variant used when an original
configuration is unusable; an executed name alone never completes this group.

Run `python scripts/run_lof_sensitivity.py` for a focused refresh. It executes
only the two outlier cells and refreshes the coverage CSV/display using their
measurements and retained non-LOF evidence. It does not execute the final-test
cell. All unrelated tabular result files, the selected configuration, final
artifact, raw data and tabular EDA are hash-protected. The exact source hashes,
permutation seeds and refresh scope are retained in
`results/tabular/lof_sensitivity_provenance.csv`.

Verification on **3 December 2026**: the focused real-data refresh took about
**71 seconds**. All three k-distinct settings passed 20 permutations with no
observed score or removal-label change; 152 tests passed and one Windows
symlink test was skipped (153 tests total). The book built all five chapters.
Original final-model/test evidence and unrelated tabular results were preserved.

## Advanced class resampling and PCA-linked image t-SNE

Section 15 of the tabular notebook compares baseline, **SMOTE, ADASYN and Random
Under-sampling** with fixed seed/settings. Imputation/scaling/encoding fit on the
training side before resampling; prediction never resamples validation/test.
The same five temporal windows use full outcome-purged training histories.
In nearly balanced windows ADASYN can round every synthetic allocation to zero;
these cases retain missing scores and explicit reasons rather than substituting
another sampler or changing the ratio. Evaluated-fold counts accompany CV means.

All four fixed candidates refit on the same mature development cohort and report
cancellation precision/recall, macro F1 and ROC-AUC on all original test bookings.
These are **four additional post-hoc test evaluations**, not a fresh independent
benchmark or a new model-selection stage. The original model, selected policy,
result CSVs and original manifest remain hash-protected. Actual sampler counts,
per-class metrics and predictions live in `results/tabular/resampling_*.csv`,
with a separate `resampling_manifest.json`. Vanilla SMOTE/ADASYN interpolate the
numeric one-hot design and can produce fractional indicators/counts/cyclic
coordinates; this feature-space limitation and changed probability priors are
discussed explicitly. Sampling is not claimed to improve every metric.

Section 9.1 of the image notebook uses the **same 16x16 RGB full-PCA basis fitted
to all 13,947 retained train originals**. A disclosed sample of 200/class (1,200
originals) supplies identical IDs to PCA2 and t-SNE, whose input is the first50
components (91.3764% training variance). Retained spectrum, threshold and PCA2
projection checks link this supplement to the existing advanced PCA analysis.
Trustworthiness at k15 is 0.8591 for PCA2 and 0.9264 for t-SNE; class silhouettes
remain negative. Seeds42/43/44 yield identical PCA-initialized layouts here, so
they demonstrate reproducibility rather than independent optimization replicates.
No classifier or image-test evaluation is performed. Five `pca_tsne_*.csv` tables
and a separate manifest preserve the original image evidence.

For focused reproduction:

```powershell
python scripts/run_tabular_resampling.py
python scripts/run_image_pca_embedding.py
python -m unittest discover -s tests -p "test_tabular_resampling.py" -v
python -m unittest discover -s tests -p "test_image_pca_embedding.py" -v
python scripts/build_book.py
```

Both supplements also run from their source notebooks on Run All. Their
interpretations, parameters, tables, figures and evidence links are part of the
single book. A regular `pip install -r requirements.txt` installs the newly
pinned assignment-approved `imbalanced-learn==0.14.2` and its own dependencies.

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
test is discretionary. Explicit `[Nâng cao]` class resampling is included in the
separate fixed-policy supplement above; the required advanced encoders remain included.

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

Uncertain perceptual matches remain disclosed in the image chapters.
Publication of the single Jupyter Book and submission of its GitHub Pages link
on Moodle remain separate final delivery steps.
