# Hotel Booking Demand & Intel Image Classification

This university project studies cancellation prediction from tabular booking data.
The completed exploratory analysis motivates an executable preprocessing chapter.

The **Intel Image Classification — Exploratory Data Analysis** chapter
adds the image-data branch of the project. The notebook automatically downloads
public data with `kagglehub`, discovers splits and classes from directories, counts
labeled/unlabeled images, checks metadata and decoding for each image, and displays
train samples using a fixed seed. The requirement of at least 5 classes and 5,000
labeled images is evaluated from the actual image-reading results. Original data
is preserved. Statistical EDA examines pHash duplicate candidates with separate
decoded-pixel confirmation, class proportions, full-pixel RGB histograms/KDE,
and image-level brightness/contrast by class. A keep/exclude manifest records
duplicate decisions without changing source files. The following image
preprocessing chapter compares three resolutions, four color spaces, four pixel
normalizations, and six training-only augmentation operations. A fixed
training-fitted PCA50 plus Logistic Regression adapter supports controlled
validation comparisons, removal ablations, and one frozen official test evaluation.
SSIM/PSNR, before/after-normalization KS, a shared augmentation t-SNE, and optional
full PCA/edge analyses supply separate diagnostic evidence. Detailed results live
in `results/image_preprocessing/`; model and pixel caches remain local.

The preprocessing chapter defines prediction at booking creation, excludes outcome
fields and questionable later information, and compares the required techniques on
chronological development cohorts. Its saved tables, plots and discussion distinguish
descriptive diagnostics from predictive evaluation. The last test evaluation follows
configuration selection and a new fit on the mature development snapshot.

See the repository README for reproduction commands and the limitations of the
snapshot dataset. Saved notebook outputs are published without re-executing the EDA.

The project imports only the assignment-approved third-party libraries. UMAP is
implemented locally with NumPy, SciPy, and scikit-learn; notebook execution,
display capture, model persistence, and the static book builder use Python's
standard library. The builder reads the chapter order from `_toc.yml`, preserves
saved tables and plots, and renders mathematical formulas with native MathML.
