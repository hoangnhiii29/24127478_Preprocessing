"""Training-only t-SNE linked to the advanced all-training 16x16 PCA basis."""
from __future__ import annotations

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import silhouette_score


TABLE_NAMES = {"pca_tsne_sample.csv", "pca_tsne_coordinates.csv",
               "pca_tsne_metrics.csv", "pca_tsne_basis_check.csv"}


def pca_linked_embeddings(model, images, records, reference_scree, reference_thresholds,
                          *, sample_seed=42, max_per_class=200,
                          layout_seeds=(42, 43, 44), components=50,
                          perplexity=30., max_iter=1000, reference_projection=None):
    """Use an existing full-training PCA model, never refitting a sample basis.

    Class labels only stratify the descriptive sample and evaluate silhouettes.
    t-SNE receives the same leading unwhitened PCA scores for all seeds. PCA2
    and every layout use exactly the same sampled original source IDs.
    """
    required = {"relative_path", "class_label", "split", "training_keep"}
    if (not required.issubset(records) or not records.relative_path.is_unique
            or records.empty or not records.split.eq("train").all()
            or not records.training_keep.eq(True).all()
            or records.class_label.isna().any() or records.class_label.eq("").any()):
        raise ValueError("Supply unique retained labeled training originals only.")
    values = np.asarray(images, dtype=np.float32)
    if (values.ndim < 2 or len(values) != len(records) or not np.isfinite(values).all()
            or values.min() < 0 or values.max() > 1):
        raise ValueError("Images must be aligned finite canonical RGB values in [0,1].")
    matrix = values.reshape(len(values), -1)
    if (getattr(model, "n_features_in_", None) != matrix.shape[1]
            or getattr(model, "n_samples_", None) != len(records)
            or bool(getattr(model, "whiten", False))):
        raise ValueError("Use the unwhitened PCA already fitted on all supplied training originals.")
    if (not isinstance(max_per_class, int) or max_per_class < 2 or components < 2
            or not layout_seeds or len(set(layout_seeds)) != len(layout_seeds)
            or perplexity <= 0 or max_iter < 250):
        raise ValueError("Declare a positive sample cap, distinct seeds and valid t-SNE parameters.")
    ratios = np.asarray(model.explained_variance_ratio_)
    reference = reference_scree.sort_values("component").explained_variance_ratio.to_numpy()
    if len(reference) != len(ratios) or not np.allclose(ratios, reference, rtol=2e-5, atol=2e-7):
        raise ValueError("The supplied PCA does not reproduce the advanced full spectrum.")
    cumulative = np.cumsum(ratios)
    checks = []
    for row in reference_thresholds.itertuples(index=False):
        actual = min(int(np.searchsorted(cumulative, row.target_variance)) + 1, len(ratios))
        if (actual != row.components_required or row.observations != len(records)
                or row.input_features != matrix.shape[1]):
            raise ValueError("Advanced PCA thresholds, observations or feature space do not match.")
        checks.append({"target_variance": row.target_variance,
                       "reference_components": row.components_required,
                       "current_components": actual, "observations": len(records),
                       "input_features": matrix.shape[1],
                       "max_spectrum_absolute_difference": float(np.max(np.abs(ratios - reference)))})
    rng = np.random.default_rng(sample_seed)
    labels = records.class_label.to_numpy(dtype=str)
    chosen, counts = [], []
    for label in np.unique(labels):
        eligible = np.flatnonzero(labels == label)
        selected = np.sort(rng.choice(eligible, min(len(eligible), max_per_class), replace=False))
        chosen.extend(selected)
        counts.append({"class_label": label, "eligible_originals": len(eligible),
                       "sampled_originals": len(selected),
                       "sampling_fraction": len(selected) / len(eligible)})
    chosen = np.asarray(chosen, dtype=int)
    if len(np.unique(labels[chosen])) < 2 or len(chosen) < 12:
        raise ValueError("Need multiple represented classes and at least twelve sampled originals.")
    used_components = min(int(components), len(ratios))
    scores = (matrix[chosen] - model.mean_) @ model.components_[:used_components].T
    sample = records.iloc[chosen][["relative_path", "class_label", "split", "training_keep"]].copy()
    sample.insert(0, "training_position", chosen)
    sample = sample.reset_index(drop=True)
    sample["sample_seed"] = sample_seed
    sample["pca1"], sample["pca2"] = scores[:, :2].T
    if reference_projection is not None:
        reference_positions = reference_projection.set_index("relative_path").loc[
            sample.relative_path, ["pca1", "pca2"]].to_numpy()
        current_positions = sample[["pca1", "pca2"]].to_numpy()
        if not np.allclose(current_positions, reference_positions, rtol=2e-5, atol=2e-5):
            raise ValueError("The PCA2 positions do not match the advanced all-source projection.")
        for row in checks:
            row["max_pca2_projection_difference"] = float(np.max(np.abs(current_positions - reference_positions)))
    used_perplexity = min(float(perplexity), (len(sample) - 1) / 3)
    neighborhoods = [k for k in (5, 15, 30) if k < len(sample) / 2]
    metrics, layouts = [], []

    def describe(method, coordinates, layout_seed):
        metrics.append({"method": method, "layout_seed": layout_seed,
                        "sample_seed": sample_seed, "sampled_originals": len(sample),
                        "pca_fit_originals": len(records), "pca_input_features": matrix.shape[1],
                        "pca_input_components": used_components,
                        "pca_retained_variance": float(cumulative[used_components - 1]),
                        "perplexity": used_perplexity if method == "t-SNE" else np.nan,
                        "max_iter": max_iter if method == "t-SNE" else 0,
                        "silhouette": float(silhouette_score(coordinates, labels[chosen])),
                        **{f"trustworthiness_k{k}": float(trustworthiness(scores, coordinates, n_neighbors=k))
                           for k in neighborhoods}})

    describe("PCA_input", scores, -1)
    describe("PCA2", scores[:, :2], -1)
    for layout_seed in layout_seeds:
        embedding = TSNE(n_components=2, perplexity=used_perplexity,
                         init="pca", learning_rate="auto", max_iter=max_iter,
                         random_state=layout_seed, n_jobs=1).fit_transform(scores)
        if not np.isfinite(embedding).all():
            raise ValueError("t-SNE produced nonfinite coordinates.")
        layout = sample.copy()
        layout["layout_seed"] = layout_seed
        layout["tsne1"], layout["tsne2"] = embedding.T
        layouts.append(layout)
        describe("t-SNE", embedding, layout_seed)
    return {"pca_tsne_sample.csv": sample,
            "pca_tsne_coordinates.csv": pd.concat(layouts, ignore_index=True),
            "pca_tsne_metrics.csv": pd.DataFrame(metrics),
            "pca_tsne_basis_check.csv": pd.DataFrame(checks)}, pd.DataFrame(counts)


def plot_pca_linked_embeddings(tables, layout_seed=42):
    """Compare projections on the same original IDs and consistent class colors."""
    sample = tables["pca_tsne_sample.csv"]
    layout = tables["pca_tsne_coordinates.csv"]
    layout = layout.loc[layout.layout_seed.eq(layout_seed)].reset_index(drop=True)
    if layout.relative_path.tolist() != sample.relative_path.tolist():
        raise ValueError("PCA and t-SNE must display the same ordered source IDs.")
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    for color, label in enumerate(sorted(sample.class_label.unique())):
        chosen = sample.class_label.eq(label)
        axes[0].scatter(sample.loc[chosen, "pca1"], sample.loc[chosen, "pca2"],
                        s=9, alpha=.55, color=f"C{color}", label=label)
        axes[1].scatter(layout.loc[chosen, "tsne1"], layout.loc[chosen, "tsne2"],
                        s=9, alpha=.55, color=f"C{color}", label=label)
    axes[0].set(title="Same full-train 16x16 PCA: components 1 and 2", xlabel="PCA 1", ylabel="PCA 2")
    axes[1].set(title=f"Same PCA input to t-SNE; seed {layout_seed}", xlabel="t-SNE 1", ylabel="t-SNE 2")
    axes[1].legend(markerscale=1.5, fontsize=8)
    figure.tight_layout()
    return figure


def pca_embedding_interpretation(tables):
    metrics = tables["pca_tsne_metrics.csv"]
    base = metrics.loc[metrics.method.eq("PCA2")].iloc[0]
    inputs = metrics.loc[metrics.method.eq("PCA_input")].iloc[0]
    layouts = metrics.loc[metrics.method.eq("t-SNE")]
    return (
        f"**Computed PCA-linked findings.** All layouts use the same **{int(base.sampled_originals):,}** "
        f"retained training originals and first **{int(base.pca_input_components)}** components of the "
        f"same all-training 16x16 RGB PCA basis, retaining **{base.pca_retained_variance:.2%}** "
        "of its training variance. "
        f"Class-label silhouette is **{inputs.silhouette:.4f}** in that input, "
        f"**{base.silhouette:.4f}** in PCA2, and **{layouts.silhouette.min():.4f} to "
        f"{layouts.silhouette.max():.4f}** across the predeclared t-SNE seeds. "
        f"At k=15, trustworthiness is **{base.get('trustworthiness_k15', float('nan')):.4f}** "
        "for PCA2 and "
        f"**{layouts.get('trustworthiness_k15', pd.Series([np.nan])).min():.4f} to "
        f"{layouts.get('trustworthiness_k15', pd.Series([np.nan])).max():.4f}** for t-SNE. "
        "Trustworthiness measures introduced-neighbor ranks relative to the shared PCA input; "
        "silhouette describes these sampled labels under each geometry. Higher values or more "
        "separated islands do not establish held-out classification improvement. Balanced sampling "
        "changes class proportions, the first-component truncation omits variance, scene dependence "
        "may remain, and three seeds do not measure sampling uncertainty. No layout or parameter "
        "is selected by these scores. The augmentation t-SNE remains a separate experiment."
    )


def export_pca_embedding(project_root, tables, class_sample, *, dataset_manifest):
    """Write only this supplement's files and a separate, noncircular manifest."""
    if set(tables) != TABLE_NAMES:
        raise ValueError("Unexpected PCA-linked supplement table names.")
    root = Path(project_root).resolve()
    output = root / "results/image_preprocessing"
    output.mkdir(parents=True, exist_ok=True)
    if not output.resolve().is_relative_to(root):
        raise ValueError("PCA supplement output must remain inside the project.")
    evidence = {**tables, "pca_tsne_class_sample.csv": class_sample}
    for name, frame in evidence.items():
        frame.to_csv(output / name, index=False)
    sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    source_paths = [root / "src/image_pca_embedding.py", root / "src/image_transforms.py",
                    root / "src/image_preprocessing_diagnostics.py",
                    root / "scripts/run_image_pca_embedding.py"]
    input_paths = [output / name for name in ("pca_scree.csv", "pca_thresholds.csv",
                   "pca_all_source_projection.csv", "run_manifest.json")]
    input_paths += [root / "results/image_eda/run_manifest.json", Path(dataset_manifest)]
    sample = tables["pca_tsne_sample.csv"]
    metrics = tables["pca_tsne_metrics.csv"]
    layouts = metrics.loc[metrics.method.eq("t-SNE")]
    first = layouts.iloc[0]
    manifest = {
        "scope": "Descriptive retained-training-original embedding; no classifier fit or test evaluation.",
        "official_test_evaluations": 0, "changes_final_selection": False,
        "pca_basis": "Same full-rank PCA fitted to all retained train at16x16 RGB; no sample PCA refit.",
        "sample": {"seed": int(sample.sample_seed.iloc[0]), "originals": len(sample),
                   "per_class": class_sample.to_dict("records"),
                   "policy": "Uniform sampling without replacement within each class; same sources across views."},
        "layout": {"pca_components": int(first.pca_input_components),
                   "seeds": layouts.layout_seed.astype(int).tolist(),
                   "perplexity": float(first.perplexity), "max_iter": int(first.max_iter),
                   "init": "pca", "learning_rate": "auto", "n_jobs": 1},
        "limitations": "Descriptive balanced sample; geometry-dependent silhouette, local trustworthiness; no layout tuning or predictive claim.",
        "versions": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "Pillow", "matplotlib")},
        "source_sha256": {str(p.relative_to(root)): sha(p) for p in source_paths},
        "input_sha256": {str(p.relative_to(root)): sha(p) for p in input_paths},
        "result_sha256": {name: sha(output / name) for name in evidence},
    }
    (output / "pca_tsne_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
