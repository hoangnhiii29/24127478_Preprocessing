"""Focused checks for the same-basis, same-source advanced PCA/t-SNE study."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from image_pca_embedding import (pca_linked_embeddings, plot_pca_linked_embeddings,
                                 export_pca_embedding, TABLE_NAMES)


class PCALinkedEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.images = np.random.default_rng(2).uniform(size=(72, 4, 4, 3)).astype(np.float32)
        self.records = pd.DataFrame({"relative_path": [f"train/{i}.jpg" for i in range(72)],
                                     "class_label": np.repeat(["a", "b", "c"], 24),
                                     "split": "train", "training_keep": True})
        self.model = PCA(svd_solver="full").fit(self.images.reshape(72, -1))
        ratios = self.model.explained_variance_ratio_
        self.scree = pd.DataFrame({"component": np.arange(1, len(ratios) + 1),
                                   "explained_variance_ratio": ratios})
        self.thresholds = pd.DataFrame([{"target_variance": t,
            "components_required": int(np.searchsorted(np.cumsum(ratios), t)) + 1,
            "observations": 72, "input_features": 48} for t in (.9, .95, .99)])

    def run_study(self, **kwargs):
        defaults = {"max_per_class": 20, "components": 15, "layout_seeds": (42, 43), "max_iter": 250}
        defaults.update(kwargs)
        with patch("image_pca_embedding.TSNE") as tsne:
            # Distinct axes keep silhouettes and neighborhood ranks defined.
            tsne.return_value.fit_transform.side_effect = lambda scores: scores[:, :2].copy()
            tables, sample = pca_linked_embeddings(self.model, self.images, self.records,
                                                  self.scree, self.thresholds, **defaults)
            inputs = [call.args[0].copy() for call in tsne.return_value.fit_transform.call_args_list]
        return tables, sample, inputs

    def test_uses_existing_full_basis_and_same_sources_without_refitting(self):
        with patch.object(self.model, "fit", side_effect=AssertionError("must not refit sample PCA")):
            tables, counts, inputs = self.run_study()
        sample = tables["pca_tsne_sample.csv"]
        expected = ((self.images.reshape(72, -1)[sample.training_position] - self.model.mean_)
                    @ self.model.components_[:15].T)
        for scores in inputs:
            np.testing.assert_array_equal(scores, expected)
        for seed, layout in tables["pca_tsne_coordinates.csv"].groupby("layout_seed"):
            self.assertEqual(layout.relative_path.tolist(), sample.relative_path.tolist())
        self.assertEqual(counts.sampled_originals.tolist(), [20, 20, 20])
        self.assertEqual(set(tables), TABLE_NAMES)
        figure = plot_pca_linked_embeddings(tables, layout_seed=43)
        plt.close(figure)

    def test_seeded_sample_is_repeatable_and_actual_geometry_metrics_are_retained(self):
        first, _, _ = self.run_study()
        repeated, _, _ = self.run_study()
        pd.testing.assert_frame_equal(first["pca_tsne_sample.csv"], repeated["pca_tsne_sample.csv"])
        changed, _, _ = self.run_study(sample_seed=77)
        self.assertNotEqual(first["pca_tsne_sample.csv"].relative_path.tolist(),
                            changed["pca_tsne_sample.csv"].relative_path.tolist())
        metrics = first["pca_tsne_metrics.csv"]
        self.assertTrue(np.isfinite(metrics.silhouette).all())
        self.assertTrue(metrics.trustworthiness_k5.between(0, 1).all())
        self.assertEqual(set(metrics.method), {"PCA_input", "PCA2", "t-SNE"})

    def test_eval_unlabeled_excluded_or_duplicate_sources_are_rejected(self):
        for column, value in [("split", "test"), ("training_keep", False), ("class_label", "")]:
            records = self.records.copy(); records.loc[0, column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                pca_linked_embeddings(self.model, self.images, records, self.scree, self.thresholds)
        records = self.records.copy(); records.loc[1, "relative_path"] = records.loc[0, "relative_path"]
        with self.assertRaises(ValueError):
            pca_linked_embeddings(self.model, self.images, records, self.scree, self.thresholds)

    def test_wrong_basis_spectrum_and_coordinates_are_rejected(self):
        altered = self.scree.copy(); altered.loc[0, "explained_variance_ratio"] += .01
        with self.assertRaises(ValueError):
            pca_linked_embeddings(self.model, self.images, self.records, altered, self.thresholds)
        wrong = self.thresholds.copy(); wrong.loc[0, "components_required"] += 1
        with self.assertRaises(ValueError):
            pca_linked_embeddings(self.model, self.images, self.records, self.scree, wrong)
        wrong_projection = self.records[["relative_path"]].assign(pca1=100., pca2=200.)
        with self.assertRaises(ValueError):
            self.run_study(reference_projection=wrong_projection)

    def test_separate_export_preserves_core_files_and_records_actual_settings(self):
        tables, sample, _ = self.run_study(sample_seed=77)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for relative in ["src/image_pca_embedding.py", "src/image_transforms.py",
                             "src/image_preprocessing_diagnostics.py", "scripts/run_image_pca_embedding.py",
                             "results/image_preprocessing/pca_scree.csv", "results/image_preprocessing/pca_thresholds.csv",
                             "results/image_preprocessing/pca_all_source_projection.csv",
                             "results/image_preprocessing/run_manifest.json", "results/image_eda/run_manifest.json",
                             ".cache/integrity.json"]:
                path = root / relative; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b"original evidence")
            protected = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
            manifest = export_pca_embedding(root, tables, sample, dataset_manifest=root / ".cache/integrity.json")
            self.assertTrue(all(p.read_bytes() == value for p, value in protected.items()))
            self.assertEqual(manifest["sample"]["seed"], 77)
            self.assertEqual(manifest["layout"]["seeds"], [42, 43])
            self.assertEqual(manifest["official_test_evaluations"], 0)
            self.assertEqual(len(manifest["result_sha256"]), 5)
            self.assertTrue((root / "results/image_preprocessing/pca_tsne_manifest.json").is_file())
            with self.assertRaises(ValueError):
                export_pca_embedding(root, {"final_test_metrics.csv": tables["pca_tsne_metrics.csv"]}, sample,
                                     dataset_manifest=root / ".cache/integrity.json")


if __name__ == "__main__":
    unittest.main()
