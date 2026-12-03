"""Refresh only the image ablation evidence, preserving selection and official test.

Run from the repository: python scripts/run_image_ablation.py
The notebook also contains the same study for a complete future reproduction.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Set the project's numerical thread limits before importing NumPy/sklearn.
from notebook_runtime import Markdown, display, _active_outputs

import pandas as pd

from image_ablation import (ablation_interpretation, ablation_notes, combined_contrasts,
                            contrast_summary, run_ablation_study)
from image_dataset import ensure_intel_dataset
from image_preprocessing_workflow import prepare_image_records
from image_transforms import ImageConfig


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _display_outputs(*values):
    outputs = []
    token = _active_outputs.set(outputs)
    try:
        display(*values)
    finally:
        _active_outputs.reset(token)
    return outputs


def refresh_notebook(tables, metrics, combined_summary, selection):
    """Refresh affected sources/outputs without executing unrelated diagnostics/test cells."""
    path = ROOT / "book/04_preprocessing_image.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = notebook["cells"]

    def find(prefix):
        return next(cell for cell in cells if "".join(cell["source"]).startswith(prefix))

    def source(cell, value):
        cell["source"] = value.splitlines(keepends=True)

    def outputs(cell, values, origin):
        cell["outputs"] = _display_outputs(*values)
        cell["execution_count"] = None
        cell.setdefault("metadata", {})["ablation_refresh"] = origin

    imports = find("from pathlib import Path")
    import_text = "".join(imports["source"])
    if "from image_ablation import" not in import_text:
        import_text = import_text.replace("SEED = 42", "from image_ablation import (combined_contrasts, contrast_summary, run_ablation_study,\n"
                                          "                            ablation_interpretation, ablation_notes)\n\nSEED = 42")
    source(imports, import_text)
    source(find("## 7. Combined Pipeline and Ablation"), """## 7. Combined Pipeline and Ablation

Combine the individual validation winners and compare actual baseline resets.
Only changed configurations are fitted or ranked. `combined_ablation_summary.csv`
marks already-absent steps as `not_applicable`, with missing scores and deltas.
Resetting the input to 32x32 is a resolution comparison, not removal of resizing.

Selection uses the original candidate search and validation macro F1, with ties
preferring fewer input features and no augmentation. The separate fixed-reference
component study below does not enter this ranking or reselect the final pipeline.
""")
    combined_cell = find("combined_config = ImageConfig")
    source(combined_cell, """combined_config = ImageConfig(size=int(best_resize['size']),
    color_space=str(best_color.color_space), normalization=str(best_normalization.normalization),
    augment=bool(augmentation_delta > 0))
configs['combined'] = combined_config
runner.evaluate(combined_config, 'combined', 'combined')
combined_resets = combined_contrasts(combined_config)
for name, (config, comparison_type, changed_factor) in combined_resets.items():
    configs[name] = config
    if config != combined_config:
        runner.evaluate(config, name, 'ablation')
experiment_metrics = pd.DataFrame(runner.metrics)
per_class_validation = pd.DataFrame(runner.per_class)
combined_ablation_summary = contrast_summary(experiment_metrics, 'combined', combined_config, combined_resets)
ranked = experiment_metrics.sort_values(['f1_macro', 'n_pixel_features', 'augment', 'name'],
    ascending=[False, True, True, True])
selected_name = str(ranked.iloc[0]['name'])
selected_config = configs[selected_name]
final_decisions = pd.DataFrame([{'selected_experiment': selected_name,
    'criterion': 'validation macro F1; ties: input dimensions, no augmentation, name',
    **asdict(selected_config), 'validation_f1_macro': float(ranked.iloc[0].f1_macro)}])
display(combined_ablation_summary, experiment_metrics, final_decisions)
""")
    outputs(combined_cell, [combined_summary, metrics, selection],
            "Retained valid selection measurements; identical resets removed from ranking and marked N/A.")
    discussion = find("### Individual winners do not necessarily combine")
    text = "".join(discussion["source"])
    text = text.split("Two removal rows provide no additional contrast:")[0]
    text = text.split("The original size reset and normalization removal were identical")[0].rstrip()
    source(discussion, text + "\n\nThe original size reset and normalization removal were identical to `combined`.\n"
           "They now appear as `not_applicable`, with missing scores and deltas, in\n"
           "`combined_ablation_summary.csv`; they are excluded from the measured candidate\n"
           "ranking. `size_reference_32` explicitly retains resizing. The controlled study\n"
           "below supplies distinct contrasts around a reference with normalization enabled.\n")

    study_prefix = "### Controlled component removal and resolution sensitivity"
    study_intro = """### Controlled component removal and resolution sensitivity

The declared reference is 32x32 LAB, Min-Max [0,1], augmentation enabled, PCA50 and
fixed Logistic Regression. Three removals each change one component. Two further
comparisons change only resolution to 64x64 or 128x128; every image is still resized.

All six configurations are freshly fitted on all five original scene-group folds.
Normalization statistics, PCA and classifier are fitted only on each fitting side;
augmented descendants never enter validation. Two thousand paired scene-group
bootstrap draws quantify first-fold evaluation variation. These post-selection
descriptive results are separate from the frozen candidate ranking and official test.
"""
    study_code = """ablation_tables = run_ablation_study(PROJECT_ROOT, train_records, seed=SEED, n_bootstrap=2000)
ablation_summary = ablation_tables['ablation_summary.csv']
display(ablation_summary, ablation_tables['ablation_bootstrap.csv'],
        ablation_tables['ablation_stability_summary.csv'])
display(Markdown(ablation_interpretation(ablation_tables)))
"""
    existing = next((i for i, cell in enumerate(cells) if "".join(cell["source"]).startswith(study_prefix)), None)
    if existing is None:
        index = cells.index(discussion) + 1
        cells[index:index] = [{"cell_type": "markdown", "metadata": {}, "source": []},
                              {"cell_type": "code", "metadata": {}, "source": [], "outputs": [],
                               "execution_count": None}]
    else:
        index = existing
    source(cells[index], study_intro)
    source(cells[index + 1], study_code)
    outputs(cells[index + 1], [tables['ablation_summary.csv'], tables['ablation_bootstrap.csv'],
                              tables['ablation_stability_summary.csv'], Markdown(ablation_interpretation(tables))],
            "Executed separately by scripts/run_image_ablation.py: 30 fresh fits and 2000 shared first-fold bootstrap draws.")

    export_cell = find("split_membership = pd.concat")
    export_text = "".join(export_cell["source"])
    export_text = export_text.replace("len(ablation_summary) == 5 and experiment_metrics.converged.all()",
        "len(ablation_summary) == 6 and ablation_summary.comparison_status.ne('not_applicable').all()\n"
        "         and len(ablation_tables['ablation_folds.csv']) == 30\n"
        "         and ablation_tables['ablation_folds.csv'].converged.all() and experiment_metrics.converged.all()")
    export_text = export_text.replace("'validation_per_class.csv': per_class_validation, 'ablation_summary.csv': ablation_summary,",
        "'validation_per_class.csv': per_class_validation,\n"
        "    'combined_ablation_summary.csv': combined_ablation_summary, **ablation_tables,")
    export_text = export_text.replace("'augmentation': AUGMENTATION_PARAMETERS})",
                                      "'augmentation': AUGMENTATION_PARAMETERS, 'ablation': ablation_notes(SEED, 2000)})")
    source(export_cell, export_text)
    # Recompute only the displayed conclusions from retained tables; do not run export/refit/test cells.
    outputs(export_cell, [tables['mandatory_coverage.csv'], selection, tables['final_test_metrics.csv'],
                          Markdown("The selected pipeline and its official-test measurements are retained. "
                                   "The corrected ablation tables are a separate training-only study. "
                                   "Reproduce this update with `python scripts/run_image_ablation.py`."),
                          Markdown(f"Retained evidence: {len(tables)} CSV tables and run_manifest.json.")],
            "Coverage refreshed from measured ablations; final selection/test values loaded from unchanged CSVs.")
    appendix = find("summary_names = [")
    source(appendix, """summary_names = ['validation_audit.csv', 'resize_summary.csv', 'color_pca_variance.csv',
    'normalization_ks.csv', 'experiment_metrics.csv', 'validation_per_class.csv',
    'combined_ablation_summary.csv', 'ablation_summary.csv', 'ablation_bootstrap.csv',
    'ablation_stability_summary.csv', 'ablation_paired.csv',
    'final_test_per_class.csv', 'pca_thresholds.csv', 'edge_anova.csv']
with pd.option_context('display.max_rows', None, 'display.max_columns', None):
    for name in summary_names:
        display(Markdown(f'### {name}'))
        display(tables[name])
""")
    names = ['validation_audit.csv', 'resize_summary.csv', 'color_pca_variance.csv', 'normalization_ks.csv',
             'experiment_metrics.csv', 'validation_per_class.csv', 'combined_ablation_summary.csv',
             'ablation_summary.csv', 'ablation_bootstrap.csv', 'ablation_stability_summary.csv',
             'ablation_paired.csv', 'final_test_per_class.csv', 'pca_thresholds.csv', 'edge_anova.csv']
    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        values = [value for name in names for value in (Markdown('### ' + name), tables[name])]
        outputs(appendix, values, "Summary outputs refreshed from retained and newly measured CSVs only.")
    notebook.setdefault('metadata', {})['ablation_refresh'] = {
        'command': 'python scripts/run_image_ablation.py',
        'scope': 'Selective ablation execution and table refresh; unrelated notebook cells were not rerun.'}
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


def main():
    destination = ROOT / 'results/image_preprocessing'
    manifest_path = destination / 'run_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    replaced = {'experiment_metrics.csv', 'validation_per_class.csv', 'ablation_summary.csv',
                'mandatory_coverage.csv', 'combined_ablation_summary.csv', 'ablation_folds.csv',
                'ablation_predictions.csv', 'ablation_paired.csv', 'ablation_stability_summary.csv',
                'ablation_bootstrap.csv'}
    protected = {destination / name: digest for name, digest in manifest['result_sha256'].items()
                 if name not in replaced}
    artifact = ROOT / 'data/processed/intel_image_pipeline.pkl'
    if artifact.is_file():
        protected[artifact] = _hash(artifact)
    for path, digest in protected.items():
        if _hash(path) != digest:
            raise ValueError(f'Retained evidence checksum mismatch: {path.name}')
    original_manifest_hash = _hash(manifest_path)
    metrics = pd.read_csv(destination / 'experiment_metrics.csv')
    config_fields = ('size', 'color_space', 'normalization', 'augment')
    combined = metrics.loc[metrics.name.eq('combined')].iloc[0]
    config = ImageConfig(**{field: combined[field].item() if hasattr(combined[field], 'item')
                           else combined[field] for field in config_fields})
    # Remove only the two known identical aliases, retaining all measured candidates.
    aliases = metrics.name.isin(['without_resize', 'without_normalization']) & metrics.stage.eq('ablation')
    identical = pd.Series(True, index=metrics.index)
    for field in config_fields:
        identical &= metrics[field].eq(combined[field])
    removed = set(metrics.loc[aliases & identical, 'name'])
    metrics = metrics.loc[~(aliases & identical)].copy()
    metrics.loc[metrics.name.eq('without_resize'), 'name'] = 'size_reference_32'
    per_class = pd.read_csv(destination / 'validation_per_class.csv')
    per_class = per_class.loc[~per_class.name.isin(removed)].copy()
    per_class.loc[per_class.name.eq('without_resize'), 'name'] = 'size_reference_32'
    combined_summary = contrast_summary(metrics, 'combined', config, combined_contrasts(config))
    selection = pd.read_csv(destination / 'final_decisions.csv')
    ranked = metrics.sort_values(['f1_macro', 'n_pixel_features', 'augment', 'name'],
                                 ascending=[False, True, True, True])
    if ranked.iloc[0]['name'] != selection.iloc[0]['selected_experiment']:
        raise ValueError('Removing identical aliases would change the frozen selection.')
    print('Verifying the retained dataset and EDA handoff.', flush=True)
    prepared = prepare_image_records(ROOT, ensure_intel_dataset(ROOT))
    study = run_ablation_study(ROOT, prepared['train_records'], seed=42, n_bootstrap=2000)
    coverage = pd.read_csv(destination / 'mandatory_coverage.csv')
    coverage.loc[coverage.requirement.eq('Classifier comparisons and removal ablations'), 'complete'] = (
        len(study['ablation_summary.csv']) == 6 and len(study['ablation_folds.csv']) == 30
        and study['ablation_folds.csv'].converged.all())
    updated = {**study, 'combined_ablation_summary.csv': combined_summary,
               'experiment_metrics.csv': metrics, 'validation_per_class.csv': per_class,
               'mandatory_coverage.csv': coverage}
    for name, table in updated.items():
        table.to_csv(destination / name, index=False)
        manifest['result_sha256'][name] = _hash(destination / name)
    experiments = manifest['notes']['experiments']
    for name in removed | {'without_resize'}:
        experiments.pop(name, None)
    experiments.update({name: asdict(item[0]) for name, item in combined_contrasts(config).items()})
    notes = ablation_notes()
    notes['source_manifest_sha256_before_correction'] = manifest['notes'].get('ablation', {}).get(
        'source_manifest_sha256_before_correction', original_manifest_hash)
    manifest['notes']['ablation'] = notes
    for filename in ('image_ablation.py', 'image_validation_audit.py'):
        manifest['helper_sha256'][filename] = _hash(ROOT / 'src' / filename)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    tables = {name: pd.read_csv(destination / name) for name in manifest['result_sha256']}
    refresh_notebook(tables, metrics, combined_summary, selection)
    for path, digest in protected.items():
        if _hash(path) != digest:
            raise AssertionError(f'Protected evidence changed: {path.name}')
    print(ablation_interpretation(study), flush=True)
    print('Saved corrected ablations. Frozen selection, final pipeline and official-test files verified unchanged.', flush=True)


if __name__ == '__main__':
    main()
