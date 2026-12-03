"""Execute only the advanced class-resampling supplement and its separate exports."""
from __future__ import annotations

import base64
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import notebook_runtime as runtime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from preprocessing_core import load_data, prepare_data, split_data


def main():
    path = ROOT / 'book/02_preprocessing_tabular.ipynb'
    notebook = json.loads(path.read_bytes())
    ids = ('tabular-resampling-experiment', 'tabular-resampling-export')
    original_cells = {c['id']: c for c in notebook['cells'] if c['id'] not in ids}
    manifest = json.loads((ROOT / 'results/tabular/run_manifest.json').read_text())
    config = {**manifest['configuration'], 'selection': None}
    raw = load_data(ROOT)
    X, y, meta = prepare_data(raw)
    splits = split_data(X, y, meta)
    schedule = pd.read_csv(ROOT / 'results/tabular/cv_fold_audit.csv')
    def show_plot():
        plt.tight_layout()
        plt.show()
        plt.close('all')
    namespace = dict(ROOT=ROOT, X=X, y=y, meta=meta, splits=splits, fold_audit=schedule,
        selected_configuration=config, selected_spec={'dedup': manifest['deduplicate_training']},
        SEED=42, pd=pd, plt=plt, display=runtime.display, Markdown=runtime.Markdown,
        show_plot=show_plot)
    count = max((c.get('execution_count') or 0 for c in notebook['cells']), default=0)
    original_show = plt.show
    started = time.perf_counter()
    try:
        for number, cid in enumerate(ids, 1):
            cell = next(c for c in notebook['cells'] if c['id'] == cid)
            outputs = []
            token = runtime._active_outputs.set(outputs)
            def capture(*args, **kwargs):
                for number in plt.get_fignums():
                    buffer = io.BytesIO()
                    plt.figure(number).savefig(buffer, format='png', bbox_inches='tight')
                    outputs.append({'output_type': 'display_data', 'metadata': {},
                        'data': {'image/png': base64.b64encode(buffer.getvalue()).decode('ascii')}})
            plt.show = capture
            print('Executing supplement:', cid, flush=True)
            try:
                with redirect_stdout(runtime._NotebookStream(outputs, 'stdout')), \
                        redirect_stderr(runtime._NotebookStream(outputs, 'stderr')):
                    runtime._execute_python(''.join(cell['source']), f'{path.name}:{cid}', namespace)
            finally:
                runtime._active_outputs.reset(token)
                plt.close('all')
            cell['outputs'] = outputs
            cell['execution_count'] = count + number
            cell['metadata']['execution_scope'] = 'Resampling supplement only: 20 training-CV fits and 4 fixed post-hoc test comparisons.'
    finally:
        plt.show = original_show
    assert all(c == original_cells[c['id']] for c in notebook['cells'] if c['id'] not in ids)
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    tables = namespace['resampling_tables']
    print(tables['resampling_test_metrics.csv'][['method','precision','recall','f1_macro','roc_auc']].to_string(index=False))
    print('Original baseline metric differences:', namespace['resampling_manifest']['baseline_minus_original_test_metrics'])
    print(f'Resampling supplement completed in {time.perf_counter()-started:.1f}s; original cells/results/model preserved.')


if __name__ == '__main__':
    main()
