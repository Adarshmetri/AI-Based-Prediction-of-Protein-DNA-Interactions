"""Compare DNA-binding feature groups on validation and save the best logistic model."""

import csv
import tempfile
from pathlib import Path

import joblib
import numpy as np
import sklearn
from scipy.sparse import csr_matrix, hstack

from ..common.residue_schema import INPUTS, TARGET
from ..logistic_regression_baseline.train_dna_binding_baseline import (
    BASELINE_GROUPS, fit_logistic_regression, validation_metrics,
)
from .preprocess_residue_features import OUTPUT as PREPROCESSOR, PROJECT, load_labeled_rows


REPORT = PROJECT / 'dna_binding_feature_comparison.csv'
MODEL = PROJECT / 'dna_binding_selected_model.joblib'
ADDITIONS = ((), ('conservation',), ('structure',), ('conservation', 'structure'))
SIDECHAIN_COLUMNS = {
    'accessibility__sasa_sidechain_abs',
    'accessibility__sasa_sidechain_rel_pct',
    'accessibility_missing__missingindicator_sasa_sidechain_rel_pct',
}


def experiments(prep):
    feature_names = prep['feature_names']
    excluded = {i for i, name in enumerate(feature_names) if name in SIDECHAIN_COLUMNS}
    if len(excluded) != len(SIDECHAIN_COLUMNS):
        raise ValueError('The preprocessor output is missing expected side-chain accessibility columns')

    for additions in ADDITIONS:
        groups = (*BASELINE_GROUPS, *additions)
        full = sorted(i for group in groups for i in prep['feature_groups'][group])
        yield groups, 'full', full
        yield groups, 'drop_correlated_sidechain', [i for i in full if i not in excluded]


def selected_blocks(transformer, indices):
    for name, block, columns in transformer.transformers_:
        span = transformer.output_indices_[name]
        local_indices = [i - span.start for i in indices if span.start <= i < span.stop]
        if local_indices:
            yield block, columns, local_indices


def predict_binding_score(artifact, rows):
    blocks = selected_blocks(artifact['transformer'], artifact['feature_indices'])
    selected = [csr_matrix(block.transform(rows[columns]))[:, local_indices]
                for block, columns, local_indices in blocks]
    return artifact['classifier'].predict_proba(hstack(selected, format='csr'))[:, 1]


def fit_candidates(prep, training, validation):
    transformer = prep['transformer']
    train_x = transformer.transform(training[INPUTS])
    validation_x = transformer.transform(validation[INPUTS])
    train_y = training[TARGET].to_numpy(dtype=np.int8)
    comparisons = []
    best = None
    best_scores = None
    for groups, accessibility, indices in experiments(prep):
        classifier = fit_logistic_regression(train_x[:, indices], train_y)
        scores = classifier.predict_proba(validation_x[:, indices])[:, 1]
        metrics = validation_metrics(validation, scores)
        report = {
            'feature_groups': '+'.join(groups),
            'accessibility': accessibility,
            'encoded_columns': len(indices),
            'validation_ap': metrics['all']['average_precision'],
            'dsdna_validation_ap': metrics['dsDNA']['average_precision'],
            'ssdna_validation_ap': metrics['ssDNA']['average_precision'],
        }
        comparisons.append(report)
        score = report['validation_ap']
        print(f'{report["feature_groups"]}, {accessibility}: AP {score:.6f}', flush=True)
        # Prefer the smaller feature set for an exact tie in validation AP.
        if best is None or (score, -len(indices)) > (best['validation_metrics']['all']['average_precision'],
                                                    -len(best['feature_indices'])):
            input_columns = list(dict.fromkeys(column for _, columns, _ in selected_blocks(transformer, indices)
                                               for column in columns))
            best = {
                'classifier': classifier,
                'transformer': transformer,
                'feature_groups': groups,
                'accessibility': accessibility,
                'feature_indices': indices,
                'feature_names': [prep['feature_names'][i] for i in indices],
                'input_features': input_columns,
                'validation_metrics': metrics,
                'training_rows': len(training),
                'sklearn_version': sklearn.__version__,
            }
            best_scores = scores

    comparisons.sort(key=lambda row: (-row['validation_ap'], row['encoded_columns']))
    for i, row in enumerate(comparisons):
        row['selected'] = int(i == 0)
    return comparisons, best, best_scores


def save_results(comparisons, best, validation, scores):
    report_path = None
    model_path = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=PROJECT,
                                         prefix='feature_comparison_', suffix='.tmp', delete=False) as out:
            report_path = Path(out.name)
            writer = csv.DictWriter(out, fieldnames=list(comparisons[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(comparisons)
        with tempfile.NamedTemporaryFile(dir=PROJECT, prefix='selected_model_', suffix='.tmp', delete=False) as out:
            model_path = Path(out.name)
        joblib.dump(best, model_path, compress=3)
        restored = joblib.load(model_path)
        replay = predict_binding_score(restored, validation[restored['input_features']])
        if not np.allclose(scores, replay, atol=1e-12, rtol=0):
            raise ValueError('Saved model validation scores differ from the selected experiment')
        model_path.replace(MODEL)
        report_path.replace(REPORT)
    finally:
        for path in (report_path, model_path):
            if path is not None:
                path.unlink(missing_ok=True)


def main():
    rows = load_labeled_rows(('train', 'validation'))
    training = rows.loc[rows['split'] == 'train']
    validation = rows.loc[rows['split'] == 'validation']
    prep = joblib.load(PREPROCESSOR)
    if (prep['fit_split'], prep['fit_rows'], prep['input_features'], prep['sklearn_version']) != (
            'train', len(training), INPUTS, sklearn.__version__):
        raise ValueError('Run preprocessing for the current training split before comparing features')
    comparisons, best, scores = fit_candidates(prep, training, validation)
    save_results(comparisons, best, validation, scores)
    print(f'Selected {comparisons[0]["feature_groups"]} with {best["accessibility"]} accessibility')
    print(REPORT)
    print(MODEL)


if __name__ == '__main__':
    main()
