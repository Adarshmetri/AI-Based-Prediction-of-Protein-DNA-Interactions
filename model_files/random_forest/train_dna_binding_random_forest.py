"""Train a Random Forest and compare it with the saved DNA-binding benchmarks."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier

from ..common.residue_schema import INPUTS, TARGET
from ..lightgbm.train_dna_binding_improved import REPORT as LIGHTGBM_REPORT
from ..lightgbm_optimized.train_dna_binding_optimized import REPORT as OPTIMIZED_REPORT
from ..logistic_regression.evaluate_dna_binding_test import REPORT as LOGISTIC_REPORT, evaluate_group
from ..logistic_regression.preprocess_residue_features import load_labeled_rows
from ..logistic_regression.select_dna_binding_features import MODEL as LOGISTIC_MODEL
from ..logistic_regression.select_dna_binding_threshold import choose_threshold


PROJECT = Path(__file__).resolve().parent
MODEL = PROJECT / 'dna_binding_random_forest.joblib'
REPORT = PROJECT / 'dna_binding_random_forest_results.json'
COMPARISON = PROJECT / 'dna_binding_model_progression.csv'
DNA_TYPES = ('dsDNA', 'ssDNA')


def model_inputs(rows, artifact):
    matrix = artifact['transformer'].transform(rows[INPUTS])[:, artifact['feature_indices']]
    if sparse.issparse(matrix):
        matrix = matrix.toarray(order='C')
    return np.asarray(matrix, dtype=np.float32, order='C')


def evaluate(rows, scores, threshold):
    metrics = {'all': evaluate_group(rows, scores, threshold)}
    for dna_type in DNA_TYPES:
        subset = rows['dna_type'].eq(dna_type).to_numpy()
        metrics[dna_type] = evaluate_group(rows.loc[subset], scores[subset], threshold)
    return metrics


def test_counts(metrics):
    return [(group['residues'], group['true_positives'] + group['false_negatives'])
            for group in (metrics[name] for name in ('all', *DNA_TYPES))]


def progression(forest_metrics):
    stages = (
        ('Logistic regression (selected)', LOGISTIC_REPORT, ('metrics',)),
        ('Random Forest', None, ()),
        ('LightGBM (context)', LIGHTGBM_REPORT, ('test', 'matched_recall', 'metrics')),
        ('LightGBM (optimized)', OPTIMIZED_REPORT, ('test', 'higher_recall', 'metrics')),
    )
    expected_counts = test_counts(forest_metrics)
    rows = []
    for name, path, keys in stages:
        metrics = forest_metrics
        if path is not None:
            if not path.is_file():
                print(f'Skipping {name} in the comparison because {path.name} is missing.', flush=True)
                continue
            metrics = json.loads(path.read_text(encoding='utf-8'))
            for key in keys:
                metrics = metrics[key]
        if test_counts(metrics) != expected_counts:
            print(f'Skipping {name} in the comparison because its test counts differ.', flush=True)
            continue
        overall = metrics['all']
        rows.append({
            'model': name,
            'test_residues': overall['residues'],
            'test_accuracy': overall['accuracy'],
            'test_precision': overall['precision'],
            'test_recall': overall['recall'],
            'test_f1': overall['f1'],
            'test_average_precision': overall['average_precision'],
            'dsDNA_test_average_precision': metrics['dsDNA']['average_precision'],
            'ssDNA_test_average_precision': metrics['ssDNA']['average_precision'],
        })
    return pd.DataFrame(rows)


def save_results(artifact, report, validation_sample):
    comparison = progression(report['test'])
    with TemporaryDirectory(dir=PROJECT, prefix='random_forest_') as temp:
        model_path = Path(temp) / MODEL.name
        report_path = Path(temp) / REPORT.name
        comparison_path = Path(temp) / COMPARISON.name
        joblib.dump(artifact, model_path, compress=3)
        restored = joblib.load(model_path)
        before = artifact['classifier'].predict_proba(model_inputs(validation_sample, artifact))
        after = restored['classifier'].predict_proba(model_inputs(validation_sample, restored))
        np.testing.assert_array_equal(before, after)
        report['model_sha256'] = hashlib.sha256(model_path.read_bytes()).hexdigest()
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        comparison.to_csv(comparison_path, index=False, float_format='%.9g')
        model_path.replace(MODEL)
        report_path.replace(REPORT)
        comparison_path.replace(COMPARISON)
    print(comparison.to_string(index=False, float_format=lambda value: f'{value:.6f}'), flush=True)
    for path in (MODEL, REPORT, COMPARISON):
        print(path, flush=True)


def train(jobs):
    rows = load_labeled_rows(('train', 'validation'))
    training = rows.loc[rows['split'] == 'train']
    validation = rows.loc[rows['split'] == 'validation']
    reference = joblib.load(LOGISTIC_MODEL)
    if (reference['training_rows'], reference['sklearn_version']) != (len(training), sklearn.__version__):
        raise ValueError('Regenerate the selected logistic model for the current training split and scikit-learn version')

    classifier = RandomForestClassifier(
        n_estimators=160, max_depth=24, min_samples_leaf=5, max_features=0.15,
        class_weight='balanced_subsample', random_state=42, n_jobs=jobs,
    )
    artifact = {name: reference[name] for name in ('transformer', 'feature_indices', 'feature_names')}
    artifact.update(classifier=classifier, input_features=INPUTS, sklearn_version=sklearn.__version__)
    print(f'Fitting {classifier.n_estimators} trees on {len(training):,} residues '
          f'and {len(artifact["feature_names"])} features', flush=True)
    classifier.fit(model_inputs(training, artifact), training[TARGET].to_numpy(dtype=np.int8))
    # Fixed summation order keeps a score exactly at the validation cutoff reproducible.
    classifier.set_params(n_jobs=1)
    validation_scores = classifier.predict_proba(model_inputs(validation, artifact))[:, 1]
    threshold, _ = choose_threshold(validation[TARGET].to_numpy(dtype=np.int8), validation_scores)
    artifact['threshold'] = threshold
    validation_metrics = evaluate(validation, validation_scores, threshold)
    print(f'Validation average precision: {validation_metrics["all"]["average_precision"]:.6f}', flush=True)

    test = load_labeled_rows(('test',))
    test_scores = classifier.predict_proba(model_inputs(test, artifact))[:, 1]
    report = {
        'model_file': MODEL.name,
        'feature_source': LOGISTIC_MODEL.name,
        'encoded_features': len(artifact['feature_names']),
        'training_rows': len(training),
        'selection_split': 'validation',
        'selection_objective': 'maximize residue-level F1; highest cutoff for an exact tie',
        'threshold': threshold,
        'validation': validation_metrics,
        'test': evaluate(test, test_scores, threshold),
    }
    save_results(artifact, report, validation.iloc[:64])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=4, help='number of parallel training workers')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be at least 1')
    train(args.jobs)


if __name__ == '__main__':
    main()
