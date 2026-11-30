"""Train and evaluate the sequence-and-accessibility DNA-binding baseline."""

import tempfile
from pathlib import Path

import joblib
import numpy as np
import sklearn
from scipy.sparse import hstack
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from ..common.residue_schema import ACCESSIBILITY, INPUTS, SEQUENCE, TARGET
from ..logistic_regression.preprocess_residue_features import OUTPUT as PREPROCESSOR, load_labeled_rows


PROJECT = Path(__file__).resolve().parent
OUTPUT = PROJECT / 'dna_binding_baseline.joblib'
BASELINE_GROUPS = ('sequence', 'accessibility')
BASELINE_BLOCKS = {
    'sequence': SEQUENCE,
    'accessibility': ACCESSIBILITY,
    'accessibility_missing': ACCESSIBILITY,
}


def fit_logistic_regression(features, labels):
    model = LogisticRegression(class_weight='balanced', solver='lbfgs', max_iter=500)
    model.fit(features, labels)
    if np.any(model.n_iter_ >= model.max_iter):
        raise RuntimeError('Logistic regression reached the iteration limit')
    return model


def validation_metrics(rows, scores):
    labels = rows[TARGET].to_numpy(dtype=np.int8)
    metrics = {}
    subsets = {'all': np.ones(len(rows), dtype=bool)}
    subsets.update({dna_type: rows['dna_type'].eq(dna_type).to_numpy() for dna_type in ('dsDNA', 'ssDNA')})
    for name, subset in subsets.items():
        known = labels[subset]
        metrics[name] = {
            'residues': int(len(known)),
            'binding_residues': int(known.sum()),
            'positive_fraction': float(known.mean()),
            'average_precision': float(average_precision_score(known, scores[subset])),
        }
    return metrics


def baseline_matrix(transformer, rows):
    blocks = [transformer.named_transformers_[name].transform(rows[columns])
              for name, columns in BASELINE_BLOCKS.items()]
    return hstack(blocks, format='csr')


def predict_binding_score(artifact, rows):
    matrix = baseline_matrix(artifact['transformer'], rows[artifact['input_features']])
    return artifact['classifier'].predict_proba(matrix)[:, 1]


def save_baseline(artifact, validation, expected):
    path = None
    try:
        with tempfile.NamedTemporaryFile(dir=PROJECT, prefix='baseline_', suffix='.tmp', delete=False) as out:
            path = Path(out.name)
        joblib.dump(artifact, path, compress=3)
        restored = joblib.load(path)
        replay = predict_binding_score(restored, validation.iloc[:64])
        if not np.allclose(replay, expected[:64], atol=1e-12, rtol=0):
            raise ValueError('Scores from the saved model differ from the original model')
        path.replace(OUTPUT)
    finally:
        if path is not None:
            path.unlink(missing_ok=True)


def main():
    rows = load_labeled_rows(('train', 'validation'))
    training = rows.loc[rows['split'] == 'train']
    validation = rows.loc[rows['split'] == 'validation']
    prep = joblib.load(PREPROCESSOR)
    if (prep['fit_split'], prep['fit_rows'], prep['input_features'], prep['sklearn_version']) != (
            'train', len(training), INPUTS, sklearn.__version__):
        raise ValueError('Run preprocessing for the current training split before training the baseline')

    transformer = prep['transformer']
    indices = [index for group in BASELINE_GROUPS for index in prep['feature_groups'][group]]
    matrix = baseline_matrix(transformer, training)
    model = fit_logistic_regression(matrix, training[TARGET].to_numpy(dtype=np.int8))
    artifact = {
        'classifier': model,
        'transformer': transformer,
        'input_features': SEQUENCE + ACCESSIBILITY,
        'feature_groups': BASELINE_GROUPS,
        'feature_indices': indices,
        'feature_names': [prep['feature_names'][index] for index in indices],
        'training_rows': len(training),
        'sklearn_version': sklearn.__version__,
    }
    scores = predict_binding_score(artifact, validation)
    if len(scores) != len(validation) or not np.isfinite(scores).all():
        raise ValueError('Validation predictions are incomplete or non-finite')
    artifact['validation_metrics'] = validation_metrics(validation, scores)
    save_baseline(artifact, validation, scores)

    print(f'Trained on {len(training):,} residues and {len(indices)} encoded columns')
    print(f'Solver iterations: {int(model.n_iter_[0])}')
    for name, report in artifact['validation_metrics'].items():
        print(f'{name}: {report["residues"]:,} residues, AP {report["average_precision"]:.6f}, '
              f'positive fraction {report["positive_fraction"]:.6f}')
    print(OUTPUT)


if __name__ == '__main__':
    main()
