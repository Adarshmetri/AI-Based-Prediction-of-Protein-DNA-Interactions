"""Evaluate the frozen DNA-binding model and validation cutoff on the test split."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from ..common.residue_schema import TARGET
from .preprocess_residue_features import PROJECT, load_labeled_rows
from .select_dna_binding_features import MODEL, predict_binding_score
from .select_dna_binding_threshold import OUTPUT as THRESHOLD, metrics_at


REPORT = PROJECT / 'dna_binding_test_metrics.json'
PREDICTIONS = PROJECT / 'dna_binding_test_predictions.csv'
IDENTIFIERS = ['pdb_id', 'protein_chain', 'dna_type', 'residue_num', 'insertion_code', 'amino_acid']


def frozen_model():
    with THRESHOLD.open(encoding='utf-8') as source:
        policy = json.load(source)
    model_hash = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    if (policy['selection_split'], policy['model_file'], policy['model_sha256']) != (
            'validation', MODEL.name, model_hash):
        raise ValueError('The saved threshold is not locked to this model from validation')
    threshold = float(policy['threshold'])
    if not 0 <= threshold <= 1:
        raise ValueError('Expected a validation cutoff between zero and one')
    return joblib.load(MODEL), threshold, model_hash


def evaluate_group(rows, scores, threshold):
    labels = rows[TARGET].to_numpy(dtype=np.int8)
    if np.unique(labels).size != 2:
        raise ValueError('Expected both classes in every reported test group')
    metrics = metrics_at(labels, scores, threshold)
    tp, tn, fp = (metrics[name] for name in ('true_positives', 'true_negatives', 'false_positives'))
    metrics['protein_chains'] = len(rows[['pdb_id', 'protein_chain']].drop_duplicates())
    metrics['pdb_structures'] = rows['pdb_id'].nunique()
    metrics['accuracy'] = (tp + tn) / len(labels)
    metrics['balanced_accuracy'] = (metrics['recall'] + tn / (tn + fp)) / 2
    metrics['always_nonbinding_accuracy'] = float(np.mean(labels == 0))
    metrics['average_precision'] = float(average_precision_score(labels, scores))
    return metrics


def write_results(report, predictions):
    with TemporaryDirectory(prefix='test_evaluation_', dir=PROJECT) as temp:
        candidate_report = Path(temp) / REPORT.name
        candidate_csv = Path(temp) / PREDICTIONS.name
        with candidate_report.open('w', encoding='utf-8', newline='') as out:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write('\n')
        predictions.to_csv(candidate_csv, index=False, lineterminator='\n', float_format='%.17g')

        # Read the saved score precision back and verify that it preserves the cutoff decisions.
        saved = pd.read_csv(candidate_csv, usecols=['binding_score', 'predicted_binds_dna'],
                            dtype={'binding_score': str})
        saved_scores = saved['binding_score'].map(float).to_numpy()
        if (len(saved) != len(predictions)
                or not np.array_equal(saved_scores, predictions['binding_score'])
                or not np.array_equal(saved_scores >= report['threshold'], saved['predicted_binds_dna'])):
            raise ValueError('Exported rows or score precision changed the test predictions')
        candidate_csv.replace(PREDICTIONS)
        candidate_report.replace(REPORT)


def main():
    model, threshold, model_hash = frozen_model()
    test = load_labeled_rows(('test',))
    scores = np.asarray(predict_binding_score(model, test), dtype=np.float64)
    if scores.shape != (len(test),) or not np.isfinite(scores).all():
        raise ValueError('Expected one finite score per labeled test residue')

    metrics = {'all': evaluate_group(test, scores, threshold)}
    for dna_type in ('dsDNA', 'ssDNA'):
        subset = test['dna_type'].eq(dna_type).to_numpy()
        metrics[dna_type] = evaluate_group(test.loc[subset], scores[subset], threshold)
    if sum(metrics[k]['residues'] for k in ('dsDNA', 'ssDNA')) != metrics['all']['residues']:
        raise ValueError('Test DNA subgroups do not account for all evaluated residues')

    report = {
        'split': 'test',
        'model_file': MODEL.name,
        'model_sha256': model_hash,
        'threshold_file': THRESHOLD.name,
        'threshold': threshold,
        'prediction_rule': 'binds_dna = 1 when score >= threshold',
        'metrics': metrics,
    }
    predictions = test[IDENTIFIERS + [TARGET]].rename(columns={TARGET: 'observed_binds_dna'}).copy()
    predictions['binding_score'] = scores
    predictions['predicted_binds_dna'] = (scores >= threshold).astype(np.int8)
    write_results(report, predictions)

    for dna_type, result in metrics.items():
        print(dna_type, json.dumps(result))
    print(REPORT)
    print(PREDICTIONS)


if __name__ == '__main__':
    main()
