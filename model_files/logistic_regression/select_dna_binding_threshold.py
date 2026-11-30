"""Choose a single DNA-binding score cutoff using only labeled validation residues."""

import hashlib
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

from ..common.residue_schema import TARGET
from .preprocess_residue_features import PROJECT, load_labeled_rows
from .select_dna_binding_features import MODEL, predict_binding_score


OUTPUT = PROJECT / 'dna_binding_threshold.json'


def choose_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    # The final precision-recall point has no corresponding score threshold.
    precision, recall = precision[:-1], recall[:-1]
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total > 0)
    # Thresholds are ordered from lowest to highest. Resolve exact ties at the highest one.
    best = np.flatnonzero(f1 == f1.max())[-1]
    return float(thresholds[best]), float(f1[best])


def metrics_at(labels, scores, threshold):
    tn, fp, fn, tp = (int(value) for value in confusion_matrix(labels, scores >= threshold, labels=[0, 1]).ravel())
    return {
        'residues': len(labels),
        'true_positives': tp,
        'false_positives': fp,
        'false_negatives': fn,
        'true_negatives': tn,
        'precision': tp / (tp + fp) if tp + fp else 0.0,
        'recall': tp / (tp + fn) if tp + fn else 0.0,
        'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def write_report(report):
    path = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=PROJECT,
                                         prefix='threshold_', suffix='.tmp', delete=False) as out:
            path = Path(out.name)
            json.dump(report, out, indent=2, allow_nan=False)
            out.write('\n')
        path.replace(OUTPUT)
    finally:
        if path is not None:
            path.unlink(missing_ok=True)


def main():
    validation = load_labeled_rows(('validation',))
    labels = validation[TARGET].to_numpy(dtype=np.int8)
    model = joblib.load(MODEL)
    scores = predict_binding_score(model, validation)
    if scores.shape != labels.shape or not np.isfinite(scores).all() or np.unique(labels).size != 2:
        raise ValueError('Expected finite validation scores and both residue labels')

    previous = model['validation_metrics']['all']
    ap = float(average_precision_score(labels, scores))
    if (len(labels), int(labels.sum())) != (previous['residues'], previous['binding_residues']) or not np.isclose(
            ap, previous['average_precision'], atol=1e-12, rtol=0):
        raise ValueError('Validation rows or scores differ from the model selection run')

    threshold, best_f1 = choose_threshold(labels, scores)
    overall = metrics_at(labels, scores, threshold)
    reference = metrics_at(labels, scores, 0.5)
    if not np.isclose(overall['f1'], best_f1, atol=1e-12, rtol=0) or overall['f1'] < reference['f1'] - 1e-12:
        raise ValueError('The recorded cutoff did not reproduce the best validation F1')

    by_type = {}
    for dna_type in ('dsDNA', 'ssDNA'):
        subset = validation['dna_type'].eq(dna_type).to_numpy()
        by_type[dna_type] = metrics_at(labels[subset], scores[subset], threshold)

    report = {
        'model_file': MODEL.name,
        'model_sha256': hashlib.sha256(MODEL.read_bytes()).hexdigest(),
        'selection_split': 'validation',
        'selection_objective': 'maximize residue-level F1; highest cutoff for an exact tie',
        'prediction_rule': 'binds_dna = 1 when score >= threshold',
        'threshold': threshold,
        'validation_average_precision': ap,
        'validation': {'all': overall, **by_type},
        'validation_at_0_5': reference,
    }
    write_report(report)
    print(json.dumps(report, indent=2))
    print(OUTPUT)


if __name__ == '__main__':
    main()
