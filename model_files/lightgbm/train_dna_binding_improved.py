"""Train boosted residue classifiers and evaluate a frozen winner on held-out proteins.

Requires LightGBM 4.6.0 alongside the project's NumPy, pandas and scikit-learn stack.
"""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from ..common.build_residue_features import read_protein
from ..common.residue_schema import CHAIN_KEY, DATASET, FEATURES, INPUTS, SEQUENCE, SPLITS, STRUCTURE, TARGET
from ..logistic_regression.evaluate_dna_binding_test import REPORT as BASELINE_RESULTS
from ..logistic_regression.select_dna_binding_threshold import OUTPUT as BASELINE_THRESHOLD, metrics_at


PROJECT = Path(__file__).resolve().parent
MODEL = PROJECT / 'dna_binding_improved_model.joblib'
REPORT = PROJECT / 'dna_binding_improved_results.json'
CATEGORICAL = SEQUENCE + STRUCTURE
SIGNALS = ('sasa_all_rel_pct', 'r4s_score')
PATCH_SIGNALS = (*SIGNALS, 'positive_exposure', 'negative_exposure')
ACCURACY_RECALL_FLOOR = 0.20


def read_split_rows(names):
    assignment_cols = [*CHAIN_KEY, 'split', 'dna_type']
    assignments = pd.read_csv(SPLITS, usecols=assignment_cols, dtype=str, keep_default_na=False)
    if (assignments.duplicated(CHAIN_KEY).any()
            or assignments.groupby('pdb_id')['split'].nunique().gt(1).any()):
        raise ValueError('Expected unique chain assignments and one split per PDB')
    assignments = assignments[assignments['split'].isin(names)]
    metadata = [*CHAIN_KEY, 'seq_position', 'dna_type', 'residue_num', 'insertion_code', TARGET]
    schema = {name: str for name in [*CHAIN_KEY, 'dna_type', 'insertion_code', *CATEGORICAL]}
    schema.update({name: np.float32 for name in INPUTS if name not in CATEGORICAL})
    features = pd.read_csv(FEATURES, usecols=metadata + INPUTS, dtype=schema,
                           keep_default_na=False, na_values=[''])
    rows = features.merge(assignments, on=[*CHAIN_KEY, 'dna_type'], validate='many_to_one')
    if len(rows[CHAIN_KEY].drop_duplicates()) != len(assignments):
        raise ValueError('A split chain is absent from the feature data')
    return rows.sort_values([*CHAIN_KEY, 'seq_position'], ignore_index=True)


def nearby_residues(coordinates, radius):
    located = np.flatnonzero(np.isfinite(coordinates).all(axis=1))
    if not len(located):
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
    pairs = cKDTree(coordinates[located]).query_pairs(radius, output_type='ndarray')
    first, second = located[pairs[:, 0]], located[pairs[:, 1]]
    return np.concatenate((first, second)), np.concatenate((second, first))


def patch_mean(values, center, neighbor):
    present = np.isfinite(values[neighbor])
    counts = np.bincount(center[present], minlength=len(values))
    totals = np.bincount(center[present], weights=values[neighbor[present]], minlength=len(values))
    return np.divide(totals, counts, out=np.full(len(values), np.nan), where=counts > 0)


def chain_context(folder, pdb, chain, chain_rows):
    order = chain_rows['seq_position'].to_numpy()
    if not np.array_equal(order, np.arange(1, len(order) + 1)):
        raise ValueError(f'Unexpected residue order for {pdb} chain {chain}')
    keys = list(zip(chain_rows['residue_num'], chain_rows['insertion_code'].fillna('')))
    path = folder / 'interacting_pairs' / f'{pdb}_{chain}_pc.pdb'
    residues, ca = read_protein(path, chain)
    assembly = folder / f'{pdb}.pdb1'
    if set(residues) != set(keys) and assembly.is_file():
        residues, ca = read_protein(assembly, chain)
    if set(residues) != set(keys):
        raise ValueError(f'Coordinate residue mismatch for {pdb} chain {chain}')

    coordinates = np.array([ca.get(key, (np.nan, np.nan, np.nan)) for key in keys])
    result = {'observed_chain_length': len(keys), 'relative_sequence_position': order / len(order)}
    for name in SIGNALS:
        signal = chain_rows[name]
        for window in (5, 11):
            rolling = signal.rolling(window, center=True, min_periods=1)
            result[f'sequence_mean_{window}_{name}'] = rolling.mean().to_numpy()
        result[f'chain_mean_{name}'] = signal.mean()

    patch_signals = chain_rows[list(SIGNALS)].to_numpy(dtype=np.float64)
    aa = chain_rows['amino_acid'].to_numpy()
    exposure = patch_signals[:, 0]
    values = np.column_stack((patch_signals, np.where(np.isin(aa, ('K', 'R')), exposure, 0),
                              np.where(np.isin(aa, ('D', 'E')), exposure, 0)))
    for radius in (8, 12):
        center, neighbor = nearby_residues(coordinates, radius)
        for name, value in zip(PATCH_SIGNALS, values.T):
            result[f'patch_mean_{radius}a_{name}'] = patch_mean(value, center, neighbor)
    return pd.DataFrame(result, index=chain_rows.index, dtype=np.float32)


def add_context(rows):
    with (DATASET / 'manifest.csv').open(newline='', encoding='utf-8-sig') as source:
        folders = {row['pdb_id']: DATASET / row['path'] for row in csv.DictReader(source)}
    needed = ['seq_position', 'residue_num', 'insertion_code', 'amino_acid', *SIGNALS]
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(chain_context, folders[pdb], pdb, chain, group)
                   for (pdb, chain), group in rows.groupby(CHAIN_KEY, sort=False)[needed]]
        context = pd.concat(future.result() for future in futures).reindex(rows.index)
    return rows.join(context), context.columns.tolist()


def category_values(rows, name):
    return rows[name].fillna('UNKNOWN' if name in STRUCTURE else 'PAD')


def model_inputs(rows, columns, categories, numeric_categories=False):
    frame = rows[columns].copy()
    for name, levels in categories.items():
        if name not in frame:
            continue
        encoded = pd.Categorical(category_values(rows, name), categories=levels)
        frame[name] = np.where(encoded.codes < 0, np.nan, encoded.codes) if numeric_categories else encoded
    return frame.to_numpy(dtype=np.float32) if numeric_categories else frame


def metrics(labels, scores, threshold):
    result = metrics_at(labels, scores, threshold)
    tn, fp, tp = (result[key] for key in ('true_negatives', 'false_positives', 'true_positives'))
    result['accuracy'] = (tp + tn) / len(labels)
    result['balanced_accuracy'] = (result['recall'] + tn / (tn + fp)) / 2
    result['average_precision'] = float(average_precision_score(labels, scores))
    result['always_nonbinding_accuracy'] = float(np.mean(labels == 0))
    return result


def accuracy_cutoff(labels, scores, minimum_recall):
    order = np.argsort(-scores, kind='stable')
    ranked = scores[order]
    ends = np.r_[np.flatnonzero(ranked[1:] != ranked[:-1]), len(ranked) - 1]
    tp = np.cumsum(labels[order], dtype=np.int64)[ends]
    fp = ends + 1 - tp
    positives = int(labels.sum())
    correct = tp + len(labels) - positives - fp
    eligible = np.flatnonzero(tp / positives >= minimum_recall)
    best = eligible[np.argmax(correct[eligible])]
    return float(ranked[ends[best]])


def predict_members(rows, members, categories, threads):
    cache = {}
    predictions = []
    for member in members:
        engine = member['engine']
        columns = member['columns']
        key = engine, tuple(columns)
        if key not in cache:
            cache[key] = model_inputs(rows, columns, categories, engine == 'histogram')
        if engine == 'histogram':
            with threadpool_limits(limits=threads):
                scores = member['estimator'].predict_proba(cache[key])[:, 1]
        else:
            scores = member['estimator'].predict(cache[key], num_threads=threads)
        predictions.append(scores)
    return np.mean(predictions, axis=0)


def fit_histogram(train, categories, threads):
    model = HistGradientBoostingClassifier(
        categorical_features=[name in CATEGORICAL for name in INPUTS], early_stopping=False,
        random_state=42, max_bins=255, l2_regularization=1.0, max_iter=150,
        learning_rate=0.10, max_leaf_nodes=31, min_samples_leaf=40,
    )
    with threadpool_limits(limits=threads):
        model.fit(model_inputs(train, INPUTS, categories, numeric_categories=True), train[TARGET])
    return {'name': 'histogram_gradient_boosting', 'engine': 'histogram', 'estimator': model, 'columns': INPUTS}


def fit_lightgbm(train, validation, columns, categories, leaves, threads, name):
    import lightgbm as lgb

    train_x = model_inputs(train, columns, categories)
    valid_x = model_inputs(validation, columns, categories)
    source = lgb.Dataset(train_x, label=train[TARGET].to_numpy(dtype=np.int8))
    held_out = source.create_valid(valid_x, label=validation[TARGET].to_numpy(dtype=np.int8))
    params = {
        'objective': 'binary', 'metric': 'average_precision', 'learning_rate': 0.04,
        'num_leaves': leaves, 'min_data_in_leaf': 120 if leaves > 31 else 80,
        'feature_fraction': 0.85, 'bagging_fraction': 0.9, 'bagging_freq': 1,
        'lambda_l2': 5, 'cat_smooth': 15, 'verbosity': -1, 'seed': 42,
        'num_threads': threads, 'deterministic': True, 'force_col_wise': True,
    }
    booster = lgb.train(params, source, num_boost_round=650, valid_sets=[held_out],
                        callbacks=[lgb.early_stopping(60, verbose=False)])
    print(f'{name}: {booster.best_iteration} boosting rounds', flush=True)
    return {'name': name, 'engine': 'lightgbm', 'estimator': booster, 'columns': columns}


def compare_models(train, validation, context, categories, recall_floor, threads):
    labels = validation[TARGET].to_numpy(dtype=np.int8)
    candidates = [fit_histogram(train, categories, threads)]
    candidates.append(fit_lightgbm(train, validation, INPUTS, categories, 31, threads, 'lightgbm_raw'))
    for leaves in (31, 63):
        candidates.append(fit_lightgbm(train, validation, INPUTS + context, categories, leaves, threads,
                                       f'lightgbm_context_{leaves}'))
    collections = [(member['name'], [member]) for member in candidates]
    collections.append(('lightgbm_context_ensemble', candidates[2:]))
    best = None
    comparisons = []
    for name, members in collections:
        scores = predict_members(validation, members, categories, threads)
        policies = {}
        for policy, minimum in (('matched_recall', recall_floor), ('accuracy_first', ACCURACY_RECALL_FLOOR)):
            threshold = accuracy_cutoff(labels, scores, minimum)
            policies[policy] = {'minimum_validation_recall': minimum, 'threshold': threshold,
                                'validation': metrics(labels, scores, threshold)}
        comparison = {'model': name, 'policies': policies}
        comparisons.append(comparison)
        primary = policies['matched_recall']['validation']
        rank = primary['accuracy'], primary['average_precision']
        print(f'{name}: matched-recall accuracy {rank[0]:.5f}, AP {rank[1]:.5f}, '
              f'accuracy-first {policies["accuracy_first"]["validation"]["accuracy"]:.5f}', flush=True)
        if best is None or rank > best[0]:
            best = rank, members, comparison
    _, members, selection = best
    return {'members': members, 'categories': categories, 'selection': selection,
            'validation_comparison': comparisons}


def train_model(threads):
    rows, context = add_context(read_split_rows(('train', 'validation')))
    rows = rows.loc[rows[TARGET].notna()]
    train = rows.loc[rows['split'] == 'train']
    validation = rows.loc[rows['split'] == 'validation']
    categories = {name: sorted(category_values(train, name).unique().tolist()) for name in CATEGORICAL}
    baseline_threshold = json.loads(BASELINE_THRESHOLD.read_text(encoding='utf-8'))
    recall_floor = baseline_threshold['validation']['all']['recall']
    artifact = compare_models(train, validation, context, categories, recall_floor, threads)
    with TemporaryDirectory(dir=PROJECT, prefix='improved_model_') as temp:
        path = Path(temp) / MODEL.name
        joblib.dump(artifact, path, compress=3)
        restored = joblib.load(path)
        sample = validation.iloc[:64]
        original = predict_members(sample, artifact['members'], categories, threads)
        replay = predict_members(sample, restored['members'], restored['categories'], threads)
        if not np.allclose(original, replay, rtol=0, atol=1e-12):
            raise ValueError('Saved model scores do not match the fitted model')
        path.replace(MODEL)
    print(f'Selected {artifact["selection"]["model"]}. Saved {MODEL}', flush=True)


def evaluate_test(threads):
    artifact = joblib.load(MODEL)
    rows = read_split_rows(('test',))
    if any(set(member['columns']) - set(INPUTS) for member in artifact['members']):
        rows, _ = add_context(rows)
    rows = rows.loc[rows[TARGET].notna()]
    labels = rows[TARGET].to_numpy(dtype=np.int8)
    scores = predict_members(rows, artifact['members'], artifact['categories'], threads)
    if scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError('Expected one finite score for each labeled test residue')
    previous = json.loads(BASELINE_RESULTS.read_text(encoding='utf-8'))['metrics']
    if len(labels) != previous['all']['residues'] or int(labels.sum()) != (
            previous['all']['true_positives'] + previous['all']['false_negatives']):
        raise ValueError('The current test split differs from the earlier benchmark')
    tested = {}
    for policy, config in artifact['selection']['policies'].items():
        threshold = config['threshold']
        subsets = {'all': np.ones(len(rows), dtype=bool)}
        subsets.update({name: rows['dna_type'].eq(name).to_numpy() for name in ('dsDNA', 'ssDNA')})
        tested[policy] = {'threshold': threshold, 'metrics': {
            name: metrics(labels[mask], scores[mask], threshold) for name, mask in subsets.items()
        }}
    report = {'selected_model': artifact['selection']['model'], 'selection_split': 'validation',
              'selection_rule': 'highest accuracy at or above the earlier validation recall',
              'model_file': MODEL.name, 'model_sha256': hashlib.sha256(MODEL.read_bytes()).hexdigest(),
              'validation_comparison': artifact['validation_comparison'], 'test': tested,
              'earlier_logistic_test': previous}
    with TemporaryDirectory(dir=PROJECT, prefix='improved_results_') as temp:
        path = Path(temp) / REPORT.name
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        path.replace(REPORT)
    print(json.dumps(tested, indent=2), flush=True)
    print(REPORT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluate', action='store_true', help='apply the saved model to the test benchmark')
    parser.add_argument('--threads', type=int, default=3)
    args = parser.parse_args()
    if args.evaluate:
        evaluate_test(args.threads)
    else:
        train_model(args.threads)


if __name__ == '__main__':
    main()
