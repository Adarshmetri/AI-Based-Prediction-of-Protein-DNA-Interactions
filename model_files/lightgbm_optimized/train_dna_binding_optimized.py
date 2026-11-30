"""Optimize the DNA-binding classifier without rewriting an earlier model or report.

Requires LightGBM 4.6.0 and the existing scientific Python environment.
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

from ..common.build_residue_features import read_protein
from ..common.residue_schema import CHAIN_KEY, DATASET, INPUTS, TARGET
from ..lightgbm.train_dna_binding_improved import (
    CATEGORICAL, MODEL as PRIOR_MODEL, REPORT as PRIOR_REPORT, accuracy_cutoff, add_context,
    category_values, fit_lightgbm, metrics, nearby_residues, patch_mean, predict_members, read_split_rows,
)


PROJECT = Path(__file__).resolve().parent
MODEL = PROJECT / 'dna_binding_optimized_model.joblib'
REPORT = PROJECT / 'dna_binding_optimization_results.json'
MSA = DATASET.parent / 'conservation_uniref90_r4s' / 'msa'
ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'
RESIDUE_GROUPS = {'basic': 'KRH', 'acidic': 'DE', 'aromatic': 'FWY', 'hydrophobic': 'AILVMCFWY'}
PROFILE_COLUMNS = (
    'msa_log_depth', 'msa_coverage', 'msa_reference_frequency', 'msa_gap_fraction', 'msa_entropy',
    'msa_major_residue_frequency', *[f'msa_{group}_frequency' for group in RESIDUE_GROUPS],
)
POLICY_NAMES = ('accuracy_first', 'higher_recall')


def alignment_records(path):
    records = []
    sequence = []
    with path.open('rb') as source:
        for line in source:
            if line.startswith(b'>'):
                if sequence:
                    records.append(b''.join(sequence))
                    sequence = []
            else:
                sequence.append(line.strip().upper())
    if sequence:
        records.append(b''.join(sequence))
    return records


def alignment_profile(sequence):
    sequence_id = 'q' + hashlib.sha1(sequence).hexdigest()[:16]
    path = MSA / f'{sequence_id}.fasta'
    if not path.is_file():
        return dict.fromkeys(PROFILE_COLUMNS, np.nan)
    records = alignment_records(path)
    if not records or records[0] != sequence or {len(row) for row in records} != {len(sequence)}:
        raise ValueError(f'Alignment does not match the observed query in {path}')
    homologs = np.frombuffer(b''.join(records[1:]), dtype=np.uint8).reshape(-1, len(sequence))
    if not len(homologs):
        return dict.fromkeys(PROFILE_COLUMNS, np.nan)
    counts = np.array([(homologs == ord(amino)).sum(axis=0) for amino in ALPHABET])
    covered = counts.sum(axis=0)
    frequencies = np.divide(counts, covered, out=np.zeros(counts.shape, dtype=float), where=covered > 0)
    entropy = -(frequencies * np.log2(np.maximum(frequencies, 1e-12))).sum(axis=0)
    query_codes = [ALPHABET.index(chr(amino)) for amino in sequence]
    profile = {
        'msa_log_depth': np.log1p(len(homologs)),
        'msa_coverage': covered / len(homologs),
        'msa_reference_frequency': frequencies[query_codes, np.arange(len(sequence))],
        'msa_gap_fraction': (homologs == ord('-')).mean(axis=0),
        'msa_entropy': entropy,
        'msa_major_residue_frequency': frequencies.max(axis=0),
    }
    for label, amino_acids in RESIDUE_GROUPS.items():
        profile[f'msa_{label}_frequency'] = frequencies[[ALPHABET.index(aa) for aa in amino_acids]].sum(axis=0)
    for key in ('msa_reference_frequency', 'msa_entropy', 'msa_major_residue_frequency',
                *(f'msa_{label}_frequency' for label in RESIDUE_GROUPS)):
        profile[key][covered == 0] = np.nan
    return profile


def local_weighted_mean(values, center, neighbor, weights):
    use = np.isfinite(values[neighbor]) & np.isfinite(weights)
    n = len(values)
    denominator = np.bincount(center[use], weights=weights[use], minlength=n)
    numerator = np.bincount(center[use], weights=weights[use] * values[neighbor[use]], minlength=n)
    return np.divide(numerator, denominator, out=np.full(n, np.nan), where=denominator > 0)


def geometric_patch_features(coordinates, amino_acids, asa, conservation):
    result = {}
    exposure = np.clip(asa / 100.0, 0, 1.5)
    charges = np.isin(amino_acids, tuple('KR')).astype(float) - np.isin(amino_acids, tuple('DE'))
    aromatic = np.isin(amino_acids, tuple('FWY')).astype(float)
    for radius in (7, 13):
        center, neighbor = nearby_residues(coordinates, radius)
        vectors = coordinates[neighbor] - coordinates[center]
        distances = np.linalg.norm(vectors, axis=1)
        weights = 1 / np.maximum(distances, 1)
        base = f'extended_patch_{radius}a'
        distant = (np.abs(center - neighbor) > 5).astype(float)
        # Count observed edges. The original C-alpha neighbor feature marks missing coordinates.
        result[f'{base}_long_range_contacts'] = np.bincount(center, weights=distant, minlength=len(asa))
        result[f'{base}_exposure_weighted_conservation'] = local_weighted_mean(
            conservation, center, neighbor, weights * exposure[neighbor],
        )
        result[f'{base}_surface_charge'] = local_weighted_mean(charges * exposure, center, neighbor, weights)
        result[f'{base}_aromatic_exposure'] = local_weighted_mean(aromatic * exposure, center, neighbor, weights)
        for name, signal in [('conservation', conservation), ('accessibility', asa)]:
            mean = patch_mean(signal, center, neighbor)
            variance = patch_mean(signal ** 2, center, neighbor) - mean ** 2
            result[f'{base}_{name}_spread'] = np.sqrt(np.maximum(variance, 0))
        # An exposed residue often has more neighbors toward the interior than toward solvent.
        unit = vectors / np.maximum(distances[:, None], 1)
        n = len(asa)
        count = np.bincount(center, minlength=n)
        direction = np.column_stack([np.bincount(center, weights=unit[:, axis], minlength=n) for axis in range(3)])
        result[f'{base}_neighbor_directionality'] = np.divide(
            np.linalg.norm(direction, axis=1), count, out=np.full(n, np.nan), where=count > 0,
        )
    return result


def extended_chain(folder, pdb, chain, rows):
    sequence = ''.join(rows['amino_acid']).encode('ascii')
    keys = list(zip(rows['residue_num'], rows['insertion_code'].fillna('')))
    residues, ca = read_protein(folder / 'interacting_pairs' / f'{pdb}_{chain}_pc.pdb', chain)
    assembly = folder / f'{pdb}.pdb1'
    if set(residues) != set(keys) and assembly.is_file():
        residues, ca = read_protein(assembly, chain)
    if set(residues) != set(keys):
        raise ValueError(f'Coordinate residue mismatch for {pdb} chain {chain}')

    coordinates = np.array([ca.get(key, (np.nan, np.nan, np.nan)) for key in keys])
    aa = rows['amino_acid'].to_numpy()
    asa = rows['sasa_all_rel_pct'].to_numpy(dtype=float)
    conservation = rows['r4s_score'].to_numpy(dtype=float)
    result = geometric_patch_features(coordinates, aa, asa, conservation)
    for name, members in RESIDUE_GROUPS.items():
        fraction = pd.Series(np.isin(aa, list(members)), dtype=float).rolling(15, center=True, min_periods=1).mean()
        result[f'sequence_{name}_fraction_15'] = fraction.to_numpy()
    result.update(alignment_profile(sequence))
    return pd.DataFrame(result, index=rows.index, dtype=np.float32)


def add_extended_features(rows):
    with (DATASET / 'manifest.csv').open(newline='', encoding='utf-8-sig') as source:
        folders = {row['pdb_id']: DATASET / row['path'] for row in csv.DictReader(source)}
    needed = ['residue_num', 'insertion_code', 'amino_acid', 'sasa_all_rel_pct', 'r4s_score']
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(extended_chain, folders[pdb], pdb, chain, group)
                   for (pdb, chain), group in rows.groupby(CHAIN_KEY, sort=False)[needed]]
        extra = pd.concat(future.result() for future in futures).reindex(rows.index)
    return rows.join(extra), [name for name in extra if name not in PROFILE_COLUMNS]


def prepare_splits(names, with_extended):
    rows, context = add_context(read_split_rows(names))
    geometry = []
    if with_extended:
        rows, geometry = add_extended_features(rows)
    return rows.loc[rows[TARGET].notna()], context, geometry


def predict(rows, candidate, categories, threads):
    members = candidate['members']
    weights = candidate.get('weights')
    if weights is None:
        return predict_members(rows, members, categories, threads)
    scores = [predict_members(rows, [member], categories, threads) for member in members]
    return np.average(scores, axis=0, weights=weights)


def compare_candidates(prior, train, validation, context, geometry, categories, threads, extra_candidates):
    original_name = prior['selection']['model']
    prior_policies = prior['selection']['policies']
    floors = {'accuracy_first': prior_policies['accuracy_first']['validation']['recall'],
              'higher_recall': prior_policies['matched_recall']['validation']['recall']}
    inputs = INPUTS + context + geometry
    combined = inputs + list(PROFILE_COLUMNS)
    print(f'Training on {len(train):,} residues with up to {len(combined)} features', flush=True)
    variants = [
        fit_lightgbm(train, validation, inputs, categories, 31, threads, 'extended_geometry'),
        fit_lightgbm(train, validation, combined, categories, 31, threads, 'geometry_and_alignment_31'),
        fit_lightgbm(train, validation, combined, categories, 63, threads, 'geometry_and_alignment_63'),
    ]
    candidates = [{'name': original_name, 'members': prior['members']}]
    candidates.extend({'name': member['name'], 'members': [member]} for member in variants)
    candidates.append({'name': 'geometry_alignment_ensemble', 'members': variants[1:]})
    for weight in (0.25, 0.5):
        members = prior['members'] + variants[1:]
        weights = [weight / len(prior['members'])] * len(prior['members']) + [(1 - weight) / 2] * 2
        candidates.append({'name': f'geometry_alignment_blend_prior_{weight:.2f}', 'members': members, 'weights': weights})
    for path in extra_candidates:
        candidate = joblib.load(path)
        if candidate['categories'] != categories:
            raise ValueError(f'Candidate categorical encoding differs from this training data: {path}')
        candidates.append({'name': candidate['selection']['model'], 'members': candidate['members'],
                           'weights': candidate.get('weights')})

    labels = validation[TARGET].to_numpy(dtype=np.int8)
    best = None
    summary = []
    for candidate in candidates:
        scores = predict(validation, candidate, categories, threads)
        if scores.shape != labels.shape or not np.isfinite(scores).all():
            raise ValueError(f'Invalid validation scores for {candidate["name"]}')
        policies = {}
        for name, floor in floors.items():
            cutoff = accuracy_cutoff(labels, scores, floor)
            policies[name] = {'threshold': cutoff, 'minimum_validation_recall': floor,
                              'validation': metrics(labels, scores, cutoff)}
        report = {'name': candidate['name'], 'policies': policies}
        summary.append(report)
        accuracy = policies['accuracy_first']['validation']
        higher_recall = policies['higher_recall']['validation']['accuracy']
        rank = accuracy['accuracy'], accuracy['average_precision'], higher_recall
        print(f'{candidate["name"]}: accuracy {rank[0]:.6f}, AP {rank[1]:.6f}, '
              f'higher-recall accuracy {rank[2]:.6f}', flush=True)
        if best is None or rank > best[0]:
            best = rank, candidate, report
    _, selected, report = best
    return {'selected': selected, 'categories': categories, 'selection': report, 'validation_comparison': summary}


def train_model(threads, extra_candidates):
    prior = joblib.load(PRIOR_MODEL)
    rows, context, geometry = prepare_splits(('train', 'validation'), with_extended=True)
    training = rows.loc[rows['split'] == 'train']
    validation = rows.loc[rows['split'] == 'validation']
    categories = {name: sorted(category_values(training, name).unique().tolist()) for name in CATEGORICAL}
    if prior['categories'] != categories:
        raise ValueError('The prior model uses a different categorical encoding')
    artifact = compare_candidates(prior, training, validation, context, geometry, categories, threads, extra_candidates)
    artifact['requires_extended_features'] = any(
        set(member['columns']) - set(INPUTS + context) for member in artifact['selected']['members']
    )
    with TemporaryDirectory(dir=PROJECT, prefix='optimized_model_') as temp:
        path = Path(temp) / MODEL.name
        joblib.dump(artifact, path, compress=3)
        saved = joblib.load(path)
        sample = validation.iloc[:64]
        first = predict(sample, artifact['selected'], categories, threads)
        second = predict(sample, saved['selected'], saved['categories'], threads)
        if not np.allclose(first, second, rtol=0, atol=1e-12):
            raise ValueError('Saved model scores differ from fitted model scores')
        path.replace(MODEL)
    print(f'Selected {artifact["selection"]["name"]}. Saved {MODEL}', flush=True)


def evaluate_test(threads):
    previous = json.loads(PRIOR_REPORT.read_text(encoding='utf-8'))
    artifact = joblib.load(MODEL)
    rows, _, _ = prepare_splits(('test',), artifact['requires_extended_features'])
    labels = rows[TARGET].to_numpy(dtype=np.int8)
    scores = predict(rows, artifact['selected'], artifact['categories'], threads)
    old = previous['test']['accuracy_first']['metrics']['all']
    if len(labels) != old['residues'] or int(labels.sum()) != old['true_positives'] + old['false_negatives']:
        raise ValueError('Test labels are inconsistent with the previous benchmark')
    if scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError('Expected a finite score for each labeled test residue')

    subsets = {'all': np.ones(len(labels), dtype=bool)}
    subsets.update({name: rows['dna_type'].eq(name).to_numpy() for name in ('dsDNA', 'ssDNA')})
    tested = {}
    for policy in POLICY_NAMES:
        cutoff = artifact['selection']['policies'][policy]['threshold']
        tested[policy] = {'threshold': cutoff, 'metrics': {
            name: metrics(labels[mask], scores[mask], cutoff) for name, mask in subsets.items()
        }}
    report = {
        'selected_model': artifact['selection']['name'], 'selection_split': 'validation',
        'selection_rule': 'maximize validation accuracy at the previous model accuracy-first recall or higher',
        'benchmark': 'same previously evaluated protein-grouped test split',
        'model_file': MODEL.name, 'model_sha256': hashlib.sha256(MODEL.read_bytes()).hexdigest(),
        'validation_comparison': artifact['validation_comparison'], 'test': tested,
        'previous_model_test': previous['test'],
    }
    with TemporaryDirectory(dir=PROJECT, prefix='optimization_results_') as temp:
        path = Path(temp) / REPORT.name
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        path.replace(REPORT)
    for policy in POLICY_NAMES:
        print(policy, json.dumps(tested[policy]['metrics']['all']), flush=True)
    print(REPORT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluate', action='store_true', help='evaluate the selected, saved model on test')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--extra-candidate', type=Path, action='append', default=[])
    args = parser.parse_args()
    if args.evaluate:
        evaluate_test(args.threads)
    else:
        train_model(args.threads, args.extra_candidate)


if __name__ == '__main__':
    main()
