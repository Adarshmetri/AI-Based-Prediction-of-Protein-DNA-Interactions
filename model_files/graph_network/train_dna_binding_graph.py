"""Train a multi-hop residue graph neural network and compare a frozen LightGBM blend.

Requires the existing project stack, PyTorch, and LightGBM 4.6 for the benchmark.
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
import torch
from scipy.sparse import csr_matrix
from sklearn.metrics import average_precision_score
from torch import nn

from ..common.build_residue_features import read_protein
from ..common.residue_schema import CHAIN_KEY, DATASET, INPUTS, SEQUENCE, STRUCTURE, TARGET
from ..lightgbm.train_dna_binding_improved import (
    accuracy_cutoff, add_context, category_values, metrics, nearby_residues, read_split_rows,
)
from ..lightgbm_optimized.train_dna_binding_optimized import (
    MODEL as TREE_MODEL, REPORT as TREE_REPORT, PROFILE_COLUMNS, add_extended_features, predict as predict_tree,
)


PROJECT = Path(__file__).resolve().parent
MODEL = PROJECT / 'dna_binding_graph_network.pt'
REPORT = PROJECT / 'dna_binding_graph_results.json'
BLEND_REPORT = PROJECT.parent / 'graph_lightgbm_blend' / 'dna_binding_graph_lightgbm_blend_results.json'
POLICIES = ('accuracy_first', 'higher_recall')
CAT_COLUMNS = SEQUENCE + STRUCTURE
BRANCHES = 4
BATCH_SIZE = 1024


def expanded_rows(splits):
    rows, context = add_context(read_split_rows(splits))
    rows, geometry = add_extended_features(rows)
    return rows, INPUTS + context + geometry + list(PROFILE_COLUMNS)


def fit_encoder(rows, columns):
    numeric = [name for name in columns if name not in CAT_COLUMNS]
    train = rows[numeric].to_numpy(dtype=np.float32)
    medians = np.nanmedian(train, axis=0)
    filled = np.where(np.isfinite(train), train, medians)
    if not np.isfinite(filled).all():
        raise ValueError('A training feature has no finite entries')
    levels = sorted({value for name in CAT_COLUMNS for value in category_values(rows, name).unique()})
    return {'numeric': numeric, 'medians': medians.tolist(), 'means': filled.mean(axis=0).tolist(),
            'scales': np.maximum(filled.std(axis=0), 1e-5).tolist(),
            'missing_columns': np.flatnonzero((~np.isfinite(train)).any(axis=0)).tolist(), 'levels': levels}


def encode_rows(rows, encoder):
    raw = rows[encoder['numeric']].to_numpy(dtype=np.float32)
    missing = ~np.isfinite(raw)
    fill = np.array(encoder['medians'], dtype=np.float32)
    mean = np.array(encoder['means'], dtype=np.float32)
    scale = np.array(encoder['scales'], dtype=np.float32)
    numeric = np.clip((np.where(missing, fill, raw) - mean) / scale, -8, 8)
    numeric = np.column_stack((numeric, missing[:, encoder['missing_columns']])).astype(np.float32, copy=False)
    lookup = {level: i for i, level in enumerate(encoder['levels'], start=1)}
    categorical = np.column_stack([category_values(rows, col).map(lookup).fillna(0).to_numpy(dtype=np.int64)
                                   for col in CAT_COLUMNS])
    onehot = np.eye(len(lookup) + 1, dtype=np.float32)
    node_features = np.column_stack((numeric, onehot[categorical[:, 0]], onehot[categorical[:, -1]]))
    return numeric, categorical, node_features


def graph_operator(coordinates, radius, exposure=None):
    center, neighbor = nearby_residues(coordinates, radius)
    distance = np.linalg.norm(coordinates[center] - coordinates[neighbor], axis=1)
    weights = np.exp(-0.5 * (distance / (0.55 * radius)) ** 2)
    if exposure is not None:
        weights *= 0.1 + np.sqrt(np.clip(exposure[neighbor] / 100, 0, 1))
    totals = np.bincount(center, weights=weights, minlength=len(coordinates))
    isolated = np.flatnonzero(totals == 0)
    indices = (np.r_[center, isolated], np.r_[neighbor, isolated])
    values = np.r_[weights / totals[center], np.ones(len(isolated))].astype(np.float32)
    return csr_matrix((values, indices), shape=(len(coordinates), len(coordinates)))


def diffuse_chain(folder, pdb, chain, rows, node_features):
    keys = list(zip(rows['residue_num'], rows['insertion_code'].fillna('')))
    path = folder / 'interacting_pairs' / f'{pdb}_{chain}_pc.pdb'
    residues, ca = read_protein(path, chain)
    assembly = folder / f'{pdb}.pdb1'
    if set(residues) != set(keys) and assembly.is_file():
        residues, ca = read_protein(assembly, chain)
    if set(residues) != set(keys):
        raise ValueError(f'Coordinate residue mismatch for {pdb} chain {chain}')
    coords = np.array([ca.get(key, (np.nan, np.nan, np.nan)) for key in keys])
    short = graph_operator(coords, 6.5)
    broad = graph_operator(coords, 11.0)
    surface = graph_operator(coords, 11.0, exposure=rows['sasa_all_rel_pct'].fillna(0).to_numpy())
    one_hop = broad @ node_features
    return np.stack((short @ node_features, one_hop, broad @ one_hop, surface @ node_features), axis=1)


def graph_arrays(rows, encoder):
    numeric, categories, nodes = encode_rows(rows, encoder)
    with (DATASET / 'manifest.csv').open(newline='', encoding='utf-8-sig') as source:
        folders = {row['pdb_id']: DATASET / row['path'] for row in csv.DictReader(source)}
    blocks = np.empty((len(rows), BRANCHES, nodes.shape[1]), dtype=np.float32)
    needed = ['residue_num', 'insertion_code', 'sasa_all_rel_pct']
    with ThreadPoolExecutor(max_workers=8) as executor:
        jobs = [(group.index.to_numpy(), executor.submit(diffuse_chain, folders[pdb], pdb, chain,
                                                         group, nodes[group.index.to_numpy()]))
                for (pdb, chain), group in rows.groupby(CHAIN_KEY, sort=False)[needed]]
        for indices, job in jobs:
            blocks[indices] = job.result()
    if not np.isfinite(blocks).all():
        raise ValueError('Expected finite 3D graph messages')
    return tuple(torch.from_numpy(array) for array in (numeric, categories, blocks))


class ResidualBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.update = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
                                    nn.Dropout(dropout), nn.Linear(width, width))

    def forward(self, x):
        return x + self.update(x)


class ResidueGraphNet(nn.Module):
    def __init__(self, n_numeric, n_patch, vocabulary):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary, 6, padding_idx=0)
        self.node = nn.Sequential(nn.Linear(n_numeric + len(CAT_COLUMNS) * 6, 96), nn.LayerNorm(96), nn.GELU())
        self.patches = nn.ModuleList(nn.Sequential(nn.Linear(n_patch, 40), nn.LayerNorm(40), nn.GELU())
                                     for _ in range(BRANCHES))
        self.gates = nn.Linear(96, BRANCHES)
        self.combine = nn.Sequential(nn.Linear(96 + 40 * BRANCHES, 112), nn.GELU(), nn.Dropout(0.12),
                                     ResidualBlock(112, 0.17), ResidualBlock(112, 0.17),
                                     nn.LayerNorm(112), nn.Linear(112, 1))

    def forward(self, numeric, categorical, neighborhoods):
        embedded = self.embedding(categorical).flatten(1)
        node = self.node(torch.cat((numeric, embedded), dim=1))
        gates = torch.sigmoid(self.gates(node))
        messages = [self.patches[i](neighborhoods[:, i]) * gates[:, i:i + 1] for i in range(BRANCHES)]
        return self.combine(torch.cat((node, *messages), dim=1)).squeeze(1)


def graph_scores(network, arrays, indices):
    network.eval()
    with torch.inference_mode():
        parts = [torch.sigmoid(network(*(array[chunk] for array in arrays))).numpy()
                 for chunk in np.array_split(indices, max(1, (len(indices) + 4095) // 4096))]
    return np.concatenate(parts).astype(np.float64)


def fit_network(arrays, labels, train_index, validation_index, architecture, epochs):
    torch.manual_seed(724)
    rng = np.random.default_rng(724)
    network = ResidueGraphNet(**architecture)
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.0018, weight_decay=0.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00015)
    objective = nn.BCEWithLogitsLoss()
    target = torch.from_numpy(labels)
    best_ap = -1.0
    best_epoch = 0
    best_state = None
    y_val = labels[validation_index].astype(np.int8)
    for epoch in range(1, epochs + 1):
        network.train()
        shuffled = rng.permutation(train_index)
        for start in range(0, len(shuffled), BATCH_SIZE):
            indices = shuffled[start:start + BATCH_SIZE]
            optimizer.zero_grad(set_to_none=True)
            logits = network(*(array[indices] for array in arrays))
            loss = objective(logits, target[indices])
            loss.backward()
            optimizer.step()
        schedule.step()
        ap = average_precision_score(y_val, graph_scores(network, arrays, validation_index))
        if ap > best_ap:
            best_ap, best_epoch = float(ap), epoch
            best_state = {name: value.detach().clone() for name, value in network.state_dict().items()}
        print(f'Epoch {epoch}: validation AP {ap:.5f} (best {best_ap:.5f})', flush=True)
        if epoch >= 12 and epoch - best_epoch >= 7:
            break
    network.load_state_dict(best_state)
    return network, best_epoch


def evaluate_validation(y, graph, tree, prior):
    floors = {name: prior['selection']['policies'][name]['validation']['recall'] for name in POLICIES}
    comparison = []
    for graph_weight in (0.0, 0.20, 0.40, 0.60, 0.80, 1.0):
        scores = graph_weight * graph + (1 - graph_weight) * tree
        policies = {}
        for name, floor in floors.items():
            cutoff = accuracy_cutoff(y, scores, floor)
            policies[name] = {'threshold': cutoff, 'minimum_validation_recall': floor,
                              'metrics': metrics(y, scores, cutoff)}
        result = {'graph_weight': graph_weight, 'policies': policies}
        comparison.append(result)
        accuracy = policies['accuracy_first']['metrics']
        print(f'Graph weight {graph_weight:.2f}: accuracy {accuracy["accuracy"]:.6f}, '
              f'AP {accuracy["average_precision"]:.6f}', flush=True)

    def rank(row):
        accuracy = row['policies']['accuracy_first']['metrics']
        return accuracy['accuracy'], accuracy['average_precision']

    return max(comparison, key=rank), comparison


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_benchmark():
    report = json.loads(TREE_REPORT.read_text(encoding='utf-8'))
    if report['model_sha256'] != file_digest(TREE_MODEL):
        raise ValueError('Benchmark report and model digest disagree')
    return joblib.load(TREE_MODEL), report


def train_graph(threads, epochs):
    prior, _ = load_benchmark()
    rows, columns = expanded_rows(('train', 'validation'))
    train_index = np.flatnonzero(rows['split'].eq('train') & rows[TARGET].notna())
    validation_index = np.flatnonzero(rows['split'].eq('validation') & rows[TARGET].notna())
    encoder = fit_encoder(rows.iloc[train_index], columns)
    print(f'Generating graph messages for {len(rows):,} observed residues', flush=True)
    arrays = graph_arrays(rows, encoder)
    names = {'n_numeric': arrays[0].shape[1], 'n_patch': arrays[2].shape[2], 'vocabulary': len(encoder['levels']) + 1}
    print(f'Training graph network on {len(train_index):,} labeled residues', flush=True)
    labels = rows[TARGET].fillna(-1).to_numpy(dtype=np.float32)
    network, epoch = fit_network(arrays, labels, train_index, validation_index, names, epochs)
    graph = graph_scores(network, arrays, validation_index)
    tree = predict_tree(rows.iloc[validation_index], prior['selected'], prior['categories'], threads)
    winner, comparison = evaluate_validation(labels[validation_index].astype(np.int8), graph, tree, prior)
    artifact = {'state_dict': network.state_dict(), 'architecture': names, 'encoder': encoder, 'best_epoch': epoch,
                'benchmark_sha256': file_digest(TREE_MODEL), 'selection': winner, 'validation_comparison': comparison}
    with TemporaryDirectory(dir=PROJECT, prefix='graph_model_') as temp:
        destination = Path(temp) / MODEL.name
        torch.save(artifact, destination)
        reloaded = torch.load(destination, map_location='cpu', weights_only=True)
        replay = ResidueGraphNet(**reloaded['architecture'])
        replay.load_state_dict(reloaded['state_dict'])
        if not np.allclose(graph, graph_scores(replay, arrays, validation_index), rtol=0, atol=1e-7):
            raise ValueError('Reloaded graph scores do not match the training checkpoint')
        destination.replace(MODEL)
    print(f'Locked graph weight {winner["graph_weight"]}, epoch {epoch}. Saved {MODEL}', flush=True)


def blend_report(report):
    selected_test = report['test']['validation_selected']
    graph_weight = selected_test['graph_weight']
    return {
        'source_report': f'../{PROJECT.name}/{REPORT.name}',
        'graph_model_file': f'../{PROJECT.name}/{report["model_file"]}',
        'graph_model_sha256': report['model_sha256'],
        'lightgbm_model_file': f'../{TREE_MODEL.parent.name}/{TREE_MODEL.name}',
        'lightgbm_model_sha256': report['benchmark_sha256'],
        'benchmark': report['benchmark'],
        'selection_split': 'validation',
        'graph_weight': graph_weight,
        'lightgbm_weight': 1 - graph_weight,
        'validation_selection': report['validation_selection'],
        'test': selected_test,
    }


def evaluate_test(threads):
    prior, previous = load_benchmark()
    artifact = torch.load(MODEL, map_location='cpu', weights_only=True)
    if artifact['benchmark_sha256'] != previous['model_sha256']:
        raise ValueError('The locked graph comparison used a different benchmark model')
    rows, _ = expanded_rows(('test',))
    indices = np.flatnonzero(rows[TARGET].notna())
    test = rows.iloc[indices]
    network = ResidueGraphNet(**artifact['architecture'])
    network.load_state_dict(artifact['state_dict'])
    graph = graph_scores(network, graph_arrays(rows, artifact['encoder']), indices)
    tree = predict_tree(test, prior['selected'], prior['categories'], threads)
    y = test[TARGET].to_numpy(dtype=np.int8)
    baseline = previous['test']['accuracy_first']['metrics']['all']
    if len(y) != baseline['residues'] or int(y.sum()) != baseline['true_positives'] + baseline['false_negatives']:
        raise ValueError('Current test labels do not match the existing benchmark')
    if not np.isfinite(graph).all() or not np.isfinite(tree).all():
        raise ValueError('Expected finite graph and benchmark scores')

    subsets = {'all': np.ones(len(y), dtype=bool)}
    subsets.update({name: test['dna_type'].eq(name).to_numpy() for name in ('dsDNA', 'ssDNA')})
    evaluated = {}
    solo = next(entry for entry in artifact['validation_comparison'] if entry['graph_weight'] == 1.0)
    for name, candidate in [('graph_network', solo), ('validation_selected', artifact['selection'])]:
        weight = candidate['graph_weight']
        scores = weight * graph + (1 - weight) * tree
        evaluated[name] = {'graph_weight': weight, 'policies': {}}
        for policy in POLICIES:
            threshold = candidate['policies'][policy]['threshold']
            results = {group: metrics(y[mask], scores[mask], threshold) for group, mask in subsets.items()}
            evaluated[name]['policies'][policy] = {'threshold': threshold, 'metrics': results}
            overall = results['all']
            print(f'{name} {policy}: accuracy {overall["accuracy"]:.6f}, recall {overall["recall"]:.6f}, '
                  f'F1 {overall["f1"]:.6f}, AP {overall["average_precision"]:.6f}', flush=True)
    report = {'model_file': MODEL.name, 'model_sha256': file_digest(MODEL), 'benchmark_sha256': previous['model_sha256'],
              'benchmark': 'same previously evaluated protein-grouped test split', 'best_epoch': artifact['best_epoch'],
              'validation_selection': artifact['selection'], 'validation_comparison': artifact['validation_comparison'],
              'test': evaluated, 'previous_lightgbm_test': previous['test']}
    with TemporaryDirectory(dir=PROJECT, prefix='graph_results_') as temp:
        graph_path = Path(temp) / REPORT.name
        blend_path = Path(temp) / BLEND_REPORT.name
        graph_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        blend_path.write_text(json.dumps(blend_report(report), indent=2, allow_nan=False) + '\n', encoding='utf-8')
        graph_path.replace(REPORT)
        blend_path.replace(BLEND_REPORT)
    print(REPORT)
    print(BLEND_REPORT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluate', action='store_true')
    parser.add_argument('--threads', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.evaluate:
        evaluate_test(args.threads)
    else:
        train_graph(args.threads, args.epochs)


if __name__ == '__main__':
    main()
