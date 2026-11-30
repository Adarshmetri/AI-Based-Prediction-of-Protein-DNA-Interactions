"""Train a validation-only tabular residual network from the optimized residue features."""

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from threadpoolctl import threadpool_limits

from ..common.residue_schema import INPUTS, SEQUENCE, STRUCTURE, TARGET
from ..lightgbm.train_dna_binding_improved import CATEGORICAL, accuracy_cutoff, category_values, metrics
from ..lightgbm_optimized.train_dna_binding_optimized import MODEL, PROFILE_COLUMNS, REPORT, prepare_splits, predict


PROJECT = Path(__file__).resolve().parent
OUTPUT = PROJECT / 'dna_binding_tabular_mlp_candidate.pt'


class ResidualTabularModel(nn.Module):
    def __init__(self, n_numeric, n_amino_acids, n_secondary, width=96, layers=3, dropout=0.10):
        super().__init__()
        self.amino_embedding = nn.Embedding(n_amino_acids, 6)
        self.secondary_embedding = nn.Embedding(n_secondary, 4)
        self.stem = nn.Linear(n_numeric + 6 * len(SEQUENCE) + 4, width)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(),
                          nn.Dropout(dropout), nn.Linear(2 * width, width))
            for _ in range(layers)
        ])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def forward(self, numeric, amino_acids, secondary):
        amino = self.amino_embedding(amino_acids).flatten(start_dim=1)
        hidden = self.stem(torch.cat((numeric, amino, self.secondary_embedding(secondary)), dim=1))
        for block in self.blocks:
            hidden = hidden + 0.5 * block(hidden)
        return self.head(hidden)[:, 0]


def fit_inputs(training, numeric_columns):
    raw = training[numeric_columns].to_numpy(dtype=np.float32)
    present = np.isfinite(raw)
    median = np.nanmedian(np.where(present, raw, np.nan), axis=0)
    median = np.where(np.isfinite(median), median, 0).astype(np.float32)
    imputed = np.where(present, raw, median)
    scale = imputed.std(axis=0)
    scale[scale < 1e-6] = 1
    return {
        'columns': numeric_columns, 'median': median, 'scale': scale, 'missing': np.flatnonzero(~present.all(axis=0)),
        'amino_acids': sorted({str(value) for name in SEQUENCE for value in category_values(training, name).unique()}),
        'secondary': sorted(str(value) for value in category_values(training, STRUCTURE[0]).unique()),
    }


def transform_inputs(rows, prep):
    raw = rows[prep['columns']].to_numpy(dtype=np.float32)
    present = np.isfinite(raw)
    scaled = np.clip((np.where(present, raw, prep['median']) - prep['median']) / prep['scale'], -8, 8)
    numeric = np.column_stack((scaled, ~present[:, prep['missing']]))
    amino_vocab = pd.Index(prep['amino_acids'])
    amino = np.column_stack([amino_vocab.get_indexer(category_values(rows, name)) + 1 for name in SEQUENCE])
    secondary = pd.Index(prep['secondary']).get_indexer(category_values(rows, STRUCTURE[0])) + 1
    return tuple(torch.from_numpy(x) for x in (numeric, amino, secondary))


@torch.inference_mode()
def score_rows(model, inputs):
    model.eval()
    scores = [model(*(x[start:start + 4096] for x in inputs)).sigmoid().numpy()
              for start in range(0, len(inputs[0]), 4096)]
    return np.concatenate(scores)


def evaluate(labels, scores, floors):
    result = {}
    for name, floor in floors.items():
        cutoff = accuracy_cutoff(labels, scores, floor)
        result[name] = {'threshold': cutoff, 'recall_floor': floor, 'validation': metrics(labels, scores, cutoff)}
    return result


def rank(results):
    low = results['accuracy_first']['validation']
    high = results['higher_recall']['validation']
    return low['accuracy'], low['average_precision'], high['accuracy']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(142)
    with threadpool_limits(limits=args.threads):
        rows, context, geometry = prepare_splits(('train', 'validation'), with_extended=True)
        train = rows.loc[rows['split'].eq('train')]
        valid = rows.loc[rows['split'].eq('validation')]
        prior = joblib.load(MODEL)
        prior_scores = predict(valid, prior['selected'], prior['categories'], args.threads)
        numeric = [name for name in INPUTS + context + geometry + list(PROFILE_COLUMNS) if name not in CATEGORICAL]
        prep = fit_inputs(train, numeric)
        train_x, valid_x = transform_inputs(train, prep), transform_inputs(valid, prep)
        train_y = torch.from_numpy(train[TARGET].to_numpy(dtype=np.float32))
        valid_y = valid[TARGET].to_numpy(dtype=np.int8)

        report = json.loads(REPORT.read_text(encoding='utf-8'))
        prior_metrics = next(row['policies'] for row in report['validation_comparison']
                             if row['name'] == report['selected_model'])
        floors = {key: row['validation']['recall'] for key, row in prior_metrics.items()}
        reference = evaluate(valid_y, prior_scores, floors)
        print('reference', rank(reference), 'recall floors', floors, flush=True)
        config = {'n_numeric': train_x[0].shape[1], 'n_amino_acids': 1 + len(prep['amino_acids']),
                  'n_secondary': 1 + len(prep['secondary']), 'width': 96, 'layers': 3, 'dropout': 0.10}
        model = ResidualTabularModel(**config)
        averaged = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.995))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.008)
        batch_size, epochs = 1024, 18
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=8e-5)
        best = None
        best_nn = None
        for epoch in range(1, epochs + 1):
            model.train()
            for indices in torch.randperm(len(train_y)).split(batch_size):
                optimizer.zero_grad(set_to_none=True)
                logits = model(*(x[indices] for x in train_x))
                loss = nn.functional.binary_cross_entropy_with_logits(logits, train_y[indices])
                loss.backward()
                optimizer.step()
                averaged.update_parameters(model)
            scheduler.step()
            if epoch not in (3, 6, 9, 12, 15, 18):
                continue
            nn_scores = score_rows(averaged.module, valid_x)
            outcomes = []
            for weight in (0.20, 0.40, 0.60, 1.00):
                scores = nn_scores if weight == 1 else (1 - weight) * prior_scores + weight * nn_scores
                outcome = evaluate(valid_y, scores, floors)
                outcomes.append((weight, outcome))
                if weight == 1 and (best_nn is None or rank(outcome) > rank(best_nn[1])):
                    best_nn = epoch, outcome
                if best is None or rank(outcome) > rank(best['validation']):
                    best = {'epoch': epoch, 'network_weight': weight, 'validation': outcome,
                            'state': deepcopy(averaged.module.state_dict())}
            print('epoch', epoch, [(weight, tuple(round(x, 8) for x in rank(outcome)))
                                   for weight, outcome in outcomes], flush=True)

        print('best NN', json.dumps(best_nn), flush=True)
        print('best mixture', json.dumps({key: value for key, value in best.items() if key != 'state'}), flush=True)
        if rank(best['validation']) > rank(reference):
            if OUTPUT.exists():
                raise FileExistsError(OUTPUT)
            artifact = {**best, 'model_config': config, 'preprocessing': prep,
                        'prior_filename': MODEL.name, 'prior_sha256': hashlib.sha256(MODEL.read_bytes()).hexdigest(),
                        'selection_split': 'validation'}
            torch.save(artifact, OUTPUT)
            print('saved', OUTPUT, flush=True)


if __name__ == '__main__':
    main()
