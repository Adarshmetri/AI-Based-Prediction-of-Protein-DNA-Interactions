"""Create a reproducible protein-grouped split from the residue feature table.

Requires numpy and parasail==1.3.4. Full-alignment identity uses exact residue
matches divided by the number of columns in a global BLOSUM62 alignment.
Near-identical fragments are also grouped based on the shorter sequence length.
"""

import csv
import hashlib
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import parasail

from .residue_schema import COMMON, FEATURES, SPLITS as OUTPUT


SPLIT_NAMES = ('train', 'validation', 'test')
FRACTIONS = np.array([0.70, 0.15, 0.15])
DNA_TYPES = ('dsDNA', 'ssDNA')
IDENTITY_CUTOFF = 0.30
FRAGMENT_MATCH_CUTOFF = 0.70
GAP_OPEN, GAP_EXTEND = 11, 1


@dataclass
class Protein:
    dna_type: str
    amino_acids: list[str] = field(default_factory=list)
    labels: Counter = field(default_factory=Counter)

    @property
    def sequence(self):
        return ''.join(self.amino_acids).encode('ascii')


class Components:
    def __init__(self, count):
        self.parent = list(range(count))
        self.size = [1] * count

    def find(self, index):
        while self.parent[index] != index:
            self.parent[index] = self.parent[self.parent[index]]
            index = self.parent[index]
        return index

    def join(self, first, second):
        first, second = self.find(first), self.find(second)
        if first == second:
            return
        if self.size[first] < self.size[second]:
            first, second = second, first
        self.parent[second] = first
        self.size[first] += self.size[second]


def read_proteins():
    proteins = {}
    with FEATURES.open(newline='', encoding='utf-8') as source:
        for row in csv.DictReader(source):
            key = (row['pdb_id'], row['protein_chain'])
            label = row['binds_dna']
            if row['dna_type'] not in DNA_TYPES or label not in {'0', '1', ''}:
                raise ValueError(f'Unexpected DNA type or label for {key}')
            if key not in proteins:
                proteins[key] = Protein(row['dna_type'])
            protein = proteins[key]
            if (int(row['seq_position']) != len(protein.amino_acids) + 1
                    or row['dna_type'] != protein.dna_type):
                raise ValueError(f'Unexpected sequence position or inconsistent DNA type for {key}')
            protein.amino_acids.append(row['amino_acid'])
            protein.labels[label] += 1
    return dict(sorted(proteins.items()))


def alignment_statistics(first, second):
    aligned = parasail.nw_stats_scan_16(first, second, GAP_OPEN, GAP_EXTEND, parasail.blosum62)
    if aligned.saturated:
        aligned = parasail.nw_stats_scan_32(first, second, GAP_OPEN, GAP_EXTEND, parasail.blosum62)
    if aligned.saturated:
        raise ValueError('Sequence alignment statistics overflowed')
    return aligned.matches, aligned.length


def compare_sequences(sequences):
    identity = np.zeros((len(sequences), len(sequences)))
    shorter_match = np.zeros_like(identity)
    for i, first in enumerate(sequences):
        for j in range(i):
            second = sequences[j]
            # Tied score-optimal alignments can report different identities by order.
            direct_matches, direct_length = alignment_statistics(first, second)
            reverse_matches, reverse_length = alignment_statistics(second, first)
            identity[i, j] = max(direct_matches / direct_length, reverse_matches / reverse_length)
            shorter_match[i, j] = max(direct_matches, reverse_matches) / min(len(first), len(second))
        if i and i % 250 == 0:
            print(f'Aligned {i * (i + 1) // 2:,} of {len(sequences) * (len(sequences) - 1) // 2:,} pairs', flush=True)
    return identity, shorter_match


def build_groups(proteins, sequence_indices, components):
    by_pdb = defaultdict(list)
    for (pdb, chain), index in sequence_indices.items():
        by_pdb[pdb].append(index)
    for indices in by_pdb.values():
        for index in indices[1:]:
            components.join(indices[0], index)

    groups = defaultdict(list)
    for key in proteins:
        groups[components.find(sequence_indices[key])].append(key)
    return sorted(groups.values(), key=lambda members: members[0])


def groups_from_similarity(proteins, sequence_indices, related):
    components = Components(len(related))
    for i, j in zip(*np.nonzero(related)):
        components.join(int(i), int(j))
    return build_groups(proteins, sequence_indices, components)


def group_counts(groups, proteins):
    # Balance chain counts and the two known residue labels within each DNA type.
    counts = np.zeros((len(groups), 3 * len(DNA_TYPES)), dtype=np.int32)
    for i, group in enumerate(groups):
        for key in group:
            protein = proteins[key]
            start = 3 * DNA_TYPES.index(protein.dna_type)
            counts[i, start:start + 3] += (1, protein.labels['0'], protein.labels['1'])
    return counts


def assign_groups(counts):
    totals = counts.sum(axis=0)
    if len(counts) < len(SPLIT_NAMES) or np.any(totals == 0):
        raise ValueError('The dataset cannot support the requested three splits')
    normalized = counts / totals
    targets = FRACTIONS[:, None]
    achieved = np.zeros((len(SPLIT_NAMES), counts.shape[1]))
    assignments = np.zeros(len(counts), dtype=np.int32)
    order = sorted(range(len(counts)), key=lambda i: (-normalized[i].max(), i))

    def change_cost(split, difference):
        error = achieved[split] - targets[split]
        return np.dot(2 * error + difference, difference) / FRACTIONS[split]

    for i in order:
        best = min(range(len(SPLIT_NAMES)), key=lambda s: change_cost(s, normalized[i]))
        assignments[i] = best
        achieved[best] += normalized[i]

    # Improve balance with whole-group moves. Thresholds and group membership stay fixed.
    changed = True
    while changed:
        changed = False
        for i in order:
            current = assignments[i]
            candidates = [s for s in range(len(SPLIT_NAMES)) if s != current]
            best = min(candidates, key=lambda s: change_cost(s, normalized[i]))
            if change_cost(current, -normalized[i]) + change_cost(best, normalized[i]) < -1e-10:
                achieved[current] -= normalized[i]
                achieved[best] += normalized[i]
                assignments[i] = best
                changed = True
    return assignments


def verify_splits(proteins, split_by_key, sequence_indices, identity, shorter_match):
    by_pdb, by_sequence = {}, {}
    label_counts = Counter()
    for key, protein in proteins.items():
        split = split_by_key[key]
        index = sequence_indices[key]
        if by_pdb.setdefault(key[0], split) != split or by_sequence.setdefault(index, split) != split:
            raise ValueError(f'PDB or identical sequence crossed a split at {key}')
        for label, count in protein.labels.items():
            label_counts[split, protein.dna_type, label] += count

    for split in range(len(SPLIT_NAMES)):
        for dna_type in DNA_TYPES:
            if not all(label_counts[split, dna_type, label] for label in ('0', '1')):
                raise ValueError(f'Missing label coverage for {SPLIT_NAMES[split]} {dna_type}')

    sequence_splits = np.array([by_sequence[i] for i in range(len(identity))])
    cross_split = np.tril(sequence_splits[:, None] != sequence_splits[None, :], k=-1)
    highest_identity = float(np.max(identity[cross_split]))
    highest_shorter_match = float(np.max(shorter_match[cross_split]))
    if highest_identity >= IDENTITY_CUTOFF or highest_shorter_match >= FRAGMENT_MATCH_CUTOFF:
        raise ValueError('Sequence similarity threshold violated across splits')
    return highest_identity, highest_shorter_match


def write_split(proteins, group_by_key, split_by_key):
    path = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=COMMON,
                                         prefix='protein_split_', suffix='.tmp', delete=False) as out:
            path = Path(out.name)
            writer = csv.writer(out, lineterminator='\n')
            writer.writerow(['pdb_id', 'protein_chain', 'dna_type', 'sequence_id', 'protein_group',
                             'split', 'n_residues', 'n_binding', 'n_nonbinding', 'n_unlabeled'])
            for (pdb, chain), protein in proteins.items():
                key = (pdb, chain)
                seq_id = 'q' + hashlib.sha1(protein.sequence).hexdigest()[:16]
                writer.writerow([pdb, chain, protein.dna_type, seq_id, f'PG{group_by_key[key]:04d}',
                                 SPLIT_NAMES[split_by_key[key]], len(protein.amino_acids),
                                 protein.labels['1'], protein.labels['0'], protein.labels['']])
        path.replace(OUTPUT)
    finally:
        if path is not None:
            path.unlink(missing_ok=True)


def main():
    proteins = read_proteins()
    sequences = sorted({protein.sequence for protein in proteins.values()})
    indices = {sequence: i for i, sequence in enumerate(sequences)}
    sequence_indices = {key: indices[protein.sequence] for key, protein in proteins.items()}
    identity, shorter_match = compare_sequences(sequences)
    related = (identity >= IDENTITY_CUTOFF) | (shorter_match >= FRAGMENT_MATCH_CUTOFF)
    groups = groups_from_similarity(proteins, sequence_indices, related)
    print(f'{len(proteins)} chains, {len(sequences)} unique sequences, {len(groups)} groups')
    print(f'Largest group: {max(map(len, groups))} chains')
    counts = group_counts(groups, proteins)
    assignments = assign_groups(counts)
    group_by_key = {key: i for i, group in enumerate(groups, start=1) for key in group}
    split_by_key = {key: int(split) for group, split in zip(groups, assignments) for key in group}
    max_identity, max_shorter_match = verify_splits(proteins, split_by_key, sequence_indices, identity, shorter_match)
    write_split(proteins, group_by_key, split_by_key)
    print(f'Highest measured identity across splits: {max_identity:.3%}')
    print(f'Highest shorter-sequence match across splits: {max_shorter_match:.3%}')
    for split in range(len(SPLIT_NAMES)):
        print(SPLIT_NAMES[split], counts[assignments == split].sum(axis=0).tolist())
    print(OUTPUT)


if __name__ == '__main__':
    main()
