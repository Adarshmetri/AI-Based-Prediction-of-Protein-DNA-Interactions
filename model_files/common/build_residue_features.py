"""Join protein-only features and DNA-interface labels for the curated dataset."""

import argparse
import csv
import io
import json
import re
import shlex
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .residue_schema import COMMON, DATASET, FEATURES as OUTPUT


INTERFACE_ARCHIVE = COMMON / 'int-20261103T035551Z-1-001.zip'
AMINO_ACIDS = dict(zip(
    'ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR'.split(),
    'ACDEFGHIKLMNPQRSTVWY',
))
WINDOW = (*range(-5, 0), *range(1, 6))
WINDOW_COLUMNS = [f'aa_{"before" if offset < 0 else "after"}_{abs(offset)}' for offset in WINDOW]
ACCESSIBILITY_COLUMNS = [
    'sasa_all_abs', 'sasa_all_rel_pct', 'sasa_sidechain_abs', 'sasa_sidechain_rel_pct',
    'sasa_mainchain_abs', 'sasa_mainchain_rel_pct', 'sasa_nonpolar_abs',
    'sasa_nonpolar_rel_pct', 'sasa_polar_abs', 'sasa_polar_rel_pct',
]
NEIGHBOR_COLUMNS = [
    'ca_neighbors_within_8a', 'ca_neighbor_kr_fraction', 'ca_neighbor_de_fraction',
]
COLUMNS = [
    'pdb_id', 'protein_chain', 'interface_id', 'dna_type', 'group', 'seq_position',
    'residue_num', 'insertion_code', 'amino_acid', *WINDOW_COLUMNS,
    *ACCESSIBILITY_COLUMNS, 'secondary_structure', *NEIGHBOR_COLUMNS,
    'r4s_score', 'r4s_missing', 'binds_dna',
]


def read_table(path, delimiter=','):
    with path.open(encoding='utf-8-sig', newline='') as source:
        yield from csv.DictReader(source, delimiter=delimiter)


def read_protein(path, chain):
    """Preserve coordinate-file residue order and choose the highest-occupancy C-alpha."""
    residues = {}
    ca = {}
    with path.open(encoding='ascii', errors='replace') as source:
        for line in source:
            if line.startswith('ENDMDL'):
                break
            # A few already-isolated protein files leave the chain column blank.
            if not line.startswith('ATOM  ') or line[21].strip() not in {'', chain}:
                continue
            name = line[17:20]
            if name not in AMINO_ACIDS:
                continue
            key = int(line[22:26]), line[26].strip()
            residues.setdefault(key, name)
            if line[12:16].strip() != 'CA' or name != residues[key]:
                continue
            occupancy = float(line[54:60].strip() or 0)
            if key not in ca or occupancy > ca[key][0]:
                ca[key] = occupancy, tuple(float(line[i:i + 8]) for i in (30, 38, 46))
    return residues, {key: point for key, (_, point) in ca.items()}


def read_accessibility(path):
    rows = {}
    with path.open(encoding='ascii', errors='replace') as source:
        for line in source:
            if line.startswith('RES '):
                # FreeSASA can print an insertion code immediately after the number.
                key = line[9:14].strip(), line[4:7]
                values = line[14:].split()
                if len(values) != len(ACCESSIBILITY_COLUMNS):
                    raise ValueError(f'Unexpected accessibility fields in {path}: {line.strip()}')
                rows[key] = [value if value != 'N/A' else '' for value in values]
    return rows


def pdb_ranges(path):
    with path.open(encoding='ascii', errors='replace') as source:
        for line in source:
            if line.startswith('HELIX ') and line[19] == line[31]:
                yield line[19], 'helix', (int(line[21:25]), line[25].strip()), (int(line[33:37]), line[37].strip())
            if line.startswith('SHEET ') and line[21] == line[32]:
                yield line[21], 'strand', (int(line[22:26]), line[26].strip()), (int(line[33:37]), line[37].strip())


def cif_ranges(path):
    """Read structure annotation loops from the assembly mmCIF files in this dataset."""
    blocks = re.split(r'^loop_\s*$', path.read_text(encoding='utf-8', errors='replace'), flags=re.M)
    for block in blocks:
        lines = iter(block.strip().splitlines())
        first = next(lines, '')
        category = first.split('.', 1)[0]
        if category not in {'_struct_conf', '_struct_sheet_range'}:
            continue
        fields = [first.split('.', 1)[1].strip()]
        for line in lines:
            if not line.startswith(category + '.'):
                break
            fields.append(line.split('.', 1)[1].strip())
        else:
            continue
        data = []
        while line.strip() and not line.startswith(('#', '_')):
            data.extend(token.strip("'\"") for token in shlex.split(line, comments=False, posix=False))
            line = next(lines, '')
        if len(data) % len(fields):
            raise ValueError(f'Incomplete {category} loop in {path}')
        for start in range(0, len(data), len(fields)):
            row = dict(zip(fields, data[start:start + len(fields)]))
            kind = 'strand' if category == '_struct_sheet_range' else 'helix'
            if kind == 'helix' and not row['conf_type_id'].startswith('HELX'):
                continue
            for namespace in ('auth', 'label'):
                chain = row.get(f'beg_{namespace}_asym_id')
                if chain in {None, '?', '.'} or chain != row.get(f'end_{namespace}_asym_id'):
                    continue
                raw_start = row.get('beg_auth_seq_id', '')
                raw_end = row.get('end_auth_seq_id', '')
                if raw_start in {'', '?', '.'} or raw_end in {'', '?', '.'}:
                    continue
                insertions = [row.get(f'pdbx_{end}_PDB_ins_code', '') for end in ('beg', 'end')]
                start_ins, end_ins = (code if code not in {'.', '?'} else '' for code in insertions)
                yield namespace, chain, kind, (int(raw_start), start_ins), (int(raw_end), end_ins)


def secondary_structure(folder, pdb):
    pdb1 = folder / f'{pdb}.pdb1'
    annotations = defaultdict(list)
    if pdb1.is_file():
        for chain, kind, start, end in pdb_ranges(pdb1):
            annotations[chain].append((kind, start, end))
        return annotations

    namespaces = {'auth': defaultdict(list), 'label': defaultdict(list)}
    for namespace, chain, kind, start, end in cif_ranges(folder / f'{pdb}-assembly1.cif'):
        namespaces[namespace][chain].append((kind, start, end))
    remap = folder / 'chain_map.json'
    if remap.is_file():
        chain_map = json.loads(remap.read_text(encoding='utf-8'))
        for chain, original in chain_map.items():
            annotations[chain] = (namespaces['auth'].get(original)
                                  or namespaces['auth'].get(re.sub(r'-\d+$', '', original))
                                  or namespaces['label'].get(original, []))
    else:
        annotations.update(namespaces['label'])
        annotations.update(namespaces['auth'])
    return annotations


def secondary_class(key, ranges):
    if not ranges:
        return ''
    matched = {kind for kind, start, end in ranges if start <= key <= end}
    if len(matched) > 1:
        return 'overlap'
    return next(iter(matched), 'other')


def neighbor_features(residues, ca):
    keys = [key for key in residues if key in ca]
    if not keys:
        return {}
    coordinates = np.array([ca[key] for key in keys])
    names = np.array([residues[key] for key in keys])
    positive = np.isin(names, ('LYS', 'ARG'))
    negative = np.isin(names, ('ASP', 'GLU'))
    result = {}
    for start in range(0, len(keys), 128):
        end = min(start + 128, len(keys))
        offsets = coordinates[start:end, None, :] - coordinates
        neighbors = np.einsum('ijk,ijk->ij', offsets, offsets) <= 8.0 ** 2
        neighbors[np.arange(end - start), np.arange(start, end)] = False
        totals = neighbors.sum(axis=1)
        kr = neighbors[:, positive].sum(axis=1)
        de = neighbors[:, negative].sum(axis=1)
        for key, count, positive_count, negative_count in zip(keys[start:end], totals, kr, de):
            result[key] = [int(count), round(float(positive_count / count), 6) if count else '',
                           round(float(negative_count / count), 6) if count else '']
    return result


def read_binding_labels(folder, pdb, chain, iid):
    filename = f'{chain}_iface{iid}_residues.int'
    path = folder / 'working' / 'int' / filename
    rows = list(read_table(path, '\t')) if path.is_file() else []
    expected = (pdb, chain, iid)
    if {(row['pdb_id'], row['protein_chain'], row['interface_id']) for row in rows} != {expected}:
        # Preserve case-sensitive chain IDs when the extracted Windows filename collides.
        with ZipFile(INTERFACE_ARCHIVE) as archive:
            with archive.open(f'int/{pdb}_{filename}') as member:
                with io.TextIOWrapper(member, encoding='utf-8-sig', newline='') as source:
                    rows = list(csv.DictReader(source, delimiter='\t'))
        if {(row['pdb_id'], row['protein_chain'], row['interface_id']) for row in rows} != {expected}:
            raise ValueError(f'Unexpected chain or interface in {path} and its archive copy')
    return {(int(row['residue_num']), row['residue_name']) for row in rows}


def features_for_interface(folder, selection, conservation, annotations):
    pdb, chain, iid = (selection[key] for key in ('pdb_id', 'protein_chain', 'interface_id'))
    basename = f'{pdb}_{chain}_pc'
    residues, ca = read_protein(folder / 'interacting_pairs' / f'{basename}.pdb', chain)
    assembly = folder / f'{pdb}.pdb1'
    if set(residues) != set(conservation) and assembly.is_file():
        residues, ca = read_protein(assembly, chain)
    accessibility = read_accessibility(folder / 'working' / 'asa' / f'{basename}.rsa')
    raw_labels = read_binding_labels(folder, pdb, chain, iid)
    if not residues or set(residues) != set(conservation):
        raise ValueError(f'Protein and conservation residue keys differ for {pdb} chain {chain}')

    # The .int format omits insertion codes. Use the dataset's mapping to place raw labels.
    selected = {key for key, row in conservation.items() if iid in row['interface_ids'].split(';')}
    mapped_labels = {(key[0], residues[key]) for key in selected}
    if mapped_labels != raw_labels or len(selected) != int(selection['n_interface_residues']):
        raise ValueError(f'Interface residue labels differ for {pdb} chain {chain}, interface {iid}')

    sequence = [AMINO_ACIDS[name] for name in residues.values()]
    spatial = neighbor_features(residues, ca)
    ranges = annotations.get(chain, [])
    group = selection['_grp']
    for i, (key, name) in enumerate(residues.items()):
        number, insertion_code = key
        conserved = conservation[key]
        access_key = f'{number}{insertion_code}', name
        if access_key not in accessibility or conserved['residue_name'] != name:
            raise ValueError(f'Residue mapping disagrees for {pdb} chain {chain}, residue {key}')
        label = 1 if key in selected else '' if conserved['interface_ids'] else 0
        context = [sequence[i + offset] if 0 <= i + offset < len(sequence) else '' for offset in WINDOW]
        score = conserved['r4s_score']
        yield [pdb, chain, iid, group.split('_', 1)[0], group, i + 1, number, insertion_code,
               sequence[i], *context, *accessibility[access_key], secondary_class(key, ranges),
               *spatial.get(key, ['', '', '']), score, int(score == ''), label]


def build(writer, pdb_filter=None):
    folders = sorted({DATASET / row['path'] for row in read_table(DATASET / 'manifest.csv')})
    stats = Counter()
    for folder in folders:
        pdb = folder.name
        if pdb_filter and pdb != pdb_filter:
            continue
        choices = list(read_table(folder / 'nonredundant_rows.csv'))
        selected = [row for row in choices if row['na_type'] == 'DNA']
        stats['excluded_DNA_RNA_interfaces'] += len(choices) - len(selected)
        if not selected:
            continue
        conservation = defaultdict(dict)
        for row in read_table(folder / 'results' / 'per_residue_conservation_r4s.csv'):
            key = int(row['residue_num']), row['insertion_code']
            conservation[row['protein_chain']][key] = row
        annotations = secondary_structure(folder, pdb)
        for selection in selected:
            stats['interfaces'] += 1
            for features in features_for_interface(folder, selection, conservation[selection['protein_chain']], annotations):
                if writer:
                    writer.writerow(features)
                stats['residues'] += 1
                stats[{1: 'positive', 0: 'negative', '': 'unlabeled_other_interface'}[features[-1]]] += 1
    if not stats['interfaces']:
        raise ValueError(f'No DNA-only curated interface found for {pdb_filter or DATASET}')
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-pdb', type=str.upper, metavar='PDB_ID',
                        help='verify one PDB and print counts without writing a file')
    args = parser.parse_args()
    if args.check_pdb:
        print(dict(build(None, args.check_pdb)))
        return

    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=COMMON,
                                         prefix='residue_features_', suffix='.tmp', delete=False) as output:
            temporary_path = Path(output.name)
            writer = csv.writer(output, lineterminator='\n')
            writer.writerow(COLUMNS)
            stats = build(writer)
        temporary_path.replace(OUTPUT)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    print(dict(stats))
    print(OUTPUT)


if __name__ == '__main__':
    main()
