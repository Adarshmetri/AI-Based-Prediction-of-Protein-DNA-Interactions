"""Paths and column names for the shared residue feature table and protein split."""

from pathlib import Path


COMMON = Path(__file__).resolve().parent
DATASET = COMMON / 'DNA_dataset_2026-11-02' / 'DNA_dataset' / 'dataset'
FEATURES = COMMON / 'dna_binding_residue_features.csv'
SPLITS = COMMON / 'dna_binding_protein_split.csv'

CHAIN_KEY = ['pdb_id', 'protein_chain']
RESIDUE_KEY = [*CHAIN_KEY, 'dna_type', 'residue_num', 'insertion_code']
TARGET = 'binds_dna'
SEQUENCE = ['amino_acid', *[f'aa_before_{i}' for i in range(5, 0, -1)],
            *[f'aa_after_{i}' for i in range(1, 6)]]
ACCESSIBILITY = [
    'sasa_all_abs', 'sasa_all_rel_pct', 'sasa_sidechain_abs', 'sasa_sidechain_rel_pct',
    'sasa_mainchain_abs', 'sasa_mainchain_rel_pct', 'sasa_nonpolar_abs',
    'sasa_nonpolar_rel_pct', 'sasa_polar_abs', 'sasa_polar_rel_pct',
]
GEOMETRY = ['ca_neighbors_within_8a', 'ca_neighbor_kr_fraction', 'ca_neighbor_de_fraction']
STRUCTURE = ['secondary_structure']
CONSERVATION = ['r4s_score']
CONSERVATION_MISSING = ['r4s_missing']
NUMERIC = ACCESSIBILITY + GEOMETRY + CONSERVATION
INPUTS = SEQUENCE + ACCESSIBILITY + GEOMETRY + STRUCTURE + CONSERVATION + CONSERVATION_MISSING
