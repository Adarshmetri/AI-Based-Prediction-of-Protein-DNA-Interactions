"""Fit train-only preprocessing and export the transformed residue features."""

import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..common.residue_schema import (
    ACCESSIBILITY, CHAIN_KEY, CONSERVATION, CONSERVATION_MISSING, FEATURES, GEOMETRY,
    INPUTS, NUMERIC, RESIDUE_KEY, SEQUENCE, SPLITS, STRUCTURE, TARGET,
)


PROJECT = Path(__file__).resolve().parent
OUTPUT = PROJECT / 'dna_binding_preprocessor.joblib'
CSV_OUTPUT = PROJECT / 'dna_binding_preprocessed_residues.csv'


def load_labeled_rows(split_names):
    """Return labeled feature rows and metadata for the requested splits."""
    split_types = {name: str for name in [*CHAIN_KEY, 'dna_type', 'split']}
    assignments = pd.read_csv(SPLITS, dtype=split_types, keep_default_na=False,
                              usecols=[*CHAIN_KEY, 'dna_type', 'split'])
    if assignments.duplicated(CHAIN_KEY).any() or assignments.groupby('pdb_id')['split'].nunique().gt(1).any():
        raise ValueError('The split contains duplicate assignments or a PDB in multiple splits')
    if set(split_names) - set(assignments['split']):
        raise ValueError(f'Unknown dataset split in {split_names}')

    schema = {name: np.float32 for name in NUMERIC}
    schema.update({name: str for name in [*CHAIN_KEY, 'dna_type', 'insertion_code', *SEQUENCE, *STRUCTURE]})
    schema.update({'r4s_missing': np.uint8, TARGET: 'Int8'})
    features = pd.read_csv(FEATURES, dtype=schema, keep_default_na=False, na_values=[''],
                           usecols=RESIDUE_KEY + INPUTS + [TARGET])
    selected = assignments[assignments['split'].isin(split_names)]
    rows = features.merge(selected, on=[*CHAIN_KEY, 'dna_type'], how='inner', validate='many_to_one')
    if len(rows[CHAIN_KEY].drop_duplicates()) != len(selected):
        raise ValueError('A selected chain is missing from the feature table or has a mismatched DNA type')
    rows = rows.loc[rows[TARGET].notna()].reset_index(drop=True)
    if not rows[TARGET].isin([0, 1]).all():
        raise ValueError('Unexpected binding label')
    if not rows['r4s_missing'].eq(rows['r4s_score'].isna()).all():
        raise ValueError('Conservation missing flags disagree with the score column')
    return rows


def encode_categories(missing_value):
    return make_pipeline(SimpleImputer(strategy='constant', fill_value=missing_value),
                         OneHotEncoder(handle_unknown='ignore', dtype=np.float32))


def scale_numeric():
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler())


def make_preprocessor():
    return ColumnTransformer([
        ('sequence', encode_categories('PAD'), SEQUENCE),
        ('accessibility', scale_numeric(), ACCESSIBILITY),
        ('accessibility_missing', MissingIndicator(error_on_new=False), ACCESSIBILITY),
        ('geometry', scale_numeric(), GEOMETRY),
        ('geometry_missing', MissingIndicator(error_on_new=False), GEOMETRY),
        ('secondary_structure', encode_categories('UNKNOWN'), STRUCTURE),
        ('conservation', scale_numeric(), CONSERVATION),
        ('conservation_missing', 'passthrough', CONSERVATION_MISSING),
    ], remainder='drop', sparse_threshold=1.0)


def verify_transforms(transformer, training, validation, train_matrix, validation_matrix):
    width = len(transformer.get_feature_names_out())
    for name, rows, matrix in (('train', training, train_matrix),
                               ('validation', validation, validation_matrix)):
        values = matrix.data if sparse.issparse(matrix) else matrix
        if matrix.shape != (len(rows), width) or not np.isfinite(values).all():
            raise ValueError(f'Unexpected shape or non-finite values in {name} output')

    for step, columns in [('accessibility', ACCESSIBILITY), ('geometry', GEOMETRY),
                          ('conservation', CONSERVATION)]:
        pipe = transformer.named_transformers_[step]
        if not np.allclose(pipe.named_steps['simpleimputer'].statistics_, training[columns].median()):
            raise ValueError(f'Imputation differs from the training median for {step}')
        block = train_matrix[:, transformer.output_indices_[step]]
        if not np.allclose(np.asarray(block.mean(axis=0)), 0, atol=1e-4):
            raise ValueError(f'Training numeric columns are not centered for {step}')


def feature_groups(transformer):
    blocks = {
        'sequence': ['sequence'],
        'accessibility': ['accessibility', 'accessibility_missing'],
        'structure': ['geometry', 'geometry_missing', 'secondary_structure'],
        'conservation': ['conservation', 'conservation_missing'],
    }
    indices = transformer.output_indices_
    return {group: [i for block in names for i in range(indices[block].start, indices[block].stop)]
            for group, names in blocks.items()}


def write_processed_csv(path, feature_names, splits):
    metadata_columns = [*RESIDUE_KEY, 'split', TARGET]
    batch_size = 2048
    with path.open('w', encoding='utf-8', newline='') as out:
        pd.DataFrame(columns=[*metadata_columns, *feature_names]).to_csv(out, index=False)
        for rows, matrix in splits:
            for start in range(0, len(rows), batch_size):
                batch = slice(start, start + batch_size)
                values = matrix[batch]
                if sparse.issparse(values):
                    values = values.toarray()
                metadata = rows.iloc[batch][metadata_columns].reset_index(drop=True)
                features = pd.DataFrame(values, columns=feature_names)
                pd.concat([metadata, features], axis=1).to_csv(
                    out, index=False, header=False, float_format='%.17g'
                )


def save_outputs(artifact, training, validation, train_matrix, validation_matrix):
    with tempfile.TemporaryDirectory(dir=PROJECT, prefix='preprocessor_') as directory:
        model_path = Path(directory) / OUTPUT.name
        csv_path = Path(directory) / CSV_OUTPUT.name
        joblib.dump(artifact, model_path, compress=3)
        restored = joblib.load(model_path)['transformer']
        before = validation_matrix[:32]
        after = restored.transform(validation.iloc[:32][INPUTS])
        if sparse.issparse(before):
            identical = (before != after).nnz == 0
        else:
            identical = np.array_equal(before, after)
        if not identical:
            raise ValueError('Saved preprocessor disagrees with in-memory output')
        write_processed_csv(csv_path, artifact['feature_names'],
                            ((training, train_matrix), (validation, validation_matrix)))
        model_path.replace(OUTPUT)
        csv_path.replace(CSV_OUTPUT)


def main():
    rows = load_labeled_rows(('train', 'validation'))
    training = rows.loc[rows['split'] == 'train']
    validation = rows.loc[rows['split'] == 'validation']
    transformer = make_preprocessor()
    train_matrix = transformer.fit_transform(training[INPUTS])
    validation_matrix = transformer.transform(validation[INPUTS])
    verify_transforms(transformer, training, validation, train_matrix, validation_matrix)

    groups = feature_groups(transformer)
    artifact = {
        'transformer': transformer,
        'feature_names': transformer.get_feature_names_out().tolist(),
        'feature_groups': groups,
        'input_features': INPUTS,
        'target': TARGET,
        'fit_split': 'train',
        'fit_rows': len(training),
        'sklearn_version': sklearn.__version__,
    }
    save_outputs(artifact, training, validation, train_matrix, validation_matrix)
    print(f'Train: {train_matrix.shape}; validation: {validation_matrix.shape}')
    print('Encoded columns by group:', {key: len(value) for key, value in groups.items()})
    print('Training class counts:', rows.loc[rows['split'] == 'train', TARGET].value_counts().to_dict())
    print('scikit-learn:', sklearn.__version__)
    print(OUTPUT)
    print(CSV_OUTPUT)


if __name__ == '__main__':
    main()
