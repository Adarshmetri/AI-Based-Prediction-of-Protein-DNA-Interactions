# AI-Based Prediction of Protein-DNA Interactions

Which amino acids on a protein contact DNA? This project assigns a binding score to each residue using its sequence neighborhood, solvent accessibility, evolutionary conservation, and position in the folded protein. Curated protein–DNA interface annotations provide the training labels.

[Pipeline walkthrough](walkthrough.ipynb) · [Project slides](docs/project-overview.pptx) · [Saved evaluation](model_files/graph_lightgbm_blend/dna_binding_graph_lightgbm_blend_results.json)

## Results

The held-out set contains 37,741 residues, including 4,982 annotated DNA contacts. The graph network and optimized LightGBM blend achieved an average precision of **0.633**. At the higher-recall validation cutoff, the blend recovered 2,879 contacts and made 1,910 false-positive calls.

| Model | Precision | Recall | F1 | Average precision |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.375 | 0.566 | 0.451 | 0.413 |
| Random forest | 0.423 | 0.563 | 0.483 | 0.475 |
| Context LightGBM | 0.518 | 0.584 | 0.549 | 0.581 |
| Optimized LightGBM | 0.549 | 0.595 | 0.571 | 0.605 |
| Graph network + optimized LightGBM (higher recall) | 0.601 | 0.578 | 0.589 | 0.633 |

All rows use the project's previously evaluated protein-grouped test split. Average precision summarizes the ranking across thresholds. Precision, recall, and F1 describe the predictions at each model's selected cutoff. [Tabular model comparison](model_files/random_forest/dna_binding_model_progression.csv) · [Blend metrics by DNA type and threshold](model_files/graph_lightgbm_blend/dna_binding_graph_lightgbm_blend_results.json)

## Run the tabular baseline

Use Python 3.12 in a virtual environment. Run these commands from the repository root. The included residue table and protein split supply the inputs. The scripts write generated tables and fitted artifacts into their model directories.

```sh
python -m pip install -r requirements.txt
python -m model_files.logistic_regression.preprocess_residue_features
python -m model_files.logistic_regression_baseline.train_dna_binding_baseline
```

## Reproduce the full walkthrough

1. Obtain the project's curated structure archive, `DNA_dataset_2026-11-02.zip`, from the project owner. Extract it so the manifest is at `model_files/common/DNA_dataset_2026-11-02/DNA_dataset/dataset/manifest.csv`. The repository includes the companion interface archive used to resolve case-sensitive chain identifiers.
2. Install the baseline requirements above, then run `python -m pip install torch jupyterlab` in the same environment.
3. Run `python -m jupyterlab walkthrough.ipynb` and execute the cells in order. The notebook rebuilds the residue table, groups related proteins before splitting, fits preprocessing on training data, and trains the logistic regression and random forest models. It evaluates the saved LightGBM and graph checkpoints and writes each run under `mentor_demo_runs/`.

## Source guide

| Directory | Contents |
| --- | --- |
| [Common data processing](model_files/common/) | Residue feature construction, schema, protein grouping, and saved split assignments |
| [Logistic regression](model_files/logistic_regression/) | Preprocessing, feature selection, validation cutoff, and held-out evaluation |
| [Random forest](model_files/random_forest/) | Tree baseline and tabular model comparison |
| [LightGBM](model_files/lightgbm/) and [optimized LightGBM](model_files/lightgbm_optimized/) | Sequence and spatial context features, boosted models, and evaluation reports |
| [Graph network](model_files/graph_network/) and [blend](model_files/graph_lightgbm_blend/) | Structure-based residue neighborhoods, graph checkpoint, and validation-selected ensemble |
