# CASIA-B same-view gait experiment

This experiment implements and evaluates the averaged-silhouette gait methods from Xu et al., *Marginal Fisher Analysis and Its Variants for Human Gait Recognition and Content-Based Image Retrieval*, IEEE TIP 16(11), 2811-2821, 2007, DOI `10.1109/TIP.2007.906769`, on the supplied CASIA-B distribution.

The experiment uses registered identities shared by training and testing, the 90-degree view, and 64 by 64 silhouettes. Its methods are cycle-mean Euclidean matching, LDA, LPP, MFA-1, and MFA-2. The target paper uses USF data with different resolutions, covariates, and parameter selection. This is a partial method reproduction on a replacement dataset.

## Code organization

```text
run_casia_b.py          CASIA-B command-line entry point
casia_b/data.py         PNG decoding, input audit, cached cycle means, recording splits
casia_b/cycles.py       Period estimation and gap-aware cycle averaging
casia_b/evaluation.py   Recording-level matching and identification
casia_b/experiment.py   Validation search, gallery refitting, checkpoints, figures
casia_b/README.md       CASIA-B protocol and measured results
tests/test_casia_b.py   CASIA-B regression checks
mfa/methods.py         Shared LDA, LPP, MFA-1, and MFA-2 algorithms
```

The CASIA-B loader and evaluator handle PNG recordings directly. The shared numerical subspace implementations also serve the USF experiments.

## Input data

Use the environment and dependencies in the root README. Place the silhouettes in the following structure.

```text
data/CASIA-B/
    001/
        nm-01/090/001-nm-01-090-047.png
        ...
        nm-06/090/...
        bg-01/090/...
        bg-02/090/...
        cl-01/090/...
        cl-02/090/...
    ...
    124/
```

The local inventory contains 124 identities, 13,592 view-specific recording directories, and 1,117,083 PNG frames across all views. All 1,240 expected 90-degree directories are present. Identity `005` is excluded before fitting or scoring because several required recordings contain one to eleven frames and fragmented intervals. This rule uses input quality.

All 73,106 eligible frames in the remaining 1,230 recordings were decoded and hashed. They have 64 by 64 pixels and intermediate grayscale values. Eighteen eligible recordings have frame-number gaps. No decoded frame becomes empty at threshold 128. The dataset audit covers every eligible recording at the selected view. The all-view counts above come from a directory inventory.

## Cycle representation

1. Parse numeric frame numbers and sort each recording chronologically.
2. Decode grayscale pixels and threshold at 128, with foreground equal to one.
3. Separate continuous intervals at missing or empty frames. Record and remove any empty thresholded frame.
4. Estimate a period from the longest continuous interval using lower-half foreground area and occupied-column width. Standardize the varying signals and compute normalized lagged correlation.
5. Search step lags 6-20. Choose the earliest local peak reaching 0.2 and 60% of the strongest eligible peak. If that set is empty, choose the strongest eligible peak. If no local peak exists, use the maximum eligible lag score.
6. Double the selected lag to estimate a complete two-step period. Average nonoverlapping windows of that length separately inside each continuous interval. Discard incomplete tails and short intervals.

Period lengths and boundaries are estimates from the supplied silhouettes. External cycle annotations are unavailable. A correlation below 0.3 or a fallback peak is flagged as low confidence and retained. Spatial normalization remains at the supplied 64 by 64 resolution. The threshold and period estimator are explicit adaptation choices.

The measured periods range from 20 to 32 frames. The 2,473 retained cycle means cover 60,224 frames. The other 12,882 frames belong to incomplete tails or intervals shorter than a period. Recording `096-cl-01-090` has a low-confidence 22-frame estimate, with correlation approximately 0.1154. The audit preserves this case for review.

## Recording splits

| Split | Recording types | Recordings | Cycle means |
| --- | --- | ---: | ---: |
| Training for selection | nm-01, nm-02, nm-03 | 369 | 747 |
| Validation | nm-04 | 123 | 250 |
| Final gallery and training | nm-01, nm-02, nm-03, nm-04 | 492 | 997 |
| Probe NM | nm-05, nm-06 | 246 | 493 |
| Probe BG | bg-01, bg-02 | 246 | 497 |
| Probe CL | cl-01, cl-02 | 246 | 486 |

Every split covers the same 123 identities. All cycles of a recording stay together. The two probe recordings of each identity are scored separately. The gallery/probe recording-type convention follows OpenGait's single-view gallery evaluator. [OpenGait evaluator](https://github.com/ShiqiYu/OpenGait/blob/master/opengait/evaluation/evaluator.py)

This protocol evaluates enrolled-identity recognition at a fixed view. The commonly used 74/50 identity split and cross-view benchmark have their own training and evaluation protocols.

## Methods and parameter selection

- **Euclidean** applies Equation (9) to cycle-mean silhouettes.
- **LDA** uses training-only 98%-variance PCA and sample-weighted within/between class scatters.
- **LPP** uses training-only 98%-variance PCA, a symmetric nearest-neighbor heat-kernel graph, and ascending generalized eigenvalues. Its heat scale is the mean squared training graph-edge distance.
- **MFA-1** uses the graphs from Equations (5)-(6), training-only 98%-variance PCA, and the Ratio Trace GED solution.
- **MFA-2** follows Procedure 2 on the full positive graph-total-scatter support. Each dimension has a separate Trace Ratio optimization, with seed zero, up to ten updates, and projection-change tolerance `1e-6`.

An orthonormal basis of the centered training-sample span reduces the eigensystem size while preserving sample distances and graph scatters on their support. PCA for LDA/LPP/MFA-1 is computed inside this span. MFA-2 uses its full support. Selected projections are lifted to the original 4,096 pixel coordinates. The relative numerical rank tolerance is `1e-10`.

The validation grid uses dimensions `{10, 30, 50, 70, 100}`, MFA positive-neighbor counts `{1, 2, 3}`, and per-class cross-label margin-pair counts `{50, 100}`. LPP searches `{5, 7, 10}` neighbors. Every feasible MFA-2 update is a candidate. Infeasible dimensions or graph settings are recorded explicitly. Some identities supply only three training cycles, so the `k1=3` settings exceed their available same-identity neighbors.

The completed search retains 241 feasible validation candidates across 17 job archives. Four graph jobs with `k1=3` are recorded as infeasible.

One complete configuration per method maximizes validation Rank-1, then Rank-5. Further ties prefer smaller dimension, k1, k2, LPP neighborhood, and iteration count, in that order. Refit that setting on all four normal gallery recordings and use it for both test ranks and all three conditions. The final training set computes its own PCA, graphs, and applicable heat scale.

Matching follows Equation (9). Each probe cycle finds its minimum squared Euclidean distance to any gallery cycle of each identity. The median over that probe recording's cycles supplies one distance per identity. Sorted identities and stable sorting resolve exact ties. Rank-5 counts five distinct identities.

## Run

Run commands from the repository root in PowerShell.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
.venv/Scripts/python.exe run_casia_b.py --output results/casia-b-090
```

Inspect inputs and generate cycle examples and period diagnostics.

```powershell
.venv/Scripts/python.exe run_casia_b.py --inspect-only --output results/casia-b-inspection-090
```

Use `--help` for grid and preprocessing options. For example, `--dimensions 10 30 50 --k1 1 2 --k2 50 100` chooses a smaller search. `--workers` controls recording decoders. The default cycle cache is `results/casia-b-cache/cycles-090.npz`.

Completed validation jobs and final projection models are checkpointed atomically. Resume using the same experiment settings and input data.

```powershell
.venv/Scripts/python.exe run_casia_b.py --output results/casia-b-090 --resume
```

The cache stores recording content hashes. Cache reuse checks ordered relative paths, sizes, modification times, and preprocessing code/settings. Experiment signatures bind the dataset, fitting source files, and search arguments.

## Final results

Each test condition contains 246 independent probe recordings. Entries give Rank-1 / Rank-5 in percent.

| Method | NM | BG | CL | Pooled |
| --- | ---: | ---: | ---: | ---: |
| Euclidean | 96.34 / 98.78 | 38.21 / 60.98 | 13.01 / 32.52 | 49.19 / 64.09 |
| LDA | 99.59 / 100.00 | 54.88 / 78.86 | 20.33 / 41.46 | 58.27 / 73.44 |
| LPP | 98.37 / 99.19 | 52.44 / 76.02 | 18.70 / 39.43 | 56.50 / 71.54 |
| MFA-1 | 98.78 / 100.00 | 39.84 / 67.07 | 9.35 / 28.86 | 49.32 / 65.31 |
| MFA-2 | 99.59 / 100.00 | 39.02 / 66.67 | 6.91 / 17.07 | 48.51 / 61.25 |

| Method | Selected dimension | k1 | k2 | LPP neighbors | MFA-2 update | Validation Rank-1 / Rank-5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Euclidean | 4096 | - | - | - | - | 99.19 / 100.00 |
| LDA | 30 | - | - | - | - | 100.00 / 100.00 |
| LPP | 70 | - | - | 5 | - | 100.00 / 100.00 |
| MFA-1 | 10 | 1 | 50 | - | - | 100.00 / 100.00 |
| MFA-2 | 10 | 1 | 50 | - | 2 | 100.00 / 100.00 |

### Interpretation and original-paper comparison

All learned methods improve normal-condition Rank-1 over Euclidean cycle matching. LDA and MFA-2 each identify 245 of 246 NM recordings. LDA has the highest pooled performance, with 430 correct Rank-1 predictions among 738 test recordings. Bag and coat conditions reduce accuracy substantially, particularly for the validation-selected MFA configurations.

Validation uses normal walking, so it provides little information about appearance changes from bags and coats. Many configurations achieve perfect validation accuracy. The deterministic tie rule selects the small 10-dimensional MFA settings, and MFA-2's second update. These choices are fixed before BG/CL scoring. The observed performance documents the difficulty of transferring a normal-condition selection rule to those covariates.

| Method | CASIA-B pooled Rank-1 / Rank-5 | Original USF paper Rank-1 / Rank-5 |
| --- | ---: | ---: |
| LDA | 58.27 / 73.44 | 50.0 / 69.5 |
| LPP | 56.50 / 71.54 | 49.7 / 70.2 |
| MFA-1 | 49.32 / 65.31 | 52.4 / 72.5 |
| MFA-2 | 48.51 / 61.25 | 55.0 / 75.4 |

The original USF values quote Tables I-II and supply context for the method ranking. Their probe sets, subjects, and difficulty differ. The original paper also selects settings per probe and rank, whereas this CASIA-B experiment uses one validation-selected setting per method. The numerical differences combine those protocol differences with the replacement data, estimated cycle boundaries, upstream image normalization, 64 by 64 resolution, and limited search grid. The original overall ordering of MFA above LDA/LPP has yet to be reproduced by this CASIA-B setting.

## Output and verification

- `dataset_report.json` records hashes, decoded formats, exclusions, gaps, period estimates, cycle boundaries, and splits.
- `validation_scores.csv`, `trace_ratio.csv`, and `skipped_configurations.json` retain selection evidence and numerical diagnostics.
- `selected_parameters.json` identifies the complete selected settings. `models/` holds final gallery-trained projections.
- `summary.csv` and `per_sequence_predictions.csv` give condition-level metrics and every recording's prediction/rank. `distances/` stores probe-to-identity distances with recording labels.
- `accuracy.png` compares conditions. `dimension_curves.png` shows best validation accuracy by dimension. `silhouette_preview.png` and `period_diagnostics.png` visualize preprocessing.
- `run.json` records source signatures, dependency versions, selection policy, and completion state.

The CASIA-B regression checks cover gap-aware cycle windows, two recordings of one identity, equation-(9) matching, split isolation, exact-span equivalence, validation projection checkpoints, deterministic selection, and source-image cache invalidation. Run all project checks with `.venv/Scripts/python.exe -m unittest discover -s tests -v`.

The retained experiment passed independent verification of all 2,473 cycle bounds, validation-only parameter selection, 3,690 recording predictions, and 453,870 probe-to-identity distance entries. All four learned models were refitted from the gallery for this check. Twenty-two raw recordings were decoded again, including every gapped and low-confidence case. All 29 saved result/checkpoint artifacts compared for resume equivalence were byte-identical. The generated `verification.json` records these checks. The complete project suite has 44 passing regression checks.

Datasets, caches, models, and generated results use ignored directories. The loader, estimator, evaluator, runner, and checks are project implementations. OpenGait supplies a reference for split conventions. Obtain and handle CASIA-B data under its provider's terms.
