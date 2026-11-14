# CASIA-B same-view gait experiment

This experiment implements and evaluates the averaged-silhouette gait methods from Xu et al., *Marginal Fisher Analysis and Its Variants for Human Gait Recognition and Content-Based Image Retrieval*, IEEE TIP 16(11), 2811-2821, 2007, DOI `10.1109/TIP.2007.906769`, on the supplied CASIA-B distribution.

The experiment uses registered identities shared by training and testing, the 90-degree view, and 64 by 64 silhouettes. Its methods are cycle-mean Euclidean matching, LDA, LPP, MFA-1, MFA-2, DATER, and MMFA. The target paper uses USF data with different resolutions and covariates. This is a partial method reproduction on a replacement dataset.

## Code organization

```text
run_casia_b.py          CASIA-B command-line entry point
casia_b/data.py         PNG decoding, input audit, cached cycle means, recording splits
casia_b/cycles.py       Period estimation and gap-aware cycle averaging
casia_b/evaluation.py   Recording-level matching and identification
casia_b/experiment.py   Shared utilities and optional validation protocol
casia_b/matrix_experiment.py  Shared matrix helpers and optional validation search
casia_b/probe_search.py  Full-gallery fitting and independent probe/rank selection
casia_b/README.md       CASIA-B protocol and measured results
tests/test_casia_b.py   CASIA-B regression checks
mfa/methods.py         Shared LDA, LPP, MFA-1, and MFA-2 algorithms
mfa/matrix_methods.py  Shared DATER and MMFA algorithms
```

The CASIA-B loader and evaluator handle PNG recordings directly. The mfa package supplies the numerical subspace implementations, and its common graph and solver routines also support image retrieval.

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

## Training and probe groups

| Role | Recording types | Recordings | Cycle means |
| --- | --- | ---: | ---: |
| Training and gallery for every candidate | nm-01, nm-02, nm-03, nm-04 | 492 | 997 |
| Probe NM | nm-05, nm-06 | 246 | 493 |
| Probe BG | bg-01, bg-02 | 246 | 497 |
| Probe CL | cl-01, cl-02 | 246 | 486 |

Every group covers the same 123 identities. All cycles of a recording stay together. The two probe recordings of an identity are scored separately. The gallery/probe recording-type convention follows OpenGait's single-view gallery evaluator. [OpenGait evaluator](https://github.com/ShiqiYu/OpenGait/blob/master/opengait/evaluation/evaluator.py)

This evaluates enrolled-identity recognition at a fixed view. The commonly used 74/50 identity split and cross-view benchmark have their own protocols.

## Methods and candidate fitting

Every candidate uses all four normal gallery recordings to fit its projection and any PCA, graph, or heat scale. The candidate projection is then scored on all three probe groups.

- **Euclidean** applies Equation (9) to cycle-mean silhouettes.
- **LDA** uses gallery-only 98%-variance PCA and sample-weighted within/between class scatters.
- **LPP** uses gallery-only 98%-variance PCA, a symmetric nearest-neighbor heat-kernel graph, and ascending generalized eigenvalues. Its heat scale is the mean squared gallery graph-edge distance.
- **MFA-1** uses the graphs from Equations (5)-(6), gallery-only 98%-variance PCA, and the Ratio Trace GED solution.
- **MFA-2** follows Procedure 2 on the positive graph-total-scatter support. Every requested dimension has an independent Trace Ratio optimization, seed zero, at most ten updates, and projection-change tolerance of 1e-6.
- **DATER** uses two-mode Fisher scatters and full identity initialization. Both mode updates use the complementary projection from the preceding outer iteration. [DATER source](https://mmlab.ie.cuhk.edu.hk/2005/01467312.pdf)
- **MMFA** follows Procedure 1 and Equations (10)-(15). It updates the column projection using the preceding row projection, then the row projection using the new column projection. Its sample graphs remain fixed.

An orthonormal centered-gallery sample span reduces vector eigensystem size while preserving sample distances and graph scatters on their support. LDA/LPP/MFA-1 perform 98%-variance PCA inside that span. MFA-2 uses its full support. Saved vector projections are lifted to the original 4,096 pixel coordinates. DATER and MMFA operate directly on the cycle-mean matrices. The relative rank tolerance is 1e-10.

The vector grid uses dimensions {10, 30, 50, 70, 100}, MFA positive-neighbor counts {1, 2, 3}, and per-class cross-label margin-pair counts {50, 100}. LPP searches {5, 7, 10} neighbors. All three k1 settings are feasible with the full gallery.

DATER and MMFA share row dimensions {5, 10, ..., 60} and column dimensions {2, 4, ..., 60}, giving 360 output-size pairs. Each pair starts an independent optimization and evaluates updates 1-10. MMFA also searches the six k1/k2 combinations. This gives 360 DATER jobs and 2,160 MMFA jobs. Infeasible mode ranks are recorded. Completed iterates preceding a later rank failure remain eligible.

## Probe-selected reporting

The default paper-search protocol follows the selection structure of the original Tables I-II.

1. Fit each candidate using nm-01 through nm-04.
2. Compute recording-level Rank-1 and Rank-5 separately on NM, BG, and CL.
3. Select the highest Rank-1 configuration independently for each method and probe group.
4. Select the highest Rank-5 configuration independently for each method and probe group.
5. Export each selected projection directly from its full-gallery candidate checkpoint.

The selection key uses the requested rank alone. Further ties prefer smaller feature dimension, k1, k2, LPP neighborhood, update number, row dimension, and column dimension, in that order. Matrix feature dimension is the product of the two mode dimensions.

The same probe labels determine the selected settings and reported scores. A method can therefore have six selected configurations across the three groups and two rank metrics. Pooled scores sum the three selected correct counts for each rank and divide by 738 recordings. Each score and its complete parameter setting remain associated in the exported tables.

## Matching and numerical scoring

Matching follows Equation (9). Each probe cycle finds its minimum squared Euclidean distance to any gallery cycle of each identity. The median over that probe recording's cycles gives one distance per identity. Sorted identities and stable sorting resolve exact ties. Rank-5 counts five distinct identities.

Search evaluation batches all probe cycles and uses BLAS squared distances. A conservative floating-point error bound screens the Rank-1 and Rank-5 boundaries. Ambiguous recording distances are recomputed with direct SciPy squared distances. Every exported selected score is recomputed using the direct-distance evaluator.

## Run and resume

Run commands from the repository root in PowerShell.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
.venv/Scripts/python.exe run_casia_b.py --protocol paper-search --search-workers 4 --output results/casia-b-090-paper-search
```

The default protocol is paper-search. Output defaults to results/casia-b-090-paper-search for view 090. Use --help for the grid and preprocessing arguments. --workers controls recording decoders, and --search-workers controls parallel matrix-fitting workers.

A smaller run can use --dimensions 10 30 --row-dimensions 5 10 --column-dimensions 2 4 --k1 1 3 --k2 50 --max-iterations 2. Select methods with --methods.

Resume with the same data, fitting code, and semantic arguments.

```powershell
.venv/Scripts/python.exe run_casia_b.py --protocol paper-search --search-workers 4 --output results/casia-b-090-paper-search --resume
```

The optional validation protocol trains on nm-01..03, selects a single setting per method using nm-04, and refits on nm-01..04. It has its own output directory.

```powershell
.venv/Scripts/python.exe run_casia_b.py --protocol validation --search-workers 4 --output results/casia-b-090-validation
```

Inspect inputs and generate period diagnostics with --inspect-only and a new --output path. The default cycle cache is results/casia-b-cache/cycles-090.npz. Cache reuse checks ordered source paths, sizes, modification times, and preprocessing-code/settings signatures. The audit also retains recording content hashes.

## Final probe-selected results

The completed run fits 21,088 feasible candidate configurations and records 63,264 probe-group scores. All candidates use 492 gallery recordings and 997 cycle means. Each probe group contains 246 recordings. Rank-1 and Rank-5 use independently selected settings.

### Rank-1

| Method | NM | BG | CL | Pooled |
| --- | ---: | ---: | ---: | ---: |
| Euclidean | 96.34% | 38.21% | 13.01% | 49.19% |
| LDA | 99.59% | 61.79% | 27.64% | 63.01% |
| LPP | 98.78% | 54.88% | 22.76% | 58.81% |
| MFA-1 | 100.00% | 66.67% | 26.42% | 64.36% |
| MFA-2 | 100.00% | 64.23% | 29.67% | 64.63% |
| DATER | 99.19% | 61.38% | 32.11% | 64.23% |
| MMFA | 99.19% | 73.17% | 36.18% | 69.51% |

### Rank-5

| Method | NM | BG | CL | Pooled |
| --- | ---: | ---: | ---: | ---: |
| Euclidean | 98.78% | 60.98% | 32.52% | 64.09% |
| LDA | 100.00% | 84.55% | 55.28% | 79.95% |
| LPP | 99.19% | 78.05% | 42.28% | 73.17% |
| MFA-1 | 100.00% | 88.21% | 50.00% | 79.40% |
| MFA-2 | 100.00% | 85.77% | 54.07% | 79.95% |
| DATER | 99.59% | 84.55% | 58.94% | 81.03% |
| MMFA | 100.00% | 91.46% | 58.94% | 83.47% |

### Selected configurations

The Euclidean baseline uses all 4,096 original pixel coordinates in every group. The learned settings below give separate configurations for the two reported ranks. For matrix methods, size is row output dimension times column output dimension. The symbol t denotes the selected update.

| Method | Probe | Rank-1 configuration | Rank-5 configuration |
| --- | --- | --- | --- |
| LDA | NM | d=30 | d=10 |
| LDA | BG | d=50 | d=100 |
| LDA | CL | d=100 | d=100 |
| LPP | NM | d=50, neighbors=5 | d=30, neighbors=5 |
| LPP | BG | d=100, neighbors=5 | d=100, neighbors=5 |
| LPP | CL | d=100, neighbors=5 | d=100, neighbors=5 |
| MFA-1 | NM | d=30, k1=1, k2=50 | d=10, k1=1, k2=50 |
| MFA-1 | BG | d=100, k1=2, k2=50 | d=100, k1=1, k2=100 |
| MFA-1 | CL | d=100, k1=2, k2=100 | d=70, k1=3, k2=100 |
| MFA-2 | NM | d=10, k1=2, k2=50, t=5 | d=10, k1=1, k2=50, t=1 |
| MFA-2 | BG | d=100, k1=2, k2=50, t=4 | d=100, k1=1, k2=50, t=4 |
| MFA-2 | CL | d=100, k1=1, k2=50, t=9 | d=100, k1=2, k2=50, t=9 |
| DATER | NM | 40 x 2, t=3 | 20 x 2, t=3 |
| DATER | BG | 40 x 32, t=3 | 25 x 12, t=3 |
| DATER | CL | 30 x 48, t=10 | 25 x 14, t=10 |
| MMFA | NM | 10 x 4, k1=2, k2=50, t=3 | 10 x 2, k1=3, k2=100, t=1 |
| MMFA | BG | 35 x 36, k1=2, k2=50, t=8 | 35 x 18, k1=2, k2=50, t=8 |
| MMFA | CL | 40 x 40, k1=3, k2=100, t=8 | 40 x 40, k1=3, k2=100, t=8 |

### Interpretation and original-paper comparison

MMFA has the highest pooled Rank-1 and Rank-5 in this run. The Rank-1 ordering places MFA-2 above MFA-1, LDA, and LPP, while DATER also exceeds LDA. These directions agree with several comparisons in the target paper. Rank-5 differences vary, including equal pooled scores for LDA and MFA-2.

Each table entry is a probe-selected maximum within the documented grid. The group labels participate in selection. The fitted projections all use the same normal gallery. Separate choices across conditions and ranks explain the reported parameter differences.

| Method | CASIA-B pooled Rank-1 / Rank-5 | Original USF paper Rank-1 / Rank-5 |
| --- | ---: | ---: |
| LDA | 63.01 / 79.95 | 50.0 / 69.5 |
| LPP | 58.81 / 73.17 | 49.7 / 70.2 |
| MFA-1 | 64.36 / 79.40 | 52.4 / 72.5 |
| MFA-2 | 64.63 / 79.95 | 55.0 / 75.4 |
| DATER | 64.23 / 81.03 | 57.1 / 76.9 |
| MMFA | 69.51 / 83.47 | 59.9 / 79.9 |

The original values quote Tables I-II on the USF database and probes A-L. They provide context for the method ordering. CASIA-B uses different people, conditions, normalized image sizes, and estimated cycle boundaries. Its parameter grids and probe composition also differ. This experiment follows the paper's per-probe, per-rank selection structure on the replacement data.


## Output and verification

- candidate_scores.csv stores one row per candidate and probe group, including both rank metrics.
- selected_parameters.json is indexed by method, probe, and rank. selected_parameters.csv gives the same 42 selection contexts as rows.
- summary.csv records each reported score with its rank-specific parameters. per_sequence_predictions.csv includes the selected rank, source job, and candidate model identifier.
- jobs/ checkpoints retain all candidate scores and each job's six locally best settings, with deduplicated full-gallery projections.
- models/ stores the selected learned projections per probe and rank. distances/ includes all 42 selected probe-to-identity matrices.
- trace_ratio.csv, matrix_iterations.csv, and skipped_configurations.json preserve numerical histories and failed mode sizes.
- accuracy.png displays independently selected rank metrics. dimension_curves.png shows the best probe score at each vector dimension. matrix_rank1.png and matrix_rank5.png show rank-specific matrix-size profiles and selected cells.
- matrix_dimension_profile.csv identifies one complete setting per method, probe, rank, and feasible matrix size.
- run.json binds the experiment to input signatures, fitting sources, dependency versions, and the selection protocol. It records that probe labels participate in selection.

The project regression suite covers recording isolation, gap-aware cycles, exact-span compression, bilinear checkpoints, partial-iteration recovery, independent probe/rank choices, and batched/direct distance agreement including near ties.

All 40 regression checks pass. An independent audit verifies all 2,537 jobs, all 63,264 candidate/probe rows, the 42 selected contexts, and all 10,332 selected-model recording predictions. It refits 30 distinct selected settings from the full gallery and recomputes 1,270,836 probe-to-identity distance entries using direct squared distances. All selected scores agree.

The search records 60 DATER jobs and 360 MMFA jobs with no feasible candidate because of mode-rank limits. Another 59 matrix jobs retain valid updates before a later rank failure. The published maxima use the feasible candidates. Two near-cutoff search evaluations required direct-distance rechecking. A complete resume preserves all 2,624 checked checkpoint and numerical result artifacts byte for byte. The local verification.json records the audit counts and checks.

Datasets, caches, fitted models, and generated results use ignored directories. The loader, period estimator, evaluators, runners, and checks are project implementations. The mfa package contains the subspace algorithms used by this experiment. OpenGait supplies a reference for split conventions. Obtain and handle CASIA-B under its provider's terms.
