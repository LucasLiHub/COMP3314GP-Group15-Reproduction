# COMP3314 Group 15 - MFA Reproduction

From-scratch Python implementations of the paper's gait recognition and content-based image retrieval experiments for a COMP3314 group project. The gait methods are USF silhouette matching, LDA, LPP, MFA-1, MFA-2, DATER, and MMFA. The retrieval methods are Euclidean matching, BDA, MBA, KDBDA, and KMBA.

## Paper

Dong Xu, Shuicheng Yan, Dacheng Tao, Stephen Lin, and Hong-Jiang Zhang. *Marginal Fisher Analysis and Its Variants for Human Gait Recognition and Content-Based Image Retrieval*. IEEE Transactions on Image Processing, 16(11), 2811-2821, 2007. DOI `10.1109/TIP.2007.906769`. [Publication](https://doi.org/10.1109/TIP.2007.906769)

## USF data and scope

The experiments use the small USF v1.7 release distributed with Haiping Lu's MPCA package. The gallery contains 731 samples from 71 identities. Each sample is a binary `32 x 22 x 10` normalized half-cycle tensor. Averaging its time axis produces a 32 by 22 mean silhouette for the learned subspace methods.

Probe sets A-G provide 369 eligible recording-level queries after excluding 131 segments with identity label zero. Each positive identity identifies one recording within each split. Accuracy is pooled by counting correct recording-level predictions across the probe sets.

This is an adapted partial reproduction. The target paper evaluates 122 identities and probes A-L using 128 by 88 silhouettes averaged over complete gait cycles. The current experiments use the available normalized half cycles and lower spatial resolution. USF Baseline is evaluated on the supplied half-cycle windows. Its continuous-recording matcher is also implemented and verified with synthetic ordered sequences.

### Obtain the data

Download the MPCA sample package from its original distribution and place the gait MAT files in the layout below. The package README and included MPCA paper describe the source preprocessing. [MPCA package](https://www.mathworks.com/matlabcentral/fileexchange/26168-multilinear-principal-component-analysis-mpca)

```text
data/MPCACodes/USFGait17_32x22x10/
    Gal.mat
    PrbA.mat
    PrbB.mat
    PrbC.mat
    PrbD.mat
    PrbE.mat
    PrbF.mat
    PrbG.mat
```

Each MAT file must contain `fea3D` with shape `(height, width, time, samples)` and `gnd` with one identity label per sample. The loader validates binary values, dimensions, identity coverage, and segment counts. It records file hashes and the label-zero exclusions in the generated dataset report.

## Setup

Use Python 3.12 and the pinned dependencies. Run these commands from the repository root in PowerShell.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
```

On macOS or Linux, use `.venv/bin/python` for the Python commands and set the corresponding environment variables in your shell.

## Run the USF gait experiments

Inspect the input files and create a silhouette preview.

```powershell
.venv/Scripts/python.exe run_experiment.py --inspect-only --output results/inspection
```

Run the seven methods with fixed parameters.

```powershell
.venv/Scripts/python.exe run_experiment.py --output results/fixed
```

Reproduce the reported LDA, LPP, MFA-1, MFA-2, and half-cycle USF Baseline results.

```powershell
.venv/Scripts/python.exe run_experiment.py --methods USFBaselineAdapted LDA LPP MFA1 MFA2 --protocol paper-search --dimensions 10 30 50 --k1 1 2 3 --k2 50 100 --output results/comparison
```

Reproduce the reported DATER result.

```powershell
.venv/Scripts/python.exe run_experiment.py --methods DATER --protocol paper-search --row-dimensions 5 10 15 20 25 30 32 --column-dimensions 2 4 6 8 10 12 14 16 18 20 22 --max-iterations 10 --output results/dater
```

Reproduce the reported MMFA result.

```powershell
.venv/Scripts/python.exe search_mmfa.py --workers 4 --output results/mmfa
```

DATER and MMFA evaluate the same 77 output-size pairs, with row dimensions `{5, 10, 15, 20, 25, 30, 32}`, column dimensions `{2, 4, ..., 22}`, and outer iterations 1-10. Each size pair has an independent optimization. MMFA additionally searches `k1` in `{1, 2, 3}` and `k2` in `{50, 100}`. DATER has 770 size-and-iteration configurations. MMFA has 4,620 size, graph, and iteration configurations. The other learned methods use the vector dimensions shown in the comparison command. All commands use the same eligible probe recordings.

Use `--methods`, `--probes`, and the dimension arguments to select a smaller experiment. `--protocol fixed` uses one parameter setting and the final iterate. `--protocol paper-search` selects the highest score per probe and rank metric. An output directory is created for each run, so use a new `--output` path when repeating a command. Both entry points provide `--help`.

## USF gait results

The reproduced scores below are the final pooled results on the 369 eligible queries. Parameters are selected separately for each probe and each rank metric using probe labels, following the target paper's reporting approach. These are probe-selected results. DATER and MMFA use the same size and iteration grids specified above.

| Method | Reproduced Rank-1 | Reproduced Rank-5 | Paper Rank-1 | Paper Rank-5 |
| --- | ---: | ---: | ---: | ---: |
| USF Baseline, half-cycle adaptation | 36.59% | 57.72% | 41.0% | 64.5% |
| LDA | 43.90% | 65.85% | 50.0% | 69.5% |
| LPP | 35.50% | 59.62% | 49.7% | 70.2% |
| MFA-1 | 47.15% | 68.29% | 52.4% | 72.5% |
| MFA-2 | 50.14% | 68.83% | 55.0% | 75.4% |
| DATER | 47.97% | 71.27% | 57.1% | 76.9% |
| MMFA | 50.14% | 69.92% | 59.9% | 79.9% |

The paper columns quote Tables I-II for the original full database and probes A-L. Dataset version, spatial resolution, temporal averaging, eligible identities, probe coverage, and parameter-search extent contribute to the discrepancies. LPP also has the explicit neighborhood and heat-scale choices described below.

## Method correspondence

- **MFA-1** uses the intrinsic and penalty graphs from Equations (5)-(6), gallery-only 98%-variance PCA, and the Ratio Trace generalized eigenproblem. The penalty graph selects the closest cross-class pairs for each class.
- **MFA-2** follows Procedure 2 and Equations (19)-(20), using the unwhitened positive eigenspace of the graph total scatter and a separate trace-ratio optimization for every target dimension.
- **LDA** uses 98%-variance PCA followed by sample-weighted within-class and between-class Fisher scatters.
- **LPP** uses 98%-variance PCA, an unsupervised symmetric nearest-neighbor heat-kernel graph, and ascending generalized eigenvalues. The target paper leaves its neighborhood and heat scale unspecified. The implemented choices are 7 neighbors and the mean squared gallery edge distance for the heat scale, approximately `12.2988022151` on this gallery. Both are configurable. [LPP source](https://people.engr.tamu.edu/rgutier/web_courses/cpsc689_s07/he2005laplacianfaces.pdf)
- **DATER** implements the two-mode matrix formulation from Figure 3 of the cited DATER paper. Both projections are updated from the preceding outer iteration's complementary projection, starting from full-size identity matrices. [DATER source](https://mmlab.ie.cuhk.edu.hk/2005/01467312.pdf)
- **MMFA** follows Procedure 1 and Equations (10)-(15). It first updates the column projection using the preceding row projection, then updates the row projection using the new column projection. The sample graphs stay fixed.
- **USF Baseline** implements Tanimoto frame similarity, sliding temporal correlation, and median aggregation from Equations (3)-(5) of the cited baseline paper. `USFBaselineAdapted` evaluates the available normalized half-cycle windows using foreground value zero. [Baseline source](https://academicweb.nd.edu/~kwb/Sarkar_Phillips_EtAl_PAMI_2005.pdf)

The learned methods use the directional median-of-minimum squared Euclidean sequence distance in Equation (9). Numerical defaults are a relative rank threshold of `1e-10` and unit-Euclidean generalized eigenvectors. The GED solver removes the common null space and retains zero-within-scatter discriminant directions. MFA-2 initializes a column-orthonormal projection with seed zero and uses a projection-change tolerance of `1e-6`. Run metadata records these settings and dependency versions.

### Ordered USF Baseline input

For continuous-recording evaluation, provide `Gal.npz` and the required `PrbA.npz` through `PrbG.npz` under a directory passed to `--baseline-sequences`. Each file contains binary `frames` with shape `(total_frames, height, width)`, integer recording `offsets` of length `recordings + 1`, and unique positive recording `labels` matching the eligible MAT split. Probe files also contain positive integer `periods`, one per recording. Gallery periods are optional.

```powershell
.venv/Scripts/python.exe run_experiment.py --methods USFBaseline --baseline-sequences path/to/ordered-recordings --foreground-value 1 --output results/ordered-baseline
```

## CASIA-B gait experiment

The separate run_casia_b.py entry point evaluates Euclidean cycle matching, LDA, LPP, MFA-1, MFA-2, DATER, and MMFA on 123 eligible identities at 90 degrees. Every candidate trains on nm-01..04. NM uses nm-05..06, BG uses bg-01..02, and CL uses cl-01..02.

The default paper-search protocol selects settings independently for each probe group and each reported rank, following the reporting structure of Tables I-II. The reported scores use probe labels for parameter selection. Pooled results aggregate the probe-specific maxima. The completed run fits 21,088 feasible configurations. MMFA reports pooled Rank-1/Rank-5 of 69.51%/83.47%, MFA-2 reports 64.63%/79.95%, and DATER reports 64.23%/81.03%.

```powershell
.venv/Scripts/python.exe run_casia_b.py --protocol paper-search --search-workers 4 --output results/casia-b-090-paper-search
```

CASIA-B data handling and experiment protocols live in casia_b/. The shared algorithms are in mfa/methods.py and mfa/matrix_methods.py. The dedicated casia_b/probe_search.py module handles full-gallery candidate fitting, probe/rank selection, and checkpoints. The validation protocol is available through --protocol validation. [CASIA-B protocol and final results](casia_b/README.md)

## Content-based image retrieval

### Data and features

The CBIR experiments use the supplied Corel-10K distribution, with 100 numeric category folders and 100 images per category. Place its `dataset` directory under `data/corel-10k-dataset-main/`. Category zero is retained. All 10,000 images decode successfully. The main experiment retains the pixel-identical pair `45/45_4553.jpg` and `45/45_4588.jpg`, and the manually flagged `91/91_9145.jpg`. The latter shows cigars among instrument examples and is a fully opaque PNG/RGBA image with a JPG extension. The loader decodes by content and converts every image to RGB. File hashes, actual formats, dimensions, and duplicate groups are saved in the dataset audit. [Corel-10K distribution](https://github.com/gabrieldgf4/corel-10k-dataset)

The feature vector follows Section VI-B and has 285 coordinates.

| Descriptor | Definition | Coordinates |
| --- | --- | ---: |
| Color | Joint HSV histogram with 8 hue, 8 saturation, and 4 value bins | 256 |
| Texture | Three Haar pyramid levels, four subbands per level, mean and population SD | 24 |
| Shape | Global frequencies of horizontal, 45-degree, vertical, 135-degree, and isotropic edges | 5 |

Images retain their original dimensions and orientation. Histograms are divided by the number of pixels or image blocks. Texture statistics use signed wavelet coefficients and replicated boundaries for odd-sized levels. Luminance is full-range `0.299 R + 0.587 G + 0.114 B`. Edge detection uses the five MPEG-7 filters, power-of-two blocks targeting approximately 1,100 blocks per image, and a threshold of `11/255`. The concatenated vector is standardized with the unlabeled database's per-coordinate mean and population SD. These extraction conventions make the details left unspecified in the target paper explicit. [Edge descriptor reference](https://www.ee.columbia.edu/~sfchang/course/spr/papers/MPEG-7colortexture.pdf)

### Run CBIR

```powershell
.venv/Scripts/python.exe run_cbir.py --tune --workers 8 --output results/cbir-tuned
```

The experiment uses 300 randomly selected queries with seed zero, nine feedback rounds, and precision at 20, 30, 40, 50, 60, and 70 results. Every setting uses the same query list. Tuning searches requested dimensions `{2, 5, 10, 20, 30}`, positive-neighbor counts `{1, 3, 5}`, and margin-pair counts `{5, 10, 25, 50, 100}`. BDA and KDBDA vary the output dimension. MBA and KMBA vary all three parameters. The `--dimensions`, `--k1-grid`, and `--k2-grid` options customize these grids and also activate tuning.

Both kernel methods sweep all 21 bandwidths `delta = 2 ** ((n - 10) / 2.5) * delta0`, with `n = 0, ..., 20`. Here `delta0` is the RMS of the per-coordinate database population SDs, equal to approximately one after standardization. The Gaussian kernel is `exp(-squared_distance / (2 * delta ** 2))`. A seed sweep chooses initial bandwidths. The search then alternates a complete structural grid at each incumbent bandwidth with a complete bandwidth sweep at each selected structural setting. It stops when the selected job identities stabilize. This procedure visits a subset of the full joint Cartesian product. All evaluated combinations are retained.

The first run caches feature vectors and an approximately 800 MB squared-distance matrix under `results/cache`. Worker processes share the distance cache through read-only memory mapping. Completed queries are checkpointed inside each job archive. Resume an interrupted experiment with the same grids, fitting code, and query arguments, adding `--resume`.

```powershell
.venv/Scripts/python.exe run_cbir.py --tune --workers 8 --output results/cbir-tuned --resume
```

### Methods and feedback protocol

- **BDA** implements Equation (16) with the positive scatter shrunk toward its trace-scaled identity using `mu = 0.1`, following Equation (4) of the original BiasMap paper. The nonzero discriminant directions are obtained from Fisher GED and normalized to unit Euclidean norm. [BDA reference](https://doi.org/10.1109/CVPR.2001.990450)
- **MBA** implements Equation (17), with positive-only intrinsic neighbors and the globally closest positive-negative margin pairs. Its Ratio Trace solution uses GED. The searched `k1` and `k2` values are clipped to the available positives and cross-class pairs in each feedback round.
- **KMBA** implements Equation (18) using the feedback Gram matrix and unit-RKHS-norm projection directions. Gaussian-kernel neighbor order agrees with squared Euclidean neighbor order, so the input distances determine the graph ordering.
- **KDBDA** implements the direct method in Table I and the modified criterion in Equation (28) of Tao et al. (2006). It removes the null space of the negative scatter, whitens that scatter, diagonalizes the positive scatter plus the whitened identity, and applies the prescribed final inverse-square-root scaling. Its output dimension also follows the paper's upper bound of the positive sample count minus one. This method is called DKBDA in the cited source. A regression verifies the kernel implementation against explicit feature-space scatters. [KDBDA reference](https://mmlab.ie.cuhk.edu.hk/2006/01658034.pdf)

Each query is an initial positive and is excluded from the retrieval results and feedback pool. Round zero ranks by original Euclidean distance. Each later round selects the first five positives and first five negatives from the top 40 currently unlabeled images, using fewer when unavailable. Labels accumulate across rounds. The displayed result list contains previously labeled positives followed by the unseen ranking, and known negatives leave the candidate pool. This interface convention follows Section IV of the cited KDBDA system. Evaluation includes the displayed positives.

The learned ranking uses squared distance to the feedback-positive centroid in the fitted subspace. Retrieval ties are resolved by original Euclidean distance and then database index. A round with fewer than two positives or no negatives carries forward its previous metric, and its skipped fit is recorded. Precision SD is the population SD over queries.

Requested output dimensions are clipped to the available feasible rank in each feedback round, including KDBDA's positive-sample bound. Job-level dimensions and graph parameters override the scalar session defaults, and `selected_parameters.json` identifies the job used for each reported method. The target paper leaves the CBIR output dimensions, graph parameters, BDA shrinkage, normalization details, and parts of the feedback interface unspecified. The grids and extraction conventions above are explicit reproduction choices. BDA uses `mu = 0.1`. Each query's model uses only its accumulated feedback labels. Database labels supply the simulated user judgments and evaluation ground truth.

For each method, one complete parameter setting maximizes final-round mean precision averaged equally over all six cutoffs and all 300 queries. That setting supplies every point of the reported curve. Exact objective ties retain the first recorded job. This selection uses evaluation-query labels. The paper reports the best of 21 kernel settings and leaves the detailed selection metric unspecified. `parameter_scores.csv` ranks the evaluated settings, and `candidates.csv` records their round-by-round scores. The original scalar `--dimension`, `--k1`, and `--k2` arguments support runs with one output dimension and one graph configuration, and set the preferred seed point for tuning.

### CBIR results

The completed search uses all 10,000 database images and 300 fixed random queries, covering 98 categories. It evaluates 263 distinct settings and 78,900 query sessions. The settings comprise one Euclidean baseline, five BDA, 75 MBA, 67 KDBDA, and 115 KMBA candidates. At convergence, the complete structural grid at each selected bandwidth and all 21 bandwidths at each selected kernel structure have been evaluated.

Each method uses the selected setting below for every query and every point of its reported curve. The requested dimension is clipped to the feasible rank during fitting. Mean final precision is the equally weighted average of P@20 through P@70 after nine feedback rounds.

| Method | Requested d | k1 | k2 | Kernel index n | Bandwidth delta | Mean final precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BDA | 20 | - | - | - | - | 74.93% |
| MBA | 10 | 3 | 100 | - | - | 62.47% |
| KDBDA | 30 | - | - | 16 | 5.27803164 | 66.49% |
| KMBA | 30 | 3 | 100 | 14 | 3.03143313 | 70.41% |

The table below gives reproduced precision / approximate paper precision, in percent. Feedback methods are reported after round nine, and Euclidean matching supplies the round-zero baseline.

| Method | P@20 | P@30 | P@40 | P@50 | P@60 | P@70 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Euclidean | 28.93 / ~30 | 25.59 / ~26 | 23.21 / ~24 | 21.58 / ~22 | 20.19 / ~21 | 18.82 / ~20 |
| BDA | 92.17 / ~82 | 85.80 / ~73 | 79.25 / ~64 | 71.05 / ~55 | 63.68 / ~48 | 57.62 / ~43 |
| MBA | 85.33 / ~82 | 75.27 / ~74 | 65.54 / ~67 | 56.22 / ~59 | 48.98 / ~52 | 43.49 / ~47 |
| KDBDA | 86.68 / ~86 | 80.74 / ~80 | 72.08 / ~74 | 61.28 / ~66 | 52.38 / ~59 | 45.77 / ~54 |
| KMBA | 89.43 / ~86 | 82.07 / ~81 | 75.00 / ~75 | 66.28 / ~67 | 58.16 / ~60 | 51.52 / ~54 |

The paper reports curves in Figures 5-6. The reference values are manual visual readings rounded to two decimal places, with an estimated readout uncertainty of about 0.01 in precision or SD. The original query-level measurements are unavailable. The reference file supplies approximate precision and SD at all six cutoffs. [Paper figure readings](references/cbir_paper_reference.csv)

The generated `parameter_scores.csv` ranks all 263 evaluated settings and records their final precision and SD at each cutoff. `summary.csv` includes the selected curves for every feedback round, and `per_query_scores.csv` contains individual query scores. `parameter_grid.png` shows the MBA and KMBA grids at the selected widths. `precision_curves.png`, `standard_deviation_curves.png`, and `paper_comparison.png` visualize the selected results and paper comparison under the output directory.

The retained run was checked against all 45 corresponding control jobs using the original dimension and graph configuration, whose per-query scores, feedback IDs, and fitted dimensions agree exactly. All checkpoint signatures, feedback labels, rank bounds, candidate objectives, and reported means and SDs pass verification. Fifteen selected query sessions also agree with fresh recomputation.

All four learned methods improve on their common initial Euclidean precision. BDA has the highest final precision at all six cutoffs in this run. KMBA exceeds MBA and KDBDA at all six final cutoffs. The ordering differs from the target paper, which reports MBA outperforming BDA and KMBA as the strongest method overall.

The feedback trajectories differ by method. By round nine, the mean number of newly labeled positives is 32.63 for BDA and 26.54 for MBA. Their displayed-result precision includes these accumulated positives. Seven queries acquire no positive beyond the initial query throughout the nine rounds. Each learned method records 124 rounds without sufficient positive feedback for fitting and carries forward its preceding metric in those rounds.

This is an adapted partial reproduction on a balanced 100-category, 10,000-image collection. The target paper uses over 22,000 images and 100 concepts, and the overlap of images and labels is unverified. Possible contributors to the different numerical results and method ordering include database composition, query selection, image preprocessing, the explicit dimension and graph grids, shrinkage, and feedback-interface conventions.

## Code and generated outputs

```text
mfa/                 Algorithms, data loading, and sequence evaluation
tests/               Numerical and paper-specific regression checks
run_experiment.py    Main experiment entry point
search_mmfa.py       Parallel MMFA search and result aggregation
run_cbir.py          CBIR feature extraction, feedback, kernel search, and comparison
run_casia_b.py       CASIA-B same-view gait experiment
casia_b/             CASIA-B data, period estimation, validation, and recording scoring
references/          Approximate readings of the paper's CBIR figures
requirements.txt     Pinned Python dependencies
```

Each run writes dataset audits, parameter and version metadata, candidate scores, selected results, and applicable plots under its output directory. The repository's ignore rules cover datasets, run outputs, environments, caches, logs, and local credential files. Source code, tests, dependency declarations, and this README form the versioned project.

## Verification and attribution

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

The 50 checks cover graph definitions, GED equivalence, trace-ratio optimization, sequence matching, bilinear projections, matrix update order, baseline temporal correlation, input handling, search aggregation, CBIR features, kernel scatters, feedback isolation, checkpoint reuse, method-specific parameter grids, per-job parameter application, complete-job selection, CASIA-B cycle boundaries, recording isolation, exact sample-span compression, source-image cache validation, identical matrix size grids, bilinear checkpoints, partial-iteration failure recovery, independent probe/rank selection, and batched/direct score agreement.

The Python algorithms, data adapters, runners, and checks were implemented from scratch for this reproduction. NumPy and SciPy provide array operations, linear algebra, MAT-file reading, sparse matrices, and distances. Matplotlib provides figures and HSV conversion. Pillow decodes images. The MPCA package supplies the gait sample data and its preprocessing documentation. Its paper is Haiping Lu, K. N. Plataniotis, and A. N. Venetsanopoulos, *MPCA: Multilinear Principal Component Analysis of Tensor Objects*, IEEE Transactions on Neural Networks, 19(1), 18-39, 2008. The Corel-10K distributor credits Guang-Hai Liu and requests citation of Liu, Li, Zhang, and Xu, *Image retrieval based on micro-structure descriptor*, Pattern Recognition, 44(9), 2123-2133, 2011. This project extracts the target MFA paper's descriptors from those images. Retain the data providers' attribution and applicable licenses when obtaining or handling their packages.
