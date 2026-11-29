# COMP3314 Group 15 - MFA Reproduction

In this reproduction, we applied from-scratch Python implementations of CASIA-B gait recognition and Corel-10K content-based image retrieval, with gait methods including cycle-mean Euclidean matching, LDA, LPP, MFA-1, MFA-2, DATER, and MMFA as in the paper. The retrieval methods are Euclidean matching, BDA, MBA, KDBDA, and KMBA.

## Paper
Our reproduction references from the paper that we are investigating into, i.e.
Dong Xu, Shuicheng Yan, Dacheng Tao, Stephen Lin, and Hong-Jiang Zhang. *Marginal Fisher Analysis and Its Variants for Human Gait Recognition and Content-Based Image Retrieval*. IEEE Transactions on Image Processing, 16(11), 2811-2821, 2007. DOI `10.1109/TIP.2007.906769`. [Publication](https://doi.org/10.1109/TIP.2007.906769)

## Setup and Run

From the repository root, run the following commands in PowerShell with Python 3.12 to create a virtual environment and install the pinned dependencies.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
```

Place the CASIA-B silhouette recordings under `data/CASIA-B/` and the Corel-10K category folders under `data/corel-10k-dataset-main/dataset/`. Each experiment can be run independently and requires only its own dataset.

| Experiment | Command |
| --- | --- |
| CASIA-B gait recognition across all seven methods, with the full parameter search | `.venv/Scripts/python.exe run_casia_b.py --protocol paper-search --search-workers 4 --output results/casia-b-090-paper-search` |
| Corel-10K image retrieval across all five methods, with parameter tuning | `.venv/Scripts/python.exe run_cbir.py --tune --workers 8 --output results/cbir-tuned` |

Each command writes the final results to `summary.csv` in its output directory. To continue an interrupted run, repeat the same command with `--resume`. To start a fresh run, choose a new output directory.

On macOS or Linux, use `.venv/bin/python` in place of `.venv/Scripts/python.exe` and set the thread limits with `export OPENBLAS_NUM_THREADS=1` and `export OMP_NUM_THREADS=1`.

## Gait recognition reproduction on CASIA-B


The run_casia_b.py entry point evaluates seven gait methods on 123 eligible identities, with identity 005 excluded by the input-quality rule, at 90 degrees using 64 by 64 silhouettes. The experiment estimates full gait cycles and averages each cycle into one silhouette. This is a partial method reproduction on CASIA-B. The paper uses USF data with alternating people, image sizes, and conditions.

Every candidate trains on nm-01..04. NM uses nm-05..06, BG uses bg-01..02, and CL uses cl-01..02. The default paper-search protocol selects settings independently for each probe group and each reported rank, following the reporting structure of Tables I-II. The reported scores use probe labels for parameter selection. Pooled results aggregate the probe-specific maxima.

Place the silhouette recordings under data/CASIA-B/ with identity, recording-type, and view subdirectories. The following specifies the complete input layout, preprocessing rules, candidate grids, method equations, and selected settings. [CASIA-B protocol and final results](casia_b/README.md)

```powershell
.venv/Scripts/python.exe run_casia_b.py --protocol paper-search --search-workers 4 --output results/casia-b-090-paper-search
```

The completed run fits 21,088 feasible configurations and records 63,264 probe-group scores. Each candidate uses 492 gallery recordings and 997 cycle means and each probe group contains 246 recording-level queries. The table reports independently selected Rank-1 / Rank-5 percentages.

| Method | NM | BG | CL | Pooled |
| --- | ---: | ---: | ---: | ---: |
| Euclidean | 96.34 / 98.78 | 38.21 / 60.98 | 13.01 / 32.52 | 49.19 / 64.09 |
| LDA | 99.59 / 100.00 | 61.79 / 84.55 | 27.64 / 55.28 | 63.01 / 79.95 |
| LPP | 98.78 / 99.19 | 54.88 / 78.05 | 22.76 / 42.28 | 58.81 / 73.17 |
| MFA-1 | 100.00 / 100.00 | 66.67 / 88.21 | 26.42 / 50.00 | 64.36 / 79.40 |
| MFA-2 | 100.00 / 100.00 | 64.23 / 85.77 | 29.67 / 54.07 | 64.63 / 79.95 |
| DATER | 99.19 / 99.59 | 61.38 / 84.55 | 32.11 / 58.94 | 64.23 / 81.03 |
| MMFA | 99.19 / 100.00 | 73.17 / 91.46 | 36.18 / 58.94 | 69.51 / 83.47 |

Use --resume with the command above to reuse completed checkpoints and validation protocol is optionally available through --protocol validation and uses nm-04 for parameter selection. Both of the protocols operate on CASIA-B. This README describes their selection rules and output files.

## Content-based image retrieval reproduction on Corel-10K

### Data and features

The CBIR experiments use the supplied Corel-10K distribution, with 100 numeric category folders and 100 images per category. Place its `dataset` directory under `data/corel-10k-dataset-main/`. Category zero is retained. All 10,000 images decode successfully. The main experiment retains the pixel-identical pair `45/45_4553.jpg` and `45/45_4588.jpg`, alongside the manually flagged `91/91_9145.jpg`. The latter shows cigars among instrument examples and is a fully opaque PNG/RGBA image with a JPG extension. The loader decodes by content and converts every image to RGB. File hashes, actual formats, dimensions, and duplicate groups are saved in the dataset audit. [Corel-10K distribution](https://github.com/gabrieldgf4/corel-10k-dataset)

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

## Project structure

```text
README.md                      Project overview, setup, run commands, and final results
requirements.txt               Pinned Python dependencies
.gitignore                     Local data, generated outputs, environments, and credential exclusions
run_casia_b.py                 CASIA-B inspection, search, evaluation, and resume entry point
run_cbir.py                    Corel-10K features, relevance feedback, tuning, and result export
casia_b/
    README.md                  Detailed gait protocol, equations, selected parameters, and results
    __init__.py                CASIA-B package definition
    data.py                    PNG audit, decoding, cycle cache, and recording-level splits
    cycles.py                  Period estimation and gap-aware cycle averaging
    evaluation.py              Recording-level matching and batched probe scoring
    experiment.py              Shared fitting/checkpoint helpers and optional validation protocol
    matrix_experiment.py       Matrix fitting helpers and optional DATER/MMFA validation search
    probe_search.py            Full-gallery candidates and independent probe/rank parameter selection
mfa/
    __init__.py                Numerical methods package definition
    methods.py                 PCA, graph construction, GED, LDA, LPP, MFA-1, and MFA-2
    matrix_methods.py          Bilinear projections and DATER/MMFA iteration equations
    evaluation.py              Equation-(9) reference matching and closed-set rank metrics
    cbir_data.py               Corel image audit, 285-dimensional descriptors, and feature cache
    cbir_methods.py            BDA, MBA, KDBDA, KMBA, and kernel projection routines
    cbir_evaluation.py         Feedback simulation, retrieval scoring, and resumable query jobs
references/
    cbir_paper_reference.csv    Approximate precision and SD readings from the paper's CBIR figures
tests/
    test_core.py               Common graph, eigensolver, trace-ratio, and matching checks
    test_comparisons.py        LPP equations, bilinear geometry, and DATER/MMFA update checks
    test_casia_b.py            CASIA-B input, cycle, split, search, checkpoint, and scoring checks
    test_cbir.py               Descriptor, kernel, feedback, parameter-search, and resume checks
```

Each run writes dataset audits, parameter and version metadata, candidate scores, selected results, and applicable plots under its output directory. Local data belongs under data/, and generated results and caches belong under results/. The repository's ignore rules cover these directories, environments, logs, and credential files. Source code, tests, reference readings, dependency declarations, and English documentation form the versioned project.

## Verification and attribution

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

The 40 checks cover graph definitions, GED equivalence, trace-ratio optimization, sequence matching, bilinear projections, matrix update order, CASIA-B cycle boundaries, recording isolation, exact sample-span compression, source-image cache validation, identical matrix size grids, bilinear checkpoints, partial-iteration recovery, independent probe/rank selection, batched/direct score agreement, CBIR descriptors, kernel scatters, feedback isolation, parameter application, complete-job selection, and checkpoint reuse.

The Python algorithms, data adapters, runners, and checks were implemented from scratch for this reproduction. NumPy and SciPy provide array operations, linear algebra, sparse matrices, and distances. Matplotlib provides figures and HSV conversion. Pillow decodes images. Obtain CASIA-B under its provider's terms. OpenGait supplies a reference for the CASIA-B split conventions cited in the experiment README. The Corel-10K distributor credits Guang-Hai Liu and requests citation of Liu, Li, Zhang, and Xu, *Image retrieval based on micro-structure descriptor*, Pattern Recognition, 44(9), 2123-2133, 2011. This project extracts the target MFA paper's descriptors from those images. Retain the data providers' attribution and applicable licenses when obtaining or handling their packages.
