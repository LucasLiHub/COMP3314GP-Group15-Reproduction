# COMP3314 Group 15 - MFA Reproduction

From-scratch Python implementations of USF silhouette matching, LDA, LPP, MFA-1, MFA-2, DATER, and MMFA for a COMP3314 group project.

## Paper

Dong Xu, Shuicheng Yan, Dacheng Tao, Stephen Lin, and Hong-Jiang Zhang. *Marginal Fisher Analysis and Its Variants for Human Gait Recognition and Content-Based Image Retrieval*. IEEE Transactions on Image Processing, 16(11), 2811-2821, 2007. DOI `10.1109/TIP.2007.906769`. [Publication](https://doi.org/10.1109/TIP.2007.906769)

## Scope and dataset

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

## Run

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

## Final results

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

## Code and generated outputs

```text
mfa/                 Algorithms, data loading, and sequence evaluation
tests/               Numerical and paper-specific regression checks
run_experiment.py    Main experiment entry point
search_mmfa.py       Parallel MMFA search and result aggregation
requirements.txt     Pinned Python dependencies
```

Each run writes dataset audits, parameter and version metadata, candidate scores, selected results, and applicable plots under its output directory. The repository's ignore rules cover datasets, run outputs, environments, caches, logs, and local credential files. Source code, tests, dependency declarations, and this README form the versioned project.

## Verification and attribution

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

The 24 checks cover graph definitions, GED equivalence, trace-ratio optimization, sequence matching, bilinear projections, matrix update order, baseline temporal correlation, input handling, and search aggregation.

The Python algorithms, data adapter, runners, and checks were implemented from scratch for this reproduction. NumPy and SciPy provide array operations, linear algebra, MAT-file reading, sparse matrices, and distances. Matplotlib provides figures. The MPCA package supplies the sample data and its preprocessing documentation. Its paper is Haiping Lu, K. N. Plataniotis, and A. N. Venetsanopoulos, *MPCA: Multilinear Principal Component Analysis of Tensor Objects*, IEEE Transactions on Neural Networks, 19(1), 18-39, 2008. Retain the data provider's attribution and applicable license when obtaining or handling that package.
