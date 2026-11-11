"""Inspect the supplied data and run the adapted Xu et al. gait experiment."""

import argparse
import csv
import json
import os
import platform
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.io import loadmat
from scipy.linalg import eigvalsh

from mfa.data import load_dataset
from mfa.baseline import (
    identify_normalized_segments,
    identify_ordered_recordings,
    load_ordered_recordings,
)
from mfa.evaluation import identify
from mfa.matrix_methods import (
    MatrixDimensionError,
    MatrixGraphProblem,
    iterate_dater,
    iterate_mmfa,
)
from mfa.methods import (
    TraceRatioProblem,
    build_graphs,
    fit_lda,
    fit_lpp,
    fit_mfa1,
    fit_pca,
    graph_scatter,
    iterate_mfa2,
)

METHODS = ["USFBaselineAdapted", "USFBaseline", "LDA", "LPP", "MFA1", "MFA2", "DATER", "MMFA"]
CONFIGURATION_FIELDS = ["dimension", "k1", "k2", "iteration", "row_dimension", "column_dimension",
                        "lpp_neighbors", "lpp_heat_scale"]


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def plot_preview(data_directory, gallery, output):
    frames = loadmat(data_directory / "Gal.mat", variable_names=["fea3D"])["fea3D"]
    identities = np.unique(gallery.labels)[:3]
    figure, axes = plt.subplots(len(identities), frames.shape[2] + 1,
                                figsize=(15, 1.5 * len(identities)), squeeze=False)
    for row, identity in enumerate(identities):
        index = np.flatnonzero(gallery.labels == identity)[0]
        for time in range(frames.shape[2]):
            axes[row, time].imshow(frames[:, :, time, index], cmap="gray", vmin=0, vmax=1)
            axes[row, time].set_title(f"Frame {time + 1}", fontsize=8)
        axes[row, -1].imshow(gallery.images[index], cmap="gray", vmin=0, vmax=1)
        axes[row, -1].set_title("Segment mean", fontsize=8)
        axes[row, 0].set_ylabel(f"Identity {identity}")
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle("Supplied normalized half-cycle samples and their mean silhouettes")
    figure.tight_layout()
    figure.savefig(output / "dataset_preview.png", dpi=160)
    plt.close(figure)


def dimensions_for(requested, maximum, method):
    if requested == ["all"]:
        return list(range(1, maximum + 1))
    dimensions = sorted(set(int(value) for value in requested))
    if not dimensions or dimensions[0] < 1 or dimensions[-1] > maximum:
        raise ValueError(f"{method} supports dimensions 1 through {maximum} for this gallery.")
    return dimensions


def summarize(best):
    rows = []
    method_order = {method: index for index, method in enumerate(METHODS)}
    methods = sorted({key[0] for key in best},
                     key=lambda method: (method_order.get(method, len(METHODS)), method))
    for method in methods:
        probes = sorted({key[1] for key in best if key[0] == method})
        for probe in probes:
            first = best[method, probe, 1]
            fifth = best[method, probe, 5]
            row = {"method": method, "probe": probe, "sequences": first["sequences"]}
            for rank, record in [(1, first), (5, fifth)]:
                row[f"rank{rank}"] = record[f"rank{rank}"]
                row[f"correct_rank{rank}"] = record[f"correct_rank{rank}"]
                for field in CONFIGURATION_FIELDS:
                    row[f"rank{rank}_{field}"] = record.get(field, "")
            rows.append(row)
        total = sum(row["sequences"] for row in rows if row["method"] == method)
        pooled = {"method": method, "probe": "ALL", "sequences": total}
        for rank in [1, 5]:
            correct = sum(
                row[f"correct_rank{rank}"] for row in rows if row["method"] == method
            )
            pooled[f"correct_rank{rank}"] = correct
            pooled[f"rank{rank}"] = correct / total
        rows.append(pooled)
    return rows


def plot_results(summary, output):
    pooled = [row for row in summary if row["probe"] == "ALL"]
    positions = np.arange(len(pooled))
    figure, axis = plt.subplots(figsize=(max(6, len(pooled) * 1.5), 4))
    for offset, rank in [(-0.18, 1), (0.18, 5)]:
        axis.bar(positions + offset, [row[f"rank{rank}"] * 100 for row in pooled],
                 width=0.36, label=f"Rank-{rank}")
    display_names = {"USFBaselineAdapted": "USF Baseline\n(half-cycle)",
                     "USFBaseline": "USF Baseline", "MFA1": "MFA-1", "MFA2": "MFA-2"}
    axis.set_xticks(positions, [display_names.get(row["method"], row["method"]) for row in pooled])
    axis.set_ylabel("Pooled identification accuracy (%)")
    axis.set_ylim(0, 100)
    axis.set_title("Adapted USF v1.7 experiment")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "accuracy.png", dpi=160)
    plt.close(figure)

    groups = {}
    with (output / "trace_ratio.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[field] for field in ["k1", "k2", "dimension"])
            if key not in groups and len(groups) == 3:
                break
            groups.setdefault(key, []).append(row)
    if groups:
        figure, axis = plt.subplots(figsize=(6, 4))
        for (k1, k2, dimension), records in groups.items():
            iterations = [0] + [int(row["iteration"]) for row in records]
            values = [float(records[0]["lambda_before"])] + [
                float(row["trace_ratio"]) for row in records
            ]
            axis.plot(iterations, values, marker="o", markersize=3,
                      label=f"k1={k1}, k2={k2}, d={dimension}")
        axis.set_xlabel("Completed MFA-2 updates")
        axis.set_ylabel("Between / total trace ratio")
        axis.set_title("MFA-2 convergence for the first three configurations")
        axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(output / "convergence.png", dpi=160)
        plt.close(figure)

    for method in ["MFA2", "DATER", "MMFA"]:
        records = []
        first_configuration = None
        with (output / "candidates.csv").open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row["method"] != method:
                    continue
                key = tuple(row[field] for field in
                            ["k1", "k2", "dimension", "row_dimension", "column_dimension"])
                if first_configuration is None:
                    first_configuration = key
                if key == first_configuration:
                    records.append(row)
        if not records:
            continue
        figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for probe in sorted({row["probe"] for row in records}):
            probe_rows = [row for row in records if row["probe"] == probe]
            for axis, rank in zip(axes, [1, 5]):
                axis.plot([int(row["iteration"]) for row in probe_rows],
                          [float(row[f"rank{rank}"]) * 100 for row in probe_rows],
                          marker="o", markersize=3, label=probe)
                axis.set_title(f"Rank-{rank}")
                axis.set_xlabel("Completed outer iterations")
        axes[0].set_ylabel("Identification accuracy (%)")
        axes[0].set_ylim(0, 100)
        axes[1].legend(title="Probe", fontsize=8)
        k1, k2, dimension, row_dimension, column_dimension = first_configuration
        if method == "MFA2":
            title = f"MFA-2 recognition with k1={k1}, k2={k2}, d={dimension}"
            filename = "recognition_iterations.png"
        else:
            title = f"{method} recognition with {row_dimension} x {column_dimension} features"
            filename = f"{method.lower()}_iterations.png"
        figure.suptitle(title)
        figure.tight_layout()
        figure.savefig(output / filename, dpi=160)
        plt.close(figure)


def run(args, gallery, probes, output, manifest):
    samples = gallery.features
    mean = samples.mean(axis=0)
    pca = None
    if any(method in args.methods for method in ["LDA", "LPP", "MFA1"]):
        pca = fit_pca(samples, rank_tolerance=args.rank_tolerance)
    manifest["pca_dimension"] = pca.matrix.shape[1] if pca is not None else None
    manifest["graph_diagnostics"] = []
    manifest["skipped_configurations"] = []
    fields = ["method", "probe", *CONFIGURATION_FIELDS, "sequences",
              "correct_rank1", "correct_rank5", "rank1", "rank5"]
    trace_fields = ["k1", "k2", "dimension", "iteration", "lambda_before", "trace_ratio",
                    "projection_change", "converged"]
    best = {}
    matrix_fields = ["method", "row_dimension", "column_dimension", "k1", "k2",
                     "iteration", "within_energy", "between_energy"]
    with (output / "candidates.csv").open("w", newline="", encoding="utf-8") as candidates, \
            (output / "trace_ratio.csv").open("w", newline="", encoding="utf-8") as traces, \
            (output / "matrix_iterations.csv").open("w", newline="", encoding="utf-8") as matrices:
        writer = csv.DictWriter(candidates, fieldnames=fields)
        writer.writeheader()
        trace_writer = csv.DictWriter(traces, fieldnames=trace_fields)
        trace_writer.writeheader()
        matrix_writer = csv.DictWriter(matrices, fieldnames=matrix_fields)
        matrix_writer.writeheader()

        def record_metrics(metrics, probe, method, configuration, eligible=True):
            record = {"method": method, "probe": probe.name, **configuration, **metrics}
            writer.writerow(record)
            if eligible:
                for rank in [1, 5]:
                    key = method, probe.name, rank
                    if key not in best or record[f"rank{rank}"] > best[key][f"rank{rank}"]:
                        best[key] = record

        def evaluate(model, dimension, method, k1="", k2="", iteration=0, eligible=True,
                     **extra_configuration):
            gallery_features = model.transform(samples, dimension)
            configuration = {"dimension": dimension, "k1": k1, "k2": k2,
                             "iteration": iteration, **extra_configuration}
            for probe in probes:
                metrics = identify(gallery_features, gallery.labels,
                                   model.transform(probe.features, dimension), probe.labels)
                record_metrics(metrics, probe, method, configuration, eligible)
            candidates.flush()

        def evaluate_matrix(iterator, method, row_dimension, column_dimension, k1="", k2=""):
            iteration = 0
            try:
                for model, diagnostics in iterator:
                    iteration = diagnostics["iteration"]
                    matrix_writer.writerow({"method": method, "row_dimension": row_dimension,
                                            "column_dimension": column_dimension,
                                            "k1": k1, "k2": k2, **diagnostics})
                    eligible = args.protocol == "paper-search" or iteration == args.max_iterations
                    evaluate(model, row_dimension * column_dimension, method, k1, k2,
                             iteration, eligible, row_dimension=row_dimension,
                             column_dimension=column_dimension)
                matrices.flush()
            except MatrixDimensionError as error:
                if args.protocol == "fixed":
                    raise
                manifest["skipped_configurations"].append({
                    "method": method, "row_dimension": row_dimension,
                    "column_dimension": column_dimension, "k1": k1, "k2": k2,
                    "completed_iterations": iteration, "reason": str(error),
                })

        if "USFBaselineAdapted" in args.methods:
            manifest["baseline_input"] = "Independent normalized half-cycle windows from the MAT files."
            for probe in probes:
                metrics = identify_normalized_segments(gallery, probe, args.foreground_value)
                record_metrics(metrics, probe, "USFBaselineAdapted", {})
            print("USF Baseline half-cycle adaptation completed.", flush=True)
        if "USFBaseline" in args.methods:
            ordered_gallery, gallery_audit = load_ordered_recordings(
                args.baseline_sequences / "Gal.npz", gallery.labels, args.foreground_value,
                require_periods=False,
            )
            manifest["ordered_baseline_inputs"] = {"Gallery": gallery_audit}
            for probe in probes:
                ordered_probe, probe_audit = load_ordered_recordings(
                    args.baseline_sequences / f"Prb{probe.name}.npz", probe.labels,
                    args.foreground_value,
                )
                manifest["ordered_baseline_inputs"][probe.name] = probe_audit
                metrics = identify_ordered_recordings(ordered_gallery, ordered_probe)
                record_metrics(metrics, probe, "USFBaseline", {})
            print("USF Baseline ordered-recording matching completed.", flush=True)

        if "LDA" in args.methods:
            model = fit_lda(samples, gallery.labels, pca, args.rank_tolerance)
            for dimension in dimensions_for(args.dimensions, model.matrix.shape[1], "LDA"):
                evaluate(model, dimension, "LDA")
            print(f"LDA completed with {model.matrix.shape[1]} available directions.", flush=True)

        if "LPP" in args.methods:
            model, diagnostics = fit_lpp(samples, pca, args.lpp_neighbors,
                                         args.lpp_heat_scale, args.rank_tolerance)
            manifest["lpp"] = diagnostics
            for dimension in dimensions_for(args.dimensions, model.matrix.shape[1], "LPP"):
                evaluate(model, dimension, "LPP", lpp_neighbors=diagnostics["neighbors"],
                         lpp_heat_scale=diagnostics["heat_scale"])
            print(f"LPP completed with heat-kernel scale {diagnostics['heat_scale']:.6g}.", flush=True)

        if "DATER" in args.methods:
            for row_dimension in args.row_dimensions:
                for column_dimension in args.column_dimensions:
                    evaluate_matrix(iterate_dater(
                        gallery.images, gallery.labels, row_dimension, column_dimension,
                        args.max_iterations, args.rank_tolerance,
                    ), "DATER", row_dimension, column_dimension)
            print("DATER matrix configurations completed.", flush=True)

        if any(method in args.methods for method in ["MFA1", "MFA2", "MMFA"]):
            for k1 in args.k1:
                for k2 in args.k2:
                    intrinsic, penalty = build_graphs(samples, gallery.labels, k1, k2)
                    centered = samples - mean
                    within = graph_scatter(centered, intrinsic)
                    between = graph_scatter(centered, penalty)
                    total_values = eigvalsh(within + between)
                    within_values = eigvalsh(within)
                    total_rank = int(np.sum(total_values > total_values[-1] * args.rank_tolerance))
                    within_rank = int(np.sum(within_values > within_values[-1] * args.rank_tolerance))
                    manifest["graph_diagnostics"].append({
                        "k1": k1,
                        "k2": k2,
                        "intrinsic_edges": int(intrinsic.sum() // 2),
                        "penalty_edges": int(penalty.sum() // 2),
                        "total_scatter_rank": total_rank,
                        "within_scatter_rank": within_rank,
                        "zero_within_directions_on_total_support": total_rank - within_rank,
                    })
                    print(f"Training MFA with k1={k1}, k2={k2}.", flush=True)
                    if "MFA1" in args.methods:
                        model = fit_mfa1(within, between, pca, args.rank_tolerance)
                        dimensions = dimensions_for(args.dimensions, model.matrix.shape[1], "MFA1")
                        for dimension in dimensions:
                            evaluate(model, dimension, "MFA1", k1, k2)
                    if "MFA2" in args.methods:
                        problem = TraceRatioProblem.from_scatters(within, between, args.rank_tolerance)
                        dimensions = dimensions_for(args.dimensions, problem.basis.shape[1], "MFA2")
                        for dimension in dimensions:
                            print(f"  MFA2 dimension {dimension} of {problem.basis.shape[1]}.", flush=True)
                            for model, diagnostics in iterate_mfa2(
                                problem, mean, dimension, args.max_iterations,
                                args.seed, args.tolerance,
                            ):
                                iteration = diagnostics["iteration"]
                                trace_writer.writerow({"k1": k1, "k2": k2,
                                                       "dimension": dimension, **diagnostics})
                                eligible = (args.protocol == "paper-search"
                                            or iteration == args.max_iterations
                                            or diagnostics["converged"])
                                evaluate(model, dimension, "MFA2", k1, k2, iteration, eligible)
                            traces.flush()

                    if "MMFA" in args.methods:
                        matrix_problem = MatrixGraphProblem.from_graphs(gallery.images, intrinsic, penalty)
                        for row_dimension in args.row_dimensions:
                            for column_dimension in args.column_dimensions:
                                evaluate_matrix(iterate_mmfa(
                                    matrix_problem, row_dimension, column_dimension,
                                    args.max_iterations, args.rank_tolerance,
                                ), "MMFA", row_dimension, column_dimension, k1, k2)

    missing = set(args.methods) - {key[0] for key in best}
    if missing:
        raise ValueError(f"No feasible evaluated configuration for {sorted(missing)}.")
    summary = summarize(best)
    summary_fields = list(summary[0])
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary)
    plot_results(summary, output)
    for row in summary:
        if row["probe"] == "ALL":
            print(f"{row['method']} pooled over {row['sequences']} sequences, "
                  f"Rank-1 {row['rank1']:.2%}, Rank-5 {row['rank5']:.2%}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        default=ROOT / "data/MPCACodes/USFGait17_32x22x10")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--protocol", choices=["fixed", "paper-search"], default="fixed")
    parser.add_argument("--methods", nargs="+", choices=METHODS,
                        default=[method for method in METHODS if method != "USFBaseline"])
    parser.add_argument("--probes", nargs="+", choices=list("ABCDEFG"), default=list("ABCDEFG"))
    parser.add_argument("--dimensions", nargs="+", help="Positive integers or all.")
    parser.add_argument("--row-dimensions", nargs="+", type=int)
    parser.add_argument("--column-dimensions", nargs="+", type=int)
    parser.add_argument("--lpp-neighbors", type=int, default=7)
    parser.add_argument("--lpp-heat-scale", type=float,
                        help="Heat-kernel t. The default is the mean squared gallery edge distance.")
    parser.add_argument("--foreground-value", type=int, choices=[0, 1], default=0)
    parser.add_argument("--baseline-sequences", type=Path,
                        help="Ordered-recording NPZ directory for USFBaseline.")
    parser.add_argument("--k1", nargs="+", type=int)
    parser.add_argument("--k2", nargs="+", type=int)
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rank-tolerance", type=float, default=1e-10)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    args = parser.parse_args()
    search = args.protocol == "paper-search"
    args.dimensions = args.dimensions or (["all"] if search else ["30"])
    args.k1 = sorted(set(args.k1 or ([1, 2, 3] if search else [1])))
    args.k2 = sorted(set(args.k2 or (list(range(50, 501, 50)) if search else [100])))
    args.probes = sorted(set(args.probes))
    args.methods = sorted(set(args.methods))
    if (args.max_iterations < 1 or args.seed < 0 or args.tolerance < 0
            or not np.isfinite(args.tolerance) or not 0 < args.rank_tolerance < 1):
        parser.error("Iteration count, seed, and numerical tolerances are outside their valid ranges.")
    try:
        if args.dimensions != ["all"] and any(int(value) < 1 for value in args.dimensions):
            raise ValueError("Dimensions must be positive.")
    except ValueError:
        parser.error("Use positive integer dimensions or the single word all.")
    if min(args.k1 + args.k2) < 1:
        parser.error("k1 and k2 must be positive.")
    if args.lpp_neighbors < 1 or (args.lpp_heat_scale is not None
            and (not np.isfinite(args.lpp_heat_scale) or args.lpp_heat_scale <= 0)):
        parser.error("LPP neighbors and heat-kernel scale must be positive.")
    if "USFBaseline" in args.methods and args.baseline_sequences is None:
        parser.error("USFBaseline requires --baseline-sequences with ordered frames and probe periods.")
    if not search and (args.dimensions == ["all"] or len(args.dimensions) != 1
                       or len(args.k1) != 1 or len(args.k2) != 1):
        parser.error("The fixed protocol requires one dimension, one k1, and one k2.")

    gallery, probes = load_dataset(args.data_dir, args.probes)
    height, width = gallery.images.shape[1:]
    args.row_dimensions = sorted(set(args.row_dimensions or
                                    ([value for value in range(5, 61, 5) if value <= height]
                                     if search else [20])))
    args.column_dimensions = sorted(set(args.column_dimensions or
                                       ([value for value in range(2, 61, 2) if value <= width]
                                        if search else [10])))
    if any(method in args.methods for method in ["DATER", "MMFA"]):
        if (not args.row_dimensions or not args.column_dimensions
                or min(args.row_dimensions) < 1 or max(args.row_dimensions) > height
                or min(args.column_dimensions) < 1 or max(args.column_dimensions) > width):
            parser.error("Matrix mode dimensions must fit within the silhouette size.")
        if not search and (len(args.row_dimensions) != 1 or len(args.column_dimensions) != 1):
            parser.error("The fixed protocol requires one row dimension and one column dimension.")
    default_name = "inspection" if args.inspect_only else args.protocol
    output = args.output or ROOT / "results" / default_name
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error("The output directory already exists. Choose a new --output path.")
    audit = {
        "scope": "Adapted USF v1.7 experiment using normalized half-cycle segment means.",
        "unknown_identity_policy": "Exclude label-zero segments from closed-set scoring.",
        "sequence_grouping": "One recording per positive identity in each supplied split.",
        "splits": {dataset.name: dataset.audit for dataset in [gallery, *probes]},
    }
    write_json(output / "dataset_report.json", audit)
    manifest = {
        "status": "running",
        "arguments": {key: str(value) if isinstance(value, Path) else value
                      for key, value in vars(args).items()},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
        "selection": ("Best parameters selected separately on each probe and rank."
                      if search else "Fixed parameters, with the final iterate of each iterative method scored."),
    }
    write_json(output / "run.json", manifest)
    try:
        for name, split in audit["splits"].items():
            print(f"{name} has {split['known_sequences']} known sequences and "
                  f"{split['used_segments']} used segments. "
                  f"Excluded {split['excluded_label_zero_segments']} label-zero segments.", flush=True)
        plot_preview(args.data_dir, gallery, output)
        if not args.inspect_only:
            run(args, gallery, probes, output, manifest)
        manifest["status"] = "complete"
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__} - {error}"
        raise
    finally:
        write_json(output / "run.json", manifest)
    print(f"Outputs saved to {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()

