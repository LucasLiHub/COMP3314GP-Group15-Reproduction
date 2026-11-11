"""Reproduce the paper's relevance-feedback experiments on Corel-10K."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from run_experiment import ROOT, write_json

import matplotlib.pyplot as plt
import numpy as np
import PIL
import scipy

from mfa.cbir_data import load_corel_features
from mfa.cbir_evaluation import initialize_worker, prepare_distances, run_job


METHODS = ["Euclidean", "BDA", "MBA", "KDBDA", "KMBA"]


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect_results(output, jobs, query_count, settings):
    """Select one kernel width per method using the complete final-round mean curve."""
    candidates, arrays = [], {}
    cutoffs = np.asarray(settings["cutoffs"])
    for job in jobs:
        with np.load(output / "jobs" / f"{job['name']}.npz", allow_pickle=False) as saved:
            if int(saved["completed_queries"]) != query_count:
                raise ValueError(f"Job {job['name']} has unfinished queries.")
            correct = saved["correct"].copy()
        if np.any(correct < 0) or np.any(correct > cutoffs):
            raise ValueError(f"Job {job['name']} has invalid precision counts.")
        arrays[job["name"]] = correct
        precision = correct / cutoffs
        means, deviations = precision.mean(axis=0), precision.std(axis=0)
        for iteration in range(settings["rounds"] + 1):
            for index, cutoff in enumerate(cutoffs):
                candidates.append({"method": job["method"], "kernel_index": job["kernel_index"],
                                   "bandwidth": job["bandwidth"], "iteration": iteration,
                                   "cutoff": int(cutoff), "queries": query_count,
                                   "mean_precision": float(means[iteration, index]),
                                   "std_precision": float(deviations[iteration, index])})
    best = {}
    for job in jobs:
        score = float((arrays[job["name"]][:, -1] / cutoffs).mean())
        if job["method"] not in best or score > best[job["method"]]["selection_score"]:
            best[job["method"]] = {**job, "selection_score": score}
    summary = [row for row in candidates if
               row["kernel_index"] == best[row["method"]]["kernel_index"]]
    write_csv(output / "candidates.csv", candidates)
    write_csv(output / "summary.csv", summary)
    write_json(output / "selected_parameters.json", best)
    per_query = []
    for method, job in best.items():
        with np.load(output / "jobs" / f"{job['name']}.npz", allow_pickle=False) as saved:
            queries = saved["queries"].copy()
        for query, counts in zip(queries, arrays[job["name"]]):
            for iteration, values in enumerate(counts):
                for cutoff, correct_count in zip(cutoffs, values):
                    per_query.append({"method": method, "query_index": int(query),
                                      "iteration": iteration, "cutoff": int(cutoff),
                                      "correct": int(correct_count),
                                      "precision": float(correct_count / cutoff)})
    write_csv(output / "per_query_scores.csv", per_query)
    return summary, best


def plot_results(summary, output, settings):
    methods = [method for method in METHODS if any(row["method"] == method for row in summary)]
    for metric, filename, ylabel in [("mean_precision", "precision_curves.png", "Mean precision"),
                                     ("std_precision", "standard_deviation_curves.png", "Precision SD")]:
        columns = min(2, len(settings["cutoffs"]))
        rows = int(np.ceil(len(settings["cutoffs"]) / columns))
        figure, axes = plt.subplots(rows, columns, figsize=(11, 3.4 * rows), squeeze=False,
                                    layout="constrained")
        for axis, cutoff in zip(axes.flat, settings["cutoffs"]):
            for method in methods:
                selected = [row for row in summary if row["method"] == method and row["cutoff"] == cutoff]
                axis.plot([row["iteration"] for row in selected], [row[metric] for row in selected],
                          marker="o", markersize=3, label=method)
            axis.set_title(f"Top {cutoff} results")
            axis.set_xlabel("Feedback rounds")
            axis.set_ylabel(ylabel)
            axis.set_ylim(0, 1 if metric == "mean_precision" else .5)
            axis.set_xticks(range(settings["rounds"] + 1))
            axis.grid(alpha=.2)
        for axis in list(axes.flat)[len(settings["cutoffs"]):]:
            axis.set_visible(False)
        axes.flat[0].legend(fontsize=8)
        figure.suptitle(f"Corel-10K relevance feedback, {summary[0]['queries']} queries")
        figure.savefig(output / filename, dpi=170)
        plt.close(figure)


def compare_with_paper(summary, output, rounds):
    """Compare final scores with explicitly approximate readings of Figures 5-6."""
    if rounds != 9:
        return
    index = {(row["method"], row["iteration"], row["cutoff"]): row for row in summary}
    comparison = []
    with (ROOT / "references/cbir_paper_reference.csv").open(newline="", encoding="utf-8") as stream:
        for reference in csv.DictReader(stream):
            key = reference["method"], int(reference["iteration"]), int(reference["cutoff"])
            if key not in index:
                continue
            measured = index[key]
            comparison.append({"method": key[0], "iteration": key[1], "cutoff": key[2],
                               "reproduced_precision": measured["mean_precision"],
                               "paper_precision_approx": float(reference["mean_precision"]),
                               "precision_difference_pp": 100 * (measured["mean_precision"]
                                                                - float(reference["mean_precision"])),
                               "reproduced_sd": measured["std_precision"],
                               "paper_sd_approx": float(reference["std_precision"]),
                               "reference_uncertainty": float(reference["uncertainty"])})
    if not comparison:
        return
    write_csv(output / "paper_comparison.csv", comparison)
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    colors = plt.get_cmap("tab10")
    for method_index, method in enumerate(METHODS):
        rows = [row for row in comparison if row["method"] == method]
        if not rows:
            continue
        for axis, measured_field, paper_field in zip(
                axes, ["reproduced_precision", "reproduced_sd"],
                ["paper_precision_approx", "paper_sd_approx"]):
            axis.plot([row["cutoff"] for row in rows], [row[measured_field] for row in rows],
                      color=colors(method_index), marker="o", markersize=4, label=method)
            axis.plot([row["cutoff"] for row in rows], [row[paper_field] for row in rows],
                      color=colors(method_index), linestyle="--", alpha=.7)
            axis.set_xlabel("Retrieved images")
            axis.grid(alpha=.2)
    axes[0].set_ylabel("Mean precision")
    axes[1].set_ylabel("Precision SD")
    axes[0].legend(fontsize=8)
    figure.suptitle("Solid lines show Corel-10K results, dashed lines show approximate paper readings\n"
                   "Round 9 for feedback methods, round 0 for Euclidean")
    figure.savefig(output / "paper_comparison.png", dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        default=ROOT / "data/corel-10k-dataset-main/dataset")
    parser.add_argument("--output", type=Path, default=ROOT / "results/cbir")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "results/cache")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--queries", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--cutoffs", nargs="+", type=int, default=[20, 30, 40, 50, 60, 70])
    parser.add_argument("--feedback-pool", type=int, default=40)
    parser.add_argument("--feedback-per-class", type=int, default=5)
    parser.add_argument("--dimension", type=int, default=10)
    parser.add_argument("--k1", type=int, default=3)
    parser.add_argument("--k2", type=int, default=10)
    parser.add_argument("--bda-shrinkage", type=float, default=.1)
    parser.add_argument("--rank-tolerance", type=float, default=1e-10)
    parser.add_argument("--kernel-indices", nargs="+", type=int, default=list(range(21)))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.queries, args.rounds, args.feedback_pool, args.feedback_per_class,
           args.dimension, args.k1, args.k2, args.workers, *args.cutoffs) < 1:
        parser.error("Counts, dimensions, and neighborhood parameters must be positive.")
    if (args.seed < 0 or not 0 < args.bda_shrinkage < 1 or not 0 < args.rank_tolerance < 1
            or min(args.kernel_indices) < 0 or max(args.kernel_indices) > 20):
        parser.error("Seed, numerical settings, and kernel indices are outside their valid ranges.")
    settings = {name: getattr(args, name) for name in
                ["rounds", "feedback_pool", "feedback_per_class", "dimension", "k1", "k2",
                 "bda_shrinkage", "rank_tolerance"]}
    settings["cutoffs"] = sorted(set(args.cutoffs))
    output = args.output.resolve()
    if args.resume:
        if not (output / "run.json").is_file():
            parser.error("Resuming requires an existing run.json in the output directory.")
    else:
        try:
            output.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error("Choose a new --output directory or use --resume with the same experiment.")
    (output / "jobs").mkdir(exist_ok=True)
    start = perf_counter()
    cache = args.cache_dir.resolve() / "corel-features.npz"
    features, labels, paths, audit = load_corel_features(args.data_dir, cache, args.workers)
    if args.queries > len(features) or max(settings["cutoffs"]) > len(features) - 1 - args.rounds * args.feedback_per_class:
        parser.error("The query count or retrieval cutoffs exceed the available database size.")
    queries = np.random.default_rng(args.seed).choice(len(features), args.queries, replace=False)
    delta0 = float(np.sqrt(np.mean(features.var(axis=0))))
    if not np.isfinite(delta0) or delta0 <= 0:
        parser.error("The feature database must have positive finite variance.")
    jobs = []
    for method in METHODS:
        if method not in args.methods:
            continue
        for kernel_index in sorted(set(args.kernel_indices)) if method in ["KMBA", "KDBDA"] else [-1]:
            bandwidth = 0. if kernel_index == -1 else float(2 ** ((kernel_index - 10) / 2.5) * delta0)
            jobs.append({"name": method if kernel_index == -1 else f"{method}-n{kernel_index:02d}",
                         "method": method, "kernel_index": kernel_index, "bandwidth": bandwidth})
    configuration = {"source_signature": audit["source_signature"], "settings": settings,
                     "queries": queries.tolist(), "jobs": jobs}
    signature = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    elapsed_before = 0.
    if args.resume:
        previous = json.loads((output / "run.json").read_text(encoding="utf-8"))
        if previous["signature"] != signature:
            parser.error("Resume arguments, source images, or query selections differ from the saved run.")
        elapsed_before = previous["elapsed_seconds"]
    report = {"status": "running", "signature": signature, **configuration,
              "versions": {"python": platform.python_version(), "numpy": np.__version__,
                           "scipy": scipy.__version__, "pillow": PIL.__version__},
              "scope": "Adapted partial reproduction on the supplied Corel-10K.",
              "selection": "One width per kernel method maximizes final-round mean precision across all cutoffs and queries.",
              "delta0": delta0, "delta0_definition": "RMS of per-coordinate database population standard deviations.",
              "ranking": "Squared distance to the feedback-positive centroid in the fitted subspace.",
              "feedback": "Accumulate first five positives and negatives from the top 40 unlabelled images; use fewer when unavailable.",
              "retrieved": "Previously labelled positives followed by unseen ranking, following Tao et al. (2006), Section IV.",
              "query_policy": "Query is an initial positive and excluded from feedback candidates and precision.",
              "tie_breaking": "Original Euclidean distance, then deterministic database index.",
              "standard_deviation": "Population SD of per-query precision (ddof=0).",
              "workers": args.workers, "completed_jobs": [], "elapsed_seconds": elapsed_before}
    write_json(output / "run.json", report)
    write_json(output / "dataset_report.json", audit)
    write_json(output / "queries.json", [{"index": int(index), "path": paths[index],
                                         "label": int(labels[index])} for index in queries])
    try:
        distance_path = prepare_distances(features, args.cache_dir, audit["feature_sha256"])
        initializer = (cache, distance_path, labels, queries, settings)
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker,
                                 initargs=initializer) as executor:
            futures = {executor.submit(run_job, job, output, signature): job for job in jobs}
            for future in as_completed(futures):
                name = future.result()
                report["completed_jobs"].append(name)
                report["elapsed_seconds"] = elapsed_before + perf_counter() - start
                write_json(output / "run.json", report)
                print(f"Finished {name}; {len(report['completed_jobs'])}/{len(jobs)} jobs.", flush=True)
        summary, best = collect_results(output, jobs, len(queries), settings)
        plot_results(summary, output, settings)
        compare_with_paper(summary, output, settings["rounds"])
        report["selected_parameters"] = best
        report["status"] = "complete"
        for method in METHODS:
            final = [row for row in summary if row["method"] == method and row["iteration"] == args.rounds]
            if final:
                text = ", ".join(f"P@{row['cutoff']}={row['mean_precision']:.2%}" for row in final)
                print(f"{method}: {text}", flush=True)
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__} - {error}"
        raise
    finally:
        report["elapsed_seconds"] = elapsed_before + perf_counter() - start
        write_json(output / "run.json", report)
    print(f"Outputs saved to {output}", flush=True)


if __name__ == "__main__":
    main()
