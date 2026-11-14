"""Reproduce the paper's relevance-feedback experiments on Corel-10K."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import platform
from time import perf_counter

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import PIL
import scipy

from mfa.cbir_data import load_corel_features
from mfa.cbir_evaluation import initialize_worker, prepare_distances, run_job


METHODS = ["Euclidean", "BDA", "MBA", "KDBDA", "KMBA"]


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_parameter_jobs(methods, dimensions, k1_values, k2_values, kernel_indices, delta0):
    """Construct canonical jobs using the parameters relevant to each method."""
    jobs = []
    for method in METHODS:
        if method not in methods:
            continue
        if method == "Euclidean":
            jobs.append({"name": method, "method": method, "kernel_index": -1, "bandwidth": 0.})
            continue
        graph_parameters = list(product(k1_values, k2_values)) if method in ["MBA", "KMBA"] else [(None, None)]
        indices = kernel_indices if method in ["KMBA", "KDBDA"] else [-1]
        for dimension, (k1, k2), kernel_index in product(dimensions, graph_parameters, indices):
            name = f"{method}-d{dimension}"
            job = {"name": name, "method": method, "dimension": dimension,
                   "kernel_index": kernel_index,
                   "bandwidth": 0. if kernel_index == -1 else float(2 ** ((kernel_index - 10) / 2.5) * delta0)}
            if k1 is not None:
                job.update(k1=k1, k2=k2)
                name += f"-k1-{k1}-k2-{k2}"
            if kernel_index != -1:
                name += f"-n{kernel_index:02d}"
            job["name"] = name
            jobs.append(job)
    return jobs


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect_results(output, jobs, query_count, settings):
    """Select one complete job per method using final-round mean precision."""
    candidates, parameter_scores, arrays = [], [], {}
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
        parameters = {"job_name": job["name"], "method": job["method"],
                      "dimension": job.get("dimension", settings.get("dimension", ""))
                      if job["method"] != "Euclidean" else "",
                      "k1": job.get("k1", settings.get("k1", ""))
                      if job["method"] in ["MBA", "KMBA"] else "",
                      "k2": job.get("k2", settings.get("k2", ""))
                      if job["method"] in ["MBA", "KMBA"] else "",
                      "kernel_index": job["kernel_index"], "bandwidth": job["bandwidth"]}
        parameter_score = {**parameters, "queries": query_count,
                           "mean_final_precision": float((correct[:, -1] / cutoffs).mean())}
        for index, cutoff in enumerate(cutoffs):
            parameter_score[f"precision_at_{cutoff}"] = float(means[-1, index])
            parameter_score[f"sd_at_{cutoff}"] = float(deviations[-1, index])
        parameter_scores.append(parameter_score)
        for iteration in range(settings["rounds"] + 1):
            for index, cutoff in enumerate(cutoffs):
                candidates.append({**parameters, "iteration": iteration,
                                   "cutoff": int(cutoff), "queries": query_count,
                                   "mean_precision": float(means[iteration, index]),
                                   "std_precision": float(deviations[iteration, index])})
    best = {}
    for job in jobs:
        score = float((arrays[job["name"]][:, -1] / cutoffs).mean())
        if job["method"] not in best or score > best[job["method"]]["selection_score"]:
            best[job["method"]] = {**job, "selection_score": score}
    summary = [row for row in candidates if row["job_name"] == best[row["method"]]["name"]]
    parameter_scores.sort(key=lambda row: (METHODS.index(row["method"]), -row["mean_final_precision"]))
    write_csv(output / "parameter_scores.csv", parameter_scores)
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


def plot_parameter_grid(output, best, search):
    """Show the complete graph-parameter grids at the final selected widths."""
    methods = [method for method in ["MBA", "KMBA"] if method in best]
    if not methods:
        return
    with (output / "parameter_scores.csv").open(newline="", encoding="utf-8") as stream:
        scores = list(csv.DictReader(stream))
    selected = [row for row in scores if row["method"] in methods and
                int(row["kernel_index"]) == best[row["method"]]["kernel_index"]]
    values_by_job = {(row["method"], int(row["dimension"]), int(row["k1"]), int(row["k2"])):
                     100 * float(row["mean_final_precision"]) for row in selected}
    lower, upper = min(values_by_job.values()), max(values_by_job.values())
    dimensions, k1_values, k2_values = search["dimensions"], search["k1"], search["k2"]
    figure, axes = plt.subplots(len(methods), len(k1_values),
                                figsize=(4.6 * len(k1_values), 3.8 * len(methods)),
                                squeeze=False, layout="constrained")
    for method_index, method in enumerate(methods):
        chosen = best[method]
        for graph_index, k1 in enumerate(k1_values):
            axis = axes[method_index, graph_index]
            values = np.array([[values_by_job[method, dimension, k1, k2] for k2 in k2_values]
                               for dimension in dimensions])
            picture = axis.imshow(values, origin="lower", aspect="auto", cmap="viridis",
                                  vmin=lower, vmax=upper)
            axis.set_xticks(range(len(k2_values)), k2_values)
            axis.set_yticks(range(len(dimensions)), dimensions)
            axis.set_xlabel("Margin pairs k2")
            axis.set_ylabel("Requested dimension d")
            kernel_label = f", n={chosen['kernel_index']}" if chosen["kernel_index"] >= 0 else ""
            axis.set_title(f"{method}, k1={k1}{kernel_label}")
            for row, dimension in enumerate(dimensions):
                for column, k2 in enumerate(k2_values):
                    red, green, blue, _ = picture.cmap(picture.norm(values[row, column]))
                    luminance = .2126 * red + .7152 * green + .0722 * blue
                    axis.text(column, row, f"{values[row, column]:.1f}", ha="center", va="center",
                              color="white" if luminance < .5 else "black", fontsize=8)
                    if (dimension, k1, k2) == (chosen["dimension"], chosen["k1"], chosen["k2"]):
                        axis.add_patch(Rectangle((column - .5, row - .5), 1, 1,
                                                 fill=False, edgecolor="red", linewidth=2.2))
    figure.colorbar(picture, ax=axes.ravel().tolist(), label="Mean final precision (%)", shrink=.85)
    figure.suptitle("Structural parameter grids at the selected kernel widths\n"
                   "Red outlines mark the selected settings")
    figure.savefig(output / "parameter_grid.png", dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        default=ROOT / "data/corel-10k-dataset-main/dataset")
    parser.add_argument("--output", type=Path)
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
    parser.add_argument("--tune", action="store_true",
                        help="Alternate structural parameter grids and kernel sweeps until the best settings stabilize.")
    parser.add_argument("--dimensions", nargs="+", type=int,
                        help="Output dimensions for tuning. Defaults to 2, 5, 10, 20, 30.")
    parser.add_argument("--k1-grid", nargs="+", type=int,
                        help="MBA/KMBA positive-neighbor counts. Defaults to 1, 3, 5.")
    parser.add_argument("--k2-grid", nargs="+", type=int,
                        help="MBA/KMBA margin-pair counts. Defaults to 5, 10, 25, 50, 100.")
    parser.add_argument("--bda-shrinkage", type=float, default=.1)
    parser.add_argument("--rank-tolerance", type=float, default=1e-10)
    parser.add_argument("--kernel-indices", nargs="+", type=int, default=list(range(21)))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.tune = args.tune or any([args.dimensions, args.k1_grid, args.k2_grid])
    dimensions = sorted(set(args.dimensions or [2, 5, 10, 20, 30]))
    k1_values = sorted(set(args.k1_grid or [1, 3, 5]))
    k2_values = sorted(set(args.k2_grid or [5, 10, 25, 50, 100]))
    if min(args.queries, args.rounds, args.feedback_pool, args.feedback_per_class,
           args.dimension, args.k1, args.k2, args.workers, *args.cutoffs,
           *dimensions, *k1_values, *k2_values) < 1:
        parser.error("Counts, dimensions, and neighborhood parameters must be positive.")
    if (args.seed < 0 or not 0 < args.bda_shrinkage < 1 or not 0 < args.rank_tolerance < 1
            or min(args.kernel_indices) < 0 or max(args.kernel_indices) > 20):
        parser.error("Seed, numerical settings, and kernel indices are outside their valid ranges.")
    settings = {name: getattr(args, name) for name in
                ["rounds", "feedback_pool", "feedback_per_class", "dimension", "k1", "k2",
                 "bda_shrinkage", "rank_tolerance"]}
    settings["cutoffs"] = sorted(set(args.cutoffs))
    default_output = ROOT / "results" / ("cbir-tuned" if args.tune else "cbir")
    output = (args.output or default_output).resolve()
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
    kernel_indices = sorted(set(args.kernel_indices))
    search = None
    if args.tune:
        seed_dimension = args.dimension if args.dimension in dimensions else dimensions[0]
        seed_k1 = args.k1 if args.k1 in k1_values else k1_values[0]
        seed_k2 = args.k2 if args.k2 in k2_values else k2_values[0]
        search = {"protocol": "Alternating structural-grid and kernel sweeps until the selected jobs stabilize.",
                  "dimensions": dimensions, "k1": k1_values, "k2": k2_values,
                  "kernel_indices": kernel_indices,
                  "seed": {"dimension": seed_dimension, "k1": seed_k1, "k2": seed_k2},
                  "fitting_sources": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                      for name in ["mfa/cbir_data.py", "mfa/cbir_methods.py",
                                                   "mfa/cbir_evaluation.py", "mfa/methods.py"]}}
        jobs = build_parameter_jobs(args.methods, [seed_dimension], [seed_k1], [seed_k2],
                                    kernel_indices, delta0)
    else:
        jobs = []
        for method in METHODS:
            if method not in args.methods:
                continue
            for kernel_index in kernel_indices if method in ["KMBA", "KDBDA"] else [-1]:
                bandwidth = 0. if kernel_index == -1 else float(2 ** ((kernel_index - 10) / 2.5) * delta0)
                jobs.append({"name": method if kernel_index == -1 else f"{method}-n{kernel_index:02d}",
                             "method": method, "kernel_index": kernel_index, "bandwidth": bandwidth})
    configuration = {"source_signature": audit["source_signature"], "settings": settings,
                     "queries": queries.tolist(), "jobs": jobs}
    if search is not None:
        configuration["search"] = search
    signature = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    elapsed_before = 0.
    previous_passes = 0
    phases = []
    if args.resume:
        previous = json.loads((output / "run.json").read_text(encoding="utf-8"))
        if previous["signature"] != signature:
            parser.error("Resume arguments, fitting code, source images, or queries differ from the saved run.")
        elapsed_before = previous["elapsed_seconds"]
        if args.tune:
            jobs = previous["jobs"]
            phases = previous.get("search_phases", [])
            previous_passes = previous.get("search_passes", 0)
    elif args.tune:
        phases = [{"kind": "seed", "jobs": [job["name"] for job in jobs], "status": "running"}]
    report = {"status": "running", "signature": signature, **configuration, "jobs": jobs,
              "versions": {"python": platform.python_version(), "numpy": np.__version__,
                           "scipy": scipy.__version__, "pillow": PIL.__version__},
              "scope": "Adapted partial reproduction on the supplied Corel-10K.",
              "selection": "One evaluated setting per method maximizes final-round mean precision across all cutoffs and queries.",
              "selection_ties": "The first recorded job wins an exact objective tie.",
              "parameter_application": "Job-level dimension, k1, and k2 override the scalar session defaults.",
              "delta0": delta0, "delta0_definition": "RMS of per-coordinate database population standard deviations.",
              "ranking": "Squared distance to the feedback-positive centroid in the fitted subspace.",
              "feedback": "Accumulate first five positives and negatives from the top 40 unlabelled images; use fewer when unavailable.",
              "retrieved": "Previously labelled positives followed by unseen ranking, following Tao et al. (2006), Section IV.",
              "query_policy": "Query is an initial positive and excluded from feedback candidates and precision.",
              "tie_breaking": "Original Euclidean distance, then deterministic database index.",
              "standard_deviation": "Population SD of per-query precision (ddof=0).",
              "workers": args.workers, "completed_jobs": [], "elapsed_seconds": elapsed_before}
    if args.tune:
        report["search_phases"] = phases
    write_json(output / "run.json", report)
    write_json(output / "dataset_report.json", audit)
    write_json(output / "queries.json", [{"index": int(index), "path": paths[index],
                                         "label": int(labels[index])} for index in queries])
    try:
        distance_path = prepare_distances(features, args.cache_dir, audit["feature_sha256"])
        initializer = (cache, distance_path, labels, queries, settings)

        def execute_jobs(pending):
            with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker,
                                     initargs=initializer) as executor:
                futures = [executor.submit(run_job, job, output, signature) for job in pending]
                for future in as_completed(futures):
                    name = future.result()
                    report["completed_jobs"].append(name)
                    report["elapsed_seconds"] = elapsed_before + perf_counter() - start
                    write_json(output / "run.json", report)
                    print(f"Finished {name}, {len(report['completed_jobs'])}/{len(jobs)} jobs.", flush=True)

        execute_jobs(jobs)
        for phase in phases:
            phase["status"] = "complete"
        known_jobs = {job["name"]: job for job in jobs}

        def evaluate_new_jobs(proposed, kind):
            pending = []
            for job in proposed:
                if job["name"] in known_jobs:
                    if known_jobs[job["name"]] != job:
                        raise ValueError("A canonical job name has conflicting parameter settings.")
                    continue
                known_jobs[job["name"]] = job
                pending.append(job)
            if not pending:
                return 0
            jobs.extend(pending)
            phase = {"kind": kind, "jobs": [job["name"] for job in pending], "status": "running"}
            phases.append(phase)
            write_json(output / "run.json", report)
            print(f"Starting {kind} with {len(pending)} new parameter settings.", flush=True)
            execute_jobs(pending)
            phase["status"] = "complete"
            write_json(output / "run.json", report)
            return len(pending)

        if args.tune:
            search_pass = previous_passes
            while True:
                _, best = collect_results(output, jobs, len(queries), settings)
                before = {method: job["name"] for method, job in best.items()}
                structural_jobs = []
                for method, chosen in best.items():
                    structural_jobs.extend(build_parameter_jobs(
                        [method], dimensions, k1_values, k2_values, [chosen["kernel_index"]], delta0))
                added_structure = evaluate_new_jobs(structural_jobs, "structural-grid")
                _, best = collect_results(output, jobs, len(queries), settings)
                kernel_jobs = []
                for method in ["KDBDA", "KMBA"]:
                    if method in best:
                        chosen = best[method]
                        kernel_jobs.extend(build_parameter_jobs(
                            [method], [chosen["dimension"]], [chosen.get("k1", args.k1)],
                            [chosen.get("k2", args.k2)], kernel_indices, delta0))
                added_kernel = evaluate_new_jobs(kernel_jobs, "kernel-grid")
                _, best = collect_results(output, jobs, len(queries), settings)
                search_pass += 1
                report["search_passes"] = search_pass
                report["selected_parameters"] = best
                write_json(output / "run.json", report)
                after = {method: job["name"] for method, job in best.items()}
                if before == after or added_structure + added_kernel == 0:
                    report["search_converged"] = True
                    break
        summary, best = collect_results(output, jobs, len(queries), settings)
        plot_results(summary, output, settings)
        if args.tune:
            plot_parameter_grid(output, best, search)
        compare_with_paper(summary, output, settings["rounds"])
        report["selected_parameters"] = best
        report["evaluated_settings"] = len(jobs)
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
