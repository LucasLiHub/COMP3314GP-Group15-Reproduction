"""Full-gallery fitting and independent probe/rank selection for CASIA-B."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import numpy as np

from mfa.matrix_methods import MatrixDimensionError, iterate_dater, iterate_mmfa
from mfa.methods import Projection, TraceRatioProblem, fit_lda, fit_lpp, fit_mfa1, iterate_mfa2
from .evaluation import ProbeEvaluator, identify_recordings
from .experiment import (METHODS, MATRIX_METHODS, graph_problem, load_model, model_arrays,
                          parameter_jobs, plot_preprocessing, prepare_space, save_archive,
                          write_csv, write_json)
from .matrix_experiment import graph_is_feasible, matrix_problem


WORKER = {}
PARAMETERS = ["dimension", "k1", "k2", "lpp_neighbors", "iteration", "row_dimension", "column_dimension"]


def probe_key(record, rank):
    return (record[f"correct_rank{rank}"], *[-record[field] for field in PARAMETERS])


def configuration(job, dimension, iteration=0):
    return {"method": job["method"], "dimension": dimension, "k1": job.get("k1", 0),
            "k2": job.get("k2", 0), "lpp_neighbors": job.get("lpp_neighbors", 0),
            "iteration": iteration, "row_dimension": job.get("row_dimension", 0),
            "column_dimension": job.get("column_dimension", 0)}


def vector_candidates(job, gallery, space, args, skipped, traces):
    coordinates, pca = space["coordinates"], space["pca"]
    method = job["method"]
    if method == "LDA":
        model = fit_lda(coordinates, gallery.labels, pca, args.rank_tolerance)
    elif method == "LPP":
        model, _ = fit_lpp(coordinates, pca, job["lpp_neighbors"], rank_tolerance=args.rank_tolerance)
    else:
        if not graph_is_feasible(gallery, job["k1"], job["k2"]):
            skipped.append({**job, "reason": "The graph exceeds available gallery neighbors or pairs."})
            return
        within, between = graph_problem(space, gallery, job["k1"], job["k2"])
        model = (fit_mfa1(within, between, pca, args.rank_tolerance) if method == "MFA1"
                 else TraceRatioProblem.from_scatters(within, between, args.rank_tolerance))
    maximum = model.basis.shape[1] if method == "MFA2" else model.matrix.shape[1]
    for dimension in args.dimensions:
        if dimension > maximum:
            skipped.append({**job, "dimension": dimension, "reason": f"Available rank is {maximum}."})
            continue
        if method == "MFA2":
            for projection, diagnostics in iterate_mfa2(model, pca.mean, dimension, args.max_iterations,
                                                         args.seed, args.tolerance):
                settings = configuration(job, dimension, diagnostics["iteration"])
                traces.append({**settings, **diagnostics})
                yield projection, settings
        else:
            yield model, configuration(job, dimension)


def matrix_candidates(job, gallery, args, problem, skipped, traces):
    rows, columns = job["row_dimension"], job["column_dimension"]
    if job["method"] == "MMFA" and not graph_is_feasible(gallery, job["k1"], job["k2"]):
        skipped.append({**job, "completed_iterations": 0,
                        "reason": "The graph exceeds available gallery neighbors or pairs."})
        return
    if job["method"] == "MMFA" and problem is None:
        problem = matrix_problem(gallery, job["k1"], job["k2"])
    iterator = (iterate_dater(gallery.images, gallery.labels, rows, columns,
                              args.max_iterations, args.rank_tolerance) if job["method"] == "DATER"
                else iterate_mmfa(problem, rows, columns, args.max_iterations, args.rank_tolerance))
    completed = 0
    try:
        for model, diagnostics in iterator:
            completed = diagnostics["iteration"]
            settings = configuration(job, rows * columns, completed)
            traces.append({**settings, **diagnostics})
            yield model, settings
    except MatrixDimensionError as error:
        skipped.append({**job, "completed_iterations": completed, "failed_iteration": completed + 1,
                        "reason": str(error)})


def read_job(path, job, signature):
    with np.load(path, allow_pickle=False) as saved:
        result = json.loads(str(saved["result"]))
        if str(saved["signature"]) != signature or result["job"] != job:
            raise ValueError(f"Probe-search checkpoint mismatch for {job['name']}.")
    return result


def fit_probe_job(job, gallery, evaluator, args, signature, path, space=None, problem=None):
    if path.is_file():
        return read_job(path, job, signature)
    records, skipped, traces, best, models = [], [], [], {}, {}
    rechecks = 0
    if job["method"] == "Euclidean":
        candidates = [(None, configuration(job, gallery.features.shape[1]))]
    elif job["method"] in MATRIX_METHODS:
        candidates = matrix_candidates(job, gallery, args, problem, skipped, traces)
    else:
        candidates = vector_candidates(job, gallery, space, args, skipped, traces)
    if space is None:
        gallery_input, probe_input = gallery.features, evaluator.features
    else:
        gallery_input = space["coordinates"]
        probe_input = (evaluator.features - space["mean"]) @ space["basis"]
    for model, settings in candidates:
        dimension = settings["dimension"]
        gallery_features = gallery_input if model is None else model.transform(gallery_input, dimension)
        probe_features = probe_input if model is None else model.transform(probe_input, dimension)
        metrics, exact_rechecks = evaluator.score_features(gallery_features, probe_features)
        rechecks += exact_rechecks
        model_id = f"d{dimension}_i{settings['iteration']}"
        improved = False
        for condition, values in metrics.items():
            record = {**settings, "probe": condition, **values, "job_name": job["name"], "model_id": model_id}
            records.append(record)
            for rank in [1, 5]:
                key = f"{condition}-rank{rank}"
                if key not in best or probe_key(record, rank) > probe_key(best[key], rank):
                    best[key] = record
                    improved = True
        if improved and model is not None:
            if space is None:
                original = model
            else:
                original = Projection(space["mean"] + space["basis"] @ model.mean,
                                      space["basis"] @ model.matrix[:, :dimension])
            models[model_id] = model_arrays(original)
            retained = {record["model_id"] for record in best.values()}
            models = {name: arrays for name, arrays in models.items() if name in retained}
    arrays = {f"{name}__{field}": value for name, values in models.items() for field, value in values.items()}
    result = {"job": job, "records": records, "best": best, "skipped": skipped, "traces": traces,
              "training_cycles": len(gallery.images), "training_recordings": len(np.unique(gallery.sequence_ids)),
              "exact_cutoff_rechecks": rechecks}
    save_archive(path, signature=signature, result=json.dumps(result), **arrays)
    return result


def initialize_worker(gallery, probes, args):
    WORKER.update(gallery=gallery, evaluator=ProbeEvaluator(gallery, probes), args=args,
                  problem_key=None, problem=None)


def execute_matrix_job(job, output, signature):
    path = Path(output) / "jobs" / f"{job['name']}.npz"
    gallery, args = WORKER["gallery"], WORKER["args"]
    if path.is_file():
        return read_job(path, job, signature)
    problem = None
    if job["method"] == "MMFA" and graph_is_feasible(gallery, job["k1"], job["k2"]):
        key = job["k1"], job["k2"]
        if WORKER["problem_key"] != key:
            WORKER["problem"] = matrix_problem(gallery, *key)
            WORKER["problem_key"] = key
        problem = WORKER["problem"]
    return fit_probe_job(job, gallery, WORKER["evaluator"], args, signature, path, problem=problem)


def selected_model(output, choice, signature):
    if choice["method"] == "Euclidean":
        return None
    with np.load(output / "jobs" / f"{choice['job_name']}.npz", allow_pickle=False) as saved:
        if str(saved["signature"]) != signature:
            raise ValueError("A selected model belongs to another experiment.")
        prefix = choice["model_id"] + "__"
        arrays = {name[len(prefix):]: saved[name].copy() for name in saved.files if name.startswith(prefix)}
    return load_model(arrays)


def run_probe_search(splits, audit, args, output, report):
    gallery = splits["Gallery"]
    probes = [splits[name] for name in ["NM", "BG", "CL"]]
    evaluator = ProbeEvaluator(gallery, probes)
    signature, jobs = report["signature"], parameter_jobs(args)
    results, space = {}, None
    report["training_cycles"] = len(gallery.images)
    report["training_recordings"] = len(np.unique(gallery.sequence_ids))
    for job in jobs:
        if job["method"] in MATRIX_METHODS:
            continue
        path = output / "jobs" / f"{job['name']}.npz"
        if job["method"] != "Euclidean" and not path.is_file() and space is None:
            space = prepare_space(gallery, args.rank_tolerance)
        results[job["name"]] = fit_probe_job(
            job, gallery, evaluator, args, signature, path,
            None if job["method"] == "Euclidean" else space)
        report["completed_jobs"] = list(results)
        write_json(output / "run.json", report)
        print(f"Scored full-gallery {job['name']} on NM, BG, and CL.", flush=True)
    space = None
    pending = []
    for job in jobs:
        if job["method"] not in MATRIX_METHODS:
            continue
        path = output / "jobs" / f"{job['name']}.npz"
        if path.is_file():
            results[job["name"]] = read_job(path, job, signature)
        else:
            pending.append(job)
    if pending:
        with ProcessPoolExecutor(max_workers=args.search_workers, initializer=initialize_worker,
                                 initargs=(gallery, probes, args)) as executor:
            futures = {executor.submit(execute_matrix_job, job, output, signature): job for job in pending}
            for future in as_completed(futures):
                job = futures[future]
                results[job["name"]] = future.result()
                if len(results) % 20 == 0 or len(results) == len(jobs):
                    report["completed_jobs"] = [candidate["name"] for candidate in jobs if candidate["name"] in results]
                    write_json(output / "run.json", report)
                    print(f"Scored {len(results)}/{len(jobs)} full-gallery jobs on all probes.", flush=True)
    report["completed_jobs"] = [job["name"] for job in jobs]
    records = [row for job in jobs for row in results[job["name"]]["records"]]
    selected = {}
    for method in args.methods:
        selected[method] = {}
        for condition in ["NM", "BG", "CL"]:
            candidates = [row for row in records if row["method"] == method and row["probe"] == condition]
            if not candidates:
                raise ValueError(f"No feasible probe-search configuration for {method}.")
            selected[method][condition] = {f"rank{rank}": max(candidates, key=lambda row: probe_key(row, rank))
                                            for rank in [1, 5]}
    write_csv(output / "candidate_scores.csv", records)
    write_json(output / "selected_parameters.json", selected)
    write_csv(output / "selected_parameters.csv", [
        {"selection_rank": rank, **selected[method][condition][f"rank{rank}"]}
        for method in args.methods for condition in ["NM", "BG", "CL"] for rank in [1, 5]])
    write_json(output / "skipped_configurations.json", [item for job in jobs for item in results[job["name"]]["skipped"]])
    for filename, methods in [("trace_ratio.csv", ["MFA2"]), ("matrix_iterations.csv", MATRIX_METHODS)]:
        traces = [row for job in jobs if job["method"] in methods for row in results[job["name"]]["traces"]]
        if traces:
            write_csv(output / filename, traces)
    summary, predictions = export_results(gallery, probes, selected, output, signature)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "per_sequence_predictions.csv", predictions)
    report.update(candidate_configurations=len(records) // len(probes), probe_score_rows=len(records),
                  selected_parameters=selected, exact_cutoff_rechecks=sum(result["exact_cutoff_rechecks"] for result in results.values()))
    plot_probe_results(records, selected, args, output)
    plot_preprocessing(splits, audit, output)
    for row in summary:
        if row["probe"] == "ALL":
            print(f"{row['method']} probe-selected Rank-1 {row['rank1']:.2%}, Rank-5 {row['rank5']:.2%}.", flush=True)
    return summary


def export_results(gallery, probes, selected, output, signature):
    summary, predictions = [], []
    for method, conditions in selected.items():
        for probe in probes:
            row = {"method": method, "probe": probe.name, "sequences": len(np.unique(probe.sequence_ids))}
            for rank in [1, 5]:
                choice = conditions[probe.name][f"rank{rank}"]
                model = selected_model(output, choice, signature)
                gallery_features = gallery.features if model is None else model.transform(gallery.features)
                probe_features = probe.features if model is None else model.transform(probe.features)
                metrics, per_recording, distances = identify_recordings(gallery_features, gallery, probe_features, probe)
                if metrics[f"correct_rank{rank}"] != choice[f"correct_rank{rank}"]:
                    raise ValueError("Direct-distance export disagrees with the selected search score.")
                row[f"correct_rank{rank}"], row[f"rank{rank}"] = metrics[f"correct_rank{rank}"], metrics[f"rank{rank}"]
                for field in PARAMETERS:
                    row[f"rank{rank}_{field}"] = choice[field]
                name = f"{method}-{probe.name}-rank{rank}"
                if model is not None:
                    save_archive(output / "models" / f"{name}.npz", signature=signature,
                                 choice=json.dumps(choice), **model_arrays(model))
                save_archive(output / "distances" / f"{name}.npz", signature=signature, distances=distances,
                             gallery_ids=np.unique(gallery.labels), sequence_ids=np.asarray([item["sequence_id"] for item in per_recording]))
                predictions.extend({"method": method, "probe": probe.name, "selection_rank": rank,
                                    "job_name": choice["job_name"], "model_id": choice["model_id"], **item}
                                   for item in per_recording)
            summary.append(row)
        pooled = {"method": method, "probe": "ALL", "sequences": sum(row["sequences"] for row in summary if row["method"] == method)}
        for rank in [1, 5]:
            pooled[f"correct_rank{rank}"] = sum(row[f"correct_rank{rank}"] for row in summary if row["method"] == method)
            pooled[f"rank{rank}"] = pooled[f"correct_rank{rank}"] / pooled["sequences"]
            for field in PARAMETERS:
                pooled[f"rank{rank}_{field}"] = ""
        summary.append(pooled)
    return summary, predictions


def plot_probe_results(records, selected, args, output):
    import matplotlib.pyplot as plt

    methods = [method for method in METHODS if method in selected]
    figure, axes = plt.subplots(1, 2, figsize=(14, 4.5), layout="constrained")
    for axis, rank in zip(axes, [1, 5]):
        for offset, condition in zip([-.25, 0, .25], ["NM", "BG", "CL"]):
            values = [100 * selected[method][condition][f"rank{rank}"][f"rank{rank}"] for method in methods]
            axis.bar(np.arange(len(methods)) + offset, values, width=.24, label=condition)
        axis.set_xticks(range(len(methods)), methods)
        axis.set_ylim(0, 100)
        axis.set_ylabel(f"Probe-selected Rank-{rank} (%)")
        axis.grid(axis="y", alpha=.2)
    axes[0].legend()
    figure.suptitle("CASIA-B 90 degrees, independent selection per probe and reported rank")
    figure.savefig(output / "accuracy.png", dpi=170)
    plt.close(figure)
    vector_methods = [method for method in methods if method != "Euclidean" and method not in MATRIX_METHODS]
    if vector_methods:
        figure, axes = plt.subplots(3, 2, figsize=(12, 10), layout="constrained")
        for row, condition in enumerate(["NM", "BG", "CL"]):
            for column, rank in enumerate([1, 5]):
                axis = axes[row, column]
                for method in vector_methods:
                    candidates = [record for record in records
                                  if record["method"] == method and record["probe"] == condition]
                    dimensions = sorted({record["dimension"] for record in candidates})
                    values = [100 * max(record[f"rank{rank}"] for record in candidates
                                        if record["dimension"] == dimension) for dimension in dimensions]
                    axis.plot(dimensions, values, marker="o", label=method)
                axis.set_title(f"{condition}, Rank-{rank}")
                axis.set_xlabel("Output dimension")
                axis.set_ylabel("Probe-selected accuracy (%)")
                axis.set_ylim(0, 100)
                axis.grid(alpha=.2)
        axes[0, 0].legend()
        figure.suptitle("Best probe score at each vector output dimension")
        figure.savefig(output / "dimension_curves.png", dpi=170)
        plt.close(figure)
    profiles = []
    for rank in [1, 5]:
        matrix_methods = [method for method in MATRIX_METHODS if method in selected]
        if not matrix_methods:
            continue
        figure, axes = plt.subplots(3, len(matrix_methods), figsize=(10 * len(matrix_methods), 12),
                                    squeeze=False, layout="constrained")
        colormap = plt.get_cmap("viridis").copy()
        colormap.set_bad("#d9d9d9")
        for row, condition in enumerate(["NM", "BG", "CL"]):
            for column, method in enumerate(matrix_methods):
                axis = axes[row, column]
                by_size = {}
                for record in records:
                    if record["method"] != method or record["probe"] != condition:
                        continue
                    key = record["row_dimension"], record["column_dimension"]
                    if key not in by_size or probe_key(record, rank) > probe_key(by_size[key], rank):
                        by_size[key] = record
                values = np.full((len(args.row_dimensions), len(args.column_dimensions)), np.nan)
                for (height, width), record in by_size.items():
                    values[args.row_dimensions.index(height), args.column_dimensions.index(width)] = 100 * record[f"rank{rank}"]
                    profiles.append({"selection_rank": rank, **record})
                picture = axis.imshow(values, origin="lower", aspect="auto", cmap=colormap, vmin=0, vmax=100)
                axis.set_xticks(range(len(args.column_dimensions)), args.column_dimensions, fontsize=7)
                axis.set_yticks(range(len(args.row_dimensions)), args.row_dimensions, fontsize=8)
                axis.set_xlabel("Column output dimension")
                axis.set_ylabel("Row output dimension")
                axis.set_title(f"{method}, {condition}, Rank-{rank}")
                choice = selected[method][condition][f"rank{rank}"]
                axis.plot(args.column_dimensions.index(choice["column_dimension"]),
                          args.row_dimensions.index(choice["row_dimension"]), marker="s", markersize=10,
                          markerfacecolor="none", markeredgecolor="red", markeredgewidth=2)
                figure.colorbar(picture, ax=axis, shrink=.8, label="Probe-selected accuracy (%)")
        figure.suptitle(f"Best Rank-{rank} per matrix size, selected settings marked in red")
        figure.savefig(output / f"matrix_rank{rank}.png", dpi=170)
        plt.close(figure)
    if profiles:
        write_csv(output / "matrix_dimension_profile.csv", profiles)
