"""Parallel CASIA-B validation grids for the shared DATER/MMFA algorithms."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import numpy as np

from mfa.matrix_methods import (MatrixDimensionError, MatrixGraphProblem, iterate_dater, iterate_mmfa)
from mfa.methods import build_graphs
from .evaluation import identify_recordings
from .experiment import model_arrays, save_archive, selection_key, write_csv, write_json


WORKER = {}


def graph_is_feasible(gallery, k1, k2):
    counts = np.unique(gallery.labels, return_counts=True)[1]
    pairs = min(int(count * (len(gallery.labels) - count)) for count in counts)
    return k1 < counts.min() and k2 <= pairs


def matrix_problem(gallery, k1, k2):
    intrinsic, penalty = build_graphs(gallery.features, gallery.labels, k1, k2)
    return MatrixGraphProblem.from_graphs(gallery.images, intrinsic, penalty)


def validate_matrix_job(job, gallery, validation, max_iterations, rank_tolerance,
                        signature, path, problem=None):
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            result = json.loads(str(saved["result"]))
            if str(saved["signature"]) != signature or result["job"] != job:
                raise ValueError(f"Checkpoint signature or setting mismatch for {job['name']}.")
            return result
    configuration = {"method": job["method"],
                     "dimension": job["row_dimension"] * job["column_dimension"],
                     "k1": job["k1"], "k2": job["k2"], "lpp_neighbors": 0,
                     "iteration": 0, "row_dimension": job["row_dimension"],
                     "column_dimension": job["column_dimension"]}
    records, iterations, skipped = [], [], []
    best, best_model = None, None
    feasible = job["method"] == "DATER" or graph_is_feasible(gallery, job["k1"], job["k2"])
    if not feasible:
        skipped.append({**configuration, "completed_iterations": 0,
                        "reason": "The graph exceeds available training neighbors or pairs."})
    else:
        rows, columns = job["row_dimension"], job["column_dimension"]
        if job["method"] == "DATER":
            iterator = iterate_dater(gallery.images, gallery.labels, rows, columns,
                                     max_iterations, rank_tolerance)
        else:
            if problem is None:
                problem = matrix_problem(gallery, job["k1"], job["k2"])
            iterator = iterate_mmfa(problem, rows, columns, max_iterations, rank_tolerance)
        try:
            for model, diagnostics in iterator:
                metrics, _, _ = identify_recordings(model.transform(gallery.features), gallery,
                                                    model.transform(validation.features), validation)
                record = {**configuration, "iteration": diagnostics["iteration"], **metrics}
                records.append(record)
                iterations.append({**configuration, **diagnostics})
                if best is None or selection_key(record) > selection_key(best):
                    best, best_model = record, model
        except MatrixDimensionError as error:
            skipped.append({**configuration, "iteration": len(records) + 1,
                            "completed_iterations": len(records), "reason": str(error)})
    arrays = ({"mean": np.empty((0, 0)), "rows": np.empty((0, 0)), "columns": np.empty((0, 0))}
              if best_model is None else model_arrays(best_model))
    result = {"job": job, "records": records, "traces": [], "matrix_iterations": iterations,
              "skipped": skipped, "best": best}
    save_archive(path, signature=signature, result=json.dumps(result), **arrays)
    return result


def initialize_worker(gallery, validation, max_iterations, rank_tolerance):
    WORKER.update(gallery=gallery, validation=validation, max_iterations=max_iterations,
                  rank_tolerance=rank_tolerance, problems={})


def execute_job(job, output, signature):
    path = Path(output) / "jobs" / f"{job['name']}.npz"
    gallery = WORKER["gallery"]
    problem = None
    if (not path.is_file() and job["method"] == "MMFA" and
            graph_is_feasible(gallery, job["k1"], job["k2"])):
        key = job["k1"], job["k2"]
        if key not in WORKER["problems"]:
            WORKER["problems"][key] = matrix_problem(gallery, *key)
        problem = WORKER["problems"][key]
    return validate_matrix_job(job, gallery, WORKER["validation"], WORKER["max_iterations"],
                                WORKER["rank_tolerance"], signature, path, problem)


def run_matrix_search(jobs, gallery, validation, args, output, report):
    results, pending = {}, []
    for job in jobs:
        path = output / "jobs" / f"{job['name']}.npz"
        if path.is_file():
            results[job["name"]] = validate_matrix_job(
                job, gallery, validation, args.max_iterations, args.rank_tolerance,
                report["signature"], path)
        else:
            pending.append(job)
    previous = list(report.get("completed_validation_jobs", []))
    if pending:
        with ProcessPoolExecutor(max_workers=args.search_workers, initializer=initialize_worker,
                                 initargs=(gallery, validation, args.max_iterations, args.rank_tolerance)) as executor:
            futures = {executor.submit(execute_job, job, output, report["signature"]): job for job in pending}
            for future in as_completed(futures):
                job = futures[future]
                results[job["name"]] = future.result()
                completed = len(results)
                if completed % 20 == 0 or completed == len(jobs):
                    print(f"Completed {completed}/{len(jobs)} DATER/MMFA size-and-graph jobs.", flush=True)
                    report["completed_validation_jobs"] = previous + [
                        candidate["name"] for candidate in jobs if candidate["name"] in results]
                    write_json(output / "run.json", report)
    report["completed_validation_jobs"] = previous + [job["name"] for job in jobs]
    write_json(output / "run.json", report)
    return [results[job["name"]] for job in jobs]


def fit_selected_matrix(choice, gallery, args):
    rows, columns = choice["row_dimension"], choice["column_dimension"]
    if choice["method"] == "DATER":
        iterator = iterate_dater(gallery.images, gallery.labels, rows, columns,
                                 choice["iteration"], args.rank_tolerance)
    else:
        problem = matrix_problem(gallery, choice["k1"], choice["k2"])
        iterator = iterate_mmfa(problem, rows, columns, choice["iteration"], args.rank_tolerance)
    for model, diagnostics in iterator:
        pass
    return model, {"row_dimension": rows, "column_dimension": columns,
                   "iteration": diagnostics, "training_cycles": len(gallery.images)}


def plot_matrix_search(records, selected, args, output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    methods = [method for method in ["DATER", "MMFA"] if method in selected]
    best_by_size = {}
    for record in records:
        if record["method"] not in methods:
            continue
        key = record["method"], record["row_dimension"], record["column_dimension"]
        if key not in best_by_size or selection_key(record) > selection_key(best_by_size[key]):
            best_by_size[key] = record
    profile = [best_by_size[key] for key in sorted(best_by_size)]
    write_csv(output / "matrix_dimension_profile.csv", profile)
    figure, axes = plt.subplots(len(methods), 1, figsize=(18, 5 * len(methods)), squeeze=False,
                                layout="constrained")
    rows, columns = args.row_dimensions, args.column_dimensions
    colormap = plt.get_cmap("viridis").copy()
    colormap.set_bad("#d9d9d9")
    for axis, method in zip(axes.flat, methods):
        values = np.full((len(rows), len(columns)), np.nan)
        for row_index, row in enumerate(rows):
            for column_index, column in enumerate(columns):
                candidate = best_by_size.get((method, row, column))
                if candidate is not None:
                    values[row_index, column_index] = candidate["rank1"] * 100
        picture = axis.imshow(values, cmap=colormap, origin="lower", aspect="auto", vmin=0, vmax=100)
        axis.set_xticks(range(len(columns)), columns)
        axis.set_yticks(range(len(rows)), rows)
        axis.set_xlabel("Column output dimension")
        axis.set_ylabel("Row output dimension")
        axis.set_title(f"{method}, best validation setting within each output size")
        for (row_index, column_index), value in np.ndenumerate(values):
            label = f"{value:.1f}" if np.isfinite(value) else "x"
            color = "black" if not np.isfinite(value) or value >= 55 else "white"
            axis.text(column_index, row_index, label, ha="center", va="center", fontsize=6, color=color)
        choice = selected[method]
        axis.add_patch(Rectangle((columns.index(choice["column_dimension"]) - .5,
                                  rows.index(choice["row_dimension"]) - .5), 1, 1,
                                 fill=False, edgecolor="red", linewidth=2))
        figure.colorbar(picture, ax=axis, label="Validation Rank-1 (%)", shrink=.85)
    figure.suptitle("CASIA-B nm-04 validation, red outlines mark the selected sizes")
    figure.savefig(output / "matrix_dimensions.png", dpi=170)
    plt.close(figure)
