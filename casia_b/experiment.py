"""Validation-selected experiments using the shared MFA implementations."""

import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.linalg import svd

from mfa.matrix_methods import MatrixProjection
from mfa.methods import (Projection, TraceRatioProblem, build_graphs, fit_lda, fit_lpp,
                         fit_mfa1, fit_pca, graph_scatter, iterate_mfa2)
from .evaluation import identify_recordings


METHODS = ["Euclidean", "LDA", "LPP", "MFA1", "MFA2", "DATER", "MMFA"]
MATRIX_METHODS = ["DATER", "MMFA"]


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_archive(path, **arrays):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def model_arrays(model):
    if isinstance(model, MatrixProjection):
        return {"mean": model.mean, "rows": model.rows, "columns": model.columns}
    return {"mean": model.mean, "matrix": model.matrix}


def load_model(saved):
    if "rows" in saved:
        return MatrixProjection(saved["mean"].copy(), saved["rows"].copy(), saved["columns"].copy())
    return Projection(saved["mean"].copy(), saved["matrix"].copy())


def selection_key(record):
    """Use validation Rank-1, then Rank-5, then a deterministic smaller setting."""
    return (record["correct_rank1"], record["correct_rank5"], -record["dimension"],
            -record["k1"], -record["k2"], -record["lpp_neighbors"], -record["iteration"],
            -record.get("row_dimension", 0), -record.get("column_dimension", 0))


def prepare_space(gallery, rank_tolerance):
    """Use an orthonormal sample span to avoid 4096 by 4096 eigensystems.

    Distances and graph scatters are preserved on the data support. MFA-2 uses
    this full support. The 98%-variance PCA is applied only by LDA/LPP/MFA-1.
    """
    mean = gallery.features.mean(axis=0)
    centered = gallery.features - mean
    _, values, right = svd(centered, full_matrices=False)
    if values[0] <= np.finfo(float).eps:
        raise ValueError("The training silhouettes have no feature variation.")
    basis = right[values > values[0] * rank_tolerance].T
    coordinates = centered @ basis
    pca = fit_pca(coordinates, energy=.98, rank_tolerance=rank_tolerance)
    return {"mean": mean, "basis": basis, "coordinates": coordinates,
            "pca": pca, "graph_scatters": {}}


def graph_problem(space, gallery, k1, k2):
    key = k1, k2
    if key not in space["graph_scatters"]:
        intrinsic, penalty = build_graphs(space["coordinates"], gallery.labels, k1, k2)
        centered = space["coordinates"] - space["pca"].mean
        space["graph_scatters"][key] = (
            graph_scatter(centered, intrinsic), graph_scatter(centered, penalty))
    return space["graph_scatters"][key]


def parameter_jobs(args):
    jobs = []
    for method in METHODS:
        if method not in args.methods:
            continue
        if method in MATRIX_METHODS:
            graphs = [(0, 0)] if method == "DATER" else [
                (k1, k2) for k1 in args.k1 for k2 in args.k2]
            for k1, k2 in graphs:
                for rows in args.row_dimensions:
                    for columns in args.column_dimensions:
                        name = f"{method}-r{rows}-c{columns}"
                        if method == "MMFA":
                            name += f"-k1-{k1}-k2-{k2}"
                        jobs.append({"name": name, "method": method, "k1": k1, "k2": k2,
                                     "row_dimension": rows, "column_dimension": columns})
            continue
        if method == "LPP":
            jobs.extend({"name": f"LPP-n{neighbors}", "method": method, "lpp_neighbors": neighbors}
                        for neighbors in args.lpp_neighbors)
        elif method in ["MFA1", "MFA2"]:
            jobs.extend({"name": f"{method}-k1-{k1}-k2-{k2}", "method": method, "k1": k1, "k2": k2}
                        for k1 in args.k1 for k2 in args.k2)
        else:
            jobs.append({"name": method, "method": method})
    return jobs


def validate_job(job, gallery, validation, space, args, signature, path):
    """Cache all validation scores and the best original-pixel projection per job."""
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if str(saved["signature"]) != signature:
                raise ValueError(f"Checkpoint signature mismatch for {job['name']}.")
            return json.loads(str(saved["result"]))
    records, traces, skipped = [], [], []
    best, best_mean, best_matrix = None, np.empty(0), np.empty((0, 0))
    configuration = {"method": job["method"], "dimension": 0, "k1": job.get("k1", 0),
                     "k2": job.get("k2", 0), "lpp_neighbors": job.get("lpp_neighbors", 0),
                     "iteration": 0, "row_dimension": 0, "column_dimension": 0}
    if job["method"] == "Euclidean":
        metrics, _, _ = identify_recordings(gallery.features, gallery, validation.features, validation)
        records.append({**configuration, "dimension": gallery.features.shape[1], **metrics})
        best = records[0]
    else:
        coordinates = space["coordinates"]
        probe_coordinates = (validation.features - space["mean"]) @ space["basis"]

        def evaluate(model, dimension, iteration=0):
            nonlocal best, best_mean, best_matrix
            metrics, _, _ = identify_recordings(model.transform(coordinates, dimension), gallery,
                                                model.transform(probe_coordinates, dimension), validation)
            record = {**configuration, "dimension": dimension, "iteration": iteration, **metrics}
            records.append(record)
            if best is None or selection_key(record) > selection_key(best):
                best = record
                best_mean = space["mean"] + space["basis"] @ model.mean
                best_matrix = space["basis"] @ model.matrix[:, :dimension]

        if job["method"] == "LDA":
            model = fit_lda(coordinates, gallery.labels, space["pca"], args.rank_tolerance)
        elif job["method"] == "LPP":
            model, _ = fit_lpp(coordinates, space["pca"], job["lpp_neighbors"],
                               rank_tolerance=args.rank_tolerance)
        else:
            counts = np.unique(gallery.labels, return_counts=True)[1]
            minimum_pairs = min(int(count * (len(gallery.labels) - count)) for count in counts)
            if job["k1"] >= counts.min() or job["k2"] > minimum_pairs:
                skipped.append({**configuration, "reason": "The graph exceeds available training neighbors or pairs."})
                model = None
            else:
                within, between = graph_problem(space, gallery, job["k1"], job["k2"])
                if job["method"] == "MFA1":
                    model = fit_mfa1(within, between, space["pca"], args.rank_tolerance)
                else:
                    model = TraceRatioProblem.from_scatters(within, between, args.rank_tolerance)
        if model is not None:
            maximum = model.basis.shape[1] if job["method"] == "MFA2" else model.matrix.shape[1]
            for dimension in args.dimensions:
                if dimension > maximum:
                    skipped.append({**configuration, "dimension": dimension,
                                    "reason": f"The available projection rank is {maximum}."})
                    continue
                if job["method"] == "MFA2":
                    for projection, diagnostics in iterate_mfa2(
                            model, space["pca"].mean, dimension, args.max_iterations,
                            args.seed, args.tolerance):
                        evaluate(projection, dimension, diagnostics["iteration"])
                        traces.append({**configuration, "dimension": dimension, **diagnostics})
                else:
                    evaluate(model, dimension)
                print(f"Validated {job['name']} at dimension {dimension}.", flush=True)
    result = {"job": job, "records": records, "traces": traces, "skipped": skipped, "best": best}
    save_archive(path, signature=signature, result=json.dumps(result), mean=best_mean, matrix=best_matrix)
    return result


def fit_selected(choice, gallery, space, args):
    """Refit one validation-selected setting using all four normal recordings."""
    method, dimension = choice["method"], choice["dimension"]
    if method in MATRIX_METHODS:
        from .matrix_experiment import fit_selected_matrix
        return fit_selected_matrix(choice, gallery, args)
    coordinates, pca = space["coordinates"], space["pca"]
    diagnostics = {"sample_span_rank": coordinates.shape[1], "pca_dimension": pca.matrix.shape[1]}
    if method == "LDA":
        model = fit_lda(coordinates, gallery.labels, pca, args.rank_tolerance)
    elif method == "LPP":
        model, lpp = fit_lpp(coordinates, pca, choice["lpp_neighbors"], rank_tolerance=args.rank_tolerance)
        diagnostics["lpp"] = lpp
    else:
        within, between = graph_problem(space, gallery, choice["k1"], choice["k2"])
        if method == "MFA1":
            model = fit_mfa1(within, between, pca, args.rank_tolerance)
        else:
            problem = TraceRatioProblem.from_scatters(within, between, args.rank_tolerance)
            for model, iteration in iterate_mfa2(problem, pca.mean, dimension, choice["iteration"],
                                                  args.seed, args.tolerance):
                diagnostics["iteration"] = iteration
    if dimension > model.matrix.shape[1]:
        raise ValueError("The selected dimension is infeasible after gallery refitting.")
    projection = Projection(space["mean"] + space["basis"] @ model.mean,
                            space["basis"] @ model.matrix[:, :dimension])
    return projection, diagnostics


def run_experiment(splits, audit, args, output, report):
    signature = report["signature"]
    gallery, validation = splits["Train"], splits["Validation"]
    results, space = [], None
    jobs = parameter_jobs(args)
    for job in jobs:
        if job["method"] in MATRIX_METHODS:
            continue
        path = output / "jobs" / f"{job['name']}.npz"
        if job["method"] != "Euclidean" and not path.is_file() and space is None:
            space = prepare_space(gallery, args.rank_tolerance)
            report["validation_training"] = {"sample_span_rank": space["basis"].shape[1],
                                               "pca_dimension": space["pca"].matrix.shape[1]}
        results.append(validate_job(job, gallery, validation, space, args, signature, path))
        report["completed_validation_jobs"] = [result["job"]["name"] for result in results]
        write_json(output / "run.json", report)
    matrix_jobs = [job for job in jobs if job["method"] in MATRIX_METHODS]
    if matrix_jobs:
        from .matrix_experiment import run_matrix_search
        space = None
        results.extend(run_matrix_search(matrix_jobs, gallery, validation, args, output, report))
    records = [record for result in results for record in result["records"]]
    write_csv(output / "validation_scores.csv", records)
    traces = [trace for result in results for trace in result["traces"]]
    if traces:
        write_csv(output / "trace_ratio.csv", traces)
    matrix_iterations = [row for result in results for row in result.get("matrix_iterations", [])]
    if matrix_iterations:
        write_csv(output / "matrix_iterations.csv", matrix_iterations)
    write_json(output / "skipped_configurations.json", [item for result in results for item in result["skipped"]])
    selected = {}
    for method in args.methods:
        candidates = [result for result in results if result["best"] and result["best"]["method"] == method]
        if not candidates:
            raise ValueError(f"No feasible validation configuration for {method}.")
        winner = max(candidates, key=lambda result: selection_key(result["best"]))
        selected[method] = {**winner["best"], "validation_job": winner["job"]["name"]}
    write_json(output / "selected_parameters.json", selected)
    report["selected_parameters"] = selected
    # Release the validation scatter cache before preparing the larger gallery.
    space = None
    final_gallery = splits["Gallery"]
    summary, predictions, final_diagnostics = [], [], {}
    for method in METHODS:
        if method not in selected:
            continue
        choice = selected[method]
        model_path = output / "models" / f"{method}.npz"
        if method == "Euclidean":
            model = None
        elif model_path.is_file():
            with np.load(model_path, allow_pickle=False) as saved:
                if str(saved["signature"]) != signature or json.loads(str(saved["choice"])) != choice:
                    raise ValueError("The final projection belongs to another experiment.")
                model = load_model(saved)
                final_diagnostics[method] = json.loads(str(saved["diagnostics"]))
        else:
            if method not in MATRIX_METHODS and space is None:
                space = prepare_space(final_gallery, args.rank_tolerance)
            model, diagnostics = fit_selected(choice, final_gallery, space, args)
            final_diagnostics[method] = diagnostics
            save_archive(model_path, signature=signature, choice=json.dumps(choice),
                         diagnostics=json.dumps(diagnostics), **model_arrays(model))
        gallery_features = final_gallery.features if model is None else model.transform(final_gallery.features)
        method_rows, distance_arrays = [], {}
        for condition in ["NM", "BG", "CL"]:
            probe = splits[condition]
            probe_features = probe.features if model is None else model.transform(probe.features)
            metrics, recording_predictions, distances = identify_recordings(
                gallery_features, final_gallery, probe_features, probe)
            row = {"method": method, "condition": condition, **metrics}
            method_rows.append(row)
            predictions.extend({"method": method, "condition": condition, **record}
                               for record in recording_predictions)
            distance_arrays[condition] = distances
            distance_arrays[f"{condition}_sequence_ids"] = np.asarray([
                record["sequence_id"] for record in recording_predictions])
            distance_arrays[f"{condition}_identities"] = np.asarray([
                record["identity"] for record in recording_predictions])
        total = sum(row["sequences"] for row in method_rows)
        correct1 = sum(row["correct_rank1"] for row in method_rows)
        correct5 = sum(row["correct_rank5"] for row in method_rows)
        summary.extend(method_rows)
        summary.append({"method": method, "condition": "ALL", "sequences": total,
                        "correct_rank1": correct1, "correct_rank5": correct5,
                        "rank1": correct1 / total, "rank5": correct5 / total})
        save_archive(output / "distances" / f"{method}.npz", signature=signature,
                     gallery_ids=np.unique(final_gallery.labels), **distance_arrays)
        print(f"{method} final pooled Rank-1 {correct1 / total:.2%}, Rank-5 {correct5 / total:.2%}.", flush=True)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "per_sequence_predictions.csv", predictions)
    write_json(output / "final_training.json", final_diagnostics)
    plot_experiment(splits, audit, records, summary, output)
    if matrix_jobs:
        from .matrix_experiment import plot_matrix_search
        plot_matrix_search(records, selected, args, output)
    report["validation_candidates"] = len(records)
    report["test_recordings_per_method"] = sum(
        row["sequences"] for row in summary
        if row["method"] == args.methods[0] and row["condition"] != "ALL")
    return summary


def plot_experiment(splits, audit, validation_records, summary, output):
    import matplotlib.pyplot as plt

    methods = [method for method in METHODS if any(row["method"] == method for row in summary)]
    indexed = {(row["method"], row["condition"]): row for row in summary}
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    positions = np.arange(len(methods))
    for axis, rank in zip(axes, [1, 5]):
        for offset, condition in zip([-.25, 0, .25], ["NM", "BG", "CL"]):
            values = [100 * indexed[method, condition][f"rank{rank}"] for method in methods]
            axis.bar(positions + offset, values, width=.24, label=condition)
        axis.set_xticks(positions, methods)
        axis.set_ylim(0, 100)
        axis.set_ylabel(f"Recording-level Rank-{rank} (%)")
        axis.grid(axis="y", alpha=.2)
    axes[0].legend()
    figure.suptitle("CASIA-B 90-degree closed-set evaluation, validation-selected parameters")
    figure.savefig(output / "accuracy.png", dpi=170)
    plt.close(figure)

    vector_methods = [method for method in methods if method != "Euclidean" and method not in MATRIX_METHODS]
    if vector_methods:
        figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
        for method in vector_methods:
            records = [row for row in validation_records if row["method"] == method]
            dimensions = sorted({row["dimension"] for row in records})
            for axis, rank in zip(axes, [1, 5]):
                values = [100 * max(row[f"rank{rank}"] for row in records
                                    if row["dimension"] == dimension) for dimension in dimensions]
                axis.plot(dimensions, values, marker="o", label=method)
                axis.set_xlabel("Output dimension")
                axis.set_ylabel(f"Validation Rank-{rank} (%)")
                axis.set_ylim(0, 100)
                axis.grid(alpha=.2)
        axes[0].legend()
        figure.suptitle("Best nm-04 validation accuracy at each dimension")
        figure.savefig(output / "dimension_curves.png", dpi=170)
        plt.close(figure)
    plot_preprocessing(splits, audit, output)


def plot_preprocessing(splits, audit, output):
    import matplotlib.pyplot as plt

    identities = np.unique(splits["Gallery"].labels)[:3]
    figure, axes = plt.subplots(len(identities), 4, figsize=(8, 2.2 * len(identities)),
                                squeeze=False, layout="constrained")
    examples = [("Gallery", "nm-01"), ("NM", "nm-05"), ("BG", "bg-01"), ("CL", "cl-01")]
    for row, identity in enumerate(identities):
        for column, (split_name, recording) in enumerate(examples):
            split = splits[split_name]
            sequence = f"{identity:03d}-{recording}-{audit['preprocessing']['view']}"
            index = np.flatnonzero(split.sequence_ids == sequence)[0]
            axes[row, column].imshow(split.images[index], cmap="gray", vmin=0, vmax=1)
            axes[row, column].set_title(sequence, fontsize=9)
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
    figure.suptitle("Estimated complete-cycle mean silhouettes")
    figure.savefig(output / "silhouette_preview.png", dpi=170)
    plt.close(figure)

    records = [record for record in audit["records"] if record["identity"] == int(identities[0]) and
               any(f"-{part}-" in record["sequence_id"] for part in ["nm-01", "bg-01", "cl-01"])]
    figure, axes = plt.subplots(len(records), 2, figsize=(12, 2.8 * len(records)), squeeze=False,
                                layout="constrained")
    for (left, right), record in zip(axes, records):
        signals = np.asarray(record["signals"])
        signals = (signals - signals.mean(axis=0)) / np.maximum(signals.std(axis=0), 1e-10)
        for index, label in enumerate(["Lower-half area", "Lower-half width"]):
            left.plot(record["frame_numbers"], signals[:, index], label=label, alpha=.8)
        for cycle in record["cycles"]:
            left.axvspan(cycle["first_frame"], cycle["last_frame"], alpha=.12, color="green")
        left.set_title(f"{record['sequence_id']}, estimated full period {record['period']}")
        left.set_xlabel("Original frame number")
        left.set_ylabel("Standardized signal")
        right.plot(record["lags"], record["correlations"], marker="o", markersize=3)
        right.axvline(record["step_period"], color="red", linestyle="--", label="Selected step lag")
        right.set_xlabel("Lag (frames)")
        right.set_ylabel("Signal autocorrelation")
        right.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].legend(fontsize=8)
    figure.suptitle("Period estimation and retained cycle windows")
    figure.savefig(output / "period_diagnostics.png", dpi=170)
    plt.close(figure)
