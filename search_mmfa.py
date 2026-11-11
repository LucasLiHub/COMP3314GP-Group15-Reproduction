"""Expand the MMFA output-size search using the existing experiment runner."""

import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np

from run_experiment import ROOT, summarize, write_json
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def read_candidates(path):
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            for field in ["dimension", "k1", "k2", "iteration", "row_dimension", "column_dimension",
                          "sequences", "correct_rank1", "correct_rank5"]:
                row[field] = int(row[field])
            for field in ["rank1", "rank5"]:
                row[field] = float(row[field])
            yield row


def update_best(best, row):
    for rank in [1, 5]:
        key = row["method"], row["probe"], rank
        if key not in best or row[f"correct_rank{rank}"] > best[key][f"correct_rank{rank}"]:
            best[key] = row


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_dimensions(profile, output):
    rows = sorted({row["row_dimension"] for row in profile})
    columns = sorted({row["column_dimension"] for row in profile})
    figure, axes = plt.subplots(1, 2, figsize=(17, 6), layout="constrained")
    for axis, rank in zip(axes, [1, 5]):
        values = np.full((len(rows), len(columns)), np.nan)
        for entry in profile:
            values[rows.index(entry["row_dimension"]), columns.index(entry["column_dimension"])] = (
                entry[f"rank{rank}"] * 100
            )
        picture = axis.imshow(values, cmap="YlGnBu", aspect="auto", origin="lower")
        axis.set_xticks(range(len(columns)), columns)
        axis.set_yticks(range(len(rows)), rows)
        axis.set_xlabel("Column output dimension")
        axis.set_ylabel("Row output dimension")
        axis.set_title(f"Rank-{rank}, one shared configuration per cell")
        for row_index, row_dimension in enumerate(rows):
            for column_index, column_dimension in enumerate(columns):
                value = values[row_index, column_index]
                if np.isfinite(value):
                    red, green, blue, _ = picture.cmap(picture.norm(value))
                    luminance = .2126 * red + .7152 * green + .0722 * blue
                    axis.text(column_index, row_index, f"{value:.1f}", ha="center", va="center",
                              fontsize=8, color="white" if luminance < .5 else "black")
                if row_dimension in [10, 20] and column_dimension in [4, 8]:
                    axis.add_patch(Rectangle((column_index - .5, row_index - .5), 1, 1,
                                             fill=False, edgecolor="red", linewidth=1.8))
        figure.colorbar(picture, ax=axis, label="Pooled accuracy (%)", shrink=.8)
    figure.suptitle("MMFA output-size search on adapted USF v1.7\n"
                   "Red outlines mark the previous grid. Each cell selects graph parameters and iteration on the probes.")
    figure.savefig(output / "dimension_accuracy.png", dpi=170)
    plt.close(figure)


def collect_results(output, jobs, previous_directory):
    best, larger_best, previous_best, full_size_best = {}, {}, {}, {}
    pooled = {}
    first_audit_path = output / jobs[0]["directory"] / "dataset_report.json"
    audit = json.loads(first_audit_path.read_text(encoding="utf-8"))
    expected_sequences = sum(split["known_sequences"] for name, split in audit["splits"].items()
                             if name != "Gallery")
    full_shape = audit["splits"]["Gallery"]["tensor_shape"][:2]
    write_json(output / "dataset_report.json", audit)
    first_path = output / jobs[0]["directory"] / "candidates.csv"
    with first_path.open(newline="", encoding="utf-8") as stream:
        fields = next(csv.reader(stream))
    with (output / "candidates.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for job in jobs:
            job_audit = json.loads((output / job["directory"] / "dataset_report.json").read_text(encoding="utf-8"))
            if job_audit != audit:
                raise ValueError("All graph searches must use the same dataset files and eligible identities.")
            for record in read_candidates(output / job["directory"] / "candidates.csv"):
                writer.writerow(record)
                update_best(best, record)
                if record["dimension"] > 160:
                    update_best(larger_best, record)
                if record["row_dimension"] in [10, 20] and record["column_dimension"] in [4, 8]:
                    update_best(previous_best, record)
                if [record["row_dimension"], record["column_dimension"]] == full_shape:
                    update_best(full_size_best, record)
                key = tuple(record[field] for field in
                            ["row_dimension", "column_dimension", "k1", "k2", "iteration"])
                if key not in pooled:
                    pooled[key] = {field: record[field] for field in
                                   ["row_dimension", "column_dimension", "dimension", "k1", "k2", "iteration"]}
                    pooled[key].update(sequences=0, correct_rank1=0, correct_rank5=0)
                for field in ["sequences", "correct_rank1", "correct_rank5"]:
                    pooled[key][field] += record[field]

    configuration_rows = list(pooled.values())
    for row in configuration_rows:
        if row["sequences"] != expected_sequences:
            raise ValueError("Every pooled configuration must cover the same eligible probe recordings.")
        for rank in [1, 5]:
            row[f"rank{rank}"] = row[f"correct_rank{rank}"] / row["sequences"]
    write_csv(output / "configuration_scores.csv", configuration_rows)

    by_size = {}
    for row in configuration_rows:
        key = row["row_dimension"], row["column_dimension"]
        if key not in by_size:
            by_size[key] = {1: row, 5: row}
        for rank in [1, 5]:
            if row[f"correct_rank{rank}"] > by_size[key][rank][f"correct_rank{rank}"]:
                by_size[key][rank] = row
    profile = []
    for (row_dimension, column_dimension), selected in sorted(by_size.items()):
        row = {"row_dimension": row_dimension, "column_dimension": column_dimension,
               "dimension": row_dimension * column_dimension}
        for rank in [1, 5]:
            candidate = selected[rank]
            row[f"rank{rank}"] = candidate[f"rank{rank}"]
            row[f"correct_rank{rank}"] = candidate[f"correct_rank{rank}"]
            for field in ["k1", "k2", "iteration"]:
                row[f"rank{rank}_{field}"] = candidate[field]
        profile.append(row)
    write_csv(output / "dimension_profile.csv", profile)
    summary = summarize(best)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "larger_summary.csv", summarize(larger_best))
    recreated = summarize(previous_best)
    saved_reference_matches = None
    previous_path = previous_directory / "summary.csv"
    if previous_path.is_file():
        with previous_path.open(newline="", encoding="utf-8") as stream:
            previous = {row["probe"]: row for row in csv.DictReader(stream) if row["method"] == "MMFA"}
        saved_reference_matches = all(
            row["probe"] in previous and all(
                row[f"correct_rank{rank}"] == int(previous[row["probe"]][f"correct_rank{rank}"])
                for rank in [1, 5]
            ) for row in recreated
        )
    plot_dimensions(profile, output)
    all_row = next(row for row in summary if row["probe"] == "ALL")
    larger_row = next(row for row in summarize(larger_best) if row["probe"] == "ALL")
    shared = {
        f"rank{rank}": max(configuration_rows, key=lambda row: row[f"correct_rank{rank}"])
        for rank in [1, 5]
    }
    previous_configuration_rows = [
        row for row in configuration_rows
        if row["row_dimension"] in [10, 20] and row["column_dimension"] in [4, 8]
    ]
    previous_shared = {
        f"rank{rank}": max(previous_configuration_rows, key=lambda row: row[f"correct_rank{rank}"])
        for rank in [1, 5]
    }
    return {"saved_reference_available": previous_path.is_file(),
            "saved_reference_matches": saved_reference_matches,
            "eligible_probe_sequences": expected_sequences,
            "completed_configurations": len(configuration_rows),
            "output_size_pairs": len(profile), "probe_selected": all_row,
            "probe_selected_larger_than_160_features": larger_row,
            "full_size_probe_selected": next((row for row in summarize(full_size_best)
                                              if row["probe"] == "ALL"), None),
            "best_shared_configurations": shared,
            "previous_shared_configurations": previous_shared,
            "previous_probe_selected": next(row for row in recreated if row["probe"] == "ALL")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/mmfa-expanded")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("The worker count must be positive.")
    try:
        args.output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error("The output directory already exists. Choose a new --output path.")
    output = args.output.resolve()
    start = perf_counter()
    rows = [5, 10, 15, 20, 25, 30, 32]
    columns = list(range(2, 23, 2))
    jobs = [{"k1": k1, "k2": k2, "directory": f"runs/k1-{k1}_k2-{k2}", "status": "pending"}
            for k1 in [1, 2, 3] for k2 in [50, 100]]
    report = {"status": "running", "row_dimensions": rows, "column_dimensions": columns,
              "k1": [1, 2, 3], "k2": [50, 100], "max_iterations": 10,
              "workers": min(args.workers, len(jobs)), "jobs": jobs,
              "scope": "Adapted USF v1.7 with eligible positive identities in probes A-G.",
              "selection": "Probe labels select dimensions, graph parameters, and iteration.",
              "reference_directory": str(ROOT / "results/comparison-search")}
    write_json(output / "search_report.json", report)

    def run_job(job):
        command = [sys.executable, str(ROOT / "run_experiment.py"), "--methods", "MMFA",
                   "--protocol", "paper-search", "--row-dimensions", *map(str, rows),
                   "--column-dimensions", *map(str, columns), "--k1", str(job["k1"]),
                   "--k2", str(job["k2"]), "--max-iterations", "10",
                   "--probes", *list("ABCDEFG"), "--output", str(output / job["directory"])]
        environment = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
        log_path = output / f"k1-{job['k1']}_k2-{job['k2']}.log"
        with log_path.open("w", encoding="utf-8") as log:
            subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
        return str(log_path)

    try:
        with ThreadPoolExecutor(max_workers=report["workers"]) as executor:
            futures = {executor.submit(run_job, job): job for job in jobs}
            for future in as_completed(futures):
                job = futures[future]
                try:
                    job["log"] = future.result()
                    job["status"] = "complete"
                except Exception as error:
                    job["status"] = "failed"
                    job["error"] = str(error)
                completed = sum(item["status"] == "complete" for item in jobs)
                report["elapsed_seconds"] = perf_counter() - start
                write_json(output / "search_report.json", report)
                print(f"Completed {completed}/{len(jobs)} graph searches. "
                      f"Latest k1={job['k1']}, k2={job['k2']}, status={job['status']}, "
                      f"elapsed={report['elapsed_seconds']:.1f} seconds.", flush=True)
        if any(job["status"] != "complete" for job in jobs):
            raise RuntimeError("A graph search failed. Inspect its saved log and search_report.json.")
        report.update(collect_results(output, jobs, ROOT / "results/comparison-search"))
        report["status"] = "complete"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__} - {error}"
        raise
    finally:
        report["elapsed_seconds"] = perf_counter() - start
        write_json(output / "search_report.json", report)
    result = report["probe_selected"]
    print(f"Expanded MMFA Rank-1 {result['rank1']:.2%}, Rank-5 {result['rank5']:.2%}.", flush=True)
    print(f"Outputs saved to {output}", flush=True)


if __name__ == "__main__":
    main()
