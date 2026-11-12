"""Run the separate CASIA-B same-view, recording-level gait experiment."""

import argparse
from hashlib import sha256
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
import numpy as np
import PIL
import scipy

from casia_b.data import load_dataset
from casia_b.experiment import METHODS, plot_preprocessing, run_experiment, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/CASIA-B")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--protocol", choices=["paper-search", "validation"], default="paper-search",
                        help="Select separately per probe and rank, or use nm-04 validation.")
    parser.add_argument("--cache", type=Path, default=ROOT / "results/casia-b-cache/cycles-090.npz")
    parser.add_argument("--view", default="090", choices=[f"{value:03d}" for value in range(0, 181, 18)])
    parser.add_argument("--exclude-identities", nargs="*", type=int, default=[5])
    parser.add_argument("--threshold", type=int, default=128)
    parser.add_argument("--min-step", type=int, default=6)
    parser.add_argument("--max-step", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8, help="Concurrent recording decoders.")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--dimensions", nargs="+", type=int, default=[10, 30, 50, 70, 100])
    parser.add_argument("--k1", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--k2", nargs="+", type=int, default=[50, 100])
    parser.add_argument("--lpp-neighbors", nargs="+", type=int, default=[5, 7, 10])
    parser.add_argument("--row-dimensions", nargs="+", type=int, default=list(range(5, 61, 5)))
    parser.add_argument("--column-dimensions", nargs="+", type=int, default=list(range(2, 61, 2)))
    parser.add_argument("--search-workers", type=int, default=4,
                        help="Concurrent DATER/MMFA validation workers.")
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--rank-tolerance", type=float, default=1e-10)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for name in ["dimensions", "k1", "k2", "lpp_neighbors", "exclude_identities",
                 "row_dimensions", "column_dimensions"]:
        setattr(args, name, sorted(set(getattr(args, name))))
    args.methods = [method for method in METHODS if method in args.methods]
    if (min(args.dimensions + args.k1 + args.k2 + args.lpp_neighbors + args.row_dimensions +
            args.column_dimensions + [args.workers, args.search_workers, args.max_iterations]) < 1
            or max(args.row_dimensions + args.column_dimensions) > 64
            or not 1 <= args.threshold <= 255 or not 2 <= args.min_step <= args.max_step
            or args.seed < 0 or not 0 < args.rank_tolerance < 1 or args.tolerance < 0
            or not np.isfinite(args.tolerance) or any(value < 1 for value in args.exclude_identities)):
        parser.error("Counts, threshold, identity exclusions, and numerical settings are outside their valid ranges.")
    default_name = f"casia-b-{args.view}-{args.protocol}"
    output = (args.output or ROOT / "results" / default_name).resolve()
    if args.resume:
        if not (output / "run.json").is_file():
            parser.error("Resuming requires an existing run.json.")
    else:
        try:
            output.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error("Choose a new output directory or use --resume.")
    for name in ["jobs", "models", "distances"]:
        (output / name).mkdir(exist_ok=True)
    start = perf_counter()
    splits, audit = load_dataset(args.data_dir, args.cache, args.view, args.exclude_identities,
                                 args.threshold, args.min_step, args.max_step, args.workers)
    fitting_sources = ["run_casia_b.py", "casia_b/data.py", "casia_b/cycles.py",
                       "casia_b/evaluation.py", "casia_b/experiment.py", "mfa/methods.py",
                       "mfa/evaluation.py", "casia_b/matrix_experiment.py", "mfa/matrix_methods.py",
                       "casia_b/probe_search.py"]
    configuration = {"dataset_signature": audit["signature"],
                     "fitting_sources": {name: sha256((ROOT / name).read_bytes()).hexdigest()
                                         for name in fitting_sources},
                     "parameters": {name: getattr(args, name) for name in [
                         "methods", "dimensions", "k1", "k2", "lpp_neighbors", "max_iterations",
                         "rank_tolerance", "tolerance", "seed", "inspect_only",
                         "row_dimensions", "column_dimensions", "protocol"]}}
    signature = sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    elapsed_before = 0.
    if args.resume:
        previous = json.loads((output / "run.json").read_text(encoding="utf-8"))
        if previous["signature"] != signature:
            parser.error("Data, preprocessing, fitting code, or experiment parameters differ from the saved run.")
        elapsed_before = previous.get("elapsed_seconds", 0.)
    report = {"status": "running", "signature": signature, "configuration": configuration,
              "protocol": args.protocol,
              "scope": "Closed-set CASIA-B same-view verification of the paper's gait methods.",
              "view": args.view, "selection": "Train on nm-01..03; select on nm-04 by Rank-1, then Rank-5, then smaller parameters.",
              "final_training": "Refit each selected setting on nm-01..04; score nm-05..06, bg-01..02, cl-01..02.",
              "matching": "Equation (9), median over probe cycles of minimum distance to all gallery cycles of an identity.",
              "scoring_unit": "Each probe recording is one independent identification query.",
              "parameter_policy": "One validation-selected configuration per method for both ranks and every test condition.",
              "selection_ties": "Prefer smaller dimension, k1, k2, LPP neighborhood, iteration, row dimension, and column dimension.",
              "search_workers": args.search_workers,
              "cycle_annotation": "Cycle boundaries and full periods are estimated from the supplied silhouettes.",
              "versions": {"python": platform.python_version(), "numpy": np.__version__,
                           "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
                           "pillow": PIL.__version__},
              "elapsed_seconds": elapsed_before}
    if args.protocol == "paper-search":
        report.update(
            selection="Fit every candidate on nm-01..04; maximize each probe group's Rank-1 and Rank-5 independently.",
            final_training="All reported projections come from the full nm-01..04 candidate fitting stage.",
            parameter_policy="Independent complete configurations per method, probe group, and reported rank.",
            selection_ties="Prefer smaller dimension, k1, k2, LPP neighborhood, iteration, row dimension, and column dimension.",
            selection_uses_probe_labels=True,
            used_splits=["Gallery", "NM", "BG", "CL"],
        )
    if args.resume and "validation_training" in previous:
        report["validation_training"] = previous["validation_training"]
    write_json(output / "run.json", report)
    write_json(output / "dataset_report.json", audit)
    try:
        print(f"Prepared {audit['recordings']} recordings, {audit['frames']} frames, {audit['cycle_means']} cycle means.", flush=True)
        if not args.inspect_only:
            if args.protocol == "paper-search":
                from casia_b.probe_search import run_probe_search
                run_probe_search(splits, audit, args, output, report)
            else:
                run_experiment(splits, audit, args, output, report)
        else:
            plot_preprocessing(splits, audit, output)
        report["status"] = "complete"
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
