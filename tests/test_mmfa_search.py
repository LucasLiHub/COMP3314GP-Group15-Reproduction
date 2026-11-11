"""Check MMFA search aggregation and the reconstructed smaller-grid comparison."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from run_experiment import CONFIGURATION_FIELDS
from search_mmfa import collect_results, update_best


class SearchAggregation(unittest.TestCase):
    def test_rank_metrics_select_their_own_candidate(self):
        first = {"method": "MMFA", "probe": "A", "correct_rank1": 2, "correct_rank5": 2}
        second = {"method": "MMFA", "probe": "A", "correct_rank1": 1, "correct_rank5": 3}
        best = {}
        update_best(best, first)
        update_best(best, second)
        self.assertIs(best["MMFA", "A", 1], first)
        self.assertIs(best["MMFA", "A", 5], second)

    def test_aggregation_uses_audit_counts_and_an_optional_saved_reference(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            job = {"directory": "runs/graph"}
            directory = output / job["directory"]
            directory.mkdir(parents=True)
            audit = {"splits": {"Gallery": {"known_sequences": 2, "tensor_shape": [32, 22, 10, 4]},
                                "A": {"known_sequences": 2}, "B": {"known_sequences": 1}}}
            (directory / "dataset_report.json").write_text(json.dumps(audit), encoding="utf-8")
            fields = ["method", "probe", *CONFIGURATION_FIELDS, "sequences", "correct_rank1",
                      "correct_rank5", "rank1", "rank5"]
            with (directory / "candidates.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for rows, columns, correct_counts in [(10, 4, [1, 0]), (32, 22, [2, 1])]:
                    for probe, count, correct in zip(["A", "B"], [2, 1], correct_counts):
                        writer.writerow({"method": "MMFA", "probe": probe,
                                         "dimension": rows * columns, "row_dimension": rows,
                                         "column_dimension": columns, "k1": 1, "k2": 50,
                                         "iteration": 1, "sequences": count,
                                         "correct_rank1": correct, "correct_rank5": count,
                                         "rank1": correct / count, "rank5": 1.})
            with patch("search_mmfa.plot_dimensions"):
                report = collect_results(output, [job], output / "missing-reference")
            self.assertEqual(report["eligible_probe_sequences"], 3)
            self.assertEqual(report["completed_configurations"], 2)
            self.assertFalse(report["saved_reference_available"])
            self.assertIsNone(report["saved_reference_matches"])
            self.assertAlmostEqual(report["previous_probe_selected"]["rank1"], 1 / 3)
            self.assertEqual(report["probe_selected_larger_than_160_features"]["rank1"], 1.)
            self.assertEqual(report["full_size_probe_selected"]["rank1"], 1.)


if __name__ == "__main__":
    unittest.main()
