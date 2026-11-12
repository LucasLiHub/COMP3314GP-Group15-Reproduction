"""Regressions for CASIA-B period boundaries, recording isolation, and fitting."""

from argparse import Namespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from PIL import Image
from scipy.spatial.distance import cdist

from casia_b.cycles import average_cycles, contiguous_runs
from casia_b.data import CasiaSet, RECORDINGS, load_dataset, make_splits
from casia_b.evaluation import ProbeEvaluator, identify_recordings
from casia_b.experiment import (fit_selected, load_model, model_arrays, parameter_jobs,
                                prepare_space, selection_key, validate_job)
from casia_b.matrix_experiment import validate_matrix_job
from casia_b.probe_search import fit_probe_job, probe_key, selected_model
from mfa.evaluation import identify
from mfa.matrix_methods import MatrixDimensionError, iterate_dater
from mfa.methods import graph_scatter


def periodic_frames(length, height=16):
    frames = np.zeros((length, height, height), dtype=bool)
    for index in range(length):
        width = 4 + int(np.round(2 * np.cos(2 * np.pi * index / 6)))
        frames[index, :height // 2, 6:9] = True
        frames[index, height // 2:, 3:3 + width] = True
    return frames


class CasiaRules(unittest.TestCase):
    def test_estimated_two_step_cycles_never_cross_frame_gaps(self):
        frames = periodic_frames(72)
        numbers = np.r_[np.arange(1, 37), np.arange(50, 86)]
        means, audit = average_cycles(frames, numbers, min_step=3, max_step=8)
        self.assertEqual(audit["step_period"], 6)
        self.assertEqual(audit["period"], 12)
        self.assertEqual(len(means), 6)
        for cycle in audit["cycles"]:
            self.assertEqual(cycle["last_frame"] - cycle["first_frame"] + 1, 12)
            self.assertTrue(cycle["last_frame"] <= 36 or cycle["first_frame"] >= 50)
        with self.assertRaises(ValueError):
            contiguous_runs([1, 1, 2])

    def test_two_probe_recordings_of_one_identity_remain_two_queries(self):
        gallery = CasiaSet("Gallery", np.array([[[0.]], [[10.]]]), np.array([1, 2]), np.array(["g1", "g2"]))
        probe = CasiaSet("NM", np.array([[[0.]], [[10.]]]), np.array([1, 1]), np.array(["p1", "p2"]))
        metrics, records, distances = identify_recordings(gallery.features, gallery, probe.features, probe)
        self.assertEqual(metrics["sequences"], 2)
        self.assertEqual(metrics["correct_rank1"], 1)
        self.assertEqual([record["rank"] for record in records], [1, 2])
        assert_array_equal(distances, [[0., 100.], [100., 0.]])

    def test_matching_agrees_with_equation9_for_single_recordings(self):
        rng = np.random.default_rng(4)
        gallery = CasiaSet("Gallery", rng.normal(size=(8, 2, 3)), np.repeat([1, 2], 4),
                           np.repeat(["g1", "g2"], 4))
        probe = CasiaSet("NM", rng.normal(size=(6, 2, 3)), np.repeat([1, 2], 3),
                         np.repeat(["p1", "p2"], 3))
        expected = identify(gallery.features, gallery.labels, probe.features, probe.labels)
        actual, _, _ = identify_recordings(gallery.features, gallery, probe.features, probe)
        self.assertEqual(actual, expected)

    def test_splits_keep_every_cycle_of_a_recording_together(self):
        sequences = [f"{identity:03d}-{recording}-090" for identity in [1, 2] for recording in RECORDINGS]
        labels = np.repeat([1, 2], 10)
        splits = make_splits(np.zeros((40, 2, 2)), np.repeat(labels, 2), np.repeat(sequences, 2))
        self.assertEqual(len(splits["Train"].labels), 12)
        self.assertEqual(len(splits["Validation"].labels), 4)
        self.assertFalse(set(splits["Train"].sequence_ids) & set(splits["Validation"].sequence_ids))
        self.assertFalse(set(splits["Gallery"].sequence_ids) & set(splits["NM"].sequence_ids))
        self.assertEqual(len(np.unique(splits["NM"].sequence_ids)), 4)

    def test_exact_sample_span_preserves_distances_and_graph_scatters(self):
        rng = np.random.default_rng(7)
        samples = rng.normal(size=(8, 4)) @ rng.normal(size=(4, 12))
        data = CasiaSet("Train", samples.reshape(8, 3, 4), np.repeat([1, 2], 4), np.arange(8).astype(str))
        space = prepare_space(data, 1e-10)
        assert_allclose(space["basis"].T @ space["basis"], np.eye(4), atol=1e-12)
        assert_allclose(cdist(samples, samples, "sqeuclidean"),
                        cdist(space["coordinates"], space["coordinates"], "sqeuclidean"), atol=1e-10)
        graph = rng.random((8, 8)) > .5
        graph |= graph.T
        expected = graph_scatter(samples, graph)
        reduced = graph_scatter(space["coordinates"], graph)
        assert_allclose(space["basis"] @ reduced @ space["basis"].T, expected, atol=1e-10)

    def test_validation_checkpoint_projection_reproduces_recorded_score(self):
        rng = np.random.default_rng(9)
        centers = rng.normal(size=(3, 12))
        gallery_samples = np.repeat(centers, 4, axis=0) + rng.normal(scale=.1, size=(12, 12))
        gallery = CasiaSet("Train", gallery_samples.reshape(12, 3, 4), np.repeat([1, 2, 3], 4),
                           np.repeat(["g1", "g2", "g3"], 4))
        probe = CasiaSet("Validation", centers.reshape(3, 3, 4), np.array([1, 2, 3]),
                         np.array(["v1", "v2", "v3"]))
        args = Namespace(dimensions=[1, 2], rank_tolerance=1e-10)
        space = prepare_space(gallery, args.rank_tolerance)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "LDA.npz"
            result = validate_job({"name": "LDA", "method": "LDA"}, gallery, probe, space, args, "test", path)
            with np.load(path, allow_pickle=False) as saved:
                gallery_features = (gallery.features - saved["mean"]) @ saved["matrix"]
                probe_features = (probe.features - saved["mean"]) @ saved["matrix"]
            metrics, _, _ = identify_recordings(gallery_features, gallery, probe_features, probe)
            self.assertEqual(metrics["correct_rank1"], result["best"]["correct_rank1"])
            self.assertEqual(result, validate_job({"name": "LDA", "method": "LDA"}, gallery, probe,
                                                  None, args, "test", path))
            with self.assertRaises(ValueError):
                validate_job({"name": "LDA", "method": "LDA"}, gallery, probe, None, args, "other", path)

    def test_selection_prioritizes_validation_rank1_before_rank5(self):
        first = {"correct_rank1": 8, "correct_rank5": 9, "dimension": 10,
                 "k1": 1, "k2": 50, "lpp_neighbors": 0, "iteration": 1}
        second = {**first, "correct_rank1": 7, "correct_rank5": 10}
        self.assertGreater(selection_key(first), selection_key(second))
        self.assertGreater(selection_key(first), selection_key({**first, "dimension": 30}))

    def test_decoded_cycle_cache_validates_changed_source_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "data"
            frames = periodic_frames(24, 64).astype(np.uint8) * 200
            for identity in [1, 2]:
                for recording in RECORDINGS:
                    folder = root / f"{identity:03d}" / recording / "090"
                    folder.mkdir(parents=True)
                    for number, frame in enumerate(frames, 1):
                        Image.fromarray(frame).save(folder / f"{identity:03d}-{recording}-090-{number:03d}.png")
            cache = Path(temporary) / "cycles.npz"
            splits, audit = load_dataset(root, cache, exclusions=(), min_step=3, max_step=8, workers=2)
            reused, second = load_dataset(root, cache, exclusions=(), min_step=3, max_step=8, workers=2)
            self.assertEqual(audit["signature"], second["signature"])
            assert_array_equal(splits["Gallery"].images, reused["Gallery"].images)
            self.assertEqual(audit["frames"], 480)
            changed = root / "001/nm-01/090/001-nm-01-090-001.png"
            frame = frames[0].copy()
            frame[0, 0] = 200
            Image.fromarray(frame).save(changed)
            _, third = load_dataset(root, cache, exclusions=(), min_step=3, max_step=8, workers=2)
            self.assertNotEqual(audit["signature"], third["signature"])
            self.assertNotEqual(audit["recording_manifest_sha256"], third["recording_manifest_sha256"])

    def test_dater_mmfa_jobs_share_the_same_output_size_grid(self):
        args = Namespace(methods=["DATER", "MMFA"], row_dimensions=[2, 3],
                         column_dimensions=[2, 4], k1=[1, 2], k2=[2, 3])
        jobs = parameter_jobs(args)
        dater = [job for job in jobs if job["method"] == "DATER"]
        mmfa = [job for job in jobs if job["method"] == "MMFA"]
        self.assertEqual(len(dater), 4)
        self.assertEqual(len(mmfa), 16)
        self.assertEqual({(job["row_dimension"], job["column_dimension"]) for job in dater},
                         {(job["row_dimension"], job["column_dimension"]) for job in mmfa})

    def test_matrix_validation_uses_core_iterates_and_serializes_both_modes(self):
        rng = np.random.default_rng(11)
        centers = rng.normal(size=(3, 6, 5))
        gallery = CasiaSet("Train", np.repeat(centers, 4, axis=0) + rng.normal(scale=.2, size=(12, 6, 5)),
                           np.repeat([1, 2, 3], 4), np.repeat(["g1", "g2", "g3"], 4))
        validation = CasiaSet("Validation", centers.copy(), np.array([1, 2, 3]), np.array(["v1", "v2", "v3"]))
        with tempfile.TemporaryDirectory() as temporary:
            for method in ["DATER", "MMFA"]:
                job = {"name": method, "method": method, "row_dimension": 2,
                       "column_dimension": 2, "k1": 0 if method == "DATER" else 1,
                       "k2": 0 if method == "DATER" else 2}
                path = Path(temporary) / f"{method}.npz"
                result = validate_matrix_job(job, gallery, validation, 2, 1e-10, "test", path)
                self.assertEqual(len(result["records"]), 2)
                with np.load(path, allow_pickle=False) as saved:
                    model = load_model(saved)
                metrics, _, _ = identify_recordings(model.transform(gallery.features), gallery,
                                                    model.transform(validation.features), validation)
                self.assertEqual(metrics["correct_rank1"], result["best"]["correct_rank1"])
                self.assertEqual(model.transform(gallery.features).shape, (12, 4))
                restored = load_model(model_arrays(model))
                assert_allclose(restored.transform(gallery.features), model.transform(gallery.features))
                fresh, _ = fit_selected(result["best"], gallery, None, Namespace(rank_tolerance=1e-10))
                assert_allclose(fresh.transform(gallery.features), model.transform(gallery.features), atol=1e-10)
                self.assertEqual(result, validate_matrix_job(job, gallery, validation, 2, 1e-10, "test", path))
                with self.assertRaises(ValueError):
                    validate_matrix_job(job, gallery, validation, 2, 1e-10, "changed", path)

    def test_later_matrix_rank_failure_keeps_completed_iterates(self):
        rng = np.random.default_rng(13)
        gallery = CasiaSet("Train", rng.normal(size=(12, 6, 5)), np.repeat([1, 2, 3], 4),
                           np.repeat(["g1", "g2", "g3"], 4))
        validation = CasiaSet("Validation", gallery.images[[0, 4, 8]], np.array([1, 2, 3]),
                              np.array(["v1", "v2", "v3"]))
        first = next(iterate_dater(gallery.images, gallery.labels, 2, 2, 1))
        def failing_iterator(*args):
            yield first
            raise MatrixDimensionError("Synthetic second-iteration rank loss.")
        job = {"name": "DATER", "method": "DATER", "row_dimension": 2,
               "column_dimension": 2, "k1": 0, "k2": 0}
        with tempfile.TemporaryDirectory() as temporary, patch(
                "casia_b.matrix_experiment.iterate_dater", failing_iterator):
            result = validate_matrix_job(job, gallery, validation, 2, 1e-10, "test",
                                          Path(temporary) / "job.npz")
        self.assertEqual(result["best"]["iteration"], 1)
        self.assertEqual(len(result["records"]), 1)
        self.assertEqual(result["skipped"][0]["completed_iterations"], 1)

    def test_batched_probe_scoring_matches_direct_distances_and_near_ties(self):
        rng = np.random.default_rng(17)
        labels = np.repeat(np.arange(1, 7), 2)
        gallery = CasiaSet("Gallery", rng.normal(size=(12, 3, 4)), labels,
                           np.repeat([f"g{value}" for value in range(1, 7)], 2))
        probes = [CasiaSet(name, rng.normal(size=(12, 3, 4)), labels,
                           np.repeat([f"{name}-{value}" for value in range(1, 7)], 2))
                  for name in ["NM", "BG", "CL"]]
        evaluator = ProbeEvaluator(gallery, probes)
        for offset in [0., 1e8]:
            scores, rechecks = evaluator.score_features(gallery.features + offset, evaluator.features + offset)
            if offset:
                self.assertGreater(rechecks, 0)
            for probe in probes:
                expected, _, _ = identify_recordings(gallery.features + offset, gallery,
                                                      probe.features + offset, probe)
                self.assertEqual(scores[probe.name], expected)

    def test_probe_rank_selection_ignores_the_other_rank(self):
        base = {"correct_rank1": 10, "correct_rank5": 12, "dimension": 10,
                "k1": 1, "k2": 50, "lpp_neighbors": 0, "iteration": 1,
                "row_dimension": 0, "column_dimension": 0}
        larger = {**base, "dimension": 30, "correct_rank5": 15}
        self.assertGreater(probe_key(base, 1), probe_key(larger, 1))
        self.assertGreater(probe_key(larger, 5), probe_key(base, 5))

    def test_probe_search_checkpoint_keeps_independent_models_for_each_rank(self):
        rng = np.random.default_rng(19)
        labels = np.repeat([1, 2, 3], 4)
        gallery = CasiaSet("Gallery", rng.normal(size=(12, 6, 5)), labels,
                           np.repeat(["g1", "g2", "g3"], 4))
        probes = [CasiaSet(name, rng.normal(size=(3, 6, 5)), np.array([1, 2, 3]),
                           np.array([f"{name}-1", f"{name}-2", f"{name}-3"])) for name in ["NM", "BG", "CL"]]
        evaluator = ProbeEvaluator(gallery, probes)
        args = Namespace(max_iterations=3, rank_tolerance=1e-10)
        job = {"name": "DATER-r2-c2", "method": "DATER", "row_dimension": 2,
               "column_dimension": 2, "k1": 0, "k2": 0}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "jobs").mkdir()
            path = output / "jobs" / f"{job['name']}.npz"
            result = fit_probe_job(job, gallery, evaluator, args, "test", path)
            self.assertEqual(len(result["records"]), 9)
            self.assertEqual(len(result["best"]), 6)
            self.assertEqual(result["training_cycles"], 12)
            for probe in probes:
                for rank in [1, 5]:
                    choice = result["best"][f"{probe.name}-rank{rank}"]
                    expected = max((row for row in result["records"] if row["probe"] == probe.name),
                                   key=lambda row: probe_key(row, rank))
                    self.assertEqual(choice, expected)
                    model = selected_model(output, choice, "test")
                    metrics, _, _ = identify_recordings(model.transform(gallery.features), gallery,
                                                        model.transform(probe.features), probe)
                    self.assertEqual(metrics[f"correct_rank{rank}"], choice[f"correct_rank{rank}"])
            self.assertEqual(result, fit_probe_job(job, gallery, evaluator, args, "test", path))


if __name__ == "__main__":
    unittest.main()
