"""CPU-only metric regressions; no pipeline, checkpoints, or dataset required."""
import importlib.util
from itertools import permutations
from pathlib import Path
import unittest

import numpy as np
import torch


# Load just the metric modules: importing the top-level package eagerly loads
# the GPU reconstruction pipelines, which are unrelated to these unit tests.
def load_metric_module(name):
    path = Path(__file__).resolve().parents[1] / "affostruction" / "metrics" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reconstruction = load_metric_module("reconstruction")
affordance = load_metric_module("affordance")


class ReconstructionMetricTests(unittest.TestCase):
    def test_euclidean_threshold_and_chamfer(self):
        pred = np.array([[0., 0., 0.]], dtype=np.float32)
        for distance, expected_fscore in [(0., 1.), (.04, 1.), (.2, 0.)]:
            with self.subTest(distance=distance):
                gt = np.array([[distance, 0., 0.]], dtype=np.float32)
                cd, fscore = reconstruction.chamfer_distance_and_fscore(
                    pred, gt, threshold=.05, device="cpu"
                )
                self.assertAlmostEqual(cd, 2 * distance, places=6)
                self.assertAlmostEqual(fscore, expected_fscore, places=6)

    def test_asymmetric_clouds_match_direct_distance(self):
        pred = np.array([[0., 0., 0.], [0., .2, 0.], [0., 1., 0.]])
        gt = np.array([[.04, 0., 0.], [0., .21, 0.]])
        distances = np.linalg.norm(pred[:, None, :] - gt[None, :, :], axis=2)
        p_to_g = distances.min(axis=1)
        g_to_p = distances.min(axis=0)
        expected_cd = p_to_g.mean() + g_to_p.mean()
        precision = (p_to_g < .05).mean()
        recall = (g_to_p < .05).mean()
        expected_fscore = 2 * precision * recall / (precision + recall)
        for first, second in [(pred, gt), (gt, pred)]:
            with self.subTest(shape=first.shape):
                cd, fscore = reconstruction.chamfer_distance_and_fscore(
                    first, second, threshold=.05, device="cpu"
                )
                self.assertAlmostEqual(cd, expected_cd, places=6)
                self.assertAlmostEqual(fscore, expected_fscore, places=6)


class AffordanceMetricTests(unittest.TestCase):
    def test_tied_scores_are_order_invariant(self):
        for labels in ([1., 0.], [0., 1.]):
            with self.subTest(labels=labels):
                auc = affordance._roc_auc(torch.tensor([.5, .5]), torch.tensor(labels))
                self.assertAlmostEqual(auc.item(), .5)

    def test_mixed_ties_match_pairwise_auc_for_all_orders(self):
        scores = torch.tensor([.1, .3, .3, .6, .6])
        labels = torch.tensor([0., 1., 0., 1., 0.])
        # Independent definition: probability that a random positive is ranked
        # above a random negative, with half credit for equal scores.
        pos = scores[labels == 1][:, None]
        neg = scores[labels == 0][None, :]
        expected = ((pos > neg).float() + .5 * (pos == neg).float()).mean().item()
        for order in permutations(range(scores.numel())):
            idx = list(order)
            auc = affordance._roc_auc(scores[idx], labels[idx])
            self.assertAlmostEqual(auc.item(), expected, places=6)

    def test_strict_order_and_single_class_controls(self):
        for scores, labels, expected in [
            ([.8, .2], [1., 0.], 1.),
            ([.2, .8], [1., 0.], 0.),
            ([.8, .2], [1., 1.], .5),
            ([.8, .2], [0., 0.], .5),
        ]:
            with self.subTest(scores=scores, labels=labels):
                auc = affordance._roc_auc(torch.tensor(scores), torch.tensor(labels))
                self.assertAlmostEqual(auc.item(), expected)

    def test_training_validation_path(self):
        metric = affordance.AffordanceMetrics()
        for labels in ([1., 0.], [0., 1.]):
            with self.subTest(labels=labels):
                result = metric([torch.tensor([0., 0.])], [torch.tensor(labels)])
                self.assertAlmostEqual(result["auc"].item(), .5)


if __name__ == "__main__":
    unittest.main()
