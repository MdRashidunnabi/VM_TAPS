import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from datasets.set.agreidvid import AGReIDVid
from utils.metrics import R1_mAP_eval


class RetrievalProtocolTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.settings = SimpleNamespace(ROOT_DIR=str(self.root), EVAL_CASE="case1", SUBSET="all")
        self.cfg = SimpleNamespace(DATASETS=self.settings)
        self.add_track("train", 42, 0)
        self.add_track("train", 84, 5)
        self.add_track("case1_aerial_to_ground/query", 42, 5)
        self.add_track("case1_aerial_to_ground/gallery", 7, 0)
        self.add_track("case1_aerial_to_ground/gallery", 42, 0)
        self.add_track("case2_ground_to_aerial/query", 84, 0)
        self.add_track("case2_ground_to_aerial/gallery", 84, 5)

    def add_track(self, split, pid, camera):
        directory = self.root / split / str(pid) / f"track-{pid}"
        directory.mkdir(parents=True)
        (directory / f"C{camera}E0F001.jpg").touch()

    def test_directions_keep_original_evaluation_ids(self):
        first = AGReIDVid(self.cfg)
        self.assertEqual({row[1] for row in first.train}, {0, 1})
        self.assertEqual({row[1] for row in first.query}, {42})
        self.assertEqual({row[1] for row in first.gallery}, {7, 42})
        self.settings.EVAL_CASE = "case2"
        second = AGReIDVid(self.cfg)
        self.assertEqual(second.query[0][1:3], (84, 0))
        self.assertEqual(second.gallery[0][1:3], (84, 5))

    def test_missing_altitude_split_fails(self):
        self.settings.SUBSET = "all_day_all_ids_80_meters"
        with self.assertRaisesRegex(FileNotFoundError, "80_meters"):
            AGReIDVid(self.cfg)

    def test_gallery_excludes_queries_and_blind_ranking_needs_no_matches(self):
        metric = R1_mAP_eval(num_query=2, feat_norm=False, gallery_only=True)
        metric.reset()
        metric.update((torch.tensor([[0.0], [1.0], [2.0], [3.0]]), [42, 42, 7, 42], [5, 4, 0, 0]))
        cmc, mean_ap, distances, *_ = metric.compute()
        self.assertEqual(distances.shape, (2, 2))
        self.assertEqual(cmc[0], 0)
        self.assertAlmostEqual(mean_ap, 0.5)

        metric.reset_v2()
        metric.update_v2((torch.tensor([[0.0], [1.0], [2.0]]), [1, 2, 3], [0, 0, 1], ["q1", "q2", "g"]))
        cmc, mean_ap, _, distances, *_ = metric.compute_v2(rankings_only=True)
        self.assertEqual(distances.shape, (2, 1))
        self.assertIsNone(cmc)
        self.assertIsNone(mean_ap)


if __name__ == "__main__":
    unittest.main()
