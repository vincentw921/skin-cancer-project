import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import main_avg as avg
from utils.low_data import stratified_indices, subset_training_loader


class LabelDataset(Dataset):
    def __init__(self):
        self.labels = np.repeat([0, 1, 2], [53, 31, 16])[:, None]
        self.images = np.arange(100, dtype=np.uint8)[:, None]
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, index):
        return index, int(self.labels[index, 0])


class LowDataTests(unittest.TestCase):
    def test_nested_balanced_reproducible_without_consuming_rng(self):
        labels = LabelDataset().labels[:, 0]
        np.random.seed(42)
        state = np.random.get_state()
        previous = set()
        for fraction in (.1, .25, .5, 1.):
            indices = stratified_indices(labels, fraction, 3)
            self.assertTrue(previous <= set(indices))
            np.testing.assert_array_equal(indices, stratified_indices(labels, fraction, 3))
            for label in np.unique(labels):
                self.assertLessEqual(abs((labels[indices] == label).sum() - fraction * (labels == label).sum()), .5)
            previous = set(indices)
        self.assertEqual(previous, set(range(100)))
        np.testing.assert_array_equal(state[1], np.random.get_state()[1])
        self.assertFalse(np.array_equal(stratified_indices(labels, .25, 3), stratified_indices(labels, .25, 4)))

    def test_loader_weights_indices_and_full_data_identity(self):
        dataset = LabelDataset()
        weights = 1 / np.bincount(dataset.labels[:, 0])[dataset.labels[:, 0]]
        original = DataLoader(dataset, batch_size=4, sampler=WeightedRandomSampler(weights, 100))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "subset.json"
            loader, metadata = subset_training_loader(original, .25, 2, path)
            self.assertEqual(len(original.dataset), 100)
            self.assertIs(loader.dataset.dataset, original.dataset)
            self.assertIs(loader.collate_fn, original.collate_fn)
            self.assertEqual(loader.sampler.num_samples, len(loader.dataset))
            targets = dataset.labels[loader.dataset.indices, 0]
            for label in range(3):
                self.assertAlmostEqual(float(loader.sampler.weights[targets == label].sum()), 1.)
            self.assertTrue(set(next(iter(loader))[0].tolist()) <= set(loader.dataset.indices))
            self.assertEqual(json.loads(path.read_text())["indices"], loader.dataset.indices)
            same, full = subset_training_loader(original, 1., 2, path)
            self.assertIs(same, original)
            self.assertEqual(metadata["full_split_sha256"], full["full_split_sha256"])

    def test_flags_roundtrip_and_invalid_inputs(self):
        args = avg.parse_args(["--dataset", "brain", "--train-fraction", ".25", "--lora-rank", "16",
                               "--lora-lr", ".001", "--record-training-subset", "--output-dir", "/tmp/x"])
        worker = avg.parse_args(avg.worker_command(args, 3, 2)[2:])
        self.assertEqual((worker.train_fraction, worker.lora_lr, worker.record_training_subset), (.25, .001, True))
        for flags in (["--train-fraction", "0"], ["--train-fraction", "1.1"],
                      ["--train-fraction", "nan"], ["--lora-lr", ".001"],
                      ["--dataset", "chestmnist", "--train-fraction", ".5"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                avg.parse_args(["--dataset", "brain", *flags])

    def test_lora_rate_is_separate_and_legacy_default_unchanged(self):
        model = SimpleNamespace(backbone=torch.nn.Linear(2, 2), head=torch.nn.Linear(2, 2), use_dw=False)
        for flags, expected in (([], 2e-5), (["--lora-lr", ".001"], .001)):
            args = avg.parse_args(["--dataset", "brain", "--lora-rank", "16", *flags])
            groups = avg.optimizer_groups(model, args)
            self.assertEqual(groups[0]["lr"], expected)
            self.assertEqual(groups[1]["lr"], 1e-4)


if __name__ == "__main__":
    unittest.main()
