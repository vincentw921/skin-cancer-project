"""Regression tests for the unified runner; no datasets, downloads, or GPUs needed."""

import contextlib
import importlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import main_avg as avg


class ArgumentTests(unittest.TestCase):
    def test_dataset_defaults(self):
        expected = {
            "skin_cancer": (100, 384, 0.0), "gi": (50, 384, 0.5),
            "brain": (100, 384, 0.5), "chest": (30, 512, 0.5),
            "eye_cancer": (100, 384, 0.0), "lung_cancer": (100, 384, 0.0),
            "breast_cancer": (20, 224, 0.5), "medmnistv2": (50, 224, 0.5),
        }
        for dataset, defaults in expected.items():
            with self.subTest(dataset=dataset):
                args = avg.parse_args(["--dataset", dataset])
                self.assertEqual((args.epochs, args.image_size, avg.model_kwargs(args)["dropout"]), defaults)
                size = "vitb16" if dataset == "skin_cancer" else "vits16"
                self.assertIn(size, args.model_ckpt)
                self.assertEqual(args.adapter_mode, "independent")
        for subset in avg.MEDMNIST_DATASETS:
            args = avg.parse_args(["--dataset", subset])
            self.assertEqual((args.dataset, args.medmnist_dataset), ("medmnistv2", subset))

    def test_worker_roundtrip(self):
        for dataset in [*avg.DATASETS, *avg.MEDMNIST_DATASETS]:
            for model in avg.MODELS:
                for mode in ([], ["--adapter-mode", "shared"], ["--adapter-mode", "shared_modulated"], ["--full-finetune"], ["--lora-rank", "16"]):
                    with self.subTest(dataset=dataset, model=model, mode=mode):
                        args = avg.parse_args([
                            "--dataset", dataset, "--model", model, *mode,
                            "--epochs", "2", "--batch-size", "3", "--image-size", "224",
                            "--model-ckpt", "custom/checkpoint", "--output-dir", "/tmp/test-avg-output",
                        ])
                        command = avg.worker_command(args, 23, 2)
                        worker = avg.parse_args(command[2:])
                        for key in ("dataset", "medmnist_dataset", "model", "epochs", "batch_size",
                                    "image_size", "adapter_mode", "model_ckpt",
                                    "output_dir", "full_finetune", "lora_rank"):
                            self.assertEqual(getattr(worker, key), getattr(args, key), key)
                        self.assertEqual((worker.seed, worker.gpu), (23, 2))

    def test_invalid_options_fail_before_training(self):
        invalid = [[], ["--dataset", "unknown"], ["--epochs", "0"], ["--lora-rank", "-1"],
                   ["--full-finetune", "--lora-rank", "16"], ["--adapter-mode", "bad"],
                   ["--adapter-mode", "shared", "--full-finetune"],
                   ["--adapter-mode", "shared_modulated", "--lora-rank", "8"], ["--seed", "0"], ["--gpu", "1"],
                   ["--seeds", "1", "1"], ["--seeds", "1"],
                   ["--medmnist-dataset", "pathmnist"]]
        for options in invalid:
            argv = options if not options or options[0] == "--dataset" else ["--dataset", "brain", *options]
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    avg.parse_args(argv)

    def test_help_does_not_import_training_dependencies(self):
        code = "import sys; import main_avg; assert 'torch' not in sys.modules; assert 'main_gi' not in sys.modules"
        subprocess.run([sys.executable, "-c", code], cwd=SRC, check=True)
        result = subprocess.run([sys.executable, str(SRC / "main_avg.py"), "--help"],
                                capture_output=True, text=True, check=True)
        self.assertIn("--dataset", result.stdout)


class RoutingTests(unittest.TestCase):
    def test_model_modes_and_constructors(self):
        for name, (module, class_name, checkpoint, size) in avg.MODELS.items():
            for flags in ([], ["--full-finetune"], ["--lora-rank", "8"]):
                args = avg.parse_args(["--dataset", "skin_cancer", "--model", name, *flags])
                constructor = mock.Mock()
                with mock.patch.object(avg.importlib, "import_module", return_value=SimpleNamespace(**{class_name: constructor})) as load:
                    avg.build_model(args, 7, "cpu")
                load.assert_called_once_with(module)
                kwargs = constructor.call_args.kwargs
                self.assertEqual(kwargs["num_classes"], 7)
                self.assertEqual(kwargs["use_dw"], not flags)
                self.assertEqual(kwargs["lora_rank"], 8 if "--lora-rank" in flags else 0)
                self.assertEqual(kwargs["image_size"], size or 384)
                if checkpoint:
                    self.assertEqual(kwargs["model_ckpt"], checkpoint)

    def test_loader_shapes_and_multilabel_dispatch(self):
        for dataset in [*avg.DATASETS, *avg.MEDMNIST_DATASETS]:
            args = avg.parse_args(["--dataset", dataset])
            med = args.dataset == "medmnistv2"
            classes = avg.FOLDER_CLASSES.get(args.dataset, ["a", "b"])
            module = SimpleNamespace(CLASS_NAMES=classes, get_datasets=mock.Mock(), MEDMNIST_2D_INFO={
                args.medmnist_dataset: {"class_names": classes, "multi_label": args.medmnist_dataset == "chestmnist"},
            })
            result = ("train", "val", "test")
            if med:
                result += (len(classes), classes, [0], [1], "pos_weight")
            elif dataset in ("gi", "brain"):
                result += (classes,)
            module.get_datasets.return_value = result
            with mock.patch.object(avg.importlib, "import_module", return_value=module) as load:
                loaded, names, multi = avg.load_dataset_module(args)
            load.assert_called_once_with(avg.DATASETS[args.dataset][0])
            self.assertIs(loaded, module)
            self.assertEqual(names, classes)
            self.assertEqual(multi, dataset == "chestmnist")
            self.assertEqual(avg.load_datasets(args, module, classes),
                             ("train", "val", "test", "pos_weight" if med else None))
            expected = {"image_size": args.image_size, "batch_size": args.batch_size}
            if med:
                expected["dataset_name"] = args.medmnist_dataset
            module.get_datasets.assert_called_once_with(**expected)


class MetricTests(unittest.TestCase):
    def test_medmnist_epoch_auroc_skips_constant_labels(self):
        from main_medmnistv2 import macro_auroc
        logits = torch.tensor([[2., 3., -1.], [-2., 4., 1.], [1., 5., 2.]])
        labels = torch.tensor([[1., 0., 0.], [0., 0., 1.], [1., 0., 1.]])
        self.assertEqual(macro_auroc(logits, labels), 1.)
        self.assertTrue(np.isnan(macro_auroc(logits, torch.zeros_like(labels))))

    def test_multiclass_with_absent_class(self):
        probs = np.array([[.8, .1, .1], [.2, .7, .1], [.2, .7, .1], [.6, .3, .1]])
        metrics = avg.compute_final_metrics(probs, np.array([0, 1, 1, 0]))
        self.assertEqual(metrics["accuracy"], 1)
        self.assertEqual(metrics["macro_auroc"], 1)
        self.assertAlmostEqual(metrics["macro_f1"], 2 / 3)

    def test_multilabel_threshold_and_undefined_auc(self):
        probs = np.array([[.9, .8], [.1, .5], [.8, .2]])
        labels = np.array([[1, 0], [0, 1], [1, 0]])
        metrics = avg.compute_final_metrics(probs, labels, True)
        self.assertAlmostEqual(metrics["mean_label_accuracy"], 5 / 6)
        self.assertAlmostEqual(metrics["exact_match_accuracy"], 2 / 3)
        self.assertAlmostEqual(metrics["macro_balanced_accuracy"], .875)
        self.assertAlmostEqual(metrics["macro_auroc"], .75)
        self.assertTrue(np.isnan(avg.compute_final_metrics(np.ones((3, 2)), np.ones((3, 2)), True)["macro_auroc"]))

    def test_prediction_activation_and_one_hot_labels(self):
        logits = torch.tensor([[2., -1.], [-1., 2.]])
        model = torch.nn.Identity()
        labels = torch.eye(2)
        probs, actual_labels = avg.collect_predictions(model, [(logits, labels)], "cpu")
        np.testing.assert_array_equal(actual_labels, [0, 1])
        np.testing.assert_allclose(probs.sum(axis=1), [1, 1])
        probs, actual_labels = avg.collect_predictions(model, [(logits, labels)], "cpu", True)
        np.testing.assert_array_equal(actual_labels, labels.numpy())
        np.testing.assert_allclose(probs, torch.sigmoid(logits).numpy())


class ExecutionTests(unittest.TestCase):
    def test_best_checkpoint_is_used_for_final_metrics(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = torch.nn.Linear(2, 2, bias=False)
                self.head = torch.nn.Linear(2, 2, bias=False)
                self.use_dw = False
            def forward(self, images):
                return self.head(images)

        with tempfile.TemporaryDirectory() as directory:
            args = avg.parse_args(["--dataset", "skin_cancer", "--seed", "0", "--gpu", "0",
                                  "--output-dir", directory, "--epochs", "2", "--full-finetune"])
            model = TinyModel()
            train_count = 0
            def train(*_args, **_kwargs):
                nonlocal train_count
                train_count += 1
                with torch.no_grad():
                    model.head.weight.copy_(torch.eye(2) * (1 if train_count == 1 else -1))
                return 0.0, 1.0
            module = SimpleNamespace(train_one_epoch=train,
                                     validate_one_epoch=mock.Mock(side_effect=[(0., .9), (0., .1)]))
            loader = [(torch.eye(2), torch.tensor([0, 1]))]
            with mock.patch.object(avg, "load_dataset_module", return_value=(module, ["a", "b"], False)), \
                 mock.patch.object(avg, "build_model", return_value=model), \
                 mock.patch.object(avg, "load_datasets", return_value=(loader, loader, loader, None)), \
                 mock.patch.object(torch.cuda, "set_device"), \
                 mock.patch.object(torch, "device", return_value="cpu"), \
                 mock.patch.object(torch.amp, "GradScaler"), contextlib.redirect_stdout(io.StringIO()):
                avg.run_seed(args)
            checkpoint = torch.load(Path(directory) / "best_seed0.pt", weights_only=False)
            self.assertEqual(checkpoint["epoch"], 1)
            metrics = json.loads((Path(directory) / ".metrics_seed0.json").read_text())
            self.assertEqual(metrics["accuracy"], 1)
            self.assertEqual(metrics["best_val_acc"], .9)

    def test_coordinator_summary_and_worker_failure(self):
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as directory:
                processes = []
                def launch(command):
                    args = avg.parse_args(command[2:])
                    metrics = avg.compute_final_metrics(np.eye(2), np.array([0, 1]))
                    metrics.update(trainable_params=10, total_params=100, trainable_pct=10,
                                   best_val_metric=.8)
                    (args.output_dir / f".metrics_seed{args.seed}.json").write_text(json.dumps(metrics))
                    process = mock.Mock(pid=100 + args.seed)
                    process.wait.return_value = int(fail)
                    process.poll.return_value = int(fail)
                    processes.append(process)
                    return process
                argv = ["--dataset", "brain", "--seeds", "1", "2", "--gpu-ids", "0", "1", "--output-dir", directory]
                with mock.patch.object(avg.subprocess, "Popen", side_effect=launch), contextlib.redirect_stdout(io.StringIO()):
                    if fail:
                        with self.assertRaises(RuntimeError):
                            avg.main(argv)
                    else:
                        avg.main(argv)
                self.assertEqual(len(processes), 2)
                output = Path(directory)
                self.assertEqual((output / "summary.txt").exists(), not fail)
                config = json.loads((output / "config.json").read_text())
                self.assertEqual(config["dataset_name"], "brain")
                self.assertEqual(config["model"]["image_size"], 384)
                if not fail:
                    self.assertIn("1.0000 +/- 0.0000", (output / "summary.txt").read_text())
                with self.assertRaises(ValueError):
                    avg.main(argv)


if __name__ == "__main__":
    unittest.main()
