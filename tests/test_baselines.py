"""Offline baseline checks using real, tiny DINOv3 transformer blocks."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import torch
from torch import nn
from transformers import DINOv3ViTConfig, DINOv3ViTModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import main_avg as avg
import benchmark_baselines as benchmark
from models import dinov3
from models.baseline_config import BASELINE_METHODS
from models.baselines import FreqFit, spatial_tokens
from models.dinov3_baselines import DinoV3BaselineClassifier


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def make_model(self, method):
        torch.manual_seed(19)
        config = DINOv3ViTConfig(image_size=32, patch_size=16, hidden_size=32,
                                intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                                num_register_tokens=2)
        backbone = DINOv3ViTModel(config)
        with mock.patch.object(dinov3.AutoConfig, "from_pretrained", return_value=config), \
             mock.patch.object(dinov3.AutoModel, "from_pretrained", return_value=backbone):
            return DinoV3BaselineClassifier(num_classes=3, image_size=32, method=method)

    def test_all_methods_gradient_optimizer_and_checkpoint(self):
        reference_head = None
        reference_rng = None
        for method in BASELINE_METHODS:
            with self.subTest(method=method):
                model = self.make_model(method)
                if reference_head is None:
                    reference_head = model.head[1].weight.detach().clone()
                    reference_rng = torch.get_rng_state().clone()
                else:
                    torch.testing.assert_close(model.head[1].weight, reference_head, rtol=0, atol=0)
                    self.assertTrue(torch.equal(torch.get_rng_state(), reference_rng))
                model.train()
                self.assertEqual(model.backbone.training, method != "linear_probe")
                args = avg.parse_args(["--dataset", "brain", "--method", method])
                groups = avg.optimizer_groups(model, args)
                trainable = [p for p in model.parameters() if p.requires_grad]
                grouped = [p for group in groups for p in group["params"]]
                self.assertEqual(len(grouped), len(set(map(id, grouped))))
                self.assertEqual(set(map(id, trainable)), set(map(id, grouped)))
                optimizer = torch.optim.AdamW(groups)
                images = torch.randn(2, 3, 32, 32)
                for _ in range(2):
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(images)
                    self.assertEqual(logits.shape, (2, 3))
                    nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                        for p in model.baseline_adapters.parameters()))
                    if method != "full_finetune":
                        self.assertTrue(all(p.grad is None for p in model.backbone.parameters()))
                    else:
                        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                            for p in model.backbone.parameters()))
                    optimizer.step()
                if method == "linear_probe":
                    self.assertEqual(set(map(id, trainable)), set(map(id, model.head.parameters())))
                else:
                    self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in trainable))
                restored = self.make_model(method)
                buffer = io.BytesIO()
                torch.save(model.state_dict(), buffer)
                buffer.seek(0)
                restored.load_state_dict(torch.load(buffer, weights_only=True))
                model.eval()
                restored.eval()
                torch.testing.assert_close(model(images), restored(images), rtol=0, atol=0)

    def test_zero_initialized_methods_preserve_backbone_predictions(self):
        images = torch.randn(2, 3, 32, 32)
        reference = self.make_model("linear_probe").eval()(images)
        for method in ("adaptformer", "convpass", "full_finetune"):
            torch.testing.assert_close(self.make_model(method).eval()(images), reference)

    def test_frozen_backbone_does_not_block_input_gradients_for_peft(self):
        for method in ("adaptformer", "convpass", "mona", "conv_adapter", "telescopic", "freqfit", "lka"):
            with self.subTest(method=method):
                model = self.make_model(method).eval()
                image = torch.randn(1, 3, 32, 32, requires_grad=True)
                model(image).sum().backward()
                self.assertGreater(image.grad.abs().sum(), 0)

    def test_autocast(self):
        for method in BASELINE_METHODS:
            with self.subTest(method=method):
                model = self.make_model(method)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    logits = model(torch.randn(2, 3, 32, 32))
                    loss = logits.float().square().mean()
                loss.backward()
                self.assertTrue(torch.isfinite(logits).all())

    def test_spatial_prefixes_are_isolated_and_rectangular_grid_supported(self):
        x = torch.zeros(1, 9, 2)  # 3 prefix + 2x3 patches
        x[:, 0] = 7
        conv = nn.Conv2d(2, 2, 3, padding=1, groups=2, bias=False)
        nn.init.ones_(conv.weight)
        y = spatial_tokens(x, 2, 3, conv)
        torch.testing.assert_close(y, x)
        y = spatial_tokens(x, 2, 3, lambda z: z * 2, filter_prefix=False)
        torch.testing.assert_close(y[:, :3], x[:, :3])

    def test_freqfit_frequency_response_and_prefix_identity(self):
        module = FreqFit(2, 6)
        with torch.no_grad():
            module.weight[..., 0].fill_(1)
            module.weight[..., 1].zero_()
            module.scale.fill_(2)
            module.shift.fill_(3)
        x = torch.randn(2, 9, 2)
        delta = module(x, 2, 3)
        torch.testing.assert_close(delta[:, :3], torch.zeros_like(x[:, :3]))
        torch.testing.assert_close(delta[:, 3:], x[:, 3:] * 2 + 3)
        with self.assertRaises(ValueError):
            module(x, 2, 2)

    def test_topology_and_published_width_schedule(self):
        for method, count in (("adaptformer", 1), ("convpass", 2), ("mona", 2), ("conv_adapter", 1),
                              ("telescopic", 2), ("freqfit", 1), ("lka", 1)):
            model = self.make_model(method)
            self.assertEqual([len(block) for block in model.baseline_adapters], [count] * 3)
        # ViT-B default: increasing widths from the published CLIPSeg source.
        from models.baselines import Telescopic
        widths = [Telescopic(768, max(8, int(64 * (i + 1) / 12 * .5))).down.out_features for i in range(12)]
        self.assertEqual(widths, [8, 8, 8, 10, 13, 16, 18, 21, 24, 26, 29, 32])


class BaselineRunnerTests(unittest.TestCase):
    def test_methods_worker_roundtrip(self):
        for method in BASELINE_METHODS:
            args = avg.parse_args(["--dataset", "brain", "--method", method, "--output-dir", "/tmp/unused",
                                  "--adapter-lr", ".002", "--head-lr", ".0003"])
            worker = avg.parse_args(avg.worker_command(args, 3, 0)[2:])
            for key in ("method", "baseline_config", "full_finetune", "adapter_lr", "head_lr", "backbone_lr"):
                self.assertEqual(getattr(args, key), getattr(worker, key))
            self.assertFalse(avg.model_kwargs(args)["use_dw"])

    def test_invalid_methods_and_configs(self):
        for flags in (["--method", "mona", "--model", "vit"], ["--method", "lka", "--adapter-mode", "shared"],
                      ["--method", "lka", "--baseline-config", '{"kernel_size":4}'],
                      ["--method", "mona", "--baseline-config", '{"bottleneck":true}'],
                      ["--method", "linear_probe", "--baseline-config", '{"bottleneck":8}'],
                      ["--baseline-config", "[]"], ["--adapter-lr", "nan"]):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                avg.parse_args(["--dataset", "brain", *flags])

    def test_matrix_includes_full_finetune_and_uses_common_checkpoint(self):
        args = benchmark.parse_args(["--output-dir", "/tmp/unused", "--datasets", "brain", "chestmnist"])
        plan = benchmark.make_plan(args)
        self.assertEqual(len(plan["runs"]), 2 * len(benchmark.METHODS))
        for dataset in args.datasets:
            self.assertIn("full_finetune", [r["method"] for r in plan["runs"] if r["dataset"] == dataset])
        self.assertEqual({r["model_ckpt"] for r in plan["runs"]}, {benchmark.DEFAULT_CHECKPOINT})

    def test_collect_marks_missing_and_preserves_multilabel_metric(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = benchmark.parse_args(["--output-dir", directory, "--datasets", "chestmnist",
                                         "--methods", "linear_probe", "full_finetune"])
            plan = benchmark.make_plan(args)
            first = plan["runs"][0]
            output = Path(first["output_dir"])
            output.mkdir(parents=True)
            summary = {key: first[key] for key in ("method", "model_ckpt", "seeds")}
            summary.update(dataset="medmnistv2_chestmnist", trainable_params=12,
                           metrics={"exact_match_accuracy": {"mean": .2, "std": .1}})
            (output / "summary.json").write_text(json.dumps(summary))
            with contextlib.redirect_stdout(io.StringIO()):
                benchmark.collect(root, plan)
            table = (root / "results.csv").read_text()
            self.assertIn("full_finetune,missing", table)
            self.assertIn("exact_match_accuracy", table)
            summary["model_ckpt"] = "wrong"
            (output / "summary.json").write_text(json.dumps(summary))
            with self.assertRaises(ValueError):
                benchmark.collect(root, plan)

    def test_archived_failures_are_not_reported_as_unstarted_or_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = benchmark.parse_args(["--output-dir", directory, "--datasets", "skin_cancer",
                                         "--methods", "mona", "lka", "telescopic"])
            plan = benchmark.make_plan(args)
            plan["archive_only"] = True
            for run, state in zip(plan["runs"], ("failed", "failed", "not_started")):
                run["status"] = state
            with contextlib.redirect_stdout(io.StringIO()):
                benchmark.collect(root, plan)
            table = (root / "results.csv").read_text()
            self.assertIn("mona,failed", table)
            self.assertIn("lka,failed", table)
            self.assertIn("telescopic,not_started", table)
            (root / "manifest.json").write_text(json.dumps(plan))
            with mock.patch.object(benchmark.subprocess, "run") as launch, self.assertRaisesRegex(ValueError, "archive"):
                benchmark.main(["--output-dir", directory, "--run"])
            launch.assert_not_called()
            plan["runs"][0]["status"] = "complete"
            with self.assertRaisesRegex(ValueError, "without a summary"):
                benchmark.collect(root, plan)


if __name__ == "__main__":
    unittest.main()
