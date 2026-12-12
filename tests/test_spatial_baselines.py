from contextlib import ExitStack
import importlib
from pathlib import Path
import sys
import unittest
from unittest import mock

import torch
from transformers import Swinv2Config, Swinv2Model, ViTConfig, ViTModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import main_avg as avg
from models.spatial_baselines import SpatialBaselineClassifier
from test_classifier_adapters import TinyIBOT


class SpatialBaselineTests(unittest.TestCase):
    def make_model(self, family, method, size=32):
        torch.manual_seed(12)
        with ExitStack() as stack:
            if family == "deit":
                module = importlib.import_module("models.google_vit_classifier")
                config = ViTConfig(image_size=size, patch_size=16, hidden_size=32,
                                   intermediate_size=64, num_hidden_layers=2, num_attention_heads=4)
                backbone = ViTModel(config, add_pooling_layer=False)
                stack.enter_context(mock.patch.object(module.ViTConfig, "from_pretrained", return_value=config))
                stack.enter_context(mock.patch.object(module.ViTModel, "from_pretrained", return_value=backbone))
            elif family == "swinv2":
                module = importlib.import_module("models.swinv2_classifier")
                config = Swinv2Config(image_size=size, patch_size=4, embed_dim=16, depths=[2, 2],
                                      num_heads=[2, 4], window_size=2, drop_path_rate=0.)
                backbone = Swinv2Model(config, add_pooling_layer=False)
                stack.enter_context(mock.patch.object(module.Swinv2Config, "from_pretrained", return_value=config))
                stack.enter_context(mock.patch.object(module.Swinv2Model, "from_pretrained", return_value=backbone))
            else:
                module = importlib.import_module("models.ibot_classifier")
                backbone = TinyIBOT(img_size=size, patch_size=16, embed_dim=32, depth=2,
                                    num_heads=4, num_classes=0, dynamic_img_size=True)
                stack.enter_context(mock.patch.object(module, "_load_ibot_backbone", return_value=backbone))
            return SpatialBaselineClassifier(num_classes=3, backbone_family=family,
                                             method=method, image_size=size)

    def reference(self, model, images):
        if model.backbone_family == "ibot":
            x = model.backbone.prepare_tokens_with_masks(images)
            for block in model.backbone.blocks:
                x = block(x)
            x = model.backbone.norm(x)[:, 0]
        else:
            x = model.backbone(pixel_values=images, interpolate_pos_encoding=True).last_hidden_state
            x = x.mean(dim=1) if model.backbone_family == "swinv2" else x[:, 0]
        return model.head(x)

    def test_zero_corrections_match_native_backbones_including_shift_and_padding(self):
        for family, size in (("deit", 32), ("ibot", 32), ("swinv2", 32), ("swinv2", 36)):
            for method in ("convpass", "conv_adapter"):
                with self.subTest(family=family, size=size, method=method):
                    model = self.make_model(family, method, size).eval()
                    with torch.no_grad():
                        for block in model.baseline_adapters:
                            for adapter in block:
                                adapter.up.weight.zero_(); adapter.up.bias.zero_()
                        images = torch.randn(2, 3, size, size)
                        torch.testing.assert_close(model(images), self.reference(model, images), rtol=1e-5, atol=1e-6)

    def test_gradients_freezing_optimizer_and_checkpoint(self):
        for family in ("deit", "ibot", "swinv2"):
            for method in ("convpass", "conv_adapter"):
                with self.subTest(family=family, method=method):
                    model = self.make_model(family, method)
                    args = avg.parse_args(["--dataset", "skin_cancer", "--model", family, "--method", method])
                    groups = avg.optimizer_groups(model, args)
                    self.assertEqual({id(p) for g in groups for p in g["params"]},
                                     {id(p) for p in model.parameters() if p.requires_grad})
                    optimizer = torch.optim.AdamW(groups)
                    images = torch.randn(2, 3, 32, 32)
                    before = model.baseline_adapters[0][-1].up.weight.detach().clone()
                    for _ in range(2):
                        optimizer.zero_grad()
                        loss = torch.nn.functional.cross_entropy(model(images), torch.tensor([0, 1]))
                        loss.backward()
                        self.assertTrue(all(p.grad is None for p in model.backbone.parameters()))
                        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                            for p in model.baseline_adapters.parameters()))
                        optimizer.step()
                    self.assertFalse(torch.equal(before, model.baseline_adapters[0][-1].up.weight))
                    restored = self.make_model(family, method)
                    restored.load_state_dict(model.state_dict())
                    torch.testing.assert_close(model.eval()(images), restored.eval()(images))
                    worker = avg.parse_args(avg.worker_command(args, 0, 0)[2:] + ["--output-dir", "/tmp/spatial-test"])
                    self.assertEqual(avg.model_kwargs(args), avg.model_kwargs(worker))
                    self.assertEqual(avg.classifier_spec(args)[1], "SpatialBaselineClassifier")


if __name__ == "__main__":
    unittest.main()
