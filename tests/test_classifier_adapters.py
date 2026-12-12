"""Exercise classifier wiring with tiny random backbones, without downloads."""
from contextlib import ExitStack
import importlib
from pathlib import Path
import sys
import unittest
from unittest import mock

import torch
from torch import nn
from timm.models.vision_transformer import VisionTransformer
from transformers import DINOv3ViTConfig, DINOv3ViTModel, Swinv2Config, Swinv2Model, ViTConfig, ViTModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from main_avg import MODELS
from models.adapters import ADAPTER_MODES, adapter_parameter_counts


class TinyIBOT(VisionTransformer):
    """Local token preparation matching iBOT's backbone interface."""
    patch_size = 16

    def prepare_tokens_with_masks(self, x):
        return self.norm_pre(self.patch_drop(self._pos_embed(self.patch_embed(x))))


class ClassifierAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def make_model(self, family, mode):
        torch.manual_seed(12)
        module_name, class_name, _, _ = MODELS[family]
        module = importlib.import_module(module_name)
        with ExitStack() as stack:
            if family == "dinov3":
                config = DINOv3ViTConfig(image_size=32, patch_size=16, hidden_size=32,
                                         intermediate_size=64, num_hidden_layers=3, num_attention_heads=4)
                backbone = DINOv3ViTModel(config)
                stack.enter_context(mock.patch.object(module.AutoConfig, "from_pretrained", return_value=config))
                stack.enter_context(mock.patch.object(module.AutoModel, "from_pretrained", return_value=backbone))
            elif family in ("vit", "deit"):
                config = ViTConfig(image_size=32, patch_size=16, hidden_size=32,
                                   intermediate_size=64, num_hidden_layers=3, num_attention_heads=4)
                backbone = ViTModel(config, add_pooling_layer=False)
                vit_module = importlib.import_module("models.google_vit_classifier")
                stack.enter_context(mock.patch.object(vit_module.ViTConfig, "from_pretrained", return_value=config))
                stack.enter_context(mock.patch.object(vit_module.ViTModel, "from_pretrained", return_value=backbone))
            elif family == "swinv2":
                config = Swinv2Config(image_size=32, patch_size=4, embed_dim=16, depths=[2, 2],
                                      num_heads=[2, 4], window_size=2, drop_path_rate=0.)
                backbone = Swinv2Model(config, add_pooling_layer=False)
                stack.enter_context(mock.patch.object(module.Swinv2Config, "from_pretrained", return_value=config))
                stack.enter_context(mock.patch.object(module.Swinv2Model, "from_pretrained", return_value=backbone))
            else:
                cls = TinyIBOT if family == "ibot" else VisionTransformer
                backbone = cls(img_size=32, patch_size=16, embed_dim=32, depth=3,
                               num_heads=4, num_classes=0, dynamic_img_size=True)
                if family == "ibot":
                    stack.enter_context(mock.patch.object(module, "_load_ibot_backbone", return_value=backbone))
                else:
                    stack.enter_context(mock.patch.object(module.timm, "create_model", return_value=backbone))
            return getattr(module, class_name)(num_classes=3, image_size=32, use_dw=True,
                                               dw_config={"adapter_mode": mode, "norm_type": "group", "norm_position": "post"})

    def test_all_families_forward_backward_and_parameter_groups(self):
        for family in MODELS:
            head_reference = None
            random_reference = None
            for mode in ADAPTER_MODES:
                with self.subTest(family=family, mode=mode):
                    model = self.make_model(family, mode)
                    # Adapter initialization must not change head or data RNG.
                    if head_reference is None:
                        head_reference = model.head[1].weight.detach().clone()
                        random_reference = torch.get_rng_state().clone()
                    else:
                        torch.testing.assert_close(model.head[1].weight, head_reference, rtol=0, atol=0)
                        self.assertTrue(torch.equal(torch.get_rng_state(), random_reference))
                    self.assertEqual(len(model.adapters), 4 if family == "swinv2" else 2)
                    self.assertEqual(model.adapter_scales.numel(), len(model.adapters))
                    self.assertEqual(model.adapters[0].conv is model.adapters[1].conv, mode != "independent")
                    if family == "swinv2":
                        self.assertIsNot(model.adapters[1].conv, model.adapters[2].conv)
                    params = [*model.adapters.parameters(), model.adapter_scales, *model.head.parameters()]
                    optimizer = torch.optim.AdamW([
                        {"params": model.adapters.parameters(), "lr": .01},
                        {"params": [model.adapter_scales, *model.head.parameters()], "lr": .001},
                    ])
                    self.assertEqual(len(params), len({id(p) for p in params}))
                    model.eval()
                    logits = model(torch.randn(2, 3, 32, 32))
                    self.assertEqual(logits.shape, (2, 3))
                    nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
                    self.assertTrue(all(p.grad is None for p in model.backbone.parameters()))
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in params))
                    self.assertGreater(model.adapters[0].conv.weight.grad.abs().sum().item(), 0)
                    optimizer.step()
                    count = adapter_parameter_counts(model.adapters, model.adapter_scales)["adapter_params"]
                    head_count = sum(p.numel() for p in model.head.parameters())
                    self.assertEqual(count + head_count, sum(p.numel() for p in model.parameters() if p.requires_grad))


if __name__ == "__main__":
    unittest.main()
