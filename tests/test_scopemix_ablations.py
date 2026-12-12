"""Controlled ScopeMix changes, checkpoint reconstruction and worker propagation."""
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

import torch
from transformers import DINOv3ViTConfig, DINOv3ViTModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import main_avg as avg
from models import dinov3
from models.adapters import build_adapters, adapter_parameter_counts, LayerNorm2d


class ScopeMixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def args(self, variant=None):
        return avg.parse_args(['--dataset', 'skin_cancer', '--image-size', '32',
                               '--output-dir', '/tmp/scopemix-test'] +
                              (['--scopemix-ablation', variant] if variant else []))

    def model(self, variant=None):
        torch.manual_seed(21)
        cfg = DINOv3ViTConfig(image_size=32, patch_size=16, hidden_size=32,
                              intermediate_size=64, num_hidden_layers=12, num_attention_heads=4)
        backbone = DINOv3ViTModel(cfg)
        kwargs = json.loads(json.dumps(avg.model_kwargs(self.args(variant), 7)))
        with mock.patch.object(dinov3.AutoConfig, 'from_pretrained', return_value=cfg), \
             mock.patch.object(dinov3.AutoModel, 'from_pretrained', return_value=backbone):
            return dinov3.DinoV3ViTB16Classifier(**kwargs)

    def test_topology_budgets_and_worker_roundtrip(self):
        budgets = {None:920843, 'late_groups4':1142027, 'token_layernorm':920843,
                   'channel_scale':929280, 'late_kernel5':957707,
                   'dwconv_only':84491, 'dwconv_groupnorm':101387, 'dwconv_pwconv':903947}
        for variant, expected in budgets.items():
            with self.subTest(variant=variant):
                args = self.args(variant)
                worker = avg.parse_args(avg.worker_command(args, 2, 4)[2:])
                self.assertEqual(avg.model_kwargs(worker), avg.model_kwargs(args))
                config = avg.model_kwargs(args)['dw_config']
                bank = build_adapters([(768,24,24)]*11, config)
                scales = torch.nn.Parameter(torch.full((11,768) if variant == 'channel_scale' else (11,), 1e-4))
                self.assertEqual(adapter_parameter_counts(bank, scales)['adapter_params'], expected)
                if variant in ('dwconv_only', 'dwconv_groupnorm'):
                    self.assertTrue(all(not a.pointwise_mix for a in bank))
                    norm = torch.nn.Identity if variant == 'dwconv_only' else torch.nn.GroupNorm
                    self.assertTrue(all(isinstance(a.norm, norm) for a in bank))
                else:
                    self.assertEqual([a.pointwise_conv.groups for a in bank],
                                     [8]*8+[4]*3 if variant == 'late_groups4' else [8]*11)
                if variant == 'dwconv_pwconv':
                    self.assertTrue(all(isinstance(a.norm, torch.nn.Identity) for a in bank))
                self.assertEqual([a.conv.kernel_size[0] for a in bank],
                                 [3]*8+[5]*3 if variant == 'late_kernel5' else [3]*11)
                self.assertEqual(len({id(a.conv) for a in bank}), 11)
                if variant == 'token_layernorm':
                    self.assertTrue(all(isinstance(a.norm, LayerNorm2d) for a in bank))

    def test_layernorm_does_not_mix_spatial_locations(self):
        norm = LayerNorm2d(32)
        x = torch.randn(2,32,4,4)
        y = x.clone(); y[:,:,0,0] += torch.randn(2,32)*10
        torch.testing.assert_close(norm(x)[:,:,1:,1:], norm(y)[:,:,1:,1:], rtol=0, atol=0)
        expected = torch.nn.functional.layer_norm(x.permute(0,2,3,1), (32,),
                    norm.norm.weight, norm.norm.bias, norm.norm.eps).permute(0,3,1,2)
        torch.testing.assert_close(norm(x), expected)

    def test_gradient_head_rng_and_checkpoint_reconstruction(self):
        baseline = self.model()
        baseline_rng = torch.get_rng_state()
        for variant in avg.SCOPEMIX_ABLATIONS:
            with self.subTest(variant=variant):
                model = self.model(variant)
                self.assertTrue(torch.equal(torch.get_rng_state(), baseline_rng))
                torch.testing.assert_close(model.head[1].weight, baseline.head[1].weight, rtol=0, atol=0)
                model.eval()
                x = torch.randn(2,3,32,32)
                if variant == 'channel_scale':
                    torch.testing.assert_close(model(x), baseline.eval()(x), rtol=0, atol=0)
                optimizer = torch.optim.AdamW(avg.optimizer_groups(model, self.args(variant)))
                model(x).square().mean().backward()
                self.assertTrue(all(p.grad is None for p in model.backbone.parameters()))
                for p in model.parameters():
                    if p.requires_grad:
                        self.assertIsNotNone(p.grad)
                        self.assertTrue(torch.isfinite(p.grad).all())
                if variant == 'channel_scale':
                    self.assertEqual(model.adapter_scales.grad.shape, (11,32))
                    self.assertGreater(model.adapter_scales.grad.std().item(), 0)
                optimizer.step()
                restored = self.model(variant).eval()
                restored.load_state_dict(model.state_dict(), strict=True)
                torch.testing.assert_close(restored(x), model(x), rtol=0, atol=0)

    def test_invalid_overrides_and_combinations(self):
        for overrides in ({'-12':{'kernel_size':5}}, {'0':{}, '-11':{}},
                          {'0':{'kernel_size':2}}, {'0':{'pointwise_mix_groups':3}},
                          {'0':{'adapter_mode':'shared'}}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                build_adapters([(32,2,2)]*11, {'layer_overrides':overrides})
        with self.assertRaises(ValueError):
            build_adapters([(32,2,2)]*11, {'adapter_mode':'shared','layer_overrides':{'-1':{'kernel_size':5}}})
        for flags in (['--method','convpass'], ['--dw-design','multiscale'],
                      ['--adapter-mode','shared'], ['--model','deit']):
            with self.subTest(flags=flags), self.assertRaises(SystemExit):
                avg.parse_args(['--dataset','skin_cancer','--scopemix-ablation','channel_scale',*flags])


if __name__ == '__main__':
    unittest.main()
