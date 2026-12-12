"""Shared-filter correctness and parameter budgets, without pretrained downloads."""
import io
from pathlib import Path
import sys
import unittest

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models.adapters import ADAPTER_MODES, adapter_parameter_counts, build_adapters, resolve_dw_config

CONFIG = {"norm_type": "group", "norm_position": "post", "pointwise_mix_groups": 8}


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def bank(self, mode, shapes=None, **kwargs):
        return build_adapters(shapes or [(16, 4, 4)] * 3,
                              {**CONFIG, "adapter_mode": mode, **kwargs})

    def test_filters_are_tied_but_norms_and_modulation_are_local(self):
        for mode in ADAPTER_MODES:
            for mixer in ("grouped", "low_rank"):
                with self.subTest(mode=mode, mixer=mixer):
                    adapters = self.bank(mode, pointwise_mix_mode=mixer, spatial_gating=True)
                    names = ["conv", "gate_conv"] + (["pointwise_conv"] if mixer == "grouped"
                                                     else ["pointwise_down", "pointwise_up"])
                    for name in names:
                        self.assertEqual(getattr(adapters[0], name) is getattr(adapters[1], name), mode != "independent")
                    self.assertIsNot(adapters[0].norm.weight, adapters[1].norm.weight)
                    self.assertIsInstance(adapters[0].norm, nn.GroupNorm)
                    if mode == "shared_modulated":
                        self.assertIsNot(adapters[0].input_scale, adapters[1].input_scale)
                        self.assertIsNot(adapters[0].input_shift, adapters[1].input_shift)
                    else:
                        self.assertIsNone(adapters[0].input_scale)

    def test_shared_gradient_equals_sum_of_independent_layer_gradients(self):
        shared = self.bank("shared_modulated")
        independent = self.bank("independent")
        for adapter in independent:
            adapter.load_state_dict({k: v for k, v in shared[0].state_dict().items()
                                     if k not in ("input_scale", "input_shift")})
        inputs = [torch.randn(2, 16, 4, 4) for _ in shared]
        targets = [torch.randn_like(x) for x in inputs]
        sum((a(x) * t).sum() for a, x, t in zip(shared, inputs, targets)).backward()
        sum((a(x) * t).sum() for a, x, t in zip(independent, inputs, targets)).backward()
        for name in ("conv", "pointwise_conv"):
            expected = sum(getattr(a, name).weight.grad for a in independent)
            torch.testing.assert_close(getattr(shared[0], name).weight.grad, expected, rtol=1e-5, atol=1e-5)
        for adapter in shared:
            self.assertGreater(adapter.norm.weight.grad.abs().sum().item(), 0)
            self.assertGreater(adapter.input_scale.grad.abs().sum().item(), 0)
            self.assertGreater(adapter.input_shift.grad.abs().sum().item(), 0)

    def test_modulation_starts_as_identity_and_changes_only_one_layer(self):
        torch.manual_seed(3)
        shared = self.bank("shared")
        torch.manual_seed(3)
        modulated = self.bank("shared_modulated")
        x = torch.randn(2, 16, 4, 4)
        for a, b in zip(shared, modulated):
            torch.testing.assert_close(a(x), b(x), rtol=0, atol=0)
        baseline = modulated[1](x).detach().clone()
        with torch.no_grad():
            modulated[0].input_scale[:, :8] *= 2
            modulated[0].input_shift[:, :8] += .5
        self.assertFalse(torch.allclose(modulated[0](x), shared[0](x)))
        torch.testing.assert_close(modulated[1](x), baseline)

    def test_independent_filters_have_independent_gradients(self):
        adapters = self.bank("independent")
        adapters[0](torch.randn(2, 16, 4, 4)).square().mean().backward()
        self.assertIsNotNone(adapters[0].conv.weight.grad)
        self.assertIsNone(adapters[1].conv.weight.grad)

    def test_stage_widths_get_separate_banks(self):
        shapes = [(16, 8, 8), (16, 8, 8), (32, 4, 4), (32, 4, 4)]
        adapters = self.bank("shared_modulated", shapes)
        self.assertIs(adapters[0].conv, adapters[1].conv)
        self.assertIs(adapters[2].conv, adapters[3].conv)
        self.assertIsNot(adapters[0].conv, adapters[2].conv)
        for adapter, (channels, height, width) in zip(adapters, shapes):
            x = torch.randn(2, channels, height, width)
            self.assertEqual(adapter(x).shape, x.shape)

    def test_optimizer_and_checkpoint_keep_unique_parameters(self):
        for mode in ("shared", "shared_modulated"):
            for mixer in ("grouped", "low_rank"):
                with self.subTest(mode=mode, mixer=mixer):
                    adapters = self.bank(mode, pointwise_mix_mode=mixer, spatial_gating=True)
                    optimizer = torch.optim.AdamW(adapters.parameters(), lr=.01)
                    params = optimizer.param_groups[0]["params"]
                    self.assertEqual(len(params), len({id(p) for p in params}))
                    x = torch.randn(2, 16, 4, 4)
                    sum(a(x).square().mean() for a in adapters).backward()
                    optimizer.step()
                    state = io.BytesIO()
                    torch.save({"adapters": adapters.state_dict(), "optimizer": optimizer.state_dict()}, state)
                    state.seek(0)
                    saved = torch.load(state, weights_only=True)
                    restored = self.bank(mode, pointwise_mix_mode=mixer, spatial_gating=True)
                    restored.load_state_dict(saved["adapters"])
                    other_optimizer = torch.optim.AdamW(restored.parameters(), lr=.01)
                    other_optimizer.load_state_dict(saved["optimizer"])
                    self.assertIs(restored[0].conv.weight, restored[2].conv.weight)
                    for a, b in zip(adapters, restored):
                        torch.testing.assert_close(a(x), b(x), rtol=0, atol=0)
                    self.assertEqual(len(other_optimizer.state), len(optimizer.state))

    def test_parameter_budgets_include_unique_filters_norms_modulation_and_alpha(self):
        # 11 useful insertion points for a 12-block CLS-token ViT.
        for width, expected in ((384, (257675, 31115, 39563)),
                                (768, (920843, 99083, 115979))):
            for mode, total in zip(ADAPTER_MODES, expected):
                with self.subTest(width=width, mode=mode):
                    adapters = self.bank(mode, [(width, 14, 14)] * 11)
                    scales = nn.Parameter(torch.full((11,), 1e-4))
                    counts = adapter_parameter_counts(adapters, scales)
                    self.assertEqual(counts["adapter_params"], total)
                    self.assertEqual(total, sum(p.numel() for p in adapters.parameters()) + scales.numel())
                    self.assertEqual(counts["adapter_norm_params"], 2 * width * 11)
                    self.assertEqual(counts["adapter_modulation_params"], 2 * width * 11 if mode == "shared_modulated" else 0)

    def test_autocast_preserves_shape_dtype_and_finite_gradients(self):
        adapters = self.bank("shared_modulated")
        x = torch.randn(2, 16, 4, 4, dtype=torch.bfloat16, requires_grad=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            output = sum(a(x) for a in adapters)
        self.assertEqual(output.dtype, x.dtype)
        self.assertEqual(output.shape, x.shape)
        output.float().square().mean().backward()
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(adapters[0].conv.weight.grad).all())

    def test_invalid_config_fails_clearly(self):
        for config in ({"unknown_key": True}, {"adapter_mode": "bad"}, {"kernel_size": 2},
                       {"groupnorm_groups": 0}, {"pointwise_mix_groups": 0}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                build_adapters([(16, 4, 4)], config)
        self.assertEqual(resolve_dw_config()["adapter_mode"], "independent")


if __name__ == "__main__":
    unittest.main()
