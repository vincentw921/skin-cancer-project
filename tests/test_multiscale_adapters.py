"""Shared {3,5,7} bank and all-layer DINOv3 integration, without downloads."""
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

import torch
from torch import nn
from transformers import DINOv3ViTConfig, DINOv3ViTModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import main_avg as avg
import benchmark_baselines as benchmark
from models import dinov3
from models.adapters import ADAPTER_MODES, build_adapters, adapter_parameter_counts

CONFIG = dict(kernel_sizes=[3, 5, 7], norm_type='group', norm_position='post')


class MultiscaleAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def bank(self, mode, count=3, width=16):
        return build_adapters([(width, 4, 4)] * count, {**CONFIG, 'adapter_mode': mode})

    def test_parallel_kernels_average_and_preserve_rectangular_shapes(self):
        adapter = build_adapters([(8, 4, 6)], {**CONFIG, 'norm_type': 'none', 'pointwise_mix': False})[0]
        # Identity-centered kernels with gains 1, 2, 3 must average to gain 2.
        for gain, conv in enumerate(adapter.conv.convs, 1):
            self.assertEqual(conv.groups, 8)
            with torch.no_grad():
                conv.weight.zero_()
                conv.bias.zero_()
                k = conv.kernel_size[0]
                conv.weight[:, 0, k // 2, k // 2].fill_(gain)
        x = torch.randn(2, 8, 4, 6)
        torch.testing.assert_close(adapter(x), 2 * nn.functional.gelu(x))

    def test_entire_bank_is_shared_and_gradients_accumulate_across_sites(self):
        shared = self.bank('shared_modulated')
        independent = self.bank('independent')
        for i in range(3):
            self.assertIs(shared[0].conv, shared[i].conv)
            self.assertIs(shared[0].pointwise_conv, shared[i].pointwise_conv)
            if i:
                self.assertIsNot(shared[0].norm, shared[i].norm)
                self.assertIsNot(shared[0].input_scale, shared[i].input_scale)
                self.assertIsNot(independent[0].conv, independent[i].conv)
            independent[i].load_state_dict({k:v for k,v in shared[0].state_dict().items()
                                            if k not in ('input_scale', 'input_shift')})
        inputs = [torch.randn(2, 16, 4, 4) for _ in shared]
        targets = [torch.randn_like(x) for x in inputs]
        for bank in (shared, independent):
            sum((a(x)*t).sum() for a,x,t in zip(bank, inputs, targets)).backward()
        shared_params = dict(shared[0].named_parameters())
        for name, parameter in shared_params.items():
            if name.startswith(('conv.', 'pointwise_conv.')):
                expected = sum(dict(a.named_parameters())[name].grad for a in independent)
                torch.testing.assert_close(parameter.grad, expected, rtol=2e-5, atol=2e-5)
        for adapter in shared:
            for parameter in (adapter.norm.weight, adapter.input_scale, adapter.input_shift):
                self.assertGreater(parameter.grad.abs().sum(), 0)

    def test_identity_modulation_and_checkpoint_optimizer_ties(self):
        torch.manual_seed(8)
        shared = self.bank('shared')
        torch.manual_seed(8)
        modulated = self.bank('shared_modulated')
        x = torch.randn(2, 16, 4, 4)
        for a,b in zip(shared, modulated):
            torch.testing.assert_close(a(x), b(x), rtol=0, atol=0)
        optimizer = torch.optim.AdamW(modulated.parameters(), lr=.01)
        sum(a(x).square().mean() for a in modulated).backward()
        optimizer.step()
        buffer = io.BytesIO()
        torch.save({'model':modulated.state_dict(), 'optimizer':optimizer.state_dict()}, buffer)
        buffer.seek(0)
        saved = torch.load(buffer, weights_only=True)
        restored = self.bank('shared_modulated')
        restored.load_state_dict(saved['model'])
        other = torch.optim.AdamW(restored.parameters(), lr=.01)
        other.load_state_dict(saved['optimizer'])
        params = other.param_groups[0]['params']
        self.assertEqual(len(params), len({id(p) for p in params}))
        for k in range(3):
            self.assertIs(restored[0].conv.convs[k].weight, restored[2].conv.convs[k].weight)
        for a,b in zip(modulated, restored):
            torch.testing.assert_close(a(x), b(x), rtol=0, atol=0)

    def test_twelve_site_parameter_budgets(self):
        for width, totals in ((384, (631308, 61068, 70284)), (768, (1704972, 158988, 177420))):
            for mode, expected in zip(ADAPTER_MODES, totals):
                with self.subTest(width=width, mode=mode):
                    bank = self.bank(mode, 12, width)
                    alpha = nn.Parameter(torch.full((12,), 1e-4))
                    counts = adapter_parameter_counts(bank, alpha)
                    self.assertEqual(counts['adapter_params'], expected)
                    self.assertEqual(expected, sum(p.numel() for p in bank.parameters()) + 12)

    def test_invalid_kernel_lists_and_single_kernel_checkpoint_names(self):
        for sizes in ([], [3,3], [2,5], [True,5], [3.0], '357', [-3,5]):
            with self.subTest(sizes=sizes), self.assertRaises(ValueError):
                build_adapters([(16,4,4)], {'kernel_sizes':sizes})
        original = build_adapters([(16,4,4)], {})[0]
        explicit = build_adapters([(16,4,4)], {'kernel_sizes':[3]})[0]
        self.assertEqual(set(original.state_dict()), set(explicit.state_dict()))
        explicit.load_state_dict(original.state_dict(), strict=True)

    def test_multiscale_autocast(self):
        bank = self.bank('shared_modulated')
        x = torch.randn(2,16,4,4,dtype=torch.bfloat16,requires_grad=True)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            y = sum(a(x) for a in bank)
        self.assertEqual(y.dtype, x.dtype)
        y.float().square().mean().backward()
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in bank.parameters()))

    def make_dino(self, mode):
        torch.manual_seed(32)
        config = DINOv3ViTConfig(image_size=64, patch_size=16, hidden_size=32, intermediate_size=64,
                                num_hidden_layers=12, num_attention_heads=4, num_register_tokens=2)
        backbone = DINOv3ViTModel(config)
        with mock.patch.object(dinov3.AutoConfig,'from_pretrained',return_value=config), \
             mock.patch.object(dinov3.AutoModel,'from_pretrained',return_value=backbone):
            return dinov3.DinoV3ViTB16Classifier(num_classes=3,image_size=64,use_dw=True,
                      adapter_placement='pre_block',dw_config={**CONFIG,'adapter_mode':mode})

    def test_all_twelve_sites_affect_cls_with_identical_head_and_rng(self):
        reference_head = reference_rng = None
        for mode in ADAPTER_MODES:
            with self.subTest(mode=mode):
                model = self.make_dino(mode).eval()
                self.assertEqual(len(model.adapters), 12)
                if reference_head is None:
                    reference_head = model.head[1].weight.detach().clone()
                    reference_rng = torch.get_rng_state().clone()
                else:
                    torch.testing.assert_close(model.head[1].weight, reference_head, rtol=0, atol=0)
                    self.assertTrue(torch.equal(torch.get_rng_state(), reference_rng))
                args = avg.parse_args(['--dataset','skin_cancer','--dw-design','multiscale','--adapter-mode',mode])
                groups = avg.optimizer_groups(model,args)
                grouped = [p for group in groups for p in group['params']]
                self.assertEqual(len(grouped),len(set(map(id,grouped))))
                self.assertEqual(set(map(id,grouped)),{id(p) for p in model.parameters() if p.requires_grad})
                image = torch.randn(2,3,64,64)
                nn.functional.cross_entropy(model(image),torch.tensor([0,1])).backward()
                self.assertTrue(all(p.grad is None for p in model.backbone.parameters()))
                self.assertTrue(torch.all(model.adapter_scales.grad.abs() > 0))
                for adapter in model.adapters:
                    for conv in adapter.conv.convs:
                        self.assertGreater(conv.weight.grad.abs().sum(),0)
                    self.assertGreater(adapter.norm.weight.grad.abs().sum(),0)
                    if mode == 'shared_modulated':
                        self.assertGreater(adapter.input_scale.grad.abs().sum(),0)
                        self.assertGreater(adapter.input_shift.grad.abs().sum(),0)

    def test_preblock_changes_patches_before_attention_and_leaves_prefixes(self):
        model = self.make_dino('shared_modulated').eval()
        image = torch.randn(1,3,64,64)
        embedded = model.backbone.embeddings(image).detach()
        seen = []
        hook = model._backbone_layers()[0].register_forward_pre_hook(lambda layer, args: seen.append(args[0].detach().clone()))
        with torch.no_grad():
            model(image)
        hook.remove()
        torch.testing.assert_close(seen[0][:,:3], embedded[:,:3], rtol=0, atol=0)
        self.assertGreater((seen[0][:,3:] - embedded[:,3:]).abs().max(),0)
        state = io.BytesIO()
        torch.save(model.state_dict(), state)
        state.seek(0)
        restored = self.make_dino('shared_modulated').eval()
        restored.load_state_dict(torch.load(state,weights_only=True),strict=True)
        torch.testing.assert_close(restored(image),model(image),rtol=0,atol=0)


class MultiscaleRunnerTests(unittest.TestCase):
    def test_worker_roundtrip_and_saved_constructor_settings(self):
        for mode in ADAPTER_MODES:
            args = avg.parse_args(['--dataset','skin_cancer','--adapter-mode',mode,'--dw-design','multiscale',
                                   '--output-dir','/tmp/unused-multiscale'])
            worker = avg.parse_args(avg.worker_command(args,2,3)[2:])
            self.assertEqual(worker.dw_design,'multiscale')
            self.assertEqual(avg.model_kwargs(args),avg.model_kwargs(worker))
            config = avg.model_kwargs(args)
            self.assertEqual(config['dw_config']['kernel_sizes'],[3,5,7])
            self.assertEqual(config['adapter_placement'],'pre_block')

    def test_invalid_combinations_fail_before_downloads(self):
        for flags in (['--method','mona'],['--full-finetune'],['--lora-rank','8'],['--model','deit']):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                avg.parse_args(['--dataset','skin_cancer','--dw-design','multiscale',*flags])

    def test_three_way_experiment_and_mixed_baseline_suite(self):
        args = benchmark.parse_args(['--output-dir','/tmp/unused-multiscale','--datasets','skin_cancer',
                                    '--methods',*ADAPTER_MODES,'--dw-design','multiscale'])
        plan = benchmark.make_plan(args)
        self.assertEqual(len(plan['runs']),3)
        for run in plan['runs']:
            resolved = avg.parse_args(run['command'][2:])
            self.assertEqual(resolved.dw_design,'multiscale')
            self.assertEqual(resolved.seeds,[0,1,2,3,4])
        args.methods.append('full_finetune')
        run = benchmark.make_plan(args)['runs'][-1]
        self.assertNotIn('--dw-design',run['command'])
        self.assertIsNone(run['dw_design'])


if __name__ == '__main__':
    unittest.main()
