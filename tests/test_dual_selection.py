"""Validate independent checkpoint selection and adapter regularization."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import main_avg as avg
from models.adapters import build_adapters
from models.baselines import AdaptFormer


class DualSelectionTests(unittest.TestCase):
    def test_cross_dataset_selection_flags(self):
        for dataset in ('retinamnist','gi','pneumoniamnist','brain','bloodmnist',
                        'pathmnist','octmnist','breast_cancer'):
            args=avg.parse_args(['--dataset',dataset,'--dual-checkpoint-selection',
                                '--output-dir','/tmp/cross-dataset-selection'])
            worker=avg.parse_args(avg.worker_command(args,0,0)[2:])
            self.assertTrue(worker.dual_checkpoint_selection)
            self.assertEqual(worker.medmnist_dataset,args.medmnist_dataset)
        for flags in (['--dataset','chestmnist'],
                      ['--dataset','medmnistv2','--medmnist-dataset','chestmnist']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                avg.parse_args([*flags,'--dual-checkpoint-selection'])

    def test_selection_counts_absent_classes_and_uses_one_pass(self):
        probs = np.array([[.8,.1,.1],[.1,.8,.1]])
        with mock.patch.object(avg, 'collect_predictions', return_value=(probs,np.array([0,1]))) as collect:
            metrics = avg.validation_selection_metrics(None,None,'cpu')
        collect.assert_called_once()
        self.assertEqual(metrics['accuracy'],1)
        self.assertAlmostEqual(metrics['macro_f1'],2/3)

    def test_two_distinct_checkpoints_ties_and_test_evaluations(self):
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone=torch.nn.Linear(2,2,bias=False)
                self.head=torch.nn.Linear(2,2,bias=False)
                self.use_dw=False
            def forward(self,x):
                return self.head(x)
        with tempfile.TemporaryDirectory() as directory:
            args=avg.parse_args(['--dataset','skin_cancer','--full-finetune','--dual-checkpoint-selection',
                                '--epochs','3','--seed','0','--gpu','0','--seeds','0','--gpu-ids','0',
                                '--output-dir',directory])
            model=Tiny(); epochs=[]; evaluated=[]
            def train(*a,**kw):
                epochs.append(1)
                with torch.no_grad():
                    model.head.weight.copy_(torch.eye(2)*(1 if len(epochs)==1 else -len(epochs)))
                return 0.,1.
            validation=[{'accuracy':.9,'macro_f1':.4},{'accuracy':.8,'macro_f1':.7},
                        {'accuracy':.9,'macro_f1':.7}]
            module=SimpleNamespace(train_one_epoch=train,validate_one_epoch=mock.Mock())
            loader=[(torch.eye(2),torch.tensor([0,1]))]
            original=avg.collect_predictions
            def collect(*a,**kw):
                evaluated.append(model.head.weight.detach().clone())
                self.assertEqual(len(epochs),3)  # Test data never enters checkpoint selection.
                return original(*a,**kw)
            with mock.patch.object(avg,'load_dataset_module',return_value=(module,['a','b'],False)), \
                 mock.patch.object(avg,'build_model',return_value=model), \
                 mock.patch.object(avg,'load_datasets',return_value=(loader,loader,loader,None)), \
                 mock.patch.object(avg,'validation_selection_metrics',side_effect=validation), \
                 mock.patch.object(avg,'collect_predictions',side_effect=collect), \
                 mock.patch.object(torch.cuda,'set_device'), \
                 mock.patch.object(torch,'device',return_value='cpu'), \
                 mock.patch.object(torch.amp,'GradScaler'), contextlib.redirect_stdout(io.StringIO()):
                avg.run_seed(args)
                avg.write_summary(args)
            module.validate_one_epoch.assert_not_called()
            folder=Path(directory)
            acc=torch.load(folder/'best_seed0.pt',weights_only=False)
            f1=torch.load(folder/'best_macro_f1_seed0.pt',weights_only=False)
            self.assertEqual((acc['epoch'],f1['epoch']),(1,2))  # Ties retain earliest checkpoint.
            self.assertEqual(len(evaluated),2)
            torch.testing.assert_close(evaluated[0],torch.eye(2))
            torch.testing.assert_close(evaluated[1],-2*torch.eye(2))
            summary=json.loads((folder/'summary.json').read_text())
            selections=summary['selection_results']
            self.assertEqual(selections['accuracy']['metrics']['accuracy']['mean'],1.)
            self.assertEqual(selections['macro_f1']['metrics']['accuracy']['mean'],0.)
            self.assertEqual(selections['macro_f1']['selected_epochs'],{'0':2})
            self.assertEqual(len((folder/'history_seed0.jsonl').read_text().splitlines()),3)

    def test_dropout_is_active_in_training_and_off_in_evaluation(self):
        bank=build_adapters([(16,8,8)],{'dropout':.1,'norm_type':'group','norm_position':'post'})
        baseline=build_adapters([(16,8,8)],{'dropout':0.,'norm_type':'group','norm_position':'post'})
        baseline.load_state_dict(bank.state_dict())
        x=torch.randn(8,16,8,8)
        bank.eval(); baseline.eval()
        torch.testing.assert_close(bank[0](x),baseline[0](x),rtol=0,atol=0)
        bank.train()
        y=bank[0](x)
        self.assertGreater((y==0).float().mean().item(),.07)
        self.assertFalse(torch.equal(y,bank[0](x)))
        af=AdaptFormer(16)
        self.assertEqual((af.dropout.p,af.scale),(.1,.1))
        with torch.no_grad():
            af.down.weight.zero_(); af.down.bias.fill_(1); af.up.weight.fill_(1)
        af.train()
        tokens=x[:,:,:,0].transpose(1,2)
        self.assertFalse(torch.equal(af(tokens,1,8),af(tokens,1,8)))
        af.eval()
        torch.testing.assert_close(af(tokens,1,8),af(tokens,1,8),rtol=0,atol=0)

    def test_new_settings_roundtrip(self):
        for variant in ('scale_init_01','dropout_01'):
            args=avg.parse_args(['--dataset','skin_cancer','--scopemix-ablation',variant,
                                '--dual-checkpoint-selection','--output-dir','/tmp/test-selection'])
            worker=avg.parse_args(avg.worker_command(args,0,0)[2:])
            self.assertTrue(worker.dual_checkpoint_selection)
            self.assertEqual(avg.model_kwargs(worker),avg.model_kwargs(args))
            cfg=avg.model_kwargs(args)
            self.assertEqual(cfg['adapter_scale_init'],.1 if variant=='scale_init_01' else 1e-4)
            self.assertEqual(cfg['dw_config']['dropout'],.1 if variant=='dropout_01' else 0.)
            self.assertNotIn('layer_overrides',cfg['dw_config'])


if __name__=='__main__':
    unittest.main()
