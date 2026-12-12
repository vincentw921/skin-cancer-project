"""One real training batch and validation batch; no test-set evaluation."""
import json
import os
from pathlib import Path
import sys

JOB = Path(__file__).resolve().parent
launch = json.loads((JOB / 'launch.json').read_text())
os.environ.update(launch['environment'])
sys.path.insert(0, str(JOB / 'source_snapshot/src'))
from training_queue import idle_gpus

available = idle_gpus()
if not available:
    raise RuntimeError('No idle GPU available for preflight')
os.environ['CUDA_VISIBLE_DEVICES'] = available[0]['uuid']

import torch
import main_avg
from models.adapters import adapter_parameter_counts

torch.manual_seed(0)
plan = json.loads((JOB / 'experiments/manifest.json').read_text())
args = main_avg.parse_args(plan['runs'][0]['command'][2:])
device = torch.device('cuda:0')
module, classes, multilabel = main_avg.load_dataset_module(args)
assert not multilabel
model = main_avg.build_model(args, len(classes), device)
assert not any(p.requires_grad for p in model.backbone.parameters())
assert len(model.adapters) == 11 and model.adapter_placement == 'parallel'
assert len({id(adapter.conv) for adapter in model.adapters}) == 11
for adapter in model.adapters:
    assert adapter.conv.kernel_size == (3, 3) and adapter.conv.groups == 768
    assert adapter.pointwise_conv.groups == 8
    assert isinstance(adapter.norm, torch.nn.GroupNorm)
    assert adapter.norm.num_groups == 8
assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 926226
train, val, test = module.get_datasets(args.image_size, args.batch_size, num_workers=0)
optimizer = torch.optim.AdamW(main_avg.optimizer_groups(model, args), weight_decay=1e-4)
criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
scaler = torch.amp.GradScaler('cuda')
train_loss, _ = module.train_one_epoch(model, [next(iter(train))], optimizer, criterion, device, scaler)
val_loss, _ = module.validate_one_epoch(model, [next(iter(val))], criterion, device)
assert torch.isfinite(torch.tensor([train_loss, val_loss])).all()
assert all(torch.isfinite(p).all() for p in model.parameters())
record = {'method': 'ScopeMix', 'passed': True, 'physical_gpu': available[0]['index'],
          'train_loss': train_loss, 'validation_loss': val_loss,
          'trainable_params': 926226,
          'adapter_counts': adapter_parameter_counts(model.adapters, model.adapter_scales),
          'split_sizes': [len(loader.dataset) for loader in (train, val, test)],
          'peak_allocated_MiB': torch.cuda.max_memory_allocated() // 2**20}
(JOB / 'preflight.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record), flush=True)
