import gc
import json
import os
from pathlib import Path
import sys
import torch
import pandas as pd

ROOT = Path('/scr2/vincew/skin-cancer-research')
sys.path.insert(0, str(ROOT / 'src'))
import main_avg as avg
import main_skin_cancer as data
from models.baseline_config import BASELINE_METHODS

torch.set_num_threads(2)
torch.cuda.set_device(0)
frame = pd.read_csv(data.METADATA_PATH)
missing = [str(name) for name in frame.image if not (Path(data.IMAGE_DIR)/(str(name)+'.jpg')).is_file()]
if missing:
    raise RuntimeError(f'{len(missing)} missing dataset images, first: {missing[:3]}')
loaders = data.get_datasets(image_size=384, batch_size=16, num_workers=0)
batch = next(iter(loaders[0]))
print('Dataset verified:', len(frame), 'images; split sizes:', [len(loader.dataset) for loader in loaders], flush=True)
records = []
for method in BASELINE_METHODS:
    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    args = avg.parse_args(['--dataset', 'skin_cancer', '--method', method])
    model = avg.build_model(args, 7, 'cuda:0')
    optimizer = torch.optim.AdamW(avg.optimizer_groups(model, args), weight_decay=1e-4)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=.05)
    scaler = torch.amp.GradScaler('cuda')
    loss, _ = data.train_one_epoch(model, [batch], optimizer, criterion, 'cuda:0', scaler)
    val_loss, _ = data.validate_one_epoch(model, [batch], criterion, 'cuda:0')
    record = dict(method=method, train_loss=loss, validation_loss=val_loss,
                  peak_allocated_MiB=round(torch.cuda.max_memory_allocated()/1024**2),
                  trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad))
    print(json.dumps(record), flush=True)
    records.append(record)
    del model, optimizer, criterion, scaler
    gc.collect()
    torch.cuda.empty_cache()
Path(__file__).with_name('preflight.json').write_text(json.dumps(records, indent=2))
print('PREFLIGHT PASSED: all nine methods.', flush=True)
