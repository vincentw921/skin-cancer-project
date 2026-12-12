"""One-time, checked consolidation of the two stopped skin-cancer baseline suites."""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import sys

ROOT = Path('/scr2/vincew/skin-cancer-research')
SOURCES = {
    'initial': ROOT/'runs/skin_cancer_dinov3_9methods_20261111T192650Z',
    'remaining': ROOT/'runs/skin_cancer_dinov3_remaining_20261113T183059Z',
}
TARGET = ROOT/'runs/skin_cancer_dinov3_comparison'
METHODS = ['linear_probe','full_finetune','adaptformer','convpass','mona',
           'conv_adapter','telescopic','freqfit','lka']
COMPLETE = {'linear_probe','full_finetune','adaptformer','convpass','conv_adapter','freqfit'}
FAILED = {'mona','lka'}
PROTOCOL_KEYS = ['dataset','model_ckpt','image_size','epochs','batch_size','seeds',
                 'adapter_lr','head_lr','backbone_lr']

def load(path):
    return json.loads(path.read_text())

def save(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n')

def inventory(root):
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}

def link(path,target):
    path.symlink_to(os.path.relpath(target,path.parent),target_is_directory=True)

def fingerprint(path):
    stat=path.stat()
    return [stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]

assert not TARGET.exists(), f'Refusing to overwrite {TARGET}'
for source in SOURCES.values():
    assert source.is_dir() and not source.is_symlink()
    assert load(source/'status.json')['state'] in ('failed','cancelled','completed','blocked_dependency')
# Refuse to relocate an experiment with an active training/queue process.
for process in Path('/proc').iterdir():
    if not process.name.isdigit():
        continue
    try:
        argv=(process/'cmdline').read_bytes().decode(errors='replace').split('\0')
    except (FileNotFoundError,PermissionError,ProcessLookupError):
        continue
    for arg in argv:
        if any(arg.startswith(str(source)+'/') for source in SOURCES.values()) and Path(arg).name in ('queue.py','main_avg.py','benchmark_baselines.py'):
            raise RuntimeError(f'Experiment process still running: {process.name}')
launches={label:load(source/'launch.json') for label,source in SOURCES.items()}
snapshots={label:inventory(source/'source_snapshot') for label,source in SOURCES.items()}
assert snapshots['initial']==snapshots['remaining'], 'Source snapshots differ'
assert launches['initial']['metadata_sha256']==launches['remaining']['metadata_sha256']
plans={label:load(source/'experiments/manifest.json') for label,source in SOURCES.items()}
protocol=None
selected=[]
artifacts={}
for method in METHODS:
    label='remaining' if method in ('conv_adapter','freqfit','lka') else 'initial'
    source=SOURCES[label]
    run=next(r for r in plans[label]['runs'] if r['method']==method).copy()
    folder=Path(run['output_dir'])
    config=load(folder/'config.json') if (folder/'config.json').exists() else None
    if config:
        current={key:config[key] for key in PROTOCOL_KEYS}
        if protocol is None:
            protocol=current
        assert current==protocol, f'Protocol differs for {method}'
    if method in COMPLETE:
        summary=load(folder/'summary.json')
        assert summary['method']==method and summary['seeds']==[0,1,2,3,4]
        assert summary['dataset']=='skin_cancer' and summary['model_ckpt']==run['model_ckpt']
        metrics=[load(folder/f'.metrics_seed{seed}.json') for seed in summary['seeds']]
        for metric,aggregate in summary['metrics'].items():
            values=[item[metric] for item in metrics]
            assert math.isclose(statistics.mean(values),aggregate['mean'],abs_tol=1e-12)
            assert math.isclose(statistics.stdev(values),aggregate['std'],abs_tol=1e-12)
        assert all((folder/f'best_seed{seed}.pt').is_file() for seed in summary['seeds'])
        state='complete'
    elif method in FAILED:
        log=(source/'logs/training.log').read_text()
        assert any('CalledProcessError:' in line and f"'--method', '{method}'" in line for line in log.splitlines())
        assert 'RuntimeError: Non-finite loss (nan)' in log
        state='failed'
    else:
        assert not folder.exists()
        state='not_started'
    for file in folder.rglob('*') if folder.exists() else []:
        if file.is_file():
            artifacts[f'{method}/{file.relative_to(folder)}']=fingerprint(file)
    run.update(status=state,source_launch=label,original_output_dir=str(folder),dw_design=None,
               artifacts_available_before_consolidation=folder.exists())
    if state=='failed':
        run.update(failure_reason='Non-finite loss (NaN); all five seed workers exited unsuccessfully.',
                   failure_log=str(TARGET/'archives'/label/'logs/training.log'))
        if not folder.exists():
            run['artifact_note']='Original method directory was already absent at consolidation; failure is preserved in the launch log.'
    selected.append(run)
print('Verified matching snapshots and protocol, six five-seed summaries, and failure evidence.',flush=True)

TARGET.mkdir()
(TARGET/'archives').mkdir()
(TARGET/'experiments/skin_cancer').mkdir(parents=True)
# Write the move plan before changing any existing artifact paths.
save(TARGET/'consolidation_plan.json',{'sources':{k:str(v) for k,v in SOURCES.items()},
     'target':str(TARGET),'selected_runs':selected,'artifact_fingerprints_before':artifacts})
for label,source in SOURCES.items():
    archive=TARGET/'archives'/label
    source.rename(archive)
    link(source,archive)

(SOURCES['initial']/'source_snapshot').rename(TARGET/'source_snapshot')
link(TARGET/'archives/initial/source_snapshot',TARGET/'source_snapshot')
# All non-cache bytes of this duplicate were checked above; retain one shared copy.
shutil.rmtree(TARGET/'archives/remaining/source_snapshot')
link(TARGET/'archives/remaining/source_snapshot',TARGET/'source_snapshot')
save(TARGET/'source_inventory.json',snapshots['initial'])

for run in selected:
    old=Path(run['original_output_dir'])
    new=TARGET/'experiments/skin_cancer'/run['method']
    if old.exists():
        old.rename(new)
        link(TARGET/'archives'/run['source_launch']/'experiments/skin_cancer'/run['method'],new)
    else:
        new.mkdir()
    run['original_command']=run['command']
    run['command']=list(run['command'])
    run['command'][1]=str(TARGET/'source_snapshot/src/main_avg.py')
    position=run['command'].index('--output-dir')+1
    run['command'][position]=str(new)
    run['output_dir']=str(new)
    save(new/'run_status.json',{key:value for key,value in run.items() if key not in ('command','original_command')})

manifest={'schema_version':2,'archive_only':True,'runs':selected,
          'source_snapshot':str(TARGET/'source_snapshot'), 'shared_protocol':protocol,
          'metadata_sha256':launches['initial']['metadata_sha256'],
          'source_launches':{label:str(TARGET/'archives'/label) for label in SOURCES}}
save(TARGET/'experiments/manifest.json',manifest)
for label in SOURCES:
    archive=TARGET/'archives'/label
    (archive/'README.md').rename(archive/'README.original.md')
    (archive/'README.md').write_text(f'# Archived launch: {label}\n\nThis launch is archived within the consolidated [comparison](../../README.md).\nOriginal logs, commands, settings and statuses are retained.\nMethod folders and the source snapshot link to the consolidated copies.\nThe former queue is disabled; old PIDs in README.original.md are historical.\n')
    if not (archive/'CANCELLED.json').exists():
        save(archive/'CANCELLED.json',{'state':'archived','reason':'Launch consolidated; queue disabled.'})
    assert "JOB / 'CANCELLED.json'" in (archive/'queue.py').read_text()
# Renames must preserve the actual files, including checkpoint inode and timestamps.
for relative,expected in artifacts.items():
    assert fingerprint(TARGET/'experiments/skin_cancer'/relative)==expected, relative
assert inventory(TARGET/'source_snapshot')==snapshots['initial']
for source in SOURCES.values():
    assert source.is_symlink() and (source/'source_snapshot/src/main_avg.py').is_file()
for run in selected:
    if run['artifacts_available_before_consolidation']:
        assert Path(run['original_output_dir']).resolve()==Path(run['output_dir'])

sys.path.insert(0,str(ROOT/'src'))
from benchmark_baselines import collect
collect(TARGET/'experiments',manifest)
rows=['| Method | Status | Test accuracy (%) | Balanced accuracy (%) | Macro AUROC (%) |',
      '| --- | --- | ---: | ---: | ---: |']
for run in selected:
    if run['status']=='complete':
        summary=load(Path(run['output_dir'])/'summary.json')
        values=[f"{summary['metrics'][metric]['mean']*100:.2f} ± {summary['metrics'][metric]['std']*100:.2f}"
                for metric in ('accuracy','balanced_accuracy','macro_auroc')]
    else:
        values=['—']*3
    rows.append('| '+ ' | '.join([run['method'],run['status'],*values])+' |')
report='\n'.join(rows)+'\n'
(TARGET/'summary.md').write_text('# Skin cancer — DINOv3 ViT-B/16\n\nMean ± sample SD across seeds 0–4; final test metrics use each seed\'s best validation checkpoint.\n\n'+report)
summary={'state':'consolidated','created_at':datetime.now(timezone.utc).isoformat(),
         'counts':{'complete':6,'failed':2,'not_started':1},'training_active':False,
         'checkpoint_files_preserved':sum(name.endswith('.pt') for name in artifacts),
         'method_statuses':{run['method']:run['status'] for run in selected}}
save(TARGET/'status.json',summary)
(TARGET/'README.md').write_text('''# Skin-cancer DINOv3 comparison

The initial nine-method launch and the three-method continuation are consolidated
here. Their source snapshots were byte-identical (excluding Python bytecode
caches), their dataset metadata hashes matched, and saved training settings agreed.

Protocol: DINOv3 ViT-B/16, 384×384, batch size 16, 100 planned epochs,
seeds 0–4, head LR 1e-4, adapter LR 1e-3, backbone LR 2e-5. The frozen-backbone
methods train their adapters and head; full fine-tuning trains the backbone too.
Training uses the saved FP16 autocast implementation. The parameter LR fields
are shared settings, but only groups with trainable parameters are optimized.

'''+report+'''
- [Metric table](summary.md) and [machine-readable results](experiments/results.csv).
- [Unified manifest](experiments/manifest.json) records method status, original
  commands, artifact provenance and shared protocol. This is an archive, with no
  automatic training or restart.
- `experiments/skin_cancer/<method>/` contains the method's saved artifacts.
  Completed methods retain all five checkpoints and per-seed test metrics.
- `source_snapshot/src/` is the single implementation actually used by both launches.
  `source_inventory.json` records file hashes. The current live repository also
  contains the later multiscale DWConv implementation.
- `archives/initial/` and `archives/remaining/` preserve both launch histories,
  logs, original manifests, statuses and settings. Old top-level run paths remain
  symlinks for compatibility. Archived method/source paths resolve to the shared
  canonical copies. Existing config files keep their original provenance paths.

Mona and LKA failed with NaN loss in all five seeds; their partial checkpoints
are not treated as completed results. Mona's method directory was already absent
when this consolidation began; its failure log is preserved. LKA's five early
checkpoints remain available. Telescopic was never started. The cancelled
multiscale follow-up is outside this baseline comparison and has no training results.

The consolidation checked each completed mean/sample SD against its five seed
metric files and preserved every available checkpoint inode, size and timestamp.
See `consolidation_plan.json` for the artifact inventory before relocation.

Method definitions and placement are explained in
[the implementation notes](../../docs/baselines.md).

Regenerate the CSV from the repository root:

```sh
.venv/bin/python src/benchmark_baselines.py --output-dir runs/skin_cancer_dinov3_comparison/experiments --collect
```

New training requires a new output directory; --run on this archive is rejected.
''')
shutil.copy2(__file__,TARGET/'consolidation_script.py')
print(json.dumps(summary,indent=2),flush=True)
print(TARGET,flush=True)
