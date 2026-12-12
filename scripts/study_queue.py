"""Frozen sequential study queue; copied into a job directory by prepare_comparison_study.py."""
import csv
from datetime import datetime,timezone
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

JOB=Path(__file__).resolve().parent
CONFIG=json.loads((JOB/'launch.json').read_text())
MANIFEST=JOB/'experiments/manifest.json'
child=None

def save(path,value):
 temporary=path.with_suffix('.tmp')
 temporary.write_text(json.dumps(value,indent=2)+'\n'); temporary.replace(path)

def status(state,**details):
 record={'state':state,'updated_at':datetime.now(timezone.utc).isoformat(),'queue_pid':os.getpid(),**details}
 save(JOB/'status.json',record); print(json.dumps(record),flush=True)

def stop(signum,frame):
 save(JOB/'CANCELLED.json',{'signal':signum,'at':datetime.now(timezone.utc).isoformat()})
 if child is not None and child.poll() is None:
  try: os.killpg(child.pid,signal.SIGTERM)
  except ProcessLookupError: pass
 status('stopped',signal=signum)
 raise SystemExit(128+signum)

def idle_gpus():
 rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=30)
 occupied=set(subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True,timeout=30).splitlines())
 return sorted([{'index':int(r[0]),'uuid':r[1].strip()} for r in csv.reader(rows.splitlines())
                if r[1].strip() not in occupied and int(r[2])<512 and int(r[3])<10],key=lambda x:x['index'])

def report(manifest):
 rows=[]
 subset_hashes={}
 for run in manifest['runs'] + manifest.get('references', []):
  path=Path(run['output_dir'])/'summary.json'
  if not path.exists():
   for study in run['studies']:
    for selection in run['selectors']:
     rows.append({'study':study,'dataset':run['label'],'backbone':run['model_ckpt'],'method':run['display_method'],
                  'fraction':run['train_fraction'],'selection':selection,'status':run['status']})
   continue
  summary=json.loads(path.read_text())
  assert summary['dataset'].removeprefix('medmnistv2_')==run['dataset']
  assert summary['method']==run['method'] and summary['seeds']==run['seeds']
  assert summary['model_ckpt']==run['model_ckpt']
  assert summary.get('train_fraction', 1.)==run['train_fraction']
  for seed,subset in summary.get('training_subsets', {}).items():
   key=(run['dataset'],run['train_fraction'],seed)
   identity=(subset['full_split_sha256'],subset['indices_sha256'])
   if key in subset_hashes: assert subset_hashes[key]==identity, f'Mismatched training subset: {key}'
   subset_hashes[key]=identity
  if run['selectors']==['auroc']:
   assert summary['primary_selection']=='auroc'
   selections={'auroc':{'metrics':summary['metrics']}}
  else:
   selections=summary['selection_results'];assert set(selections)==set(run['selectors'])
  for study in run['studies']:
   for selection,selected in selections.items():
    rows.append({'study':study,'dataset':run['label'],'backbone':run['model_ckpt'],'method':run['display_method'],
                 'fraction':run['train_fraction'],'selection':selection,'status':'complete',
                 'metrics':selected['metrics'],'trainable_params':summary['trainable_params']})
 stream=io.StringIO();writer=csv.writer(stream)
 writer.writerow(['study','dataset','backbone','method','train_fraction','selection','status','metric','mean','sample_sd','trainable_params'])
 lines=['# Experiment comparisons','',
        'Five seeds; fixed validation/test splits. ChestMNIST uses multilabel AUROC selection. Other datasets report both accuracy and macro-F1 selection.', '',
        '| Study | Dataset | Backbone | Method | Training % | Validation selector | Status | Test metric | Mean ± sample SD (%) |',
        '| --- | --- | --- | --- | ---: | --- | --- | --- | ---: |']
 for row in rows:
  prefix=[row['study'],row['dataset'],row['backbone'],row['method'],row['fraction'],row['selection'],row['status']]
  display=[str(x) for x in prefix];display[4]=f"{100*row['fraction']:g}"
  if 'metrics' not in row:
   writer.writerow(prefix+['','','',''])
   lines.append('| '+' | '.join(display+['—','—'])+' |')
   continue
  for metric,value in row['metrics'].items():
   writer.writerow(prefix+[metric,value['mean'],value['std'],row['trainable_params']])
   lines.append('| '+' | '.join(display+[metric,f"{100*value['mean']:.2f} ± {100*value['std']:.2f}"])+' |')
 (JOB/'comparison.csv').write_text(stream.getvalue())
 (JOB/'comparison.md').write_text('\n'.join(lines)+'\n')


def wait_for_predecessor():
 predecessor=Path(CONFIG['predecessor'])
 while True:
  record=json.loads((predecessor/'status.json').read_text())
  state=record['state']
  if state in ('completed','completed_with_failures'):return
  if state in ('stopped','failed') or (predecessor/'CANCELLED.json').exists():
   raise RuntimeError('Predecessor queue stopped before completion; follow-up has not started')
  pid=record.get('queue_pid')
  if not pid or not Path(f'/proc/{pid}/cmdline').exists():
   raise RuntimeError('Predecessor queue is no longer alive; follow-up has not started')
  arguments=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
  if str(predecessor/'training_queue.py').encode() not in arguments:
   raise RuntimeError('Predecessor process identity does not match')
  status('waiting_for_predecessor',predecessor=str(predecessor),predecessor_state=state,
         predecessor_dataset=record.get('dataset'),poll_seconds=60)
  time.sleep(60)

def main():
 global child
 if (JOB/'CANCELLED.json').exists(): raise RuntimeError('Queue has been cancelled')
 lock=(JOB/'queue.lock').open('w')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 signal.signal(signal.SIGTERM,stop); signal.signal(signal.SIGINT,stop)
 assert json.loads((JOB/'preflight.json').read_text())['passed']
 for relative,digest in CONFIG['source_sha256'].items():
  assert hashlib.sha256((JOB/'source_snapshot/src'/relative).read_bytes()).hexdigest()==digest
 manifest=json.loads(MANIFEST.read_text())
 if any(r['status']!='not_started' for r in manifest['runs']): raise RuntimeError('Queue has already been started; inspect existing results before resuming')
 report(manifest)
 wait_for_predecessor()
 for index,run in enumerate(manifest['runs']):
  while True:
   free=idle_gpus()
   if len(free)>=5: break
   status('waiting_for_gpus',next_experiment=run['id'],required_gpus=5,idle_gpu_indices=[g['index'] for g in free],poll_seconds=60)
   time.sleep(60)
  selected=free[:5]
  env=os.environ.copy(); env.update(CONFIG['environment'])
  env['CUDA_VISIBLE_DEVICES']=','.join(g['uuid'] for g in selected)
  run.update(status='incomplete',gpu_assignment=selected,started_at=datetime.now(timezone.utc).isoformat())
  save(MANIFEST,manifest)
  report(manifest)
  with (JOB/'logs'/f"{run['id']}.log").open('a',buffering=1) as log:
   child=subprocess.Popen(run['command'],cwd=CONFIG['repository'],env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
   status('running',experiment=run['id'],dataset=run['label'],backbone=run['model_ckpt'],method=run['display_method'],train_fraction=run['train_fraction'],experiment_index=index+1,total_experiments=len(manifest['runs']),training_pid=child.pid,physical_gpu_indices=[g['index'] for g in selected],seeds=run['seeds'])
   code=child.wait()
  child=None
  run.update(status='complete' if code==0 else 'failed',returncode=code,finished_at=datetime.now(timezone.utc).isoformat())
  save(MANIFEST,manifest)
  report(manifest)
 status('completed' if all(r['status']=='complete' for r in manifest['runs']) else 'completed_with_failures',experiment_statuses={r['id']:r['status'] for r in manifest['runs']})

if __name__=='__main__':
 try: main()
 except Exception as error:
  status('failed',error=str(error)); raise
