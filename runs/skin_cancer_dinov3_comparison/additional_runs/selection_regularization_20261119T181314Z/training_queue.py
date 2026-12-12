"""Run the dual-selection AdaptFormer / DWConv suite, five seeds at a time."""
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
 metrics=['accuracy','balanced_accuracy','macro_auroc','macro_precision','macro_recall','macro_f1']
 rows=[]; complete={}; paired={}
 for run in manifest['runs']:
  path=Path(run['output_dir'])/'summary.json'
  if not path.exists():
   for selection in ('accuracy','macro_f1'):
    rows.append({'label':run['label'],'selection':selection,'status':run['status']})
   continue
  summary=json.loads(path.read_text())
  assert summary['seeds']==run['seeds'] and summary['method']==run['method']
  assert set(summary['selection_results'])=={'accuracy','macro_f1'}
  complete[run['label']]={}
  for selection,selected in summary['selection_results'].items():
   rows.append({'label':run['label'],'selection':selection,'status':'complete',
                'metrics':selected['metrics'],'epochs':selected['selected_epochs'],
                'trainable_params':summary['trainable_params']})
   seed_results={}
   for seed in run['seeds']:
    name=f'.metrics_seed{seed}.json' if selection=='accuracy' else f'.metrics_macro_f1_seed{seed}.json'
    seed_results[seed]=json.loads((path.parent/name).read_text())
    assert seed_results[seed]['selection']==selection
   complete[run['label']][selection]=seed_results
 def delta(a,b):
  assert sorted(a)==sorted(b)
  return {metric:{'seeds':sorted(a),'per_seed_delta_pp':[100*(a[s][metric]-b[s][metric]) for s in sorted(a)],
                  'mean_delta_pp':statistics.mean([100*(a[s][metric]-b[s][metric]) for s in sorted(a)]),
                  'sample_sd_delta_pp':statistics.stdev([100*(a[s][metric]-b[s][metric]) for s in sorted(a)])}
          for metric in metrics}
 for label,selected in complete.items():
  paired[label]={'f1_selection_minus_accuracy_selection':delta(selected['macro_f1'],selected['accuracy'])}
  for reference in ('dwconv_control','adaptformer'):
   if reference in complete and reference!=label:
    paired[label]['minus_'+reference]={s:delta(selected[s],complete[reference][s]) for s in ('accuracy','macro_f1')}
 save(JOB/'paired_deltas.json',paired)
 stream=io.StringIO(); writer=csv.writer(stream)
 writer.writerow(['configuration','validation_selection','status','metric','test_mean','test_sample_sd','trainable_params','selected_epochs'])
 lines=['# AdaptFormer vs DWConv: selection, scale and dropout','','Each configuration trains once per seed and evaluates two validation-selected checkpoints.','Mean ± sample SD over seeds 0–4; test metrics below are percentages.','',
        '| Configuration | Validation selection | Status | Accuracy | Balanced accuracy | Macro AUROC | Macro precision | Macro recall | Macro F1 |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
 for row in rows:
  if 'metrics' in row:
   cells=[f"{100*row['metrics'][m]['mean']:.2f} ± {100*row['metrics'][m]['std']:.2f}" for m in metrics]
   for metric in metrics:
    value=row['metrics'][metric]
    writer.writerow([row['label'],row['selection'],row['status'],metric,value['mean'],value['std'],row['trainable_params'],json.dumps(row['epochs'])])
  else:
   cells=['—']*len(metrics); writer.writerow([row['label'],row['selection'],row['status'],'','','','',''])
  lines.append('| '+' | '.join([row['label'],row['selection'],row['status'],*cells])+' |')
 lines.extend(['','[Paired differences](paired_deltas.json) compare the two selectors within each configuration,','and each configuration against DWConv control and AdaptFormer with the same selector.','Checkpoints use validation metrics only; ties retain the earliest epoch.'])
 (JOB/'comparison.csv').write_text(stream.getvalue())
 (JOB/'comparison.md').write_text('\n'.join(lines)+'\n')

def main():
 global child
 if (JOB/'CANCELLED.json').exists(): raise RuntimeError('Queue has been cancelled')
 lock=(JOB/'queue.lock').open('w')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 signal.signal(signal.SIGTERM,stop); signal.signal(signal.SIGINT,stop)
 assert json.loads((JOB/'preflight.json').read_text())['passed']
 for relative,digest in CONFIG['source_sha256'].items():
  assert hashlib.sha256((JOB/'source_snapshot/src'/relative).read_bytes()).hexdigest()==digest
 assert hashlib.sha256((Path(CONFIG['repository'])/'classification_cleaned.csv').read_bytes()).hexdigest()==CONFIG['metadata_sha256']
 manifest=json.loads(MANIFEST.read_text())
 if any(r['status']!='not_started' for r in manifest['runs']): raise RuntimeError('Queue has already been started; inspect existing results before resuming')
 report(manifest)
 for index,run in enumerate(manifest['runs']):
  while True:
   free=idle_gpus()
   if len(free)>=5: break
   status('waiting_for_gpus',next_method=run['method'],required_gpus=5,idle_gpu_indices=[g['index'] for g in free],poll_seconds=60)
   time.sleep(60)
  selected=free[:5]
  env=os.environ.copy(); env.update(CONFIG['environment'])
  env['CUDA_VISIBLE_DEVICES']=','.join(g['uuid'] for g in selected)
  run.update(status='incomplete',gpu_assignment=selected,started_at=datetime.now(timezone.utc).isoformat())
  save(MANIFEST,manifest)
  report(manifest)
  with (JOB/'logs'/f"{run['method']}.log").open('a',buffering=1) as log:
   child=subprocess.Popen(run['command'],cwd=CONFIG['repository'],env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
   status('running',method=run['method'],experiment_index=index+1,total_experiments=4,training_pid=child.pid,physical_gpu_indices=[g['index'] for g in selected],seeds=run['seeds'])
   code=child.wait()
  child=None
  run.update(status='complete' if code==0 else 'failed',returncode=code,finished_at=datetime.now(timezone.utc).isoformat())
  save(MANIFEST,manifest)
  report(manifest)
 status('completed' if all(r['status']=='complete' for r in manifest['runs']) else 'completed_with_failures',method_statuses={r['method']:r['status'] for r in manifest['runs']})

if __name__=='__main__':
 try: main()
 except Exception as error:
  status('failed',error=str(error)); raise
