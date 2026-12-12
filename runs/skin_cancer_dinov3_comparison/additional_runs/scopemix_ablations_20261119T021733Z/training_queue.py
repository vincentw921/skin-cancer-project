"""Run four single-factor ScopeMix ablations sequentially, five seeds at a time."""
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
 baseline_dir=Path(CONFIG['baseline_dir'])
 baseline=json.loads((baseline_dir/'summary.json').read_text())
 metrics=list(baseline['metrics'])
 rows=[]
 for name,directory in [('ScopeMix baseline',baseline_dir),('AdaptFormer',Path(CONFIG['adaptformer_dir']))]:
  summary=json.loads((directory/'summary.json').read_text())
  rows.append({'method':name,'status':'complete','summary':summary})
 paired={}
 for run in manifest['runs']:
  path=Path(run['output_dir'])/'summary.json'
  if not path.exists():
   rows.append({'method':run['method'],'status':run['status']}); continue
  summary=json.loads(path.read_text())
  assert summary['seeds']==baseline['seeds'] and summary['model_ckpt']==baseline['model_ckpt']
  assert summary['method']==run['method']
  rows.append({'method':run['method'],'status':'complete','summary':summary})
  differences={}
  for metric in metrics:
   values=[]
   for seed in baseline['seeds']:
    current=json.loads((path.parent/f'.metrics_seed{seed}.json').read_text())
    previous=json.loads((baseline_dir/f'.metrics_seed{seed}.json').read_text())
    values.append(100*(current[metric]-previous[metric]))
   differences[metric]={'seeds':baseline['seeds'],'per_seed_delta_pp':values,'mean_delta_pp':statistics.mean(values),'sample_sd_delta_pp':statistics.stdev(values)}
  paired[run['method']]=differences
 save(JOB/'paired_deltas.json',paired)
 stream=io.StringIO(); writer=csv.writer(stream)
 writer.writerow(['method','status','metric','mean','sample_sd','delta_vs_scopemix_pp','trainable_params'])
 lines=['# ScopeMix ablation comparison','','Mean ± sample SD across five seeds. Metrics are percentages. Each variant changes only one feature.','',
        '| Method | Status | Accuracy | Balanced accuracy | Macro AUROC | Macro precision | Macro recall | Macro F1 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
 for row in rows:
  summary=row.get('summary')
  if summary:
   values=summary['metrics']
   cells=[f"{100*values[k]['mean']:.2f} ± {100*values[k]['std']:.2f}" for k in metrics]
   for metric in metrics:
    writer.writerow([row['method'],row['status'],metric,values[metric]['mean'],values[metric]['std'],100*(values[metric]['mean']-baseline['metrics'][metric]['mean']),summary['trainable_params']])
  else:
   cells=['—']*len(metrics); writer.writerow([row['method'],row['status'],'','','','',''])
  lines.append('| '+' | '.join([row['method'],row['status'],*cells])+' |')
 lines.extend(['','[Paired per-seed differences](paired_deltas.json) are in percentage points relative to the original ScopeMix run.','These exploratory comparisons do not establish statistical significance or an independently confirmed improvement.'])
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
 assert hashlib.sha256((Path(CONFIG['baseline_dir'])/'summary.json').read_bytes()).hexdigest()==CONFIG['baseline_summary_sha256']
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
  with (JOB/'logs'/f"{run['method']}.log").open('a',buffering=1) as log:
   child=subprocess.Popen(run['command'],cwd=CONFIG['repository'],env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
   status('running',method=run['method'],experiment_index=index+1,total_experiments=4,training_pid=child.pid,physical_gpu_indices=[g['index'] for g in selected],seeds=run['seeds'])
   code=child.wait()
  child=None
  run.update(status='complete' if code==0 else 'failed',returncode=code,finished_at=datetime.now(timezone.utc).isoformat())
  save(MANIFEST,manifest)
  subprocess.run([sys.executable,str(JOB/'source_snapshot/src/benchmark_baselines.py'),'--output-dir',str(JOB/'experiments'),'--collect'],check=True,cwd=CONFIG['repository'])
  report(manifest)
 status('completed' if all(r['status']=='complete' for r in manifest['runs']) else 'completed_with_failures',method_statuses={r['method']:r['status'] for r in manifest['runs']})

if __name__=='__main__':
 try: main()
 except Exception as error:
  status('failed',error=str(error)); raise
