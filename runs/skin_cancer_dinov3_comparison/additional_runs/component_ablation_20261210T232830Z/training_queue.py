"""Three HAM10000 DINOv3-Base component ablations, five seeds on GPUs 0–4."""
import csv,fcntl,hashlib,io,json,os,signal,subprocess,time,re,statistics,math
from pathlib import Path
from datetime import datetime,timezone
JOB=Path(__file__).resolve().parent
CONFIG=json.loads((JOB/'launch.json').read_text())
child=None

def save(path,value):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)
def status(state,**kw):
 value={'state':state,'updated_at':datetime.now(timezone.utc).isoformat(),'queue_pid':os.getpid(),**kw};save(JOB/'status.json',value);print(json.dumps(value),flush=True)
def stop(signum,frame):
 if child is not None and child.poll() is None:
  try:os.killpg(child.pid,signal.SIGTERM)
  except ProcessLookupError:pass
 save(JOB/'CANCELLED.json',{'signal':signum});status('stopped');raise SystemExit(128+signum)
def report(manifest):
 lines=['# HAM10000 DINOv3-Base component ablation','', 'Five seeds; original validation-accuracy checkpoint selection. ScopeMix result reused from the original run.','', '| Method | Status | Accuracy (%) | Balanced accuracy (%) | Macro F1 (%) | Macro AUROC (%) |', '| --- | --- | --- | --- | --- | --- |']
 stream=io.StringIO();writer=csv.writer(stream);writer.writerow(['method','status','metric','mean','sample_sd','trainable_params'])
 for r in manifest['runs']+manifest['references']:
  f=Path(r['output_dir'])/'summary.json'
  if r['status']=='complete':
   s=json.loads(f.read_text());assert s['seeds']==r['seeds'] and s['method']==r['method']
   assert s['model_ckpt']==manifest['model_ckpt']
   vals=[f"{100*s['metrics'][k]['mean']:.2f} ± {100*s['metrics'][k]['std']:.2f}" for k in ['accuracy','balanced_accuracy','macro_f1','macro_auroc']]
   for k,v in s['metrics'].items():writer.writerow([r['label'],r['status'],k,v['mean'],v['std'],s['trainable_params']])
  else:
   vals=['—']*4;writer.writerow([r['label'],r['status'],'','','',''])
  lines.append('| '+' | '.join([r['label'],r['status'],*vals])+' |')
 (JOB/'comparison.md').write_text('\n'.join(lines)+'\n');(JOB/'comparison.csv').write_text(stream.getvalue())
def idle():
 occupied=set(subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines())
 rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 return {int(i):u.strip() for i,u,m,v in csv.reader(rows.splitlines()) if u.strip() not in occupied and int(m)<512 and int(v)<10}
def validate_completed(run, manifest):
 output=Path(run['output_dir'])
 summary=json.loads((output/'summary.json').read_text())
 assert summary['dataset']=='skin_cancer'
 assert summary['method']==run['method'] and summary['seeds']==run['seeds']
 assert summary['model_ckpt']==manifest['model_ckpt']
 assert summary['primary_selection']=='accuracy' and summary['train_fraction']==1.0
 log=(JOB/'logs'/f"{run['id']}.log").read_text()
 metrics=[]
 for seed in run['seeds']:
  pattern=rf"\[seed {seed} \| gpu \d+\] epoch {run['epochs']}/{run['epochs']}\s"
  assert re.search(pattern,log), f"Seed {seed} has not completed its final epoch"
  assert (output/f'best_seed{seed}.pt').is_file(), f"Missing seed {seed} checkpoint"
  metrics.append(json.loads((output/f'.metrics_seed{seed}.json').read_text()))
 for name,aggregate in summary['metrics'].items():
  values=[m[name] for m in metrics]
  assert all(math.isfinite(v) for v in values)
  assert math.isclose(statistics.mean(values),aggregate['mean'],rel_tol=1e-9,abs_tol=1e-12)
  assert math.isclose(statistics.stdev(values),aggregate['std'],rel_tol=1e-9,abs_tol=1e-12)

def main():
 global child
 lock=(JOB/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (JOB/'CANCELLED.json').exists():raise RuntimeError('Queue cancelled')
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 assert json.loads((JOB/'memory/COMPLETE.json').read_text())['passed']
 assert json.loads((JOB/'preflight.json').read_text())['passed']
 for name,digest in json.loads((JOB/'source_sha256.json').read_text()).items():
  assert hashlib.sha256((JOB/'source_snapshot/src'/name).read_bytes()).hexdigest()==digest
 assert hashlib.sha256((Path(CONFIG['repository'])/'classification_cleaned.csv').read_bytes()).hexdigest()==CONFIG['metadata_sha256']
 manifest=json.loads((JOB/'experiments/manifest.json').read_text())
 assert all(r['status'] in ('not_started','complete') for r in manifest['runs']), 'Inspect unfinished/failed results before resuming'
 for run in manifest['runs']:
  if run['status']=='complete':validate_completed(run,manifest)
 (JOB/'queue.pid').write_text(str(os.getpid())+'\n');report(manifest)
 for index,r in enumerate(manifest['runs']):
  if r['status']=='complete':continue
  while True:
   free=idle()
   if all(i in free for i in range(5)):break
   status('waiting_for_gpus',experiment=r['id'],idle_gpu_indices=list(free));time.sleep(15)
  output=Path(r['output_dir']);assert not output.exists() or not any(output.iterdir())
  env=dict(os.environ,**CONFIG['environment']);env['CUDA_VISIBLE_DEVICES']=','.join(free[i] for i in range(5))
  r.update(status='incomplete',started_at=datetime.now(timezone.utc).isoformat(),physical_gpu_indices=list(range(5)))
  save(JOB/'experiments/manifest.json',manifest);report(manifest)
  with (JOB/'logs'/f"{r['id']}.log").open('a',buffering=1) as log:
   child=subprocess.Popen(r['command'],cwd=CONFIG['repository'],env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
   status('running',experiment=r['id'],label=r['label'],training_pid=child.pid,experiment_index=index+1,total_experiments=3,physical_gpu_indices=list(range(5)),seeds=r['seeds'])
   code=child.wait()
  child=None
  r.update(status='complete' if code==0 else 'failed',returncode=code,finished_at=datetime.now(timezone.utc).isoformat())
  save(JOB/'experiments/manifest.json',manifest)
  if code==0:validate_completed(r,manifest)
  save(JOB/'experiments/manifest.json',manifest);report(manifest)
 status('completed' if all(r['status']=='complete' for r in manifest['runs']) else 'completed_with_failures')
if __name__=='__main__':
 try:main()
 except Exception as error:status('failed',error=str(error));raise
