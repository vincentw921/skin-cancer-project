import json,os,subprocess,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
JOB=Path(__file__).resolve().parent
sys.path.insert(0,str(JOB))
from profile_memory import METHODS
ENV=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_PROGRESS_BARS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
def lane(gpu,names):
 for name in names:
  with (JOB/'logs'/f'memory_{name}.log').open('w') as log:
   code=subprocess.call([sys.executable,str(JOB/'profile_memory.py'),name],env=dict(ENV,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=subprocess.STDOUT)
  print(json.dumps({'method':name,'gpu':gpu,'returncode':code}),flush=True)
  if code:raise RuntimeError(f'Memory profile failed: {name}')
names=list(METHODS)
with ThreadPoolExecutor(max_workers=5) as pool:
 futures=[pool.submit(lane,gpu,names[gpu::5]) for gpu in range(5)]
 for f in futures:f.result()
(JOB/'memory/COMPLETE.json').write_text(json.dumps({'methods':names,'passed':True},indent=2))
