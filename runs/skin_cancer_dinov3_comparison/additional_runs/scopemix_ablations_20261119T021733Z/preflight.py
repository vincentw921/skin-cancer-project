import gc,json,os,sys,subprocess,csv
from pathlib import Path
JOB=Path(__file__).resolve().parent
config=json.loads((JOB/'launch.json').read_text())
os.environ.update(config['environment'])
listing=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
occupied=set(subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines())
free=[row for row in csv.reader(listing.splitlines()) if row[1].strip() not in occupied and int(row[2])<512 and int(row[3])<10]
assert free,'No idle GPU for preflight'
os.environ['CUDA_VISIBLE_DEVICES']=free[0][1].strip()
sys.path.insert(0,str(JOB/'source_snapshot/src'))
import torch
import main_avg as avg
from models.adapters import adapter_parameter_counts
results=[]
manifest=json.loads((JOB/'experiments/manifest.json').read_text())
for run in manifest['runs']:
 torch.manual_seed(0)
 args=avg.parse_args(run['command'][2:]); module,classes,_=avg.load_dataset_module(args)
 device=torch.device('cuda:0'); model=avg.build_model(args,len(classes),device)
 counts=adapter_parameter_counts(model.adapters,model.adapter_scales)
 expected={'late_groups4':1142027,'token_layernorm':920843,'channel_scale':929280,'late_kernel5':957707}[run['variant']]
 assert counts['adapter_params']==expected
 assert len(model.adapters)==11 and model.adapter_placement=='parallel'
 assert not any(p.requires_grad for p in model.backbone.parameters())
 loaders=module.get_datasets(args.image_size,args.batch_size,num_workers=0)
 optimizer=torch.optim.AdamW(avg.optimizer_groups(model,args),weight_decay=1e-4)
 criterion=torch.nn.CrossEntropyLoss(label_smoothing=.05)
 scaler=torch.amp.GradScaler('cuda')
 torch.cuda.reset_peak_memory_stats()
 loss,_=module.train_one_epoch(model,[next(iter(loaders[0]))],optimizer,criterion,device,scaler)
 val_loss,_=module.validate_one_epoch(model,[next(iter(loaders[1]))],criterion,device)
 assert torch.isfinite(torch.tensor([loss,val_loss])).all()
 assert all(torch.isfinite(p).all() for p in model.parameters())
 results.append({'variant':run['variant'],'passed':True,'train_loss':loss,'validation_loss':val_loss,'adapter_counts':counts,'trainable_params':sum(p.numel() for p in model.parameters() if p.requires_grad),'peak_allocated_MiB':torch.cuda.max_memory_allocated()//2**20,'split_sizes':[len(x.dataset) for x in loaders]})
 print(json.dumps(results[-1]),flush=True)
 del model,optimizer,loaders,criterion,scaler
 gc.collect(); torch.cuda.empty_cache()
(JOB/'preflight.json').write_text(json.dumps({'passed':True,'physical_gpu':int(free[0][0]),'variants':results},indent=2)+'\n')
