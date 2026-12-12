import gc,json,os,sys
from pathlib import Path
JOB=Path(__file__).resolve().parent
config=json.loads((JOB/'launch.json').read_text())
os.environ.update(config['environment'])
from training_queue import idle_gpus
free=idle_gpus(); assert free,'No idle GPU for preflight'
os.environ['CUDA_VISIBLE_DEVICES']=free[0]['uuid']
sys.path.insert(0,str(JOB/'source_snapshot/src'))
import torch
import main_avg as avg
from models.adapters import adapter_parameter_counts
results=[]
manifest=json.loads((JOB/'experiments/manifest.json').read_text())
for run in manifest['runs']:
 torch.manual_seed(0)
 args=avg.parse_args(run['command'][2:]); assert args.dual_checkpoint_selection
 module,classes,_=avg.load_dataset_module(args)
 device=torch.device('cuda:0'); model=avg.build_model(args,len(classes),device)
 assert not any(p.requires_grad for p in model.backbone.parameters())
 if run['label']=='adaptformer':
  assert len(model.baseline_adapters)==12
  for bank in model.baseline_adapters:
   assert bank[0].dropout.p==.1 and bank[0].scale==.1
  settings={'dropout':.1,'scale':.1,'scale_trainable':False,'dropout_location':'after ReLU, before up-projection'}
 else:
  expected_scale=.1 if run['label']=='dwconv_scale_01' else 1e-4
  expected_dropout=.1 if run['label']=='dwconv_dropout_01' else 0.
  assert len(model.adapters)==11 and model.adapter_placement=='parallel'
  assert model.adapter_scales.shape==(11,)
  torch.testing.assert_close(model.adapter_scales,torch.full_like(model.adapter_scales,expected_scale))
  assert all(a.dropout.p==expected_dropout and a.conv.kernel_size==(3,3) and a.pointwise_conv.groups==8 for a in model.adapters)
  assert adapter_parameter_counts(model.adapters,model.adapter_scales)['adapter_params']==920843
  settings={'dropout':expected_dropout,'scale_init':expected_scale,'scale_trainable':True,'dropout_location':'after GroupNorm, before alpha'}
 loaders=module.get_datasets(args.image_size,args.batch_size,num_workers=0)
 optimizer=torch.optim.AdamW(avg.optimizer_groups(model,args),weight_decay=1e-4)
 criterion=torch.nn.CrossEntropyLoss(label_smoothing=.05)
 scaler=torch.amp.GradScaler('cuda'); torch.cuda.reset_peak_memory_stats()
 loss,_=module.train_one_epoch(model,[next(iter(loaders[0]))],optimizer,criterion,device,scaler)
 validation=avg.validation_selection_metrics(model,[next(iter(loaders[1]))],device)
 assert torch.isfinite(torch.tensor([loss,*validation.values()])).all()
 assert all(torch.isfinite(p).all() for p in model.parameters())
 results.append({'configuration':run['label'],'passed':True,'settings':settings,'train_loss':loss,'validation':validation,'trainable_params':sum(p.numel() for p in model.parameters() if p.requires_grad),'peak_allocated_MiB':torch.cuda.max_memory_allocated()//2**20,'split_sizes':[len(x.dataset) for x in loaders]})
 print(json.dumps(results[-1]),flush=True)
 del model,optimizer,loaders,criterion,scaler
 gc.collect(); torch.cuda.empty_cache()
(JOB/'preflight.json').write_text(json.dumps({'passed':True,'physical_gpu':free[0]['index'],'configurations':results},indent=2)+'\n')
