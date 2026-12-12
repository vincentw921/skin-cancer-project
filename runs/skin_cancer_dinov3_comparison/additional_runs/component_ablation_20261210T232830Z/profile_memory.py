"""Per-method GPU memory on one fixed real HAM10000 batch; fresh process per method."""
import json, os, sys, time, random
from pathlib import Path
JOB=Path(__file__).resolve().parent
sys.path.insert(0,str(JOB/'source_snapshot/src'))
import torch
import numpy as np
import main_avg as avg
import main_skin_cancer as skin

METHODS={
 'full_finetune': ['--full-finetune'],
 'linear_probe':['--method','linear_probe'],
 **{f'lora_rank{r}':['--lora-rank',str(r)] for r in (8,16,32)},
 'convpass':['--method','convpass'],
 'conv_adapter':['--method','conv_adapter'],
 'freqfit':['--method','freqfit'],
 'dwconv':['--scopemix-ablation','dwconv_only'],
 'scopemix_g16':[], 'scopemix_g8':[], 'scopemix_r8':[], 'scopemix_r16':[],
 'dwconv_groupnorm':['--scopemix-ablation','dwconv_groupnorm'],
 'dwconv_pwconv':['--scopemix-ablation','dwconv_pwconv'],
}

def main():
 name=sys.argv[1]
 random.seed(0);np.random.seed(0);torch.manual_seed(0)
 torch.set_num_threads(2);torch.cuda.set_device(0)
 device=torch.device('cuda:0')
 args=avg.parse_args(['--dataset','skin_cancer','--model-ckpt','facebook/dinov3-vitb16-pretrain-lvd1689m','--image-size','384','--batch-size','16','--adapter-lr','.01' if name.startswith(('dwconv','scopemix')) else '.001',*METHODS[name]])
 kwargs=avg.model_kwargs(args,7)
 if name=='scopemix_g16':kwargs['dw_config']['pointwise_mix_groups']=16
 if name.startswith('scopemix_r'):
  kwargs['dw_config'].update(pointwise_mix_mode='low_rank',pointwise_mix_rank=int(name.removeprefix('scopemix_r')))
 import importlib
 module,cls=avg.classifier_spec(args)
 model=getattr(importlib.import_module(module),cls)(**kwargs).to(device)
 optimizer=torch.optim.AdamW(avg.optimizer_groups(model,args),weight_decay=1e-4)
 criterion=torch.nn.CrossEntropyLoss(label_smoothing=.05)
 scaler=torch.amp.GradScaler('cuda')
 batch=torch.load(JOB/'memory/batch.pt',map_location='cpu',weights_only=True)
 trainable=sum(x.numel() for x in model.parameters() if x.requires_grad)
 params=sum(x.numel() for x in model.parameters())
 weight_bytes=sum(x.numel()*x.element_size() for x in model.parameters())
 torch.cuda.reset_peak_memory_stats()
 losses=[];start=time.monotonic()
 for i in range(5):
  loss,_=skin.train_one_epoch(model,[batch],optimizer,criterion,device,scaler)
  losses.append(loss)
 torch.cuda.synchronize()
 training_alloc=torch.cuda.max_memory_allocated();training_reserved=torch.cuda.max_memory_reserved()
 assert all(np.isfinite(losses))
 assert all(torch.isfinite(x).all().item() for x in model.parameters())
 optimizer_bytes=sum(v.numel()*v.element_size() for state in optimizer.state.values() for v in state.values() if torch.is_tensor(v))
 assert optimizer_bytes>0
 steps=[float(state['step']) for state in optimizer.state.values() if 'step' in state]
 assert steps and max(steps)>=3, steps
 torch.cuda.reset_peak_memory_stats()
 skin.validate_one_epoch(model,[batch],criterion,device)
 torch.cuda.synchronize()
 result={'method':name,'model_settings':kwargs,'total_params':params,'trainable_params':trainable,
 'fp32_weights_MiB':weight_bytes/2**20,'optimizer_state_MiB':optimizer_bytes/2**20,
 'peak_training_allocated_MiB':training_alloc/2**20,'peak_training_reserved_MiB':training_reserved/2**20,
 'peak_validation_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,
 'peak_train_or_validation_allocated_MiB':max(training_alloc,torch.cuda.max_memory_allocated())/2**20,
 'batch_size':16,'image_size':384,'training_precision':'FP16 autocast; FP32 weights, gradients and AdamW state',
 'validation_precision':'FP32','training_steps':5,'optimizer_steps':steps,'losses':losses,
 'seconds':time.monotonic()-start,'gpu':torch.cuda.get_device_name(),'torch_version':torch.__version__,
 'physical_gpu':os.environ['CUDA_VISIBLE_DEVICES'],'batch':'one fixed real augmented HAM10000 training batch, seed 0'}
 (JOB/'memory'/f'{name}.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result),flush=True)
if __name__=='__main__':main()
