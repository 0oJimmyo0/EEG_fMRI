"""Small permitted calibration-subset fit through the original model and loss."""
import json, os, re, sys
from pathlib import Path
import numpy as np
import torch
import yaml
import main
from customized_losses import CustomMSECorrLoss
from dataset_maker import get_datasets, hf_data
from unebolt_guard import validate_split, validate_view
root=Path('.work/runs/unebolt-pilot')
manifest=json.loads((root/'manifest.json').read_text()); split=yaml.safe_load((root/'fold-0.yaml').read_text())
permitted=validate_split(manifest,split); view=root/'calibration-view'; validate_view(view,permitted)
get_datasets._PERMITTED_SCANS=permitted
if torch.cuda.device_count()!=1 or 'A6000' not in torch.cuda.get_device_name(): raise ValueError('Expected A6000')
sys.argv=['overfit','--guard_manifest',str(root/'manifest.json'),'--pretrained_weights',os.environ['LABRAM_CHECKPOINT'],'--dataset_root',str(view),'--target_mode','native']
args=main.get_args(); torch.manual_seed(12345); torch.cuda.manual_seed_all(12345); np.random.seed(12345); sub,run=map(int,re.findall(r'\d+',split['train'][0]))
eeg,bold,_=hf_data._segment_scan(sub,run,args)
x=get_datasets.convert_to_tensor(eeg[:8]).float().cuda().reshape(8,26,16,200)/100
y=get_datasets.convert_to_tensor(bold[:8]).float().cuda()
model=main.get_models(args); main.initialize_encoder(model,args); model.cuda().train()
opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.05); criterion=CustomMSECorrLoss({'mse':.8,'temporal':.1,'roi':.1}); idx=main.utils.get_input_chans(main.VU_CH_NAMES); losses=[]
for i in range(80):
    opt.zero_grad(); out=model(x,input_chans=idx); loss=criterion(out,y)
    if not torch.isfinite(loss): raise ValueError('Invalid loss')
    loss.backward()
    if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None): raise ValueError('Invalid gradients')
    opt.step(); losses.append(float(loss.detach()))
if min(losses[-10:])>=.7*losses[0]: raise ValueError('Subset did not overfit')
result={'samples':8,'iterations':80,'initial_loss':losses[0],'minimum_last_10_loss':min(losses[-10:])}
(root/'calibration-overfit.json').write_text(json.dumps(result)+'\n'); print(json.dumps(result))
