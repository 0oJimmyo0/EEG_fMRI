"""Official-model A6000 shape, initialization, gradients, update, and memorization check."""
import os, sys, json
from pathlib import Path
import numpy as np
import torch
import main
from customized_losses import CustomMSECorrLoss
from inference import scan_metrics
if torch.cuda.device_count()!=1 or 'A6000' not in torch.cuda.get_device_name(): raise ValueError('Expected one A6000')
sys.argv=['preflight','--guard_manifest','.work/runs/unebolt-pilot/manifest.json', '--pretrained_weights',os.environ['LABRAM_CHECKPOINT']]
args=main.get_args(); model=main.get_models(args); main.initialize_encoder(model,args); model.cuda().train()
torch.manual_seed(31); x=torch.randn(8,26,16,200,device='cuda'); y=torch.randn(8,64,device='cuda')*.2
idx=main.utils.get_input_chans(main.VU_CH_NAMES)
criterion=CustomMSECorrLoss({'mse':.8,'temporal':.1,'roi':.1}); opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.05)
parameter=model.patch_embed.conv1.weight; before=parameter.detach().clone(); losses=[]
for i in range(80):
    opt.zero_grad(); output=model(x,input_chans=idx); loss=criterion(output,y)
    if output.shape!=(8,64) or not torch.isfinite(loss): raise ValueError('Invalid output or loss')
    loss.backward(); grads=[p.grad for p in model.parameters() if p.grad is not None]
    if not grads or not all(torch.isfinite(g).all() for g in grads): raise ValueError('Nonfinite gradients')
    opt.step(); losses.append(float(loss.detach()))
if torch.equal(before,parameter): raise ValueError('Backbone did not update')
if min(losses[-10:]) >= losses[0]*.7: raise ValueError('Small-subset fit did not reach criterion')
model.eval()
with torch.no_grad(): pred=model(x,input_chans=idx).cpu().numpy()
metric=scan_metrics(pred,y.cpu().numpy())[0]
if not all(np.isfinite(v) for v in metric.values()): raise ValueError('Nonfinite original metrics')
result={'parameters':sum(p.numel() for p in model.parameters() if p.requires_grad), 'initial_loss':losses[0], 'minimum_last_10_loss':min(losses[-10:]), 'iterations':len(losses), 'input_shape':[8,26,3200], 'output_shape':list(pred.shape), 'generic_backbone_updated':True, 'original_metrics_finite':True}
Path('.work/runs/unebolt-pilot/preflight.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result))
