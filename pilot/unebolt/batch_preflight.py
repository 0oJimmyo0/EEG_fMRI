"""Check the official 64-sample forward/backward fits on the requested GPU."""
import json, os, sys, time
from pathlib import Path
import torch
import main
from customized_losses import CustomMSECorrLoss
if torch.cuda.device_count()!=1 or 'A6000' not in torch.cuda.get_device_name(): raise ValueError('Expected one A6000')
sys.argv=['batch-preflight','--guard_manifest','.work/runs/unebolt-pilot/manifest.json','--pretrained_weights',os.environ['LABRAM_CHECKPOINT']]
args=main.get_args(); model=main.get_models(args); main.initialize_encoder(model,args); model.cuda().train()
x=torch.randn(64,26,16,200,device='cuda'); y=torch.randn(64,64,device='cuda')
torch.cuda.synchronize(); started=time.monotonic()
out=model(x,input_chans=main.utils.get_input_chans(main.VU_CH_NAMES)); loss=CustomMSECorrLoss({'mse':.8,'temporal':.1,'roi':.1})(out,y); loss.backward()
torch.cuda.synchronize()
if out.shape!=(64,64) or not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None): raise ValueError('Batch failed')
result={'batch_size':64,'seconds':time.monotonic()-started,'peak_memory_bytes':torch.cuda.max_memory_allocated()}
Path('.work/runs/unebolt-pilot/batch-preflight.json').write_text(json.dumps(result)+'\n'); print(json.dumps(result))
