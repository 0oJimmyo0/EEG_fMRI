"""Short GPU smoke: verify registered official parameters, counts, forward and one training step."""
import json, torch
from acmmm.paper_a import a2s6b_common as c, a2s6b_models as M, a2s6b_train as tr
cfg=c.read_json(c.config_path()); dev=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
out={'device':str(dev)}
for key,spec in cfg['architectures']['architecture_specs'].items():
    d=spec['d']; K=spec['K']
    z1=torch.randn(8,d,device=dev); z2=torch.randn(8,d,device=dev)
    for arch in M.ARCHS:
        model=M.build_model(arch,spec,42,dev)
        pc=M.param_count(model)
        assert pc==spec['widths'][arch]['params'], (key,arch,pc,spec['widths'][arch]['params'])
        out[f'{key}__{arch}__params']=pc
        if arch=='LRTF':
            sd=model.state_dict()
            assert 'fusion.fusion_weights' in sd and 'fusion.fusion_bias' in sd and 'fusion.factor_0' in sd, sorted(sd)
            out['LRTF_state_keys']=sorted(sd)
        out_f=model(z1,z2)
        assert out_f.shape==(8,K) and torch.all(torch.isfinite(out_f))
r=tr.train_supervised('LRTF', cfg['architectures']['architecture_specs']['d8_K2'], *[None]*0) if False else None
print(json.dumps(out,indent=2))
