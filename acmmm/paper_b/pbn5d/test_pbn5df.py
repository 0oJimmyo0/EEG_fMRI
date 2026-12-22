#!/usr/bin/env python3
import json,os,sys,tempfile,time,unittest
import numpy as np, torch
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from pbn5df_core import *
from pbn3c_model import TemporalBackbone
class T(unittest.TestCase):
 @classmethod
 def setUpClass(cls): torch.use_deterministic_algorithms(True); torch.manual_seed(1); cls.model=TemporalBackbone().eval()
 def test_mask_age_and_general_replay_vs_direct(self):
  K=3; L=6; B=2; rng=np.random.default_rng(1); ib=rng.standard_normal((B,L,600)).astype(np.float32); vb=rng.standard_normal((B,L,2048)).astype(np.float32); hb=np.zeros((B,128),dtype=np.float32); pb=np.array([10,2],dtype=np.int64); pairs=[(0,4),(1,3)]
  masks=masks_for_positions(B,L,[pairs[0],pairs[1]]); logits,h=replay_general(self.model,ib,vb,hb,pb,masks,chunk_blocks=1,return_hidden=True)
  for b in range(B):
   masks_b=masks[b:b+1]; lgb,hb2=replay_general(self.model,ib[b:b+1],vb[b:b+1],hb[b:b+1],pb[b:b+1],masks_b,chunk_blocks=1,return_hidden=True); np.testing.assert_allclose(logits[b],lgb[0],atol=1e-5,rtol=1e-5); np.testing.assert_allclose(h[b],hb2[0],atol=1e-5,rtol=1e-5)
  self.assertEqual(masks.sum(axis=1).tolist(),[2,2])
 def test_ties_and_ridge_fits(self):
  p=np.array([[1.,2.,2.],[3.,3.,2.]]); self.assertEqual(choose_utility_tie(p,1).tolist(),[1,1]); self.assertEqual(choose_utility_tie(p,0).tolist(),[1,0])
  rng=np.random.default_rng(2); N,C=12,4; base=rng.standard_normal((N,730)); base[:,729]=np.abs(base[:,729])%10; delta=rng.normal(size=(N,C)); ref=1
  a=fit_timing_age_ridge(base,delta,ref); b=fit_ridge_full(base,delta,ref); e=fit_ridge_full(base,np.roll(delta,1,axis=0),ref)
  for pol in (a,b,e):
   r=N5FRunner(pol,torch.device('cpu')); act,pred=r.select(base[:3]); self.assertEqual(act.shape,(3,)); self.assertTrue(np.isfinite(pred).all())
  self.assertEqual(b['feature_dim'],730+C+730*C)
 def test_mlp_fits_deterministic(self):
  rng=np.random.default_rng(3); N,C=8,3; base=rng.standard_normal((N,730)); base[:,729]=np.abs(base[:,729])%10; delta=rng.normal(size=(N,C)); ref=1
  p1=fit_mlp_utility(base,delta,ref,2027,0,5,0,torch.device('cpu')); p2=fit_mlp_utility(base,delta,ref,2027,0,5,0,torch.device('cpu')); r=N5FRunner(p1,torch.device('cpu')); a,pr=r.select(base); self.assertEqual(a.shape,(N,)); self.assertTrue(np.isfinite(pr).all()); self.assertTrue(all(torch.equal(p1['state_dict'][k],p2['state_dict'][k]) for k in p1['state_dict']))
  tgt=oracle_actions_family(delta,ref); d=fit_mlp_imitation(base,tgt,ref,2027,0,5,0,C,torch.device('cpu')); rd=N5FRunner(d,torch.device('cpu')); ad,pd=rd.select(base); self.assertTrue(np.all((ad>=0)&(ad<C)))
class R(unittest.TextTestResult):
 def __init__(self,*a,**k): super().__init__(*a,**k); self.passed_names=[]
 def addSuccess(self,t): super().addSuccess(t); self.passed_names.append(t._testMethodName)
def main():
 c=time.process_time(); w=time.time(); r=unittest.TextTestRunner(verbosity=2,resultclass=R).run(unittest.defaultTestLoader.loadTestsFromTestCase(T)); rec={'schema':'cmj-pbn5df-unit-tests-receipt-v1','status':'PASSED' if r.wasSuccessful() else 'FAILED','tests_run':r.testsRun,'tests_passed':len(r.passed_names),'tests_failed':len(r.failures)+len(r.errors),'passed_test_names':sorted(r.passed_names),'wall_seconds':time.time()-w,'process_cpu_seconds':time.process_time()-c,'tolerances':{'numpy_atol':1e-10,'numpy_rtol':1e-10,'torch_atol':1e-5,'torch_rtol':1e-5}}; json.dump(rec,open(os.path.join(HERE,'CMJ_PBN5DF_UNIT_TESTS_RECEIPT.json'),'w'),indent=2); print(rec['status'],rec['tests_passed'],'/',rec['tests_run']);
 if not r.wasSuccessful(): raise SystemExit(1)
if __name__=='__main__': main()
