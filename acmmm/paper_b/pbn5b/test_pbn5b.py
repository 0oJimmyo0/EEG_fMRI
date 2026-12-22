#!/usr/bin/env python3
import json, os, sys, time, unittest
import numpy as np, torch
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from run_pbn5b import SparseVisualStore, sparse_forward_sequence, dense_forward_sequence, maxdiff
from pbn3c_model import TemporalBackbone
class T(unittest.TestCase):
 def test_store_counts_and_parity_small_cpu(self):
  torch.use_deterministic_algorithms(True); torch.manual_seed(1); model=TemporalBackbone().eval(); dev=torch.device('cpu')
  rng=np.random.default_rng(2); inertial=rng.standard_normal((5,600)).astype(np.float32); visual=rng.standard_normal((5,2048)).astype(np.float32); idx=np.array([-1,-1,2,-1,4]); store=SparseVisualStore(visual,dev)
  sp,hsp,ib=sparse_forward_sequence(model,inertial,store,idx,dev,chunk_rows=2); dn,hdn,ib2,vb=dense_forward_sequence(model,inertial,visual,idx,dev,chunk_rows=2); md,viol=maxdiff(sp,dn)
  self.assertEqual(store.fetch_indices,[2,4]); self.assertEqual(store.bytes_fetched,2*2048*4); self.assertEqual(store.proj_rows,2); self.assertEqual(vb,5*2048*4); self.assertLessEqual(md,1e-5); self.assertEqual(viol,0); self.assertTrue(torch.allclose(hsp[0,0,:],hdn[0,0,:],atol=1e-5,rtol=1e-5))
  corr=visual.copy(); corr[[0,1,3]]=np.nan; st2=SparseVisualStore(corr,dev); sp2,_,_=sparse_forward_sequence(model,inertial,st2,idx,dev,chunk_rows=2); self.assertEqual(maxdiff(sp2,sp)[0],0.0); self.assertTrue(np.isfinite(sp2).all())
class R(unittest.TextTestResult):
 def __init__(self,*a,**k): super().__init__(*a,**k); self.passed_names=[]
 def addSuccess(self,t): super().addSuccess(t); self.passed_names.append(t._testMethodName)
def main():
 c=time.process_time(); w=time.time(); r=unittest.TextTestRunner(verbosity=2,resultclass=R).run(unittest.defaultTestLoader.loadTestsFromTestCase(T)); rec={'schema':'cmj-pbn5b-unit-tests-receipt-v1','status':'PASSED' if r.wasSuccessful() else 'FAILED','tests_run':r.testsRun,'tests_passed':len(r.passed_names),'tests_failed':len(r.failures)+len(r.errors),'passed_test_names':sorted(r.passed_names),'wall_seconds':time.time()-w,'process_cpu_seconds':time.process_time()-c,'tolerances':{'torch_atol':1e-5,'torch_rtol':1e-5,'numpy_atol':1e-10,'numpy_rtol':1e-10}}; json.dump(rec,open(os.path.join(HERE,'CMJ_PBN5B_UNIT_TESTS_RECEIPT.json'),'w'),indent=2); print(rec['status'],rec['tests_passed'],'/',rec['tests_run']);
 if not r.wasSuccessful(): raise SystemExit(1)
if __name__=='__main__': main()
