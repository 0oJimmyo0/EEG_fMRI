#!/usr/bin/env python3
"""PB-N5 unit tests: delayed scheduling/end-of-stream and candidate-loss direct rollout parity."""
from __future__ import annotations
import json, os, sys, time, unittest
import numpy as np, torch
HERE=os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0,HERE)
from pbn5_ablations import delayed_periodic_schedule, candidate_losses_single_block
from pbn4_core import block_age_matrix, block_ce_from_logits
from pbn3c_model import TemporalBackbone

class TestPBN5(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.use_deterministic_algorithms(True); torch.manual_seed(2027); cls.model=TemporalBackbone().eval()
    def test_delayed_periodic_schedule_counts_and_end_of_stream(self):
        T_keep=16; K=3; r=2; blocks=T_keep//K
        for d in (1,2):
            idx,acq,deliv,disc=delayed_periodic_schedule(T_keep,K,r,d)
            self.assertEqual(acq,blocks)
            self.assertEqual(deliv+disc,blocks)
            expected_deliv=sum(1 for b in range(0,T_keep-K+1,K) if b+r+d<T_keep)
            self.assertEqual(deliv,expected_deliv)
            # every delivery points to acquisition row b+r <= delivery-d and current-row scheduling holds
            for t in np.flatnonzero(idx>=0):
                self.assertEqual(idx[t] % K, r)
                self.assertEqual(int(t), int(idx[t])+d)
                self.assertLess(int(idx[t]),int(t))
            # end-of-stream delivery beyond retained length discarded
            if r+d>=0:
                last_acq=(blocks-1)*K+r
                self.assertEqual(int((last_acq+d>=T_keep)), 1 if disc>0 else 0)
    def test_candidate_losses_single_block_vs_direct_rollout(self):
        torch.manual_seed(3); K=3
        ib=np.random.default_rng(1).standard_normal((K,600)).astype(np.float32)
        vb=np.random.default_rng(2).standard_normal((K,2048)).astype(np.float32)
        h=np.random.default_rng(3).standard_normal(128).astype(np.float32)
        labels=np.random.default_rng(4).integers(0,19,size=K,dtype=np.int64)
        prev=2
        losses=candidate_losses_single_block(self.model,ib,vb,h,prev,labels,K)
        self.assertEqual(losses.shape,(K,))
        for j in range(K):
            x=torch.as_tensor(ib)[None,:,:].permute(1,0,2)
            v=torch.as_tensor(vb)[None,:,:].permute(1,0,2)
            mask_np=np.zeros((1,K),dtype=np.float32); mask_np[0,j]=1
            mask=torch.as_tensor(mask_np.T)
            age=torch.as_tensor(block_age_matrix(K,np.array([prev]),np.array([j])))
            h0=torch.as_tensor(h)[None,None,:]
            with torch.no_grad(): lo,_=self.model(x,v,mask,age,h0)
            ref=float(block_ce_from_logits(lo.permute(1,0,2).numpy(),labels[None,:])[0])
            self.assertAlmostEqual(losses[j],ref,places=5)
    def test_pbn5_contract_present(self):
        spec=json.load(open(os.path.abspath(os.path.join(HERE,'..','pbn3b','CMJ_PBN3B_CAMPAIGN_SPEC_FROZEN.json'))))
        ab=spec['PB_N5_ablations']
        for key in ('A1_ridge_without_current_inertial_or_change','A2_ridge_without_gru_history','A3_ridge_permuted_targets','A4_mlp_vs_imitation','A5_delayed_visual_availability','A6_history_sensitivity_ridge'):
            self.assertIn(key,ab)
        self.assertEqual(ab['A5_delayed_visual_availability']['delays_rows'],[1,2])
        self.assertIn('acquisition charged',ab['A5_delayed_visual_availability']['rule'])

class _R(unittest.TextTestResult):
    def __init__(self,*a,**k): super().__init__(*a,**k); self.passed_names=[]
    def addSuccess(self,t): super().addSuccess(t); self.passed_names.append(t._testMethodName)
def main():
    c0=time.process_time(); w0=time.time()
    res=unittest.TextTestRunner(verbosity=2,resultclass=_R).run(unittest.defaultTestLoader.loadTestsFromTestCase(TestPBN5))
    r={'schema':'cmj-pbn5-unit-tests-receipt-v1','stage':'PB-N5 — Ablations and verification','generated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'status':'PASSED' if res.wasSuccessful() else 'FAILED','tests_run':res.testsRun,'tests_passed':len(res.passed_names),'tests_failed':len(res.failures)+len(res.errors),'passed_test_names':sorted(res.passed_names),'failed_test_names':sorted([t._testMethodName for t,_ in res.failures+res.errors]),'wall_seconds':time.time()-w0,'process_cpu_seconds':time.process_time()-c0,'tolerances':{'numpy_atol':1e-10,'numpy_rtol':1e-10,'torch_atol':1e-5,'torch_rtol':1e-5,'equal_nan':False}}
    json.dump(r,open(os.path.join(HERE,'CMJ_PBN5_UNIT_TESTS_RECEIPT.json'),'w'),indent=2); open(os.path.join(HERE,'CMJ_PBN5_UNIT_TESTS_RECEIPT.json'),'a').write('\n')
    print('receipt',r['status'],r['tests_passed'],'/',r['tests_run'])
    if not res.wasSuccessful(): raise SystemExit(1)
if __name__=='__main__': main()
