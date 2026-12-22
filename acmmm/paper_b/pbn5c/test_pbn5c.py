#!/usr/bin/env python3
import json,os,sys,time,unittest,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from pbn5c_common import age_from_visual_positions,metrics,labels_and_transition
class T(unittest.TestCase):
 def test_age_sequence(self):
  age,mask=age_from_visual_positions(10,5,[0,1]); self.assertEqual(mask.tolist(),[1,0,0,0,0,0,1,0,0,0]); self.assertEqual(age.tolist(),[0,1,2,3,4,5,0,1,2,3])
 def test_metrics_perfect_and_imperfect(self):
  labels=np.array([0,1,2,2,0]); logits=np.full((5,19),-10.0); logits[np.arange(5),labels]=10.0; m=metrics(logits,labels); self.assertAlmostEqual(m['accuracy'],1.0); self.assertAlmostEqual(m['macro_f1_19'],3.0/19.0); self.assertLess(m['ce'],1e-6)
  logits[0,1]=20.0; m2=metrics(logits,labels); self.assertAlmostEqual(m2['accuracy'],0.8); self.assertLess(m2['macro_f1_19'],1.0)
 def test_transition_windows_and_half_open_labels(self):
  ann={'sbj_1':{'duration':20.0,'intervals':[(2.0,4.0,1),(12.0,14.0,2)]}}; lab,tr=labels_and_transition('sbj_1',20,ann)
  mids=0.5*np.arange(20)+0.5
  # midpoint 4.0 is half-open boundary -> null; 1.5 inside activity1; 8.5 far from change boundaries -> stable region
  self.assertEqual(lab[int((2.5-0.5)/0.5)],1); self.assertEqual(lab[int((4.0-0.5)/0.5)],0); self.assertTrue(tr[int((2.5-0.5)/0.5)]); self.assertFalse(tr[int((8.5-0.5)/0.5)])
class R(unittest.TextTestResult):
 def __init__(self,*a,**k): super().__init__(*a,**k); self.passed_names=[]
 def addSuccess(self,t): super().addSuccess(t); self.passed_names.append(t._testMethodName)
def main():
 c=time.process_time(); w=time.time(); r=unittest.TextTestRunner(verbosity=2,resultclass=R).run(unittest.defaultTestLoader.loadTestsFromTestCase(T)); rec={'schema':'cmj-pbn5c-unit-tests-receipt-v1','status':'PASSED' if r.wasSuccessful() else 'FAILED','tests_run':r.testsRun,'tests_passed':len(r.passed_names),'tests_failed':len(r.failures)+len(r.errors),'passed_test_names':sorted(r.passed_names),'wall_seconds':time.time()-w,'process_cpu_seconds':time.process_time()-c,'tolerances':{'numpy_atol':1e-10,'numpy_rtol':1e-10,'torch_atol':1e-5,'torch_rtol':1e-5}}; json.dump(rec,open(os.path.join(HERE,'CMJ_PBN5C_UNIT_TESTS_RECEIPT.json'),'w'),indent=2); print(rec['status'],rec['tests_passed'],'/',rec['tests_run']);
 if not r.wasSuccessful(): raise SystemExit(1)
if __name__=='__main__': main()
