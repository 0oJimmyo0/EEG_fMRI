#!/usr/bin/env python3
"""PB-N4 aggregate/verifier schema regression tests."""
import json, os, sys, unittest, hashlib
HERE=os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0,HERE)
from aggregate_pbn4 import validate_result_payload
SPEC=os.path.abspath(os.path.join(HERE,'..','pbn3b','CMJ_PBN3B_CAMPAIGN_SPEC_FROZEN.json'))
EXPECTED='b93368a0999071c9d165a5fad6366ef7696983266340dd12d2416d86c8904eba'
class TestPBN4Schema(unittest.TestCase):
    def test_aggregate_has_complete_schema_and_verified_hash(self):
        payload=json.load(open(os.path.join(HERE,'CMJ_PBN4_RESULTS.json')))
        self.assertEqual(hashlib.sha256(open(SPEC,'rb').read()).hexdigest(),EXPECTED)
        self.assertTrue(validate_result_payload(payload,EXPECTED))
        self.assertEqual(payload['campaign_spec_sha256'],EXPECTED)
        self.assertEqual(payload['status'],'COMPLETE')
        self.assertEqual(len(payload['private_eval_files']),12)
    def test_missing_hash_rejected(self):
        payload=json.load(open(os.path.join(HERE,'CMJ_PBN4_RESULTS.json')))
        payload.pop('campaign_spec_sha256')
        with self.assertRaises(ValueError): validate_result_payload(payload,EXPECTED)
    def test_mismatched_hash_rejected(self):
        payload=json.load(open(os.path.join(HERE,'CMJ_PBN4_RESULTS.json')))
        payload['campaign_spec_sha256']='0'*64
        with self.assertRaises(ValueError): validate_result_payload(payload,EXPECTED)
if __name__=='__main__': unittest.main()
