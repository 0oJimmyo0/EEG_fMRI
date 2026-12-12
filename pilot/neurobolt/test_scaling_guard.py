"""Scaling access checks using synthetic metadata only."""
import unittest
from unittest.mock import patch
from scaling_guard import nested_people, validate_scaling, validate_folds

class ScalingGuardTest(unittest.TestCase):
    def setUp(self):
        self.split = {'train': [f'p{i:02d}-1' for i in range(12)] + [f'p{i:02d}-2' for i in range(3)],
                      'dev': ['d-1'], 'test': ['t-1']}
        p = patch('scaling_guard.allowed_scans', side_effect=lambda split, groups: tuple(split['train']))
        p.start(); self.addCleanup(p.stop)

    def test_nested_and_grouped_folds(self):
        groups = nested_people(self.split)
        self.assertTrue(groups[4] < groups[8] < groups[12])
        for budget in (4, 8, 12):
            people = sorted(groups[budget])
            draw = [s for s in self.split['train'] if s.split('-')[0] in people]
            folds = []
            for i in range(4):
                held = set(people[i * (budget // 4):(i + 1) * (budget // 4)])
                folds.append(([s for s in draw if s.split('-')[0] not in held],
                              [s for s in draw if s.split('-')[0] in held]))
            validate_folds(self.split, draw, folds, budget=budget)
            validate_scaling(self.split, draw, draw, [], budget=budget, refit=True)
            with self.assertRaises(ValueError):
                validate_folds(self.split, draw, [folds[0]] * 4, budget=budget)
            for bad in ('d-1', 't-1'):
                with self.assertRaises(ValueError):
                    validate_scaling(self.split, draw + [bad], draw, [bad], budget=budget)
            with self.assertRaises(ValueError):
                validate_scaling(self.split, draw[:-1], draw[:-1], [], budget=budget, refit=True)
            with self.assertRaises(ValueError):
                validate_scaling(self.split, draw + draw[:1], draw, [], budget=budget, refit=True)

if __name__ == '__main__':
    unittest.main()

class ScalingManifestTest(unittest.TestCase):
    def test_missing_approval_is_rejected_before_scan_access(self):
        from guard import validate_manifest_rows
        for authorization in ({}, {'approved': False}, {'approved': True}):
            with self.assertRaises(ValueError):
                validate_manifest_rows({'split': {}, 'draw': [], 'authorization': authorization}, [])

    def test_wrong_prespecified_group_rejected(self):
        from guard import validate_manifest_rows
        from scaling_guard import expected_validation_groups
        split = {'train': [f'p{i:02d}-1' for i in range(12)] + [f'p{i:02d}-2' for i in range(3)]}
        approval = {'participant_budget': 12, 'scan_budget': 15, 'gpu_hours': 3,
                    'scope': 'neurobolt-native-scaling', 'approved': True}
        manifest = {'split': split, 'draw': split['train'], 'authorization': approval}
        with patch('scaling_guard.allowed_scans', side_effect=lambda s, groups: tuple(s['train'])):
            correct = expected_validation_groups(split)[0]
            wrong = set(correct)
            wrong.pop()
            wrong.add(next(p for p in sorted(f'p{i:02d}' for i in range(12)) if p not in correct))
            rows = [{'scan': s, 'role': 'val' if s.split('-')[0] in wrong else 'train'} for s in split['train']]
            with self.assertRaises(ValueError):
                validate_manifest_rows(manifest, rows)
