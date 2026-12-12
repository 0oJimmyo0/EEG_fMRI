"""Synthetic fail-closed tests; never open participant data."""
import unittest
import tempfile
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
from guard import require_scan, validate_calibration, validate_rows, require_calibration_view, verify_scan_hashes


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.split = {'train': ['a-1', 'a-2', 'b-1', 'c-1', 'd-1'],
                      'dev': ['e-1'], 'test': ['f-1']}
        self.draw = self.split['train'][:]
        self.check = patch('guard.allowed_scans', side_effect=lambda s, groups: s['train'])
        self.check.start()
        self.addCleanup(self.check.stop)

    def test_valid_and_unknown_scan(self):
        allowed = validate_calibration(self.split, self.draw, ['a-1', 'a-2', 'b-1', 'c-1'], ['d-1'])
        require_scan('d-1', allowed)
        with self.assertRaises(ValueError):
            require_scan('f-1', allowed)

    def test_locked_and_development_rejected(self):
        for scan in ['e-1', 'f-1']:
            with self.subTest(scan=scan), self.assertRaises(ValueError):
                validate_calibration(self.split, self.draw[:-1] + [scan], self.draw[:-1], [scan])

    def test_duplicates_and_participant_leakage_rejected(self):
        with self.assertRaises(ValueError):
            validate_calibration(self.split, self.draw + ['a-1'], self.draw[:-1], ['d-1'])
        with self.assertRaises(ValueError):
            validate_calibration(self.split, self.draw, ['a-1', 'b-1', 'c-1', 'd-1'], ['a-2'])

    def test_sheet_rejects_test_and_ambiguous_roles(self):
        rows = [{'scan': s, 'role': 'train'} for s in self.draw[:-1]] + [{'scan': 'd-1', 'role': 'val'}]
        validate_rows(self.split, self.draw, rows)
        for role in ('test', '', None):
            bad = rows[:-1] + [{'scan': 'd-1', 'role': role}]
            with self.subTest(role=role), self.assertRaises(ValueError):
                validate_rows(self.split, self.draw, bad)

    def test_checksum_rejects_modified_component(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            files = []
            for release, folder, suffix in [('EEG_set', 'EEG', '_eeg.set'),
                                             ('EEG_set', 'EEG', '_eeg.fdt'),
                                             ('fMRI_difumo64', 'fMRI_difumo', '_difumo64_roi.pkl')]:
                (root / folder).mkdir(exist_ok=True)
                (root / folder / ('a-1' + suffix)).write_bytes(b'expected')
                files.append({'rfilename': f'{release}/a-1{suffix}',
                              'lfs': {'sha256': hashlib.sha256(b'expected').hexdigest()}})
            metadata = {'sha': 'dcec0d2c7fb2e8902b54f5b0245e847667937ea4', 'siblings': files}
            with patch.object(Path, 'read_text', return_value=json.dumps(metadata)):
                verify_scan_hashes('a-1', root)
                (root / 'EEG' / 'a-1_eeg.fdt').write_bytes(b'changed')
                with self.assertRaises(ValueError):
                    verify_scan_hashes('a-1', root)

    def test_view_rejects_extra_and_wrong_target(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'view'
            source = Path(temp) / 'source'
            for folder in ('EEG', 'fMRI_difumo'):
                (root / folder).mkdir(parents=True)
                (source / folder).mkdir(parents=True)
            for folder, filename in [('EEG', 'a-1_eeg.set'), ('EEG', 'a-1_eeg.fdt'),
                                     ('fMRI_difumo', 'a-1_difumo64_roi.pkl')]:
                (source / folder / filename).touch()
                (root / folder / filename).symlink_to(source / folder / filename)
            require_calibration_view(root, {'a-1'})
            (root / 'EEG' / 'unexpected').touch()
            with self.assertRaises(ValueError):
                require_calibration_view(root, {'a-1'})

    def test_refit_uses_all_calibration_and_no_validation(self):
        validate_calibration(self.split, self.draw, self.draw, [], refit=True)
        with self.assertRaises(ValueError):
            validate_calibration(self.split, self.draw, self.draw[:-1], [self.draw[-1]], refit=True)

    def test_excluding_second_scan_rejected(self):
        with self.assertRaises(ValueError):
            validate_calibration(self.split, ['a-1', 'b-1', 'c-1', 'd-1'], ['a-1', 'b-1', 'c-1'], ['d-1'])


if __name__ == '__main__':
    unittest.main()
