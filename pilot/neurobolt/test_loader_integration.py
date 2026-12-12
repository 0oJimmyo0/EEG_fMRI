"""Integration checks against the patched upstream loader, without opening scans."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch, mock_open
import pandas as pd

from dataset_maker import get_datasets


class LoaderGuardTest(unittest.TestCase):
    def setUp(self):
        get_datasets._PERMITTED_SCANS = frozenset()

    def test_scan_denied_before_eeg_or_bold_open(self):
        with patch.object(get_datasets.mne.io, 'read_raw_eeglab') as eeg, \
                patch.object(get_datasets.pd, 'read_pickle') as bold:
            with self.assertRaises(ValueError):
                get_datasets.download_vu_dataset(1, 1, '/unused')
            eeg.assert_not_called()
            bold.assert_not_called()

    def test_rejected_sheet_never_opens_a_scan(self):
        args = SimpleNamespace(prepro_datapath=None, dataset_root='/unused', TR=2.1,
                               mri_sync_event='R149', split_index_sheet='/unused/sheet',
                               guard_manifest='/unused/manifest', refit_epoch=None)
        rows = pd.DataFrame([{'scan_name': 'sub01-scan01', 'train': 0, 'val': 0, 'test': 1}])
        with patch.object(get_datasets.pd, 'read_excel', return_value=rows), \
             patch('builtins.open', mock_open(read_data='{}')), \
             patch.object(get_datasets, 'download_vu_dataset') as loader:
            with self.assertRaises(ValueError):
                get_datasets.prepare_full_dataloader(args)
            loader.assert_not_called()

    def test_cache_input_is_never_opened(self):
        with patch('builtins.open') as file_open:
            with self.assertRaises(ValueError):
                get_datasets.prepare_full_dataloader(SimpleNamespace(prepro_datapath='/unused/cache.pkl'))
            file_open.assert_not_called()


if __name__ == '__main__':
    unittest.main()
