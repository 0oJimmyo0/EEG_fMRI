"""Synthetic access and degenerate-loss tests without opening scan data."""
import unittest
from unittest.mock import patch
import torch
import unebolt_guard
from customized_losses import CustomMSECorrLoss

class SafetyTest(unittest.TestCase):
    def test_test_scans_and_ambiguous_split_rejected(self):
        manifest={'split': {}, 'draw': ['a','b','c','d']}
        with patch.object(unebolt_guard, 'validate_rows', return_value=frozenset(manifest['draw'])):
            unebolt_guard.validate_split(manifest, {'train':['a','b','c'], 'val':['d'], 'test':[]})
            for bad in ({'train':['a'], 'val':[], 'test':['locked']},
                        {'train':['a'], 'val':[]},
                        {'train':['a'], 'val':[], 'test':[], 'other':[]}):
                with self.assertRaises(ValueError): unebolt_guard.validate_split(manifest,bad)
    def test_denied_scan_rejected_before_filesystem(self):
        with patch('unebolt_guard.verify_scan_hashes') as hashes:
            with self.assertRaises(ValueError): unebolt_guard.verify_scan('locked','/none',{'allowed'})
            hashes.assert_not_called()
    def test_loss_finite_on_degenerate_and_ordinary_inputs(self):
        criterion=CustomMSECorrLoss({'mse':.8,'temporal':.1,'roi':.1})
        for a,b in [(torch.randn(8,64),torch.randn(8,64)),
                    (torch.zeros(8,64),torch.randn(8,64)),
                    (torch.randn(8,64),torch.zeros(8,64))]:
            a.requires_grad_(True); loss=criterion(a,b); loss.backward()
            self.assertTrue(torch.isfinite(loss)); self.assertTrue(torch.isfinite(a.grad).all())

class OfficialLoaderTest(unittest.TestCase):
    def test_download_is_disabled(self):
        from dataset_maker import hf_data
        with self.assertRaises(ValueError): hf_data.ensure_dataset('/nope')
    def test_legacy_pickle_is_denied(self):
        from dataset_maker import get_datasets
        from types import SimpleNamespace
        with patch('builtins.open') as opened:
            with self.assertRaises(ValueError): get_datasets.prepare_full_dataloader(SimpleNamespace(prepro_datapath='/nope'))
            opened.assert_not_called()
    def test_denied_official_loader_before_read(self):
        from dataset_maker import get_datasets
        get_datasets._PERMITTED_SCANS = frozenset()
        with patch.object(get_datasets.mne.io,'read_raw_eeglab') as eeg, patch.object(get_datasets.pd,'read_pickle') as bold:
            with self.assertRaises(ValueError): get_datasets.download_vu_dataset(1,1,'/nope')
            eeg.assert_not_called(); bold.assert_not_called()
    def test_original_loss_normal_case_unchanged(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('pristine_loss', '.work/upstream/UnEBOLT/customized_losses.py')
        original=importlib.util.module_from_spec(spec); spec.loader.exec_module(original)
        weights={'mse':.8,'temporal':.1,'roi':.1}
        torch.manual_seed(4); a=torch.randn(8,64); b=torch.randn(8,64)
        self.assertTrue(torch.equal(original.CustomMSECorrLoss(weights)(a,b), CustomMSECorrLoss(weights)(a,b)))

class WholeScanMetricsTest(unittest.TestCase):
    def test_full_scan_metrics_independent_of_batch_size(self):
        import numpy as np
        from engine import evaluate
        from torch.utils.data import DataLoader, TensorDataset
        class Dummy(torch.nn.Module):
            def forward(self, x):
                return x[:, :4, 0, :4].reshape(-1, 16)
        generator=torch.Generator().manual_seed(14)
        eeg=torch.randn(37,4,3200,generator=generator)
        target=torch.randn(37,16,generator=generator)
        data=TensorDataset(eeg,target)
        a=evaluate(DataLoader(data,batch_size=7),Dummy(),torch.device('cpu'),is_binary=False)
        b=evaluate(DataLoader(data,batch_size=16),Dummy(),torch.device('cpu'),is_binary=False)
        for k in a:
            self.assertTrue(np.isfinite(a[k]), k)
            self.assertAlmostEqual(a[k],b[k],places=7,msg=k)
