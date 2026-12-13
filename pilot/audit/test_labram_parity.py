import unittest
from pathlib import Path
import tempfile
import numpy as np

from labram_parity import (HISTORICAL_REVISION, OFFICIAL_REVISION,
                           cache_storage_features, classify_parity_status, precision_contract,
                           prepare_signal, project_context_features, source_channel_vocabulary,
                           validate_source_identity)


class FakeRaw:
    def __init__(self):
        self.info = {"sfreq": 250.0}
        self.first_samp = 0
        self.n_times = 6000

    def resample(self, rate, events, verbose):
        self.info["sfreq"] = rate
        events = events.copy()
        events[:, 0] = np.rint(events[:, 0] * rate / 250.0).astype(events.dtype)
        return self, events


class FakeMne:
    @staticmethod
    def events_from_annotations(raw, verbose):
        events = [[100, 0, 8]] + [[sample, 0, 7] for sample in range(0, 5251, 525)]
        return np.asarray(events), {"R149": 7}


class LabramPreprocessingTests(unittest.TestCase):
    def test_overall_status_does_not_hide_historical_cache_mismatch(self):
        self.assertEqual(classify_parity_status(True, False), ("PARTIAL", "PASS", "MISMATCH"))
        self.assertEqual(classify_parity_status(True, True), ("PASS", "PASS", "PASS"))
        self.assertEqual(classify_parity_status(False, False), ("FAIL", "FAIL", "MISMATCH"))
        self.assertEqual(classify_parity_status(True, None), ("PARTIAL", "PASS", "INCOMPARABLE"))

    def test_cuda_cache_replay_uses_original_full_batch_and_fp16_storage(self):
        self.assertEqual(precision_contract(True, 16), ("cuda_autocast_fp16", "float16"))
        self.assertEqual(precision_contract(False, 8), ("cpu_fp32", "float32"))
        with self.assertRaisesRegex(ValueError, "16-window"):
            precision_contract(True, 8)
        values = np.asarray([0.1, 1.25], dtype=np.float32)
        saved = cache_storage_features(values, cuda_autocast_fp16=True)
        self.assertEqual(saved.dtype, np.float16)
        np.testing.assert_array_equal(saved.astype(np.float32), values.astype(np.float16).astype(np.float32))

    def test_cuda_replay_launcher_is_single_a6000_and_bounded(self):
        source = Path(__file__).with_name("labram_parity_cuda.sbatch").read_text()
        self.assertIn("#SBATCH --gres=gpu:nvidia_rtx_a6000:1", source)
        self.assertIn("#SBATCH --time=00:15:00", source)
        self.assertIn("--cuda-autocast-fp16 --window-count 16", source)
        self.assertIn("--project-context-extractor", source)
        self.assertIn("Diagnostic output must stay under private .work/audit", source)
        self.assertIn("Refusing to overwrite", source)
        self.assertNotIn("pilot/neurobolt/train", source)

    def test_context_replay_uses_exact_project_cache_field(self):
        from unittest.mock import patch
        eeg, ends, model, channels, device = object(), object(), object(), object(), object()
        sentinel = np.asarray([[1]], dtype=np.float16)
        with patch("extract.embed_context", return_value={"ctx16": sentinel, "ctx4": None, "band4": None}) as call:
            out = project_context_features(eeg, ends, model, channels, device, 16)
        self.assertIs(out, sentinel)
        call.assert_called_once_with(eeg, ends, model, channels, device, 16)

    def test_250_hz_source_preserves_and_resamples_scanner_events(self):
        raw, triggers = prepare_signal(FakeRaw(), FakeMne())
        self.assertEqual(raw.info["sfreq"], 200)
        np.testing.assert_array_equal(triggers, [3360, 3780, 4200])

    def test_official_and_historical_sources_must_be_pinned_and_distinct(self):
        validate_source_identity(OFFICIAL_REVISION, HISTORICAL_REVISION,
                                 "https://github.com/935963004/LaBraM.git",
                                 "https://github.com/0oJimmyo0/labram_rep.git")
        with self.assertRaisesRegex(RuntimeError, "pinned author repository"):
            validate_source_identity(HISTORICAL_REVISION, HISTORICAL_REVISION,
                                     "https://github.com/0oJimmyo0/labram_rep.git",
                                     "https://github.com/0oJimmyo0/labram_rep.git")

    def test_channel_vocabulary_read_does_not_import_optional_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "utils.py"
            source.write_text("from unavailable_optional_metrics import metric\nstandard_1020 = ['A', 'B']\n")
            self.assertEqual(source_channel_vocabulary(source), ["A", "B"])


if __name__ == "__main__":
    unittest.main()
