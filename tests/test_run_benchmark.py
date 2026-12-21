"""Exercise the actual screened runner without downloading any datasets."""
import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from afdc_optimizer import AFDCConfig
from snn_eval import Benchmark, digest_tensors
from run_benchmark import CORE, run_arm, run_suite
from torch_conv import lif_sequence


class _ToySNN(nn.Module):
    neurons = (2,)

    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(1.0))

    def project(self, x):
        return self.gain * x

    def layers(self, current, theta, beta):
        spikes = lif_sequence(current, beta[0], theta[0])
        yield spikes, spikes, 1


def toy():
    x = torch.tensor([.3, .17]).expand(8, 10, 2).clone()
    y = torch.zeros(8, dtype=torch.long)
    return Benchmark("toy", _ToySNN(), np.ones(1), np.array([0.8]), (x, y),
                     (x[:4], y[:4]), (x[4:], y[4:]), 2, 2)


class TestPhase2Run(unittest.TestCase):
    def test_threshold_arm_charges_fit_and_validation_and_freezes_checkpoint(self):
        bench = toy()
        before = digest_tensors(bench.model.state_dict().values())
        cfg = AFDCConfig()
        result, ledger = run_arm("sg_threshold", 0, bench, cfg)
        self.assertEqual([r["status"] for r in ledger.records[:4]], ["SCORED", "FIT", "FIT", "SCORED"])
        self.assertEqual(result.n_evals, 620)
        self.assertEqual(sum(r["status"] == "FIT" for r in ledger.records), 310)
        self.assertEqual(sum(r.get("backward_passes", 0) for r in ledger.records), 620)
        self.assertLessEqual(ledger.units, 620 * bench.n_val)
        self.assertEqual(ledger.units, sum(r["examples"] for r in ledger.records))
        self.assertNotEqual(ledger.records[3]["theta"], [1.0])
        self.assertTrue(all(abs(r["beta"][0] - .8) < 1e-6 for r in ledger.records))
        self.assertEqual(before, digest_tensors(bench.model.state_dict().values()))
        self.assertIsNone(bench.model.gain.grad)
        with self.assertRaisesRegex(ValueError, "budget"):
            ledger.evaluate(np.full(2, .5))

    def test_run_roundtrip_and_changed_protocol_cannot_resume(self):
        bench = toy()
        small = AFDCConfig(n_agents=4, n_generations=1)
        with tempfile.TemporaryDirectory() as tmp, patch.dict("run_benchmark.DATASETS", toy=("toy", 4, 2)), \
                patch("run_benchmark.AFDCConfig", return_value=small):
            path = Path(tmp) / "toy_results.json"
            run_suite(bench, tmp, seed_limit=1)
            saved = json.loads(path.read_text())
            self.assertEqual({r["method"] for r in saved["rows"]}, set(CORE))
            for row in saved["rows"]:
                with gzip.open(Path(tmp) / row["trace"]) as f:
                    events = json.load(f)["records"]
                self.assertEqual(len(events), 8)
                self.assertEqual(sum(e["examples"] for e in events), row["forward_units"])
                self.assertEqual(row["curve_sop"][-1], row["val_sop_per_sample"])
                self.assertTrue(all("sop" not in e for e in events if e["status"] == "RATE_REJECTED"))
            with patch("run_benchmark.run_arm", side_effect=AssertionError("Unexpected repeat")):
                run_suite(bench, tmp, seed_limit=1)
            trace = Path(tmp) / saved["rows"][0]["trace"]
            original = trace.read_bytes()
            trace.write_bytes(original[:20])
            with self.assertRaisesRegex(ValueError, "matching audit log"):
                run_suite(bench, tmp, seed_limit=1)
            trace.write_bytes(original)
            bench.fit[0][0, 0, 0] += .001
            with self.assertRaisesRegex(ValueError, "Protocol changed"):
                run_suite(bench, tmp, seed_limit=1)
            self.assertEqual(saved, json.loads(path.read_text()))
