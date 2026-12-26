"""Exercise the actual screened runner without downloading any datasets."""
import gzip
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from afdc_optimizer import AFDCConfig
from snn_eval import Benchmark, digest_tensors
from run_benchmark import ARMS, Ledger, _keep_floor, run_arm, run_suite
from torch_conv import lif_sequence


class _ToySNN(nn.Module):
    neurons = (2,)
    classes, steps, input_fanout = 2, 10, 3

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
    def test_returned_answer_is_the_cheapest_try_that_keeps_the_floor(self):
        cfg = AFDCConfig(sop_budget_ratio=0.5)
        ledger = Ledger(SimpleNamespace(n_val=1000), cfg)
        tries = [(900, 1000.0), (890, 700.0), (889, 600.0), (895, 800.0)]  # start, best allowed, below floor, dearer
        ledger.scored = [(np.full(2, i / 10), (100, correct, sop, [0.1])) for i, (correct, sop) in enumerate(tries)]
        result = SimpleNamespace(b_sop=500.0, eps_final=0.0)
        _keep_floor(result, ledger)
        self.assertEqual((result.z.tolist(), result.correct, result.sop), ([0.1, 0.1], 890, 700.0))
        self.assertTrue(result.acc_floor_held and result.hom_held)
        self.assertFalse(result.sop_budget_held or result.feasible)  # an energy limit out of reach stays visible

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

    def test_every_seed_gets_its_own_network_and_an_interrupted_run_continues(self):
        small = AFDCConfig(n_agents=4, n_generations=1)
        x, y = toy().fit
        splits = (x, y), (x[:4], y[:4]), (x[4:], y[4:])

        def network(name, splits, seed, folder, device, first_seed=1200):
            bench = toy()
            bench.model.gain.data += 0.01 * seed
            return bench, first_seed + seed

        with tempfile.TemporaryDirectory() as tmp, patch("run_benchmark.AFDCConfig", return_value=small), \
                patch.dict("run_benchmark.BUDGETS", toy=0.75), patch("run_benchmark.print_report"), \
                patch("run_benchmark.get_benchmark", side_effect=network) as trained:
            cpu = torch.device("cpu")
            path = Path(tmp) / "toy_results.json"
            run_suite("toy", splits, tmp, cpu, seed_limit=1)
            run_suite("toy", splits, tmp, cpu, seed_limit=2)
            self.assertEqual([c.args[2] for c in trained.call_args_list], [0, 1])  # seed 0 is not repeated
            saved = json.loads(path.read_text())
            self.assertEqual([(r["seed"], r["method"]) for r in saved["rows"]], [(s, m) for s in (0, 1) for m in ARMS])
            self.assertNotEqual(saved["networks"]["0"]["weights"], saved["networks"]["1"]["weights"])
            # 20 input spikes per clip, three synapses each, on top of the counted internal SOPs.
            network0 = saved["networks"]["0"]
            self.assertAlmostEqual(network0["val_total_sop_per_sample"] - network0["val_sop_per_sample"], 60)
            for row in saved["rows"]:
                with gzip.open(Path(tmp) / row["trace"]) as f:
                    events = json.load(f)["records"]
                self.assertEqual((len(events), len(row["curve_saving"])), (8, 8))
                self.assertEqual(row["curve_saving"], sorted(row["curve_saving"]))
                self.assertEqual(sum(e["examples"] for e in events), row["forward_units"])
                self.assertTrue(all("sop" not in e for e in events if e["status"] == "RATE_REJECTED"))
            trace = Path(tmp) / saved["rows"][0]["trace"]
            original = trace.read_bytes()
            trace.write_bytes(original[:20])
            with self.assertRaisesRegex(ValueError, "audit log"):
                run_suite("toy", splits, tmp, cpu, seed_limit=2)
            trace.write_bytes(original)
            x[0, 0, 0] += .001
            with self.assertRaisesRegex(ValueError, "Protocol changed"):
                run_suite("toy", splits, tmp, cpu, seed_limit=2)
            self.assertEqual(saved, json.loads(path.read_text()))

            output = io.StringIO()
            with patch("run_benchmark.train_network", return_value=toy().model), redirect_stdout(output):
                run_suite("toy", splits, Path(tmp) / "pilot", cpu, pilot=True)
            pilot = json.loads((Path(tmp) / "pilot/toy_results.json").read_text())
            self.assertEqual([n["train_seed"] for n in pilot["networks"].values()], [900, 901])  # not in the study
            self.assertEqual(len(pilot["rows"]), 2 * len(ARMS))
            self.assertIn("training identical, afdc identical, bo identical, sg_threshold identical", output.getvalue())
