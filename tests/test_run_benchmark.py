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
from run_benchmark import ARMS, Ledger, _check_saved_tries, _keep_floor, main, run_arm, run_part, run_suite, searches_at_once
from study_plan import DETERMINISTIC, RIVALS, Part
from torch_conv import HardSpike, lif_sequence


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
                     (x[:4], y[:4]), (x[4:], y[4:]), 2, 2, validation_acc=1.0)


def open_toy(name, data_dir, folder, network, device, pilot=False):
    return toy(), 900 if pilot else 1200


def open_other_toy(*source):
    bench, train_seed = open_toy(*source)
    bench.model.gain += 0.01
    return bench, train_seed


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

    def run_toy(self, folder, methods=tuple(ARMS), network=open_toy, **options):
        small = AFDCConfig(n_agents=4, n_generations=1)
        output = io.StringIO()
        with patch("run_benchmark.AFDCConfig", return_value=small), patch.dict("run_benchmark.BUDGETS", toy=0.75), \
                patch.dict("train_networks.RECIPES", toy={}), patch("run_benchmark.open_network", network), \
                redirect_stdout(output):
            run_part(Part(methods, seeds=1), "toy", None, folder, torch.device("cpu"), **options)
        return json.loads((Path(folder) / "toy_results.json").read_text()), output.getvalue()

    def test_an_interrupted_run_continues_and_seeds_can_be_added(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, _ = self.run_toy(tmp)
            self.assertEqual([(r["seed"], r["method"]) for r in first["rows"]], [(0, m) for m in ARMS])
            path = Path(tmp) / "toy_results.json"
            path.write_text(json.dumps(dict(first, rows=first["rows"][:-2])))  # stopped before the last two searches
            saved, output = self.run_toy(tmp, seeds=2)
            repeated = [m for m in ARMS if m not in DETERMINISTIC]
            self.assertIn(f"{len(ARMS) - 2} searches done, {len(repeated) + 2} to do", output)
            self.assertEqual([(r["seed"], r["method"]) for r in saved["rows"]],
                             [(0, m) for m in ARMS] + [(1, m) for m in repeated])
            self.assertEqual((first["planned_seeds"], saved["planned_seeds"]), (1, 2))
            self.assertEqual(first["protocol_id"], saved["protocol_id"])
            # 20 input spikes per clip, three synapses each, on top of the counted internal SOPs.
            network = saved["network"]
            self.assertAlmostEqual(network["val_total_sop_per_sample"] - network["val_sop_per_sample"], 60)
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
                self.run_toy(tmp, seeds=2)
            trace.write_bytes(original)
            with self.assertRaisesRegex(ValueError, "Protocol changed"):
                self.run_toy(tmp, seeds=2, network=open_other_toy)
            self.assertEqual(saved, json.loads(path.read_text()))

    def test_methods_are_added_to_a_finished_run_of_earlier_code_without_repeating_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("run_benchmark.SOURCES", ("lif.py",)):
                old, _ = self.run_toy(tmp, methods=("standard_de", "pso"))
            new, output = self.run_toy(tmp)
            self.assertIn(f"2 searches done, {len(ARMS) - 2} to do", output)
            self.assertEqual([r for r in new["rows"] if r["method"] in ("standard_de", "pso")], old["rows"])
            self.assertEqual(new["earlier_protocol_ids"], [old["protocol_id"]])
            self.assertEqual({r["code"] for r in new["rows"]}, {old["manifest"]["code"], new["manifest"]["code"]})
            other = toy()
            other.cached = torch.zeros_like(other.cached)  # no input, so no spikes: every saved try had some
            with self.assertRaisesRegex(ValueError, "no longer gives the saved numbers"):
                _check_saved_tries(other, AFDCConfig(), old["rows"], Path(tmp))

    def test_searches_side_by_side_give_the_same_results_as_one_by_one(self):
        with tempfile.TemporaryDirectory() as alone, tempfile.TemporaryDirectory() as together:
            one, _ = self.run_toy(alone, workers=1)
            two, _ = self.run_toy(together, workers=2)
            self.assertEqual({r.pop("side_by_side") for r in two["rows"]}, {2})
            for row in one["rows"] + two["rows"]:
                row.pop("side_by_side", None), row.pop("elapsed_seconds"), row.pop("trace_sha256")
            self.assertEqual(one, two)

    def test_the_standard_methods_can_run_first_and_afdc_later(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, _ = self.run_toy(tmp, only=RIVALS)
            self.assertEqual({r["method"] for r in first["rows"]}, set(RIVALS))
            both, output = self.run_toy(tmp)
        self.assertIn(f"{len(RIVALS)} searches done, {len(ARMS) - len(RIVALS)} to do", output)
        self.assertEqual({r["method"] for r in both["rows"]}, set(ARMS))

    def test_a_machine_can_take_some_networks_only(self):
        with patch("run_benchmark.run_part") as run, patch("run_benchmark.print_report"), patch("run_benchmark.load_states"):
            run_suite("dvs128", None, "unused", None, networks=(2, 3))
        self.assertEqual([call.args[0].label for call in run.call_args_list], ["net2", "net3"])

    def test_the_calibration_run_is_afdc_and_pso_on_every_network(self):
        with patch("sys.argv", ["run_benchmark.py", "nmnist", "--calibration"]), patch("run_benchmark.run_part") as run, \
                patch("run_benchmark.print_report"), patch("run_benchmark.load_states"):
            main()
        self.assertEqual([(c.args[0].label, c.kwargs["only"]) for c in run.call_args_list],
                         [(label, ("afdc", "pso")) for label in ("", "net2", "net3")])

    def test_a_network_below_the_target_gets_no_search(self):
        output, part = io.StringIO(), Part(("pso",), label="net2", network=2)
        with tempfile.TemporaryDirectory() as tmp, patch.dict("run_benchmark.TARGET", toy=1.01), \
                patch.dict("run_benchmark.BUDGETS", toy=0.75), patch("run_benchmark.open_network", open_toy), \
                redirect_stdout(output):
            run_part(part, "toy", None, tmp, torch.device("cpu"))
            self.assertEqual(list(Path(tmp).iterdir()), [])
        self.assertIn("SKIPPED", output.getvalue())

    def test_without_the_firing_rate_check_no_try_is_rejected(self):
        small = dict(n_agents=4, n_generations=3)
        with_check, _ = run_arm("standard_de", 0, toy(), AFDCConfig(**small))
        without, ledger = run_arm("standard_de", 0, toy(), AFDCConfig(**small, r_min=0.0, r_max=1.0))
        self.assertGreater(with_check.n_rejected, 0)
        self.assertEqual((without.n_rejected, {r["status"] for r in ledger.records}), (0, {"SCORED"}))

    def test_potential_levels_rise_as_the_share_above_them_falls(self):
        levels = toy().potentials()
        self.assertEqual(levels(0.02).shape, (1,))
        self.assertGreater(levels(0.02)[0], levels(0.35)[0])
        self.assertIsNone(HardSpike.watch)

    def test_the_pilot_repeats_searches_and_uses_another_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            pilot, output = self.run_toy(tmp, pilot=True, workers=1)
        self.assertEqual((pilot["network"]["train_seed"], pilot["manifest"]["pilot"]), (900, True))
        self.assertEqual(len(pilot["rows"]), 2 * len(ARMS) - len(DETERMINISTIC))
        self.assertIn("afdc identical, pso identical, bo identical, sg_threshold identical, cma_es identical", output)
        self.assertIn("will take roughly", output)

    def test_the_number_of_searches_at_once_respects_the_processor(self):
        with patch.dict("run_benchmark.SIDE_BY_SIDE", toy=8):
            for cores in (1, 3, 64):
                with patch("run_benchmark.usable_cores", return_value=cores):
                    self.assertEqual(searches_at_once(toy()), min(cores, 8))


if __name__ == "__main__":
    unittest.main()
