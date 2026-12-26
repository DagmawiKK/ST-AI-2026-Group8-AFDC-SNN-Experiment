"""The study tables: goal, unfinished networks, direction of the tests."""
import hashlib
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from run_benchmark import ARMS
from study_report import FAMILIES, LABELS, NEVER, collect, compare, print_report


def study(seeds=10):
    """AFDC reaches 20 % after 100 tries, everything else after 300; "bo" stops at 10 %."""
    manifest = dict(dataset="shd", methods=list(ARMS), seeds=10)
    key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    rows = []
    for seed in range(seeds):
        for method in ARMS:
            curve = np.zeros(620)
            curve[100 if method == "afdc" else 300:] = 10 if method == "bo" else 20 + 0.01 * seed
            rows.append(dict(method=method, seed=seed, n_evals=620, curve_saving=curve.tolist(), elapsed_seconds=1.0,
                             acc_floor_held=True, feasible=True, test_acc=0.79 if method == "afdc" else 0.78,
                             test_sop_per_sample=80.0))
    networks = {str(s): dict(train_seed=1000 + s, test_acc=0.80, test_sop_per_sample=100.0) for s in range(seeds)}
    return dict(protocol_id=key, manifest=manifest, networks=networks, rows=rows)


class TestStudyReport(unittest.TestCase):
    def test_methods_in_the_runner_and_the_report_are_the_same(self):
        listed = {"afdc", *(m for methods in FAMILIES.values() for m in methods)}
        self.assertEqual(listed, set(ARMS))
        self.assertEqual(listed, set(LABELS))

    def test_tries_to_goal_and_direction_of_every_test(self):
        seeds, results = collect("shd", study())
        self.assertEqual(seeds, list(range(10)))
        self.assertEqual((results["afdc"]["tries"][0], results["pso"]["tries"][0], results["bo"]["tries"][0]), (101, 301, NEVER))
        self.assertAlmostEqual(results["afdc"]["saved"][0], 20)
        tests = compare(results)
        self.assertEqual(tests["pso", "tries"]["wtl"], (10, 0, 0))   # fewer tries is a win
        self.assertEqual(tests["pso", "lost"]["wtl"], (10, 0, 0))    # less accuracy lost is a win
        self.assertEqual(tests["pso", "saved"]["wtl"], (0, 10, 0))
        self.assertEqual((tests["pso", "saved"]["p"], tests["pso", "saved"]["effect"]), (1.0, 0.0))
        self.assertAlmostEqual(tests["pso", "tries"]["effect"], 1.0)

    def test_an_unfinished_network_is_left_out_and_stops_the_tests(self):
        state = study()
        state["rows"].pop()
        self.assertEqual(collect("shd", state)[0], list(range(9)))
        output = io.StringIO()
        with redirect_stdout(output):
            print_report("shd", state)
        self.assertIn("9 of 10 networks complete", output.getvalue())
        self.assertIn("No significance tests", output.getvalue())
        state["rows"].append(dict(state["rows"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            collect("shd", state)


if __name__ == "__main__":
    unittest.main()
