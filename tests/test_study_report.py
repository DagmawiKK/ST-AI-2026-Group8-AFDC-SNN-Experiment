"""The study tables: goal, unfinished runs, direction of the tests."""
import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from run_benchmark import ARMS
from study_report import FAMILIES, LABELS, collect, compare, draw_figures, fitness, print_report


def study(seeds=10, methods=tuple(ARMS)):
    """AFDC reaches 20 % after 100 tries, everything else after 300; "bo" stops at 10 %."""
    manifest = dict(dataset="dvs128", methods=list(methods), config=dict(n_agents=20, n_generations=30))
    key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    rows = []
    for seed in range(seeds):
        for method in methods:
            curve = np.zeros(620)
            curve[100 if method == "afdc" else 300:] = 10 if method == "bo" else 20 + 0.01 * seed
            rows.append(dict(method=method, seed=seed, n_evals=620, curve_saving=curve.tolist(), elapsed_seconds=1.0,
                             acc_floor_held=True, feasible=True, test_acc=0.79 if method == "afdc" else 0.78,
                             test_sop_per_sample=80.0, theta=[1.1], beta=[0.7]))
    network = dict(train_seed=1200, val_acc=0.81, test_acc=0.80, test_sop_per_sample=100.0, theta=[1.0], beta=[0.8])
    return dict(protocol_id=key, manifest=manifest, planned_seeds=10, network=network, rows=rows)


class TestStudyReport(unittest.TestCase):
    def test_methods_in_the_runner_and_the_report_are_the_same(self):
        listed = {"afdc", *(m for methods in FAMILIES.values() for m in methods)}
        self.assertEqual(listed, set(ARMS))
        self.assertEqual(listed, set(LABELS))

    def test_tries_to_goal_and_direction_of_every_test(self):
        seeds, results = collect("dvs128", study())
        self.assertEqual(seeds, list(range(10)))
        self.assertEqual((results["afdc"]["tries"][0], results["pso"]["tries"][0], results["bo"]["tries"][0]), (101, 301, 1240))
        self.assertAlmostEqual(results["afdc"]["saved"][0], 20)
        tests = compare(results)
        self.assertEqual(tests["pso", "tries"]["wtl"], (10, 0, 0))   # fewer tries is a win
        self.assertEqual(tests["pso", "lost"]["wtl"], (10, 0, 0))    # less accuracy lost is a win
        self.assertEqual(tests["pso", "saved"]["wtl"], (0, 10, 0))
        self.assertEqual((tests["pso", "saved"]["p"], tests["pso", "saved"]["effect"]), (1.0, 0.0))
        self.assertAlmostEqual(tests["pso", "tries"]["effect"], 1.0)

    def test_fitness_is_the_energy_left_and_the_gap_is_to_the_best_known_answer(self):
        left, gap = fitness(collect("dvs128", study())[1])
        self.assertAlmostEqual(left["afdc"][0], 80)
        self.assertAlmostEqual(left["bo"][0], 90)
        self.assertAlmostEqual(gap["afdc"].min(), 0)  # the best answer of all runs, found with seed 9
        self.assertAlmostEqual(gap["bo"][0], 100 * (90 / 79.91 - 1))

    def test_every_figure_is_saved_as_svg(self):
        with tempfile.TemporaryDirectory() as folder:
            draw_figures({"dvs128": study()}, Path(folder))
            self.assertEqual({p.stem for p in Path(folder).glob("*.svg")},
                             {"saving_by_tries", "final_saving_boxplot", "accuracy_by_saving", "learned_settings"})

    def test_standard_methods_alone_get_tables_and_figures_but_no_tests(self):
        state, output = study(methods=FAMILIES["Standard methods"]), io.StringIO()
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(output):
            print_report("dvs128", state)
            draw_figures({"dvs128": state}, Path(folder))
            self.assertEqual(len(list(Path(folder).glob("*.svg"))), 3)  # no figure of AFDC's settings
        self.assertIn("| PSO | 20.0 ± 0.0 |", output.getvalue())
        self.assertIn("AFDC has not run here", output.getvalue())

    def test_an_unfinished_seed_is_left_out_and_stops_the_tests(self):
        state = study()
        state["rows"].pop()
        self.assertEqual(collect("dvs128", state)[0], list(range(9)))
        output = io.StringIO()
        with redirect_stdout(output):
            print_report("dvs128", state)
        self.assertIn("9 of 10 runs per method complete", output.getvalue())
        self.assertIn("No significance tests", output.getvalue())
        extended = dict(study(), planned_seeds=12)  # seeds were added later: no tests until all of them are there
        with redirect_stdout(output):
            print_report("dvs128", extended)
        self.assertIn("10 of 12 runs per method complete", output.getvalue())
        self.assertNotIn("wins/ties/losses", output.getvalue())
        state["rows"].append(dict(state["rows"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            collect("dvs128", state)


if __name__ == "__main__":
    unittest.main()
