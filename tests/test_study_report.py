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
from study_plan import DETERMINISTIC, LABELS, RIVALS, parts
from study_report import FASHION_INPUT, collect, compare, draw_figures, fitness, print_report


def study(seeds=10, methods=tuple(ARMS), dataset="dvs128", **config):
    """AFDC reaches 20 % after 100 tries, everything else after 300; "bo" stops at 10 %."""
    config = dict(n_agents=20, n_generations=30, delta=0.01, sop_budget_ratio=0.8, r_min=0.02, r_max=0.35, **config)
    rows = []
    for seed in range(seeds):
        for method in methods:
            if seed and method in DETERMINISTIC:
                continue
            curve = np.zeros(620)
            curve[100 if method == "afdc" else 300:] = 10 if method == "bo" else 20 + 0.01 * seed
            rows.append(dict(method=method, seed=seed, n_evals=31 if method in DETERMINISTIC else 620, elapsed_seconds=1.0,
                             curve_saving=curve.tolist(), acc_floor_held=True, feasible=True,
                             test_acc=0.79 if method == "afdc" else 0.78, test_sop_per_sample=80.0,
                             val_layer_rates=[0.1 if seed else 0.5], theta=[1.1], beta=[0.7]))
    network = dict(train_seed=1200, val_acc=0.81, test_acc=0.80, test_sop_per_sample=100.0, test_total_sop_per_sample=150.0,
                   theta=[1.0], beta=[0.8])
    manifest = dict(dataset=dataset, methods=list(methods), config=config)
    return signed(dict(manifest=manifest, planned_seeds=10, network=network, rows=rows))


def signed(state, **config):
    state["manifest"]["config"].update(config)
    key = hashlib.sha256(json.dumps(state["manifest"], sort_keys=True).encode()).hexdigest()
    return dict(state, protocol_id=key)


def printed(name, states):
    output = io.StringIO()
    with redirect_stdout(output):
        print_report(name, states)
    return output.getvalue()


class TestStudyReport(unittest.TestCase):
    def test_methods_in_the_runner_and_the_plan_are_the_same(self):
        self.assertEqual(set(ARMS), set(parts("dvs128")[0].methods))
        self.assertEqual(set(ARMS), set(LABELS))
        for part in parts("dvs128"):
            self.assertLessEqual(set(part.methods), set(ARMS))

    def test_the_parts_of_every_dataset(self):
        labels = {name: [part.label for part in parts(name)] for name in ("nmnist", "shd", "dvs128", "fmnist")}
        few, all_parts = ["", "net2", "net3", "noband"], ["", "net2", "net3", "floor0.5", "floor2", "budget0.6", "budget0.9", "noband"]
        self.assertEqual(labels, dict(nmnist=all_parts, shd=few, dvs128=few, fmnist=all_parts))
        for name in labels:  # every method on every network, ten searches each
            self.assertEqual([(set(p.methods), p.seeds) for p in parts(name) if not p.limits], [(set(ARMS), 10)] * 3)

    def test_tries_to_goal_and_direction_of_every_test(self):
        results = collect("dvs128", study())
        self.assertEqual((results["afdc"]["tries"][0], results["pso"]["tries"][0], results["bo"]["tries"][0]), (101, 301, 1240))
        self.assertAlmostEqual(results["afdc"]["saved"][0], 20)
        self.assertAlmostEqual(results["afdc"]["total"][0], 100 * 20 / 150)  # 50 SOPs of the input layer stay
        self.assertEqual(len(results["one_factor"]["final"]), 10)  # one search stands for every seed
        tests = compare(results)
        self.assertEqual(tests["pso", "tries"]["wtl"], (10, 0, 0))   # fewer tries is a win
        self.assertEqual(tests["pso", "lost"]["wtl"], (10, 0, 0))    # less accuracy lost is a win
        self.assertEqual(tests["pso", "saved"]["wtl"], (0, 10, 0))
        self.assertEqual((tests["pso", "saved"]["p"], tests["pso", "saved"]["effect"]), (1.0, 0.0))
        self.assertAlmostEqual(tests["pso", "tries"]["effect"], 1.0)

    def test_the_multiplications_of_the_fashion_input_layer_are_counted(self):
        results = collect("fmnist", study(dataset="fmnist"))
        self.assertAlmostEqual(results["afdc"]["total"][0], 100 * 20 / (100 + FASHION_INPUT))

    def test_fitness_is_the_energy_left_and_the_gap_is_to_the_best_known_answer(self):
        left, gap = fitness(collect("dvs128", study()))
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
        state = study(methods=RIVALS)
        with tempfile.TemporaryDirectory() as folder:
            draw_figures({"dvs128": state}, Path(folder))
            self.assertEqual(len(list(Path(folder).glob("*.svg"))), 3)  # no figure of AFDC's settings
        output = printed("dvs128", {"": state})
        self.assertIn("| PSO | 20.0 ± 0.0 |", output)
        self.assertNotIn("wins/ties/losses", output)

    def test_an_unfinished_method_is_named_but_not_compared(self):
        state = study()
        state["rows"] = [r for r in state["rows"] if (r["method"], r["seed"]) != ("nsga2", 9)]
        self.assertEqual(set(ARMS) - set(collect("dvs128", state)), {"nsga2"})
        output = printed("dvs128", {"": state})
        self.assertIn("Not finished yet, so not shown: NSGA-II.", output)
        self.assertNotIn("| NSGA-II |", output)
        self.assertEqual(collect("dvs128", dict(study(), planned_seeds=12)), {})  # seeds were added: wait for PSO's goal
        state["rows"].append(dict(state["rows"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            collect("dvs128", state)

    def test_networks_and_other_limits_get_their_own_tables(self):
        four = ("afdc", "standard_de", "pso", "bo")

        def on_nmnist(methods=tuple(ARMS), **config):
            return signed(study(methods=methods, dataset="nmnist"), **config)

        states = {"": on_nmnist(), "net2": on_nmnist(parts("nmnist")[1].methods), "floor0.5": on_nmnist(four, delta=0.005),
                  "budget0.9": on_nmnist(four[1:], sop_budget_ratio=0.9), "noband": on_nmnist(four[:1], r_min=0.0, r_max=1.0)}
        output = printed("nmnist", states)
        self.assertIn("| AFDC |" + " 20.0 / 1.00 / 101 |" * 3, output)  # two networks, and all searches together
        self.assertIn("| Accuracy limit 0.5 points | AFDC | 20.0 ± 0.0 | 1.00 ± 0.00 | 10/10 |", output)
        self.assertIn("| Energy budget 0.9 | AFDC |", output)  # taken from network 1
        self.assertIn("| Energy budget 0.9 | BO | 20.0 ± 0.0 | 2.00 ± 0.00 | 10/10 | 10.0 ± 0.0 | 1240 | 10/10 |", output)
        self.assertIn("1 of 10 returned answers have a layer outside", output)


if __name__ == "__main__":
    unittest.main()
