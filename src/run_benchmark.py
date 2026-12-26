"""Benchmark: every seed trains its own network, freezes it, and gives every method the same 620 tries on it."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from afdc_optimizer import (
    AFDCConfig, _ScreenedSearch, _final_flags, _make_result, constraint_violation, deb_dominates, decode,
    epsilon_schedule, floor_correct_count, run_afdc_optimizer, run_bayesian_opt, run_penalty_de,
    run_pso, sop_excess,
)
from foresight import run_afdc, run_de_foresight, run_pso_foresight, run_random_foresight
from snn_eval import BATCHES, digest_tensors, fit_logits, load_splits
from study_report import DATASETS, print_report
from train_networks import RECIPES, get_benchmark, train_network

SEEDS = 30  # networks per dataset, one search per method on each
PILOT = dict(seeds=2, generations=5, first_seed=900)  # small test of the whole chain on networks outside the study
BUDGETS = {"nmnist": 0.75, "shd": 0.80, "dvs128": 0.80, "fmnist": 0.75}  # SOP budget / starting SOPs
SG_LR = 0.001
SOURCES = ("afdc_optimizer.py", "feasibility_step.py", "foresight.py", "lif.py", "run_benchmark.py", "snn_eval.py",
           "torch_conv.py", "train_networks.py")
FORESIGHT = (run_afdc, run_de_foresight, run_pso_foresight, run_random_foresight)
ARMS = {
    "afdc": (run_afdc, {}),
    # Standard methods
    "standard_de": (run_penalty_de, dict(standard_de=True)),
    "pso": (run_pso, {}),
    "bo": (run_bayesian_opt, {}),
    "sg_threshold": (None, {}),  # gradient based, see run_threshold
    # Standard methods with AFDC's start and foresight
    "de_foresight": (run_de_foresight, {}),
    "pso_foresight": (run_pso_foresight, {}),
    # AFDC with one part taken out
    "no_foresight": (run_afdc_optimizer, dict(step="none")),  # AFDC as first published
    "no_evolution": (run_random_foresight, {}),
    "count_only": (run_afdc, dict(memories=("count",))),
    "clips_only": (run_afdc, dict(memories=("clips",))),
    "theta_only": (run_afdc, dict(tune_beta=False)),
}


class Ledger:
    """One charged slot per trial or fit update. Log partial forwards, not just attempted slots."""

    def __init__(self, bench, cfg):
        self.bench = bench
        self.cfg = cfg
        self.records = []
        self.scored = []  # (setting, metrics) of every try inside the firing band
        self.units = 0
        self.limit = cfg.n_agents * (cfg.n_generations + 1)

    def charge(self, record, theta, beta):
        if len(self.records) >= self.limit or not 0 < record["examples"] <= self.bench.n_val:
            raise ValueError("Forward budget exceeded")
        self.units += record["examples"]
        record.update(slot=len(self.records) + 1, forward_units=self.units,
                      theta=theta.tolist(), beta=beta.tolist())
        self.records.append(record)

    def evaluate(self, z):
        th, be = decode(z, self.bench.theta, self.bench.beta, self.cfg)
        metrics, record = self.bench.evaluate(th, be)
        self.charge(record, th, be)
        if metrics is not None:
            self.scored.append((np.array(z), metrics))
        return metrics


def run_threshold(ledger, rng):
    """LT-SNN-inspired adaptation: fit layer thresholds only, then rank by final Deb rules.

    Not an end-to-end LT-SNN reproduction (doi:10.1109/IJCNN60899.2024.10650320).
    620 slots = 1 checkpoint + 310 updates + validation after updates 2 through 310.
    """
    bench, cfg = ledger.bench, ledger.cfg
    if ledger.limit % 2 or ledger.limit < 4:
        raise ValueError("The threshold schedule requires an even slot count >= 4")
    x_fit, y_fit = bench.fit
    if len(x_fit) < bench.n_val:
        raise ValueError("Fit set must contain at least n_val examples")
    search = _ScreenedSearch(ledger.evaluate, bench.n_val, cfg)
    best_z = np.full(2 * len(bench.theta), 0.5)
    best = search.score(best_z)
    floor = floor_correct_count(best[1], bench.n_val, cfg.delta)
    budget = cfg.sop_budget_ratio * best[2]
    eps0 = max(0.05, sop_excess(best[2], budget))
    eps = epsilon_schedule(cfg.n_generations, cfg.n_generations, eps0, cfg.eps_decay)
    search.record_best(best[2], best[1])

    def violation(result):
        return constraint_violation(result[1], floor, bench.n_val, result[2], budget, eps, result[3], cfg)

    t0 = torch.tensor(bench.theta, dtype=torch.float32, device=bench.device)
    beta = torch.tensor(bench.beta, dtype=torch.float32, device=bench.device)
    theta = torch.nn.Parameter(t0.clone())
    low = (t0 * (1 - cfg.eta_theta)).clamp_min(cfg.theta_lo)
    high = t0 * (1 + cfg.eta_theta)
    opt = torch.optim.Adam([theta], lr=SG_LR)
    last_valid = theta.detach().clone()
    for update in range(1, ledger.limit // 2 + 1):
        opt.zero_grad(set_to_none=True)
        idx = torch.from_numpy(rng.choice(len(x_fit), size=bench.n_val, replace=False))
        # The parameters are fixed until all microbatches contribute their gradients.
        parts = idx.split(bench.microbatch)
        for part in parts:
            logits = fit_logits(bench.model, bench.inputs(x_fit[part]), theta, beta)
            loss = F.cross_entropy(logits, y_fit[part].to(bench.device), reduction="sum") / bench.n_val
            loss.backward()
        if not torch.isfinite(theta.grad).all():
            raise ValueError("Non-finite surrogate gradient")
        ledger.charge(dict(status="FIT", examples=len(idx), layer_examples=len(idx) * len(theta),
                           backward_passes=len(parts)), theta.detach().cpu(), beta.cpu())
        opt.step()
        with torch.no_grad():
            theta.clamp_(low, high)
        search.record_best(best[2], best[1])
        if update == 1:
            continue
        z = best_z.copy()
        z[0::2] = np.clip(0.5 + (theta.detach().cpu().numpy() / bench.theta - 1) / (2 * cfg.eta_theta), 0, 1)
        result = search.score(z)
        if result is None:
            with torch.no_grad():
                theta.copy_(last_valid)
            opt.state.clear()
            continue
        last_valid.copy_(theta.detach())
        if deb_dominates(result[2], result[1], violation(result), best[2], best[1], violation(best)):
            best, best_z = result, z
        search.record_best(best[2], best[1])
    out = _make_result(best_z, best[1], best[0], best[2], best[3], floor, budget, eps, cfg, search)
    out.n_evals = len(ledger.records)  # includes FIT; n_rejected counts only failed screens
    return out


def _keep_floor(result, ledger):
    """One rule for all methods: return the lowest-energy try that keeps the accuracy floor and the firing band.

    The start always qualifies. The searches themselves are not affected.
    """
    n_val, cfg = ledger.bench.n_val, ledger.cfg
    floor = floor_correct_count(ledger.scored[0][1][1], n_val, cfg.delta)
    allowed = [(z, metrics) for z, metrics in ledger.scored if metrics[1] >= floor]
    result.z, (result.spikes, result.correct, result.sop, result.layer_rates) = min(allowed, key=lambda t: t[1][2])
    flags = _final_flags(result.correct, floor, result.sop, result.b_sop, result.eps_final, result.layer_rates, cfg)
    result.acc_floor_held, result.hom_held, result.sop_budget_held = flags
    result.feasible = all(flags)


def run_arm(method, seed, bench, cfg):
    ledger = Ledger(bench, cfg)
    rng = np.random.default_rng(seed)
    if method == "sg_threshold":
        result = run_threshold(ledger, rng)
    else:
        solver, options = ARMS[method]
        if solver in FORESIGHT:
            options = dict(options, response=lambda: bench.response, labels=bench.val[1].numpy())
        result = solver(ledger.evaluate, 2 * len(bench.theta), bench.n_val, rng, cfg, **options)
    if not ledger.limit == len(ledger.records) == result.n_evals == len(result.curve_sop):
        raise RuntimeError("Mismatch between charged slots and solver trace")
    if sum(r["status"] == "RATE_REJECTED" for r in ledger.records) != result.n_rejected:
        raise RuntimeError("Evaluator and solver disagree about the rate gate")
    if not result.hom_held:
        raise RuntimeError("Returned an unscreened or invalid solution")
    _keep_floor(result, ledger)
    return result, ledger


def protocol(name, splits, cfg, device, pilot=False):
    source = hashlib.sha256()
    for file in SOURCES:
        source.update(Path(__file__).with_name(file).read_bytes())
    meta = dict(dataset=name, config=asdict(cfg), methods=list(ARMS), seeds=PILOT["seeds"] if pilot else SEEDS, pilot=pilot, sg_lr=SG_LR, recipe=RECIPES.get(name),
                batches=BATCHES.get(name), code=source.hexdigest(), split=digest_tensors([t for part in splits for t in part]),
                torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device))
    return hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest(), meta


def saving_curve(records, start_sop, floor):
    """Best energy saving (%) after each try, counting only tries that hold the floor and the firing band."""
    best, curve = 0.0, []
    for record in records:
        if record["status"] == "SCORED" and record["correct"] >= floor:
            best = max(best, 100 * (1 - record["sop"] / start_sop))
        curve.append(best)
    return curve


def _metrics(bench, cfg, val, test):
    """Counts per clip. Total SOPs add the fixed input projection, which no setting can change."""
    values = {}
    fanout = bench.model.input_fanout
    for tag, (spikes, correct, sop, rates), (x, y) in (("val", val, bench.val), ("test", test, bench.test)):
        values[tag + "_acc"] = correct / len(y)
        values[tag + "_spikes_per_sample"] = spikes / len(y)
        values[tag + "_sop_per_sample"] = sop
        values[tag + "_energy_uj"] = sop * cfg.e_ac_pj * 1e-6
        values[tag + "_layer_rates"] = rates
        if fanout is not None:
            sites = torch.count_nonzero(x, dim=(0, 1)).double()
            values[tag + "_total_sop_per_sample"] = sop + float((sites * fanout).sum()) / len(y)
    return values


def _save(path, state):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, allow_nan=False))
    tmp.replace(path)


def _resume(path, key):
    state = json.loads(path.read_text())
    if state["protocol_id"] != key:
        raise ValueError(f"Protocol changed (code, data, library versions or GPU). Move {path.parent} away to start again; "
                         "earlier results are never mixed with new ones")
    done = set()
    for row in state["rows"]:
        pair = row["method"], row["seed"]
        trace = path.parent / row["trace"]
        if pair in done or not trace.is_file() or hashlib.sha256(trace.read_bytes()).hexdigest() != row["trace_sha256"]:
            raise ValueError(f"Duplicate row, or no matching audit log, for {pair}")
        done.add(pair)
    return state, done


def run_suite(name, splits, output, device, *, seed_limit=None, pilot=False):
    """Run seed by seed, so a session can stop at any time and later continue where it left off."""
    seeds = PILOT["seeds"] if pilot else SEEDS
    seed_limit = seed_limit or seeds
    if not 1 <= seed_limit <= seeds:
        raise ValueError(f"Expected 1 to {seeds} seeds")
    shorter = dict(n_generations=PILOT["generations"]) if pilot else {}
    other_networks = dict(first_seed=PILOT["first_seed"]) if pilot else {}
    cfg = AFDCConfig(sop_budget_ratio=BUDGETS[name], **shorter)
    key, meta = protocol(name, splits, cfg, device, pilot)
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}_results.json"
    if path.exists():
        state, done = _resume(path, key)
    else:
        state, done = dict(protocol_id=key, manifest=meta, networks={}, rows=[]), set()
    print(f"{name}: {key[:12]} · {len(done)} completed runs · {path}")
    for seed in range(seed_limit):
        todo = [method for method in ARMS if (method, seed) not in done]
        if not todo:
            continue
        bench, train_seed = get_benchmark(name, splits, seed, folder / "networks", device, **other_networks)
        weights = digest_tensors(bench.model.state_dict().values())
        start, _ = bench.evaluate(bench.theta, bench.beta)
        if str(seed) not in state["networks"]:
            test, _ = bench.evaluate(bench.theta, bench.beta, test=True)
            state["networks"][str(seed)] = dict(train_seed=train_seed, weights=weights, theta=bench.theta.tolist(),
                                                beta=bench.beta.tolist(), **_metrics(bench, cfg, start, test))
            _save(path, state)
        elif state["networks"][str(seed)]["weights"] != weights:
            raise ValueError(f"Restore the matching network file for seed {seed}")
        for method in todo:
            clock = time.perf_counter()
            res, ledger = run_arm(method, seed, bench, cfg)
            elapsed = time.perf_counter() - clock
            if digest_tensors(bench.model.state_dict().values()) != weights:
                raise RuntimeError("Frozen parameters or buffers changed")
            th, be = decode(res.z, bench.theta, bench.beta, cfg)
            test, _ = bench.evaluate(th, be, test=True)  # only the returned answer
            row = _metrics(bench, cfg, (res.spikes, res.correct, res.sop, res.layer_rates), test)
            floor = floor_correct_count(start[1], bench.n_val, cfg.delta)
            row.update(method=method, seed=seed, theta=th.tolist(), beta=be.tolist(), elapsed_seconds=elapsed,
                       curve_saving=saving_curve(ledger.records, start[2], floor), forward_units=ledger.units,
                       backward_passes=sum(r.get("backward_passes", 0) for r in ledger.records))
            for field in ("n_evals", "n_rejected", "feasible", "acc_floor_held", "hom_held", "sop_budget_held",
                          "b_sop", "eps_final"):
                row[field] = getattr(res, field)
            row["trace"] = f"traces/{name}/{method}_{seed:02d}.json.gz"
            audit = folder / row["trace"]
            audit.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(audit, "wt") as out:
                json.dump(dict(protocol_id=key, method=method, seed=seed, records=ledger.records), out, allow_nan=False)
            row["trace_sha256"] = hashlib.sha256(audit.read_bytes()).hexdigest()
            state["rows"].append(row)
            _save(path, state)
            print(f"seed {seed} {method}: {row['curve_saving'][-1]:.1f} % saved on validation, "
                  f"{res.n_rejected} rejected, {elapsed:.0f} s", flush=True)
    if pilot:
        check_pilot(name, splits, folder, device, cfg, state)
    else:
        print_report(name, state)


def check_pilot(name, splits, folder, device, cfg, state):
    """Do training and searching repeat exactly on this machine, and how long will the study take?"""
    network = state["networks"]["0"]
    again = train_network(name, splits[0], network["train_seed"], device)
    repeats = {"training": digest_tensors(again.state_dict().values()) == network["weights"]}
    bench, _ = get_benchmark(name, splits, 0, folder / "networks", device, PILOT["first_seed"])
    for method in ("afdc", "bo", "sg_threshold"):
        _, ledger = run_arm(method, 0, bench, cfg)
        with gzip.open(folder / f"traces/{name}/{method}_00.json.gz", "rt") as saved:
            repeats[method] = json.load(saved)["records"] == json.loads(json.dumps(ledger.records))
    print("\nRepeated with the same seed: "
          + ", ".join(f"{part} {'identical' if same else 'DIFFERENT'}" for part, same in repeats.items()))
    full = AFDCConfig()
    tries = full.n_agents * (full.n_generations + 1) / (cfg.n_agents * (cfg.n_generations + 1))
    hours = sum(row["elapsed_seconds"] for row in state["rows"]) * tries * SEEDS / PILOT["seeds"] / 3600
    print(f"The searches of the study will take roughly {hours:.1f} hours on {name}, training not included.")


def train(name, splits, output, device, *, seed_limit=None):
    """Train the networks that are still missing and check each one. No search and no test clips."""
    for seed in range(seed_limit or SEEDS):
        bench, train_seed = get_benchmark(name, splits, seed, Path(output) / "networks", device)
        start, _ = bench.evaluate(bench.theta, bench.beta)
        if bench.evaluate(bench.theta, bench.beta, cached=False)[0] != start:
            raise ValueError("Cached and uncached metrics disagree")
        print(f"{name}: network {train_seed} ready, {start[1]}/{bench.n_val} validation clips correct, "
              f"firing rates {[round(r, 3) for r in start[3]]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/study"))
    parser.add_argument("--seed-limit", type=int, help="Run seeds [0, limit); continue later without it")
    parser.add_argument("--train", action="store_true", help="Only train and check the networks; no search, no test clips")
    parser.add_argument("--pilot", action="store_true", help="Test the whole chain on two small runs outside the study")
    args = parser.parse_args()
    if args.pilot and args.dataset == "fmnist":
        parser.error("Fashion-MNIST stays unseen until the study")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for repeatable matrix products on a GPU
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = load_splits(args.dataset, args.data_dir or Path("data/fmnist" if args.dataset == "fmnist" else "data/processed"))
    if args.train:
        train(args.dataset, splits, args.output, device, seed_limit=args.seed_limit)
    else:
        run_suite(args.dataset, splits, args.output, device, seed_limit=args.seed_limit, pilot=args.pilot)


if __name__ == "__main__":
    main()
