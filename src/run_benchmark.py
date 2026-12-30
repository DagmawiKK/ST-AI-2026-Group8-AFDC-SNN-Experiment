"""Benchmark: frozen networks, and the same 620 tries on them for every method and every search seed.

Searches do not depend on each other, so several run side by side, each in its own process with its own copy of the
network. A search gives the same result alone and in company; only the waiting time changes.
"""

from __future__ import annotations

import os

# One processor core per process, before NumPy starts: searches run side by side, and more threads than cores slow all of
# them down. The number of threads can also change the last digit of a sum, so it stays the same everywhere.
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for repeatable matrix products on a GPU

import argparse
import gzip
import hashlib
import json
import multiprocessing
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from foresight import run_afdc, run_pso_foresight, run_random_foresight
from rivals import run_cma_es, run_nsga2, run_one_factor, run_threshold_balancing
from snn_eval import STEPS, digest_tensors, fit_logits, load_splits
from study_plan import BUDGETS, DATASETS, DETERMINISTIC, NETWORKS, RIVALS, SEEDS, parts
from study_report import load_states, print_report
from train_networks import TARGET, TRAIN_SEED, get_benchmark, recipe_of

PILOT = dict(seeds=2, generations=5, train_seed=900)  # small test of the whole chain on a network outside the study
SIDE_BY_SIDE = {"nmnist": 8, "shd": 8, "dvs128": 3, "fmnist": 4}  # most searches at once; more add nothing once the GPU is busy
SG_LR = 0.001
SOURCES = ("afdc_optimizer.py", "feasibility_step.py", "foresight.py", "lif.py", "rivals.py", "run_benchmark.py",
           "snn_eval.py", "torch_conv.py", "train_networks.py")
FORESIGHT = (run_afdc, run_pso_foresight, run_random_foresight)
ARMS = {
    "afdc": (run_afdc, {}),
    # Standard methods
    "standard_de": (run_penalty_de, dict(standard_de=True)),
    "pso": (run_pso, {}),
    "bo": (run_bayesian_opt, {}),
    "sg_threshold": (None, {}),  # gradient based, see run_threshold
    "cma_es": (run_cma_es, {}),
    "nsga2": (run_nsga2, {}),
    # Rules that tune one number
    "one_factor": (run_one_factor, {}),
    "threshold_balancing": (run_threshold_balancing, {}),
    # AFDC with one part taken out
    "theta_only": (run_afdc, dict(tune_beta=False)),
    "no_pairing": (run_afdc, dict(paired=False)),
    "penalty": (run_afdc, dict(penalty=True)),
    "no_foresight": (run_afdc_optimizer, dict(step="none")),  # AFDC as first published
    "no_evolution": (run_random_foresight, {}),
    # A standard method with AFDC's start and foresight
    "pso_foresight": (run_pso_foresight, {}),
}


def has_band(cfg):
    """One part of the study runs without the firing-rate check."""
    return cfg.r_max < 1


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
        metrics, record = self.bench.evaluate(th, be, screen=has_band(self.cfg))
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
        elif solver is run_threshold_balancing:
            options = dict(theta0=bench.theta, potentials=bench.potentials())
        result = solver(ledger.evaluate, 2 * len(bench.theta), bench.n_val, rng, cfg, **options)
    used = len(ledger.records)
    if not used == result.n_evals == len(result.curve_sop) or (used < ledger.limit and method not in DETERMINISTIC):
        raise RuntimeError("Mismatch between charged slots and solver trace")
    if sum(r["status"] == "RATE_REJECTED" for r in ledger.records) != result.n_rejected:
        raise RuntimeError("Evaluator and solver disagree about the rate gate")
    if not result.hom_held:
        raise RuntimeError("Returned an unscreened or invalid solution")
    _keep_floor(result, ledger)
    return result, ledger


def fingerprint(meta):
    return hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()


def describe(bench, train_seed, recipe, cfg, pilot, methods):
    """Everything that can change a result. The number of seeds is not part of it, so seeds can be added."""
    source = hashlib.sha256()
    for file in SOURCES:
        source.update(Path(__file__).with_name(file).read_bytes())
    return dict(dataset=bench.name, config=asdict(cfg), methods=list(methods), pilot=pilot, sg_lr=SG_LR,
                recipe=recipe, train_seed=train_seed, weights=digest_tensors(bench.model.state_dict().values()),
                batch=bench.batch, microbatch=bench.microbatch, code=source.hexdigest(),
                split=digest_tensors([*bench.fit, *bench.val, *bench.test]),
                torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(bench.device) if bench.device.type == "cuda" else str(bench.device))


def saving_curve(records, start_sop, floor, tries):
    """Best energy saving (%) after each try, counting only tries that hold the floor and the firing band.

    A method that stops early keeps its last value.
    """
    best, curve = 0.0, []
    for record in records:
        if record["status"] == "SCORED" and record["correct"] >= floor:
            best = max(best, 100 * (1 - record["sop"] / start_sop))
        curve.append(best)
    return curve + [best] * (tries - len(curve))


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


def _check_saved_tries(bench, cfg, rows, folder):
    """Methods can be added to finished searches only if the new code still measures exactly the same.

    One saved try of every finished method is measured again.
    """
    for row in {r["method"]: r for r in rows}.values():
        with gzip.open(folder / row["trace"], "rt") as saved:
            record = next(r for r in reversed(json.load(saved)["records"]) if r["status"] == "SCORED")
        _, again = bench.evaluate(np.array(record["theta"]), np.array(record["beta"]), screen=has_band(cfg))
        if any(record[key] != again.get(key) for key in ("spikes", "correct", "sop")):
            raise ValueError(f"Protocol changed: a saved try of {row['method']} no longer gives the saved numbers")


def _resume(path, meta, bench, cfg):
    """Continue a saved run, or add methods to it. Finished searches stay as they are."""
    state = json.loads(path.read_text())
    old = state["manifest"]
    changed = [key for key in old if key not in ("code", "methods") and old[key] != json.loads(json.dumps(meta[key]))]
    if changed or not set(old["methods"]) <= set(meta["methods"]):
        raise ValueError(f"Protocol changed ({', '.join(changed) or 'methods'}). Move {path} away to start again; "
                         "results under different conditions are never mixed")
    done = set()
    for row in state["rows"]:
        pair = row["method"], row["seed"]
        trace = path.parent / row["trace"]
        if pair in done or not trace.is_file() or hashlib.sha256(trace.read_bytes()).hexdigest() != row["trace_sha256"]:
            raise ValueError(f"Duplicate row, or no matching audit log, for {pair}")
        done.add(pair)
        row.setdefault("code", old["code"])
    if old["code"] != meta["code"]:
        _check_saved_tries(bench, cfg, state["rows"], path.parent)
    if state["protocol_id"] != fingerprint(meta):
        state.setdefault("earlier_protocol_ids", []).append(state["protocol_id"])
        state.update(manifest=meta, protocol_id=fingerprint(meta))
    return state, done


def search(bench, method, seed, cfg, key, weights, folder, file):
    """One complete search and its audit log. Returns the finished row of the results file."""
    clock = time.perf_counter()
    res, ledger = run_arm(method, seed, bench, cfg)
    elapsed = time.perf_counter() - clock
    if digest_tensors(bench.model.state_dict().values()) != weights:
        raise RuntimeError("Not the frozen network of this study, or its parameters or buffers changed")
    th, be = decode(res.z, bench.theta, bench.beta, cfg)
    test, _ = bench.evaluate(th, be, test=True)  # only the returned answer
    row = _metrics(bench, cfg, (res.spikes, res.correct, res.sop, res.layer_rates), test)
    start = ledger.scored[0][1]
    floor = floor_correct_count(start[1], bench.n_val, cfg.delta)
    row.update(method=method, seed=seed, theta=th.tolist(), beta=be.tolist(), elapsed_seconds=elapsed,
               curve_saving=saving_curve(ledger.records, start[2], floor, ledger.limit), forward_units=ledger.units,
               backward_passes=sum(r.get("backward_passes", 0) for r in ledger.records))
    for field in ("n_evals", "n_rejected", "feasible", "acc_floor_held", "hom_held", "sop_budget_held",
                  "b_sop", "eps_final"):
        row[field] = getattr(res, field)
    row["trace"] = f"traces/{file}/{method}_{seed:02d}.json.gz"
    audit = folder / row["trace"]
    audit.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(audit, "wt") as out:
        json.dump(dict(protocol_id=key, method=method, seed=seed, records=ledger.records), out, allow_nan=False)
    row["trace_sha256"] = hashlib.sha256(audit.read_bytes()).hexdigest()
    return row


# ---- Running searches side by side -----------------------------------------------------------------------------------

def open_network(name, data_dir, folder, network, device, pilot=False):
    recipe = recipe_of(name, network)
    splits = load_splits(name, data_dir, recipe.get("model", {}).get("steps", STEPS))
    first_seed = PILOT["train_seed"] if pilot else recipe.get("first_seed", TRAIN_SEED)
    return get_benchmark(name, splits, first_seed + network - 1, folder, device, recipe)


def make_repeatable():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def usable_cores():
    """Processor cores this program may use. A shared server often allows fewer than the machine has."""
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    group = Path("/sys/fs/cgroup")
    for files in (("cpu.max",), ("cpu/cpu.cfs_quota_us", "cpu/cpu.cfs_period_us")):
        try:
            quota, period = " ".join((group / file).read_text() for file in files).split()
        except (OSError, ValueError):
            continue
        if quota not in ("max", "-1"):
            cores = min(cores, int(quota) // int(period))
    return max(1, cores)


def searches_at_once(bench):
    """As many as the dataset gains from, with a processor core and enough GPU memory for each."""
    count = min(SIDE_BY_SIDE.get(bench.name, 1), usable_cores())
    if bench.device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(bench.device)
        bench.evaluate(bench.theta, bench.beta)
        x, y = (t[:bench.microbatch].to(bench.device) for t in bench.fit)
        theta, beta = (torch.tensor(v, dtype=torch.float32, device=bench.device) for v in (bench.theta, bench.beta))
        F.cross_entropy(fit_logits(bench.model, x.float(), theta.requires_grad_(), beta), y).backward()
        need = 1.2 * torch.cuda.max_memory_reserved(bench.device) + 0.7e9  # some slack, and what CUDA itself takes
        free = torch.cuda.mem_get_info(bench.device)[0] + torch.cuda.memory_reserved(bench.device)
        count = min(count, int(free / need))
    return max(1, count)


def _open_worker(opener, source):
    """Load this process's own copy of the network. The process ends when the main program ends, however that happens."""
    global _bench
    threading.Thread(target=lambda: (multiprocessing.parent_process().join(), os._exit(1)), daemon=True).start()
    make_repeatable()
    _bench, _ = opener(*source)


def _work(job):
    return search(_bench, *job)


def side_by_side(jobs, workers, source):
    """Yield the finished rows of all jobs, in the order in which they finish."""
    pool = ProcessPoolExecutor(min(workers, len(jobs)), multiprocessing.get_context("spawn"), _open_worker, (open_network, source))
    try:
        for done in as_completed([pool.submit(_work, job) for job in jobs]):
            yield done.result()
    finally:
        pool.shutdown(cancel_futures=True)


def reaches_target(name, network, bench):
    return network == 1 or name not in TARGET or bench.validation_acc >= TARGET[name]


def run_part(part, name, data_dir, output, device, *, seeds=None, workers=None, pilot=False, only=None):
    """Run what is missing of one part, or of the methods in `only`.

    Every finished search is saved at once, so the run can stop at any time.
    """
    planned = PILOT["seeds"] if pilot else part.seeds
    limits = dict(sop_budget_ratio=BUDGETS[name], **(dict(n_generations=PILOT["generations"]) if pilot else {}))
    cfg = AFDCConfig(**{**limits, **part.limits})
    folder, file = Path(output), part.file(name)
    path = folder / f"{file}_results.json"
    source = name, data_dir, folder / "networks", part.network, device, pilot
    bench, train_seed = open_network(*source)
    start, _ = bench.evaluate(bench.theta, bench.beta)
    if not pilot and not reaches_target(name, part.network, bench):
        print(f"{file}: SKIPPED. Network {train_seed} has {100 * bench.validation_acc:.1f} % of the validation clips right, "
              f"below the target of {100 * TARGET[name]:.0f} %", flush=True)
        return
    meta = describe(bench, train_seed, recipe_of(name, part.network), cfg, pilot, part.methods)
    key = fingerprint(meta)
    if path.exists():
        state, done = _resume(path, meta, bench, cfg)
    else:
        test, _ = bench.evaluate(bench.theta, bench.beta, test=True)
        network = dict(train_seed=train_seed, theta=bench.theta.tolist(), beta=bench.beta.tolist(),
                       validation_acc=bench.validation_acc, **_metrics(bench, cfg, start, test))
        state, done = dict(protocol_id=key, manifest=meta, planned_seeds=planned, network=network, rows=[]), set()
    state["planned_seeds"] = max(state["planned_seeds"], seeds or 0)
    _save(path, state)
    jobs = [(method, seed, cfg, key, meta["weights"], folder, file) for seed in range(seeds or planned)
            for method in part.methods if (method, seed) not in done and not (seed and method in DETERMINISTIC)
            and not (only and method not in only)]
    jobs.sort(key=lambda job: job[0] not in ("afdc", "pso"))  # first the pair that shows whether the run is worth finishing
    workers = workers or searches_at_once(bench)
    print(f"{file}: {part.title} · {key[:12]} · {len(done)} searches done, {len(jobs)} to do, {workers} at once · {path}", flush=True)

    clock = time.perf_counter()
    if workers == 1:
        finished = (search(bench, *job) for job in jobs)
    else:
        bench = None  # give its GPU memory to the workers
        if device.type == "cuda":
            torch.cuda.empty_cache()
        finished = side_by_side(jobs, workers, source) if jobs else ()
    for count, row in enumerate(finished, 1):
        state["rows"].append(dict(row, side_by_side=workers, code=meta["code"]))
        state["rows"].sort(key=lambda r: (r["seed"], part.methods.index(r["method"])))
        _save(path, state)
        hours = (time.perf_counter() - clock) / 3600
        print(f"{count}/{len(jobs)} seed {row['seed']} {row['method']}: {row['curve_saving'][-1]:.1f} % saved, "
              f"{row['n_rejected']} rejected, {row['elapsed_seconds']:.0f} s · about {hours * (len(jobs) - count) / count:.1f} h left",
              flush=True)
    if pilot and jobs:
        longer = AFDCConfig().n_generations / cfg.n_generations
        searches = sum(1 if method in DETERMINISTIC else part.seeds for method in part.methods)
        print(f"In the study, {file} will take roughly {hours / len(jobs) * longer * searches:.1f} hours if nothing of it is "
              "finished, training not included.")
    if pilot and not part.label:
        check_pilot(source, folder, cfg, state, workers)


def run_suite(name, data_dir, output, device, *, networks=NETWORKS, pilot=False, only=None, limits=True, **options):
    for part in parts(name):
        if part.limits and not limits:
            continue
        if part.network not in networks or (pilot and part.network > 2) or (only and not set(part.methods) & set(only)):
            continue  # network 3 is trained like network 2, so the pilot leaves it out
        run_part(part, name, data_dir, output, device, pilot=pilot, only=only, **options)
    print_report(name, load_states(name, Path(output)))


def check_pilot(source, folder, cfg, state, workers):
    """Does a search give the same result alone and side by side, and what does company gain?"""
    bench, _ = open_network(*source)
    rows = {(r["method"], r["seed"]): r for r in state["rows"]}
    repeats, alone, together = {}, 0.0, 0.0
    for method in ("afdc", "pso", "bo", "sg_threshold", "cma_es"):
        clock = time.perf_counter()
        _, ledger = run_arm(method, 0, bench, cfg)
        alone += time.perf_counter() - clock
        together += rows[method, 0]["elapsed_seconds"]
        with gzip.open(folder / rows[method, 0]["trace"], "rt") as saved:
            repeats[method] = json.load(saved)["records"] == json.loads(json.dumps(ledger.records))
    print("\nRepeated alone with the same seed: "
          + ", ".join(f"{method} {'identical' if same else 'DIFFERENT'}" for method, same in repeats.items()))
    if workers > 1:
        print(f"{workers} searches at once get {workers * alone / together:.1f} times as much done as one at a time.")


def train(name, data_dir, output, device, networks):
    """Train the networks that are missing and check them. No search and no test clips."""
    for network in sorted({part.network for part in parts(name)} & set(networks)):
        bench, seed = open_network(name, data_dir, Path(output) / "networks", network, device)
        start, _ = bench.evaluate(bench.theta, bench.beta)
        if bench.evaluate(bench.theta, bench.beta, cached=False)[0] != start:
            raise ValueError("Cached and uncached metrics disagree")
        verdict = "" if reaches_target(name, network, bench) else \
            f" · BELOW THE TARGET of {100 * TARGET[name]:.0f} %, no search will run on it"
        print(f"{name}: network {network} (training seed {seed}) ready, {100 * bench.validation_acc:.1f} % of the "
              f"validation clips and {100 * start[1] / bench.n_val:.1f} % of the {bench.n_val} calibration clips right, "
              f"firing rates {[round(r, 3) for r in start[3]]}{verdict}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/study"))
    parser.add_argument("--seeds", type=int, help=f"Searches per method; more can be added later. Planned (0): {SEEDS}")
    parser.add_argument("--workers", type=int, help="Searches at once. 0: what the processor and the GPU allow")
    parser.add_argument("--networks", type=int, nargs="+", choices=NETWORKS, default=NETWORKS,
                        help="Only these networks, so that several machines can share a dataset")
    parser.add_argument("--train", action="store_true", help="Only train and check the networks; no search, no test clips")
    parser.add_argument("--pilot", action="store_true", help="Test the whole chain with short searches on other networks")
    parser.add_argument("--rivals", action="store_true", help="Only the standard methods; AFDC and its variants can follow later")
    parser.add_argument("--calibration", action="store_true", help="Only AFDC and PSO, on every network under the usual limits")
    args = parser.parse_args()
    if args.pilot + args.rivals + args.calibration > 1:
        parser.error("Choose one of --pilot (all methods), --rivals and --calibration")
    if args.pilot and args.dataset == "fmnist":
        parser.error("Fashion-MNIST stays unseen until the study")
    make_repeatable()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = args.data_dir or Path("data/fmnist" if args.dataset == "fmnist" else "data/processed")
    if args.train:
        train(args.dataset, data_dir, args.output, device, args.networks)
    else:
        run_suite(args.dataset, data_dir, args.output, device, networks=args.networks, seeds=args.seeds,
                  workers=args.workers, pilot=args.pilot, limits=not args.calibration,
                  only=RIVALS if args.rivals else ("afdc", "pso") if args.calibration else None)


if __name__ == "__main__":
    main()
