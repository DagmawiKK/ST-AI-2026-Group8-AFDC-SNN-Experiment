"""Run the screened protocol, preserving the earlier JSONs as historical evidence."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from afdc_optimizer import (
    AFDCConfig, _ScreenedSearch, _make_result, constraint_violation, deb_dominates, decode,
    epsilon_schedule, floor_correct_count, run_afdc_woa, run_bayesian_opt, run_penalty_de,
    run_afdc_optimizer, run_pso, sop_excess,
)
from snn_eval import STEPS, digest_tensors, fit_logits, load_event, load_fashion
from benchmark_report import DATASETS, FAMILIES, summarize_benchmark

CORE = ("afdc", *FAMILIES["main"], *FAMILIES["ablation"])
SG_LR = 0.001


class Ledger:
    """One charged slot per trial or fit update. Log partial forwards, not just attempted slots."""

    def __init__(self, bench, cfg):
        self.bench = bench
        self.cfg = cfg
        self.records = []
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


def run_arm(method, seed, bench, cfg):
    ledger = Ledger(bench, cfg)
    rng = np.random.default_rng(seed)
    args = ledger.evaluate, len(bench.theta) * 2, bench.n_val, rng, cfg
    if method == "sg_threshold":
        result = run_threshold(ledger, rng)
    elif method in ("penalty_de", "standard_de"):
        result = run_penalty_de(*args, standard_de=method == "standard_de")
    elif method in ("pso", "bo", "afdc_woa"):
        result = {"pso": run_pso, "bo": run_bayesian_opt, "afdc_woa": run_afdc_woa}[method](*args)
    elif method in ("afdc", "afdc_jde", "deb_no_pair", "theta_only"):
        result = run_afdc_optimizer(*args, use_jde=method == "afdc_jde", paired_crossover=method != "deb_no_pair",
                                 tune_beta=method != "theta_only")
    else:
        raise ValueError(method)
    if not ledger.limit == len(ledger.records) == result.n_evals == len(result.curve_sop):
        raise RuntimeError("Mismatch between charged slots and solver trace")
    if sum(r["status"] == "RATE_REJECTED" for r in ledger.records) != result.n_rejected:
        raise RuntimeError("Evaluator and solver disagree about the rate gate")
    if not result.hom_held:
        raise RuntimeError("Returned an unscreened or invalid solution")
    # The final re-ranking can change the incumbent at termination.
    result.curve_sop[-1] = result.sop
    result.curve_acc[-1] = result.correct / bench.n_val
    return result, ledger


def protocol(bench, cfg, methods):
    source = hashlib.sha256()
    for name in ("afdc_optimizer.py", "run_benchmark.py", "snn_eval.py", "torch_conv.py"):
        source.update(Path(__file__).with_name(name).read_bytes())
    meta = dict(dataset=bench.name, config=asdict(cfg), steps=STEPS, methods=list(methods), sg_lr=SG_LR,
                batch=bench.batch, microbatch=bench.microbatch, code=source.hexdigest(),
                weights=digest_tensors(bench.model.state_dict().values()),
                initial=digest_tensors([bench.theta, bench.beta]),
                split=digest_tensors([*bench.fit, *bench.val, *bench.test]),
                torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(bench.device) if bench.device.type == "cuda" else str(bench.device))
    key = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    return key, meta


def _metrics(bench, cfg, val, test, fixed_input):
    values = {}
    for tag, (spikes, correct, sop, rates), n in (("val", val, bench.n_val), ("test", test, len(bench.test[1]))):
        values[tag + "_acc"] = correct / n
        values[tag + "_spikes_per_sample"] = spikes / n
        values[tag + "_sop_per_sample"] = sop
        values[tag + "_energy_uj"] = sop * cfg.e_ac_pj * 1e-6
        values[tag + "_layer_rates"] = rates
        if tag in fixed_input:
            values[tag + "_total_sop_per_sample"] = sop + fixed_input[tag]
    return values


def _save(path, state):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, allow_nan=False))
    tmp.replace(path)


def _resume(path, key, methods, n_seeds):
    state = json.loads(path.read_text())
    manifest_key = hashlib.sha256(json.dumps(state.get("manifest"), sort_keys=True).encode()).hexdigest()
    if state.get("protocol_id") != key or manifest_key != key:
        raise ValueError("Protocol changed: use a fresh output directory; never merge earlier rows")
    seen = set()
    for row in state["rows"]:
        pair = row["method"], row["seed"]
        if pair in seen or pair[0] not in methods or pair[1] not in range(n_seeds) or row.get("protocol_id") != key:
            raise ValueError(f"Invalid or duplicate result: {pair}")
        trace = path.parent / row["trace"]
        if not trace.is_file() or hashlib.sha256(trace.read_bytes()).hexdigest() != row.get("trace_sha256"):
            raise ValueError(f"Restore the matching audit log for {pair} before resuming")
        seen.add(pair)
    return state, seen


def run_suite(bench, output, *, hybrids=False, seed_limit=None, verify=False):
    """Run seed-major so a session can end after a complete paired seed."""
    cfg = AFDCConfig(sop_budget_ratio=0.80 if bench.name == "dvs128" else 0.75)
    methods = CORE + (FAMILIES["hybrid"] if hybrids else ())
    _, expected_n, n_seeds = DATASETS[bench.name]
    if bench.n_val != expected_n or not 1 <= (seed_limit if seed_limit is not None else n_seeds) <= n_seeds:
        raise ValueError("Unexpected validation size or seed limit")
    ck, _ = bench.evaluate(bench.theta, bench.beta)
    if ck is None:
        raise ValueError("Frozen checkpoint fails the rate screen. Check data and weights before calibration.")
    expected_correct = {"nmnist": 5691, "dvs128": 98}.get(bench.name)
    if expected_correct is not None and ck[1] != expected_correct:
        raise ValueError(f"Checkpoint validation mismatch: {ck[1]} vs {expected_correct}")
    if verify:
        if bench.evaluate(bench.theta, bench.beta, cached=False)[0] != ck:
            raise ValueError("Cached and uncached checkpoint metrics disagree")
        print(f"{bench.name}: cached and uncached agree, {ck[1]}/{bench.n_val} correct; rates={ck[3]}")
        return

    key, meta = protocol(bench, cfg, methods)
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{bench.name}_results.json"
    fixed_input = {}
    if bench.name == "nmnist":
        for tag, (x, y) in (("val", bench.val), ("test", bench.test)):
            fixed_input[tag] = int(torch.count_nonzero(x)) * 64 / len(y)
    if path.exists():
        state, done = _resume(path, key, methods, n_seeds)
    else:
        test, _ = bench.evaluate(bench.theta, bench.beta, test=True)
        state = dict(protocol_id=key, manifest=meta, checkpoint=_metrics(bench, cfg, ck, test, fixed_input), rows=[])
        done = set()
        _save(path, state)
    print(f"{bench.name}: {key[:12]} · {len(done)} completed runs · {path}")
    for seed in range(seed_limit or n_seeds):
        for method in methods:
            if (method, seed) in done:
                continue
            start = time.perf_counter()
            res, ledger = run_arm(method, seed, bench, cfg)
            elapsed = time.perf_counter() - start
            if digest_tensors(bench.model.state_dict().values()) != meta["weights"]:
                raise RuntimeError("Frozen parameters or buffers changed")
            th, be = decode(res.z, bench.theta, bench.beta, cfg)
            val = res.spikes, res.correct, res.sop, res.layer_rates
            test, _ = bench.evaluate(th, be, test=True)  # only the locked return
            row = _metrics(bench, cfg, val, test, fixed_input)
            trace = f"traces/{bench.name}/{method}_{seed:02d}.json.gz"
            row.update(method=method, seed=seed, protocol_id=key, theta=th.tolist(), beta=be.tolist(),
                       trace=trace, elapsed_seconds=elapsed, forward_units=ledger.units,
                       curve_forward_units=[r["forward_units"] for r in ledger.records],
                       backward_passes=sum(r.get("backward_passes", 0) for r in ledger.records),
                       fit_updates=sum(r["status"] == "FIT" for r in ledger.records))
            for field in ("n_evals", "n_rejected", "feasible", "acc_floor_held", "hom_held", "sop_budget_held",
                          "b_sop", "eps_final", "pareto_front", "feasible_pareto_front", "curve_sop"):
                row[field] = getattr(res, field)
            floor = floor_correct_count(ck[1], bench.n_val, cfg.delta)
            eps0 = max(0.05, sop_excess(ck[2], res.b_sop))
            for record in ledger.records:
                if method in ("afdc", "theta_only", "deb_no_pair", "afdc_jde", "afdc_woa"):
                    generation = (record["slot"] - 1) // cfg.n_agents
                    record["generation"] = generation
                    record["epsilon"] = epsilon_schedule(generation, cfg.n_generations, eps0, cfg.eps_decay)
                elif method in ("pso", "bo", "sg_threshold") and record["status"] != "FIT":
                    record["epsilon"] = res.eps_final
                if record["status"] == "SCORED":
                    excess = sop_excess(record["sop"], res.b_sop)
                    record["final_feasible"] = record["correct"] >= floor and excess <= res.eps_final + 1e-12
            audit_path = folder / trace
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(audit_path, "wt") as out:
                json.dump(dict(protocol_id=key, method=method, seed=seed, records=ledger.records), out, allow_nan=False)
            row["trace_sha256"] = hashlib.sha256(audit_path.read_bytes()).hexdigest()
            state["rows"].append(row)
            _save(path, state)
            print(f"{method} {seed}: {res.n_rejected} rejected; {ledger.units} units; feasible={res.feasible}")
    if len(state["rows"]) == n_seeds * len(methods):
        summarize_benchmark(bench.name, state["checkpoint"], state["rows"])
    else:
        print("Partial cohort; no significance tests until all paired seeds are complete.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/benchmark"))
    parser.add_argument("--seed-limit", type=int, help="Run seeds [0, limit); resume later without this flag")
    parser.add_argument("--hybrids", action="store_true", help="Include jDE and WOA from the start")
    parser.add_argument("--verify", action="store_true", help="Check the checkpoint only; no optimizer or test run")
    parser.add_argument("--train-fashion", action="store_true", help="Download Fashion data and train only if missing")
    args = parser.parse_args()
    torch.manual_seed(2026)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.dataset == "fmnist":
        bench = load_fashion(args.data_dir or Path("data/fmnist"), args.checkpoint or Path("models/fashion_snn.pt"),
                             device, train=args.train_fashion)
    else:
        default = "checkpoints/nmnist.npz" if args.dataset == "nmnist" else "models/conv_dvs.pt"
        bench = load_event(args.dataset, args.data_dir or Path("data/processed"), args.checkpoint or default, device)
    run_suite(bench, args.output, hybrids=args.hybrids, seed_limit=args.seed_limit, verify=args.verify)


if __name__ == "__main__":
    main()
