"""Improve: sequence the orders through the line (permutation flow shop with paint set-ups).

Stage 1 minimises total tardiness; stage 2 minimises the finish time at that tardiness.
"""
import random

from ortools.sat.python import cp_model


def build_jobs(orders, rows, setup_station):
    """Processing minutes from ideal cycles and each station's *measured* efficiency.

    Change-over loss is excluded at `setup_station`, where it is scheduled explicitly.
    """
    eff = []
    for r in rows:
        base = r["base_min"]
        if r["id"] == setup_station:
            base -= r["stops"].get("changeover", 0)
        eff.append(r["run_min"] / base * r["performance"] * r["quality"])
    return [{
        "id": o["order"], "units": int(o["units"]), "colour": o["colour"],
        "due": round(float(o["due_hour"]) * 60),
        "p": [max(1, round(int(o["units"]) * float(o["work_factor"]) * r["ideal_min"] / e))
              for r, e in zip(rows, eff)],
    } for o in orders]


def evaluate(jobs, seq, paint, setup):
    """Earliest-start simulation of a sequence. Independent of the solver, used to check it."""
    free = [0] * len(jobs[0]["p"])
    prev, bars, setups, tardy, late = None, [], 0, 0, 0
    for j in seq:
        job, ready, times = jobs[j], 0, []
        for m, p in enumerate(job["p"]):
            gap = setup if m == paint and prev is not None and jobs[prev]["colour"] != job["colour"] else 0
            setups += bool(gap)
            start = max(ready, free[m] + gap)
            ready = free[m] = start + p
            times.append([start, ready])
        t = max(0, ready - job["due"])
        tardy, late, prev = tardy + t, late + (t > 0), j
        bars.append({"id": job["id"], "colour": job["colour"], "units": job["units"],
                     "due": job["due"], "tardy": t, "times": times})
    return {"bars": bars, "makespan": max(free), "tardiness": tardy, "late": late,
            "setups": setups, "setup_min": setups * setup}


def fifo(jobs):
    return list(range(len(jobs)))


def edd(jobs):
    return sorted(range(len(jobs)), key=lambda j: jobs[j]["due"])


def local_search(jobs, paint, setup, restarts=12, seed=1):
    """Fast heuristic: move single orders until nothing improves, from several starts."""
    rng = random.Random(seed)

    def cost(s):
        e = evaluate(jobs, s, paint, setup)
        return e["tardiness"], e["makespan"]

    best = None
    for r in range(restarts):
        seq = [fifo(jobs), edd(jobs)][r] if r < 2 else rng.sample(range(len(jobs)), len(jobs))
        value, improved = cost(seq), True
        while improved:
            improved = False
            for i in range(len(seq)):
                rest = seq[:i] + seq[i + 1:]
                for j in range(len(seq)):
                    trial = rest[:j] + [seq[i]] + rest[j:]
                    c = cost(trial)
                    if c < value:
                        seq, value, improved = trial, c, True
                        break
                if improved:
                    break
        if best is None or value < best[0]:
            best = value, seq
    return best[1]


def optimise(jobs, paint, setup, time_limit=20):
    """`time_limit` is seconds per stage. `proven` tells whether optimality was proved."""
    n, k = len(jobs), len(jobs[0]["p"])
    hint = local_search(jobs, paint, setup)
    horizon = sum(sum(j["p"]) for j in jobs) + setup * n
    model = cp_model.CpModel()
    start = [[model.new_int_var(0, horizon, "") for _ in range(k)] for _ in jobs]
    late = [model.new_int_var(0, horizon, "") for _ in jobs]
    makespan = model.new_int_var(0, horizon, "")
    arcs, links, follows = [], {}, dict(zip(hint, hint[1:]))
    for i in range(n):
        for m in range(k - 1):
            model.add(start[i][m + 1] >= start[i][m] + jobs[i]["p"][m])
        end = start[i][-1] + jobs[i]["p"][-1]
        model.add(late[i] >= end - jobs[i]["due"])
        model.add(makespan >= end)
        first, last = model.new_bool_var(""), model.new_bool_var("")
        arcs += [(n, i, first), (i, n, last)]
        for j in range(n):
            if i == j:
                continue
            lit = model.new_bool_var("")
            model.add_hint(lit, follows.get(i) == j)
            links[i, j] = lit
            arcs.append((i, j, lit))
            for m in range(k):
                gap = setup if m == paint and jobs[i]["colour"] != jobs[j]["colour"] else 0
                model.add(start[j][m] >= start[i][m] + jobs[i]["p"][m] + gap).only_enforce_if(lit)
    model.add_circuit(arcs)
    # Redundant, tightens the bound: one order at a time on every station.
    for m in range(k):
        model.add_no_overlap([model.new_fixed_size_interval_var(start[i][m], jobs[i]["p"][m], "")
                              for i in range(n)])
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.random_seed = 1
    solver.parameters.num_workers = 8

    best = hint

    def solve(objective):
        """Keep the best sequence seen; a time-out falls back to the one already in hand."""
        nonlocal best
        model.minimize(objective)
        status = solver.solve(model)
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            found = sorted(range(n), key=lambda i: solver.value(start[i][0]))
            best = min(best, found, key=score)
        return status == cp_model.OPTIMAL

    def score(seq):
        e = evaluate(jobs, seq, paint, setup)
        return e["tardiness"], e["makespan"]

    tardiness_proven = solve(sum(late))
    model.add(sum(late) <= score(best)[0])
    # Restart stage 2 from the complete best schedule.
    model.clear_hints()
    for (i, j), lit in links.items():
        model.add_hint(lit, dict(zip(best, best[1:])).get(i) == j)
    for i, bar in zip(best, evaluate(jobs, best, paint, setup)["bars"]):
        for m in range(k):
            model.add_hint(start[i][m], bar["times"][m][0])
    makespan_proven = solve(makespan)
    result = evaluate(jobs, best, paint, setup)
    result["proven"] = tardiness_proven and makespan_proven
    return result
