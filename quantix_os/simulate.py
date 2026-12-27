"""Stress-test a sequence with random breakdowns (Monte Carlo).

Planned minutes already contain the *average* breakdown loss. Here that average is taken
out and put back as random stops, so the simulated mean equals the planned time.
"""
import numpy as np

MTTR = 45  # assumed mean repair, minutes: the log has daily totals, not single events
NOISE = 0.08  # assumed coefficient of variation of the working time


def scenarios(jobs, rows, setup_station, count, seed, level=1.0):
    """Random processing minutes, shape (count, jobs, stations). `level` scales breakdowns."""
    rng = np.random.default_rng(seed)
    p = np.array([j["p"] for j in jobs], float)
    share = []
    for r in rows:
        base = r["base_min"] - (r["stops"].get("changeover", 0) if r["id"] == setup_station else 0)
        share.append(r["stops"].get("breakdown", 0) / base)
    net = p * (1 - np.array(share))
    failures = rng.poisson(p * share * level / MTTR, (count, *p.shape))
    # The sum of k exponential repairs is Gamma(k).
    repair = np.where(failures > 0, rng.gamma(np.maximum(failures, 1), MTTR), 0)
    work = net * rng.gamma(1 / NOISE**2, NOISE**2, (count, *p.shape))
    return work + repair


def run(times, jobs, seq, paint, setup):
    """Lateness of every order (count, jobs) and finish time (count,) for a fixed sequence."""
    count, _, k = times.shape
    free = np.zeros((k, count))
    late, prev = np.zeros((count, len(jobs))), None
    for j in seq:
        ready = np.zeros(count)
        for m in range(k):
            gap = setup if m == paint and prev is not None and jobs[prev]["colour"] != jobs[j]["colour"] else 0
            ready = np.maximum(ready, free[m] + gap) + times[:, j, m]
            free[m] = ready
        late[:, j] = np.maximum(0, ready - jobs[j]["due"])
        prev = j
    return late, free.max(axis=0)


def summary(times, jobs, seq, paint, setup):
    late, finish = run(times, jobs, seq, paint, setup)
    return {"all_on_time": float((late == 0).all(axis=1).mean()),
            "late_orders": float((late > 0).sum(axis=1).mean()),
            "lateness": float(late.sum(axis=1).mean()),
            "finish_mean": float(finish.mean()), "finish_p90": float(np.percentile(finish, 90))}


def robust(times, jobs, starts, paint, setup):
    """Local search for the sequence with the lowest mean lateness over `times`."""
    def cost(s):
        late, finish = run(times, jobs, s, paint, setup)
        return late.sum(axis=1).mean(), finish.mean()

    best = None
    for seq in starts:
        value, improved = cost(seq), True
        while improved:
            improved = False
            for i in range(len(seq)):
                rest = seq[:i] + seq[i + 1:]
                c, trial = min((cost(t), t) for t in
                               (rest[:j] + [seq[i]] + rest[j:] for j in range(len(seq))))
                if c < value:
                    value, seq, improved = c, trial, True
        if best is None or value < best[0]:
            best = value, seq
    return best[1]
