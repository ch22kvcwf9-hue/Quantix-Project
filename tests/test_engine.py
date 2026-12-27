import itertools
import random

import numpy as np
import pytest

from quantix_os import diagnose, sample, schedule, simulate
from quantix_os.build import analyse


def test_oee_and_bottleneck_by_hand():
    st = [{"station": "a", "name_ar": "", "name_en": "", "ideal_cycle_sec": "60"},
          {"station": "b", "name_ar": "", "name_en": "", "ideal_cycle_sec": "30"}]
    prod = [{"station": "a", "planned_min": "500", "waiting_min": "0", "units": "360", "good_units": "342"},
            {"station": "b", "planned_min": "500", "waiting_min": "300", "units": "342", "good_units": "342"}]
    down = [{"station": "a", "reason": "breakdown", "minutes": "100"}]
    a, b = diagnose.stations(st, prod, down)
    assert (a["availability"], a["performance"], a["quality"]) == pytest.approx((0.8, 0.9, 0.95))
    assert a["capacity_per_hour"] == pytest.approx(342 / 500 * 60)
    assert b["capacity_per_hour"] == pytest.approx(342 / 200 * 60)
    assert diagnose.bottleneck([a, b])["id"] == "a"


def test_control_chart_flags_shift():
    rows = [{f"x{i}": 10 + (i - 3) for i in range(1, 6)} for _ in range(20)]
    rows.append({f"x{i}": 20 + (i - 3) for i in range(1, 6)})
    c = diagnose.control_chart(rows, 0, 20)
    assert c["ucl"] == pytest.approx(10 + 0.577 * 4)
    assert [p["n"] for p in c["points"] if p["alarm"]] == [21]


@pytest.mark.parametrize("seed", range(5))
def test_optimiser_matches_brute_force(seed):
    r = random.Random(seed)
    jobs = [{"id": str(i), "units": 1, "colour": r.choice("xyz"), "due": r.randint(60, 250),
             "p": [r.randint(5, 40) for _ in range(3)]} for i in range(6)]
    best = min((e["tardiness"], e["makespan"]) for e in
               (schedule.evaluate(jobs, s, 1, 20) for s in itertools.permutations(range(6))))
    got = schedule.optimise(jobs, 1, 20)
    assert got["proven"] and (got["tardiness"], got["makespan"]) == best


def test_sample_pipeline(tmp_path):
    sample.generate(tmp_path)
    d = analyse(tmp_path)
    assert d["bottleneck"] == "paint"
    assert d["plans"]["opt"]["tardiness"] <= min(d["plans"][k]["tardiness"] for k in ("fifo", "edd"))


def _case():
    r = random.Random(3)
    jobs = [{"id": str(i), "units": 1, "colour": r.choice("xyz"), "due": r.randint(60, 250),
             "p": [r.randint(5, 40) for _ in range(3)]} for i in range(6)]
    rows = [{"id": s, "base_min": 1000, "stops": {"breakdown": 100, "changeover": 0}} for s in "abc"]
    return jobs, rows


def test_simulation_without_randomness_equals_schedule():
    jobs, _ = _case()
    seq = [3, 1, 5, 0, 2, 4]
    late, finish = simulate.run(np.array([[j["p"] for j in jobs]], float), jobs, seq, 1, 20)
    e = schedule.evaluate(jobs, seq, 1, 20)
    assert (late.sum(), finish[0]) == (e["tardiness"], e["makespan"])


def test_random_times_average_to_plan():
    jobs, rows = _case()
    t = simulate.scenarios(jobs, rows, "b", 100_000, seed=1)
    assert t.mean(axis=0) == pytest.approx(np.array([j["p"] for j in jobs]), rel=0.03)


def test_robust_never_worse_than_its_starts():
    jobs, rows = _case()
    t = simulate.scenarios(jobs, rows, "b", 200, seed=1)
    starts = [schedule.fifo(jobs), schedule.edd(jobs)]

    def lateness(s):
        return simulate.run(t, jobs, s, 1, 20)[0].sum(axis=1).mean()

    assert lateness(simulate.robust(t, jobs, starts, 1, 20)) <= min(map(lateness, starts))
