import itertools
import random

import numpy as np
import pytest

from quantix_os import diagnose, inventory, sample, schedule, simulate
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


def _item(**kw):
    history = np.random.default_rng(0).normal(50, 10, 400).clip(0)
    return {"unit_cost": 20.0, "order_cost": 100.0, "holding_rate": 0.25, "lead_days": 4.0,
            "lead_sd": 0.0, "pack": 10.0, "daily": float(history.mean()),
            "sd": float(history.std(ddof=1)), "history": history} | kw


def test_reorder_point_and_eoq_by_hand():
    i = _item(daily=50.0, sd=10.0, lead_sd=1.0)
    rop, safety = inventory.reorder_point(i)
    assert safety == pytest.approx(1.645 * (5 * 100 + 2500) ** 0.5)
    assert rop == pytest.approx(250 + safety)
    assert inventory.eoq(i) == pytest.approx((2 * 50 * 312 * 100 / 5) ** 0.5)


def test_quantities_match_brute_force_under_capital_limit():
    items = [_item(pack=200.0), _item(pack=150.0, unit_cost=35.0), _item(pack=250.0, order_cost=60.0)]
    safety = [inventory.reorder_point(i)[1] for i in items]

    def cost(q):
        return sum(inventory.yearly_cost(i, a, s) for i, a, s in zip(items, q, safety))

    def value(q):
        return sum((a / 2 + s) * i["unit_cost"] for i, a, s in zip(items, q, safety))

    options = list(itertools.product(*[[n * i["pack"] for n in range(1, 12)] for i in items]))
    limit = 0.8 * value(min(options, key=cost))
    got = inventory.quantities(items, limit)
    assert value(got) <= limit
    assert cost(got) == pytest.approx(min(cost(q) for q in options if value(q) <= limit), abs=0.05)


def test_simulated_policy_matches_formula():
    i, q = _item(), 800
    rop, safety = inventory.reorder_point(i)
    r = inventory.simulate(i, rop, q)
    assert r["cost"] == pytest.approx(inventory.yearly_cost(i, q, safety), rel=0.03)
    assert r["short_days"] / r["orders"] < 0.05


def test_shortage_found_in_painting_order():
    paint = {"id": "p", "colour": "blue", "stock": 30.0, "per_unit": 0.1, "on_order": 0.0,
             "on_order_days": 0.0, "lead_days": 2.0}
    bars = [{"id": o, "colour": c, "units": u, "times": [[t, t + 60]]}
            for o, c, u, t in (("A", "blue", 200, 0), ("B", "red", 900, 60), ("C", "blue", 150, 120))]
    [s] = inventory.shortages([paint], {"bars": bars}, 0, 16)
    assert (s["order"], s["missing"], s["hour"], s["arrival"]) == ("C", 5, 2, 48)


def test_missing_value_is_reported(tmp_path):
    (tmp_path / "x.csv").write_text("a,b\n1,2\n3,\n")
    with pytest.raises(ValueError, match="line 3: missing value for b"):
        diagnose.read(tmp_path / "x.csv")
