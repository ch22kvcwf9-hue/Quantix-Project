"""Quantix smart shelf: stock from weight, when to order (ROP) and how much (Q).

Order quantities are chosen together, in whole packs, under one limit on tied-up capital.
"""
import math

import numpy as np
from ortools.sat.python import cp_model

Z = 1.645  # 95 % of replenishment cycles without a shortage, if demand is normal
YEAR = 312  # working days


def load(items, usage):
    """Join the item master with its usage history; stock is read from the shelf weight."""
    out = []
    for r in items:
        used = np.array([float(u["quantity"]) for u in usage if u["item"] == r["item"]])
        if len(used) < 2 or used.mean() <= 0:
            raise ValueError(f"item {r['item']}: usage.csv needs at least two days of use")
        num = {k: float(r[k]) for k in ("unit_cost", "order_cost", "holding_rate", "lead_days",
                                        "lead_sd", "gross_kg", "tare_kg", "unit_kg", "on_order",
                                        "on_order_days", "pack")}
        stock = max(0.0, (num["gross_kg"] - num["tare_kg"]) / num["unit_kg"])
        out.append({"id": r["item"], "ar": r["name_ar"], "en": r["name_en"], "unit": r["unit"],
                    "colour": r["colour"], "per_unit": float(r["use_per_unit"]), **num,
                    "stock": stock, "daily": float(used.mean()), "sd": float(used.std(ddof=1)),
                    "history": used})
    return out


def reorder_point(i):
    """Stock is checked once a day, so it must cover the lead time plus one day."""
    span = i["lead_days"] + 1
    safety = Z * math.sqrt(span * i["sd"] ** 2 + (i["daily"] * i["lead_sd"]) ** 2)
    return i["daily"] * span + safety, safety


def eoq(i):
    return math.sqrt(2 * i["daily"] * YEAR * i["order_cost"] / (i["unit_cost"] * i["holding_rate"]))


def yearly_cost(i, q, safety):
    """Ordering plus holding cost per year."""
    return (i["daily"] * YEAR / q * i["order_cost"]
            + (q / 2 + safety) * i["unit_cost"] * i["holding_rate"])


def quantities(items, capital):
    """Packs per order for each item: least yearly cost with average stock value <= capital."""
    model, cost, value, pick = cp_model.CpModel(), [], [], []
    for i in items:
        safety = reorder_point(i)[1]
        most = max(1, math.ceil(2 * eoq(i) / i["pack"]))
        row = [model.new_bool_var("") for _ in range(most)]
        model.add_exactly_one(row)
        for n, lit in enumerate(row, 1):
            q = n * i["pack"]
            cost.append(round(yearly_cost(i, q, safety) * 100) * lit)
            value.append(math.ceil((q / 2 + safety) * i["unit_cost"]) * lit)
        pick.append(row)
    if capital is not None:
        model.add(sum(value) <= int(capital))
    model.minimize(sum(cost))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 20
    solver.parameters.random_seed = 1
    if solver.solve(model) != cp_model.OPTIMAL:
        raise ValueError(f"no order quantities fit in a capital limit of {capital}")
    return [(1 + next(n for n, lit in enumerate(row) if solver.value(lit))) * i["pack"]
            for i, row in zip(items, pick)]


def simulate(i, rop, q, days=YEAR, years=400, seed=5):
    """Replay the policy day by day on resampled real usage. Unmet demand waits (backorder)."""
    rng = np.random.default_rng(seed)
    use = rng.choice(i["history"], (days, years))
    lead = np.maximum(1, np.rint(rng.normal(i["lead_days"], i["lead_sd"], (days, years)))).astype(int)
    arriving = np.zeros((days + int(lead.max()) + 2, years))
    stock = np.full(years, rop + q / 2)
    position, short, held, orders = stock.copy(), 0, 0.0, 0
    col = np.arange(years)
    for d in range(days):
        stock += arriving[d]
        stock -= use[d]
        position -= use[d]
        short += (stock < 0).sum()
        held += np.maximum(stock, 0).sum()
        need = position <= rop
        amount = np.where(need, np.ceil((rop - position + 1e-9) / q) * q, 0)
        # An order placed tonight with lead L is on the shelf before work on day d + 1 + L.
        arriving[d + 1 + lead[d], col] += amount
        position += amount
        orders += need.sum()
    return {"short_days": float(short / years), "avg_stock": float(held / days / years),
            "orders": float(orders / years),
            "cost": float(orders / years * i["order_cost"]
                          + held / days / years * i["unit_cost"] * i["holding_rate"])}


def shortages(items, plan, station, hours_per_day):
    """First open order of each colour that the shelf cannot cover, in painting sequence.

    Compares when the paint is needed with when the next delivery can be on the shelf.
    """
    out = []
    for i in items:
        if not i["colour"]:
            continue
        left = i["stock"]
        for bar in plan["bars"]:
            if bar["colour"] != i["colour"]:
                continue
            left -= bar["units"] * i["per_unit"]
            if left < 0:
                out.append({"item": i["id"], "order": bar["id"], "missing": -left,
                            "hour": bar["times"][station][0] / 60,
                            "on_order": i["on_order"],
                            "arrival": (i["on_order_days"] if i["on_order"] else i["lead_days"] + 1)
                            * hours_per_day})
                break
    return out


def analyse(items, capital, plan, station, hours_per_day):
    chosen, free = quantities(items, capital), quantities(items, None)
    rows, totals = [], {"policy": [0, 0], "habit": [0, 0]}
    for i, q in zip(items, chosen):
        rop, safety = reorder_point(i)
        position = i["stock"] + i["on_order"]
        order = math.ceil((rop - position) / q) * q if position < rop else q if position == rop else 0
        policy = simulate(i, rop, q)
        # Comparison rule: a month's use, ordered when only average lead-time use is left.
        month = max(1, round(26 * i["daily"] / i["pack"])) * i["pack"]
        habit = simulate(i, i["daily"] * (i["lead_days"] + 1), month)
        for k, v in (("policy", policy), ("habit", habit)):
            totals[k][0] += v["cost"]
            totals[k][1] += v["short_days"]
        rows.append({k: i[k] for k in ("id", "ar", "en", "unit", "stock", "on_order", "daily",
                                       "lead_days", "unit_cost")}
                    | {"rop": rop, "safety": safety, "q": q, "eoq": eoq(i), "order": order,
                       "short_days": policy["short_days"], "habit_short_days": habit["short_days"]})

    def capital_used(qs):
        return sum((q / 2 + reorder_point(i)[1]) * i["unit_cost"] for i, q in zip(items, qs))

    return {"items": rows, "capital": capital, "capital_used": capital_used(chosen),
            "capital_free": capital_used(free),
            "policy": {"cost": totals["policy"][0], "short_days": totals["policy"][1]},
            "habit": {"cost": totals["habit"][0], "short_days": totals["habit"][1]},
            "shortages": shortages(items, plan, station, hours_per_day)}
