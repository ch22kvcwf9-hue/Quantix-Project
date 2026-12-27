"""Measure & analyse: OEE, bottleneck, Pareto and X-bar/R control chart."""
import csv
from collections import defaultdict

A2, D3, D4, D2 = 0.577, 0.0, 2.114, 2.326  # control-chart constants, n = 5


def read(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} has no data rows")
    empty = [(n, k) for n, r in enumerate(rows, 2) for k, v in r.items()
             if v is None or (v.strip() == "" and k != "colour")]
    if empty:
        raise ValueError(f"{path}, line {empty[0][0]}: missing value for {empty[0][1]}")
    return rows


def stations(station_rows, production, downtime):
    """Per-station OEE and stand-alone capacity.

    Waiting (starved/blocked) time is taken out of the OEE time base: it is caused by
    other stations, and leaving it in would hide which station really limits the line.
    """
    total = defaultdict(lambda: defaultdict(float))
    for r in production:
        for k in ("planned_min", "waiting_min", "units", "good_units"):
            total[r["station"]][k] += float(r[k])
    lost = defaultdict(lambda: defaultdict(float))
    for r in downtime:
        lost[r["station"]][r["reason"]] += float(r["minutes"])
    out = []
    for s in station_rows:
        sid, t, stops = s["station"], total[s["station"]], dict(lost[s["station"]])
        base = t["planned_min"] - t["waiting_min"]
        run = base - sum(stops.values())
        ideal = float(s["ideal_cycle_sec"]) / 60
        if min(base, run, t["units"]) <= 0:
            raise ValueError(f"station {sid}: no productive time or units in the log")
        a, p, q = run / base, t["units"] * ideal / run, t["good_units"] / t["units"]
        out.append({
            "id": sid, "ar": s["name_ar"], "en": s["name_en"], "ideal_min": ideal,
            "availability": a, "performance": p, "quality": q, "oee": a * p * q,
            "capacity_per_hour": a * p * q * 60 / ideal,
            "waiting_share": t["waiting_min"] / t["planned_min"],
            "base_min": base, "run_min": run, "stops": stops,
        })
    return out


def bottleneck(rows):
    return min(rows, key=lambda r: r["capacity_per_hour"])


def pareto(stops):
    items = sorted(stops.items(), key=lambda kv: -kv[1])
    total, acc, out = sum(stops.values()), 0, []
    for reason, minutes in items:
        acc += minutes
        out.append({"reason": reason, "minutes": minutes, "cumulative": acc / total})
    return out


def control_chart(rows, lsl, usl, baseline=20):
    """Limits come from the first `baseline` subgroups; later ones are judged against them."""
    groups = [[float(r[f"x{i}"]) for i in range(1, 6)] for r in rows]
    means = [sum(g) / 5 for g in groups]
    ranges = [max(g) - min(g) for g in groups]
    base = min(baseline, len(groups))
    centre, rbar = sum(means[:base]) / base, sum(ranges[:base]) / base
    ucl, lcl, sigma = centre + A2 * rbar, centre - A2 * rbar, rbar / D2
    points, streak, side = [], 0, 0
    for i, (m, r) in enumerate(zip(means, ranges)):
        now = (m > centre) - (m < centre)
        streak = streak + 1 if now and now == side else abs(now)
        side = now
        alarm = "limit" if m > ucl or m < lcl else "run" if streak >= 8 else None
        points.append({"n": i + 1, "mean": m, "range": r, "alarm": alarm,
                       "range_alarm": r > D4 * rbar or r < D3 * rbar})

    def cpk(mu):
        return min(usl - mu, mu - lsl) / (3 * sigma)

    recent = means[base:] or means
    return {"points": points, "centre": centre, "ucl": ucl, "lcl": lcl, "lsl": lsl, "usl": usl,
            "baseline": base, "cp": (usl - lsl) / (6 * sigma), "cpk": cpk(centre),
            "cpk_recent": cpk(sum(recent) / len(recent))}
