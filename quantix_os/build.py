"""Run the whole analysis on data/ and write platform/index.html."""
import json
from pathlib import Path

from . import diagnose, inventory, sample, schedule, simulate

ROOT = Path(__file__).resolve().parent.parent
SETUP_STATION, SETUP_MIN = "paint", 35
LSL, USL = 60, 100
LEVELS, RUNS = (1.0, 1.5, 2.0), 5000  # breakdown levels and simulated weeks for each

CAPITAL = 60_000  # most money (SAR) to keep tied up in stock, on average


def analyse(folder):
    rows = {p: diagnose.read(folder / f"{p}.csv")
            for p in ("stations", "production", "downtime", "orders", "thickness", "items", "usage")}
    st = diagnose.stations(rows["stations"], rows["production"], rows["downtime"])
    bn = diagnose.bottleneck(st)
    paint = [s["id"] for s in st].index(SETUP_STATION)
    jobs = schedule.build_jobs(rows["orders"], st, SETUP_STATION)
    plans = {
        "fifo": schedule.evaluate(jobs, schedule.fifo(jobs), paint, SETUP_MIN),
        "edd": schedule.evaluate(jobs, schedule.edd(jobs), paint, SETUP_MIN),
        "opt": schedule.optimise(jobs, paint, SETUP_MIN),
    }
    index = {j["id"]: i for i, j in enumerate(jobs)}
    seqs = {k: [index[b["id"]] for b in p["bars"]] for k, p in plans.items()}
    # Chosen on one set of random weeks, judged below on different ones.
    train = simulate.scenarios(jobs, st, SETUP_STATION, 400, seed=11)
    seqs["robust"] = simulate.robust(train, jobs, list(seqs.values()), paint, SETUP_MIN)
    plans["robust"] = schedule.evaluate(jobs, seqs["robust"], paint, SETUP_MIN)
    stress = []
    for level in LEVELS:
        times = simulate.scenarios(jobs, st, SETUP_STATION, RUNS, seed=99, level=level)
        stress.append({"level": level, "plans": {
            k: simulate.summary(times, jobs, s, paint, SETUP_MIN) for k, s in seqs.items()}})
    planned = [float(r["planned_min"]) for r in rows["production"] if r["station"] == bn["id"]]
    stock = inventory.analyse(inventory.load(rows["items"], rows["usage"]), CAPITAL,
                              plans["robust"], paint, planned[-1] / 60)
    return {
        "inventory": stock,
        "stress": stress, "runs": RUNS, "mttr": simulate.MTTR,
        "days": len({r["day"] for r in rows["production"]}),
        "planned_min": sum(planned),
        "stations": st, "bottleneck": bn["id"], "pareto": diagnose.pareto(bn["stops"]),
        "spc": diagnose.control_chart(rows["thickness"], LSL, USL),
        "plans": plans, "setup_min": SETUP_MIN, "setup_station": SETUP_STATION,
    }


def main():
    if not (ROOT / "data" / "stations.csv").exists():
        sample.generate(ROOT / "data")
    result = analyse(ROOT / "data")
    blob = json.dumps(result, ensure_ascii=False).replace("<", "\\u003c")
    page = (ROOT / "platform" / "template.html").read_text(encoding="utf-8")
    (ROOT / "platform" / "index.html").write_text(page.replace("/*DATA*/null", blob), encoding="utf-8")
    for s in result["stations"]:
        print(f"{s['id']:6} OEE {s['oee']:.1%}  capacity {s['capacity_per_hour']:.1f}/h  waiting {s['waiting_share']:.1%}")
    print("bottleneck:", result["bottleneck"], result["pareto"])
    print({k: round(v, 2) for k, v in result["spc"].items() if isinstance(v, float)},
          [(p["n"], p["alarm"]) for p in result["spc"]["points"] if p["alarm"]])
    for name, p in result["plans"].items():
        print(name, {k: v for k, v in p.items() if k != "bars"}, " ".join(b["id"] for b in p["bars"]))
    inv = result["inventory"]
    for i in inv["items"]:
        print(i["id"], {k: round(v, 1) for k, v in i.items() if isinstance(v, (int, float))})
    print({k: v for k, v in inv.items() if k != "items"})
    for s in result["stress"]:
        for name, v in s["plans"].items():
            print(s["level"], name, {k: round(x, 2) for k, x in v.items()})


if __name__ == "__main__":
    main()
