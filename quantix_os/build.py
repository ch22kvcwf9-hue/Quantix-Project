"""Run the whole analysis on data/ and write platform/index.html."""
import json
from pathlib import Path

from . import diagnose, sample, schedule

ROOT = Path(__file__).resolve().parent.parent
SETUP_STATION, SETUP_MIN = "paint", 35
LSL, USL = 60, 100


def analyse(folder):
    rows = {p: diagnose.read(folder / f"{p}.csv")
            for p in ("stations", "production", "downtime", "orders", "thickness")}
    st = diagnose.stations(rows["stations"], rows["production"], rows["downtime"])
    bn = diagnose.bottleneck(st)
    paint = [s["id"] for s in st].index(SETUP_STATION)
    jobs = schedule.build_jobs(rows["orders"], st, SETUP_STATION)
    plans = {
        "fifo": schedule.evaluate(jobs, schedule.fifo(jobs), paint, SETUP_MIN),
        "edd": schedule.evaluate(jobs, schedule.edd(jobs), paint, SETUP_MIN),
        "opt": schedule.optimise(jobs, paint, SETUP_MIN),
    }
    return {
        "days": len({r["day"] for r in rows["production"]}),
        "planned_min": sum(float(r["planned_min"]) for r in rows["production"] if r["station"] == bn["id"]),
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


if __name__ == "__main__":
    main()
