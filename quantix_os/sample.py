"""Generate the SIMULATED factory: five stations, 26 working days, 12 open orders.

Replace the CSV files in data/ with real ones (same columns) to analyse a real line.
"""
import csv
from pathlib import Path

import numpy as np

PLANNED = 960  # two 8-hour shifts, minutes
BUFFER = 400  # max units waiting between two stations

# id, Arabic, English, ideal cycle (s), speed factor, reject rate
STATIONS = [
    ("cut", "القص", "Cutting", 30, 0.93, 0.008),
    ("cnc", "التشغيل", "Machining", 40, 0.94, 0.015),
    ("weld", "اللحام", "Welding", 38, 0.92, 0.018),
    ("paint", "الدهان", "Painting", 40, 0.93, 0.025),
    ("pack", "التغليف", "Packing", 24, 0.90, 0.004),
]
# station -> {reason: mean minutes per day}
STOPS = {
    "cut": {"breakdown": 45, "changeover": 40, "material": 30, "minor": 25},
    "cnc": {"breakdown": 70, "changeover": 45, "material": 15, "minor": 25},
    "weld": {"breakdown": 55, "changeover": 30, "material": 25, "minor": 35},
    "paint": {"breakdown": 48, "changeover": 185, "material": 22, "minor": 30, "cleaning": 38},
    "pack": {"breakdown": 30, "changeover": 20, "material": 35, "minor": 30},
}
# id, units, paint colour, work-content factor, due (working hours from now)
ORDERS = [
    ("A1", 260, "blue", 1.0, 30), ("A2", 180, "green", 1.1, 18),
    ("A3", 320, "yellow", 0.9, 48), ("A4", 150, "blue", 1.2, 22),
    ("A5", 240, "green", 1.0, 36), ("A6", 200, "yellow", 1.0, 54),
    ("A7", 300, "blue", 0.9, 34), ("A8", 160, "green", 1.0, 20),
    ("A9", 220, "yellow", 1.1, 56), ("A10", 280, "green", 0.9, 42),
    ("A11", 170, "blue", 1.0, 38), ("A12", 210, "yellow", 1.0, 58),
]


def write(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def generate(folder, seed=7, days=26):
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    production, stops = [], []
    n = len(STATIONS)
    queue = [0] * n  # units waiting in front of each station
    for day in range(1, days + 1):
        caps, lost = [], []
        for sid, _, _, cycle, speed, _ in STATIONS:
            total = 0
            for reason, mean in STOPS[sid].items():
                minutes = int(round(rng.gamma(6, mean / 6)))
                stops.append((day, sid, reason, minutes))
                total += minutes
            lost.append(total)
            caps.append(int((PLANNED - total) * 60 / cycle * speed * rng.normal(1, 0.015)))
        for i, (sid, _, _, _, _, reject) in enumerate(STATIONS):
            supply = caps[i] if i == 0 else queue[i]
            room = caps[i] if i == n - 1 else BUFFER - queue[i + 1] + caps[i + 1]
            units = max(0, min(caps[i], supply, room))
            good = units - int(rng.binomial(units, reject))
            if i:
                queue[i] -= units
            if i < n - 1:
                queue[i + 1] += good
            waiting = int(round((PLANNED - lost[i]) * (1 - units / caps[i])))
            production.append((day, sid, PLANNED, waiting, units, good))
    write(folder / "stations.csv", ["station", "name_ar", "name_en", "ideal_cycle_sec"],
          [s[:4] for s in STATIONS])
    write(folder / "production.csv",
          ["day", "station", "planned_min", "waiting_min", "units", "good_units"], production)
    write(folder / "downtime.csv", ["day", "station", "reason", "minutes"], stops)
    write(folder / "orders.csv", ["order", "units", "colour", "work_factor", "due_hour"], ORDERS)
    # Paint thickness in microns; the process drifts upward from subgroup 21.
    spc = []
    for g in range(1, 27):
        mean = 80 + (4.5 if g > 20 else 0)
        spc.append((g, *np.round(rng.normal(mean, 4.2, 5), 1)))
    write(folder / "thickness.csv", ["subgroup", "x1", "x2", "x3", "x4", "x5"], spc)


if __name__ == "__main__":
    generate(Path(__file__).resolve().parent.parent / "data")
