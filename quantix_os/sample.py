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
# id, Arabic, English, unit, colour, use per product, unit cost, order cost, holding rate/yr,
# lead days, lead sd, gross kg on the shelf, tare kg, kg per unit, on order,
# working days until that order arrives, pack size
ITEMS = [
    ("paint_blue", "دهان أزرق", "Blue paint", "kg", "blue", 0.12, 28, 250, 0.25, 4, 1.0, 412, 12, 1, 0, 0, 20),
    ("paint_green", "دهان أخضر", "Green paint", "kg", "green", 0.12, 30, 250, 0.25, 4, 1.0, 206, 12, 1, 0, 0, 20),
    ("paint_yellow", "دهان أصفر", "Yellow paint", "kg", "yellow", 0.12, 34, 250, 0.25, 5, 1.0, 82, 12, 1, 400, 3, 20),
    ("wire", "سلك لحام", "Welding wire", "kg", "", 0.03, 18, 180, 0.22, 6, 1.5, 318, 8, 1, 0, 0, 15),
    ("bolts", "براغي", "Bolts", "pcs", "", 4, 0.35, 150, 0.22, 3, 0.5, 170, 10, 0.012, 0, 0, 1000),
    ("carton", "كرتون", "Cartons", "pcs", "", 0.1, 4.5, 120, 0.22, 3, 0.5, 520, 20, 0.4, 0, 0, 50),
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
    write(folder / "items.csv",
          ["item", "name_ar", "name_en", "unit", "colour", "use_per_unit", "unit_cost", "order_cost",
           "holding_rate", "lead_days", "lead_sd", "gross_kg", "tare_kg", "unit_kg", "on_order",
           "on_order_days", "pack"], ITEMS)
    # Daily use follows the painted units; the colour mix changes from day to day.
    colours, usage = [i[4] for i in ITEMS if i[4]], []
    for day, sid, _, _, units, _ in production:
        if sid != "paint":
            continue
        mix = dict(zip(colours, rng.dirichlet([6] * len(colours))))
        for item in ITEMS:
            share = mix.get(item[4], 1)
            usage.append((day, item[0], round(units * share * item[5] * rng.normal(1, 0.04), 1)))
    write(folder / "usage.csv", ["day", "item", "quantity"], usage)


if __name__ == "__main__":
    generate(Path(__file__).resolve().parent.parent / "data")
