"""Append one finished season to backend/data/f1_multiyear.csv.

    git clone --depth 1 https://github.com/f1db/f1db
    git clone --depth 1 https://github.com/TracingInsights/2027
    pip install pyyaml
    python training/add_season.py 2027 path/to/f1db path/to/TracingInsights-2027

Results, grid and qualifying come from f1db. The wet flag and temperatures are FastF1 data
published by TracingInsights.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

CSV = Path(__file__).resolve().parent.parent / "backend" / "data" / "f1_multiyear.csv"
season, f1db, weather = int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])

TEAMS = {"mercedes": "Mercedes", "red-bull": "Red Bull Racing", "ferrari": "Ferrari", "mclaren": "McLaren",
         "williams": "Williams", "alpine": "Alpine", "aston-martin": "Aston Martin", "haas": "Haas F1 Team",
         "racing-bulls": "Racing Bulls", "audi": "Audi", "cadillac": "Cadillac"}
RACES = {"australia": "Australian", "china": "Chinese", "japan": "Japanese", "miami": "Miami",
         "canada": "Canadian", "monaco": "Monaco", "barcelona-catalunya": "Barcelona", "austria": "Austrian",
         "great-britain": "British", "belgium": "Belgian", "hungary": "Hungarian", "netherlands": "Dutch",
         "italy": "Italian", "spain": "Spanish", "azerbaijan": "Azerbaijan", "bahrain": "Bahrain",
         "singapore": "Singapore", "united-states": "United States", "mexico": "Mexico City",
         "sao-paulo": "São Paulo", "las-vegas": "Las Vegas", "qatar": "Qatar", "abu-dhabi": "Abu Dhabi",
         "saudi-arabia": "Saudi Arabian", "emilia-romagna": "Emilia Romagna", "portugal": "Portuguese",
         "turkey": "Turkish"}


def load(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


old = pd.read_csv(CSV)
if (old["Year"] == season).any():
    sys.exit(f"{season} is already in {CSV.name}")

home = {(a, r) for a, r in old[old["HomeRace"] == 1][["Abbreviation", "Race"]].values}
home |= {(a, "Barcelona Grand Prix") for a, r in home if r == "Spanish Grand Prix"}
home |= {("LIN", "British Grand Prix"), ("PER", "Mexico City Grand Prix"), ("HAD", "French Grand Prix")}

rows, total = [], {}
for folder in sorted((f1db / "src/data/seasons" / str(season) / "races").iterdir()):
    if not (folder / "race-results.yml").exists():
        continue
    race = RACES[load(folder / "race.yml")["grandPrixId"]] + " Grand Prix"
    w = json.loads((weather / race / "Race" / "weather.json").read_text(encoding="utf-8"))
    rain = int(any(bool(v) and v != "None" for v in w["wR"]))
    air = round(sum(w["wAT"]) / len(w["wAT"]), 1)
    track = round(sum(w["wTT"]) / len(w["wTT"]), 1)
    quali = {x["driverId"]: i for i, x in enumerate(load(folder / "qualifying-results.yml"), 1)}
    results = load(folder / "race-results.yml")
    last = max(x["gridPosition"] for x in results if isinstance(x.get("gridPosition"), int))
    pit = sorted((x["driverId"] for x in results if x.get("gridPosition") == "PL"), key=lambda d: quali.get(d, 99))

    scored = {}
    for position, x in enumerate(results, 1):
        driver = x["driverId"]
        code = load(f1db / "src/data/drivers" / f"{driver}.yml")["abbreviation"]
        grid = x.get("gridPosition")
        if grid == "PL":                              # pit-lane starters go to the back, as in FastF1
            grid = last + 1 + pit.index(driver)
        scored[code] = float(x.get("points") or 0)
        rows.append({"Abbreviation": code, "TeamName": TEAMS[x["constructorId"]], "Position": float(position),
                     "GridPosition": float(grid) if isinstance(grid, int) else 0.0, "Points": scored[code],
                     "Race": race, "Year": season, "Rainfall": rain, "AirTemp": air, "TrackTemp": track,
                     "StandingPoints": total.get(code, 0.0), "HomeRace": int((code, race) in home),
                     "QualiPosition": float(quali[driver]) if driver in quali else None})
    for code, points in scored.items():
        total[code] = total.get(code, 0.0) + points

new = pd.DataFrame(rows)[old.columns]
new.to_csv(CSV, mode="a", header=False, index=False, lineterminator="\r\n")
print(f"added {new['Race'].nunique()} races, {len(new)} rows for {season}")
