from core import F1Engine
e = F1Engine()
print(e.predict("VER", "Red Bull Racing", "Italian Grand Prix", 1, 1, False, 25, 35, 300, False))
print(e.predict("VER", "Red Bull Racing", "Italian Grand Prix", 18, 18, False, 25, 35, 300, False))
print(e.predict("HAM", "Mercedes", "Italian Grand Prix", 1, 1, False, 25, 35, 300, False))
import math
pred, prob, contribs = e.explain("VER", "Red Bull Racing", "Italian Grand Prix", 1, 1, False, 25, 35, 300, False)
print(prob)
print(contribs)
logit = e.model.intercept + sum(contribs.values())
print(1 / (1 + math.exp(-logit)))

grid = e.default_grid(2026)
entries = [{"driver": r["driver"], "team": r["team"], "grid_position": r["position"],
            "quali_position": r["position"], "standing_points": r["points"], "home_race": False}
           for r in grid]
res = e.simulate_grid(entries, "Italian Grand Prix", False, 25, 35)
print(sum(r["win_probability"] for r in res))
for r in res[:5]:
    print(r["driver"], r["win_probability"])



r1 = e.project_season(["Italian Grand Prix", "Singapore Grand Prix"], n_sims=200, seed=1)
r2 = e.project_season(["Italian Grand Prix", "Singapore Grand Prix"], n_sims=200, seed=1)
st = r1["standings"]
print(sum(x["title_win_pct"] for x in st))                          # about 100
print(sum(x["projected_mean"] - x["current_points"] for x in st))   # about 202
print(r1 == r2)                                                      # True
print(e.base_tracker.driver_features("VER"))
print(e.get_tracker().driver_features("VER"))