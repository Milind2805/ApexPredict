from core import F1Engine
e = F1Engine()
grid = e.default_grid(2026)
entries = [{"driver": r["driver"], "team": r["team"], "standing_points": r["points"]} for r in grid]
res = e.forecast("Qatar Grand Prix", entries, False)
print(sum(r["win_probability"] for r in res))                                       # about 1.0
print(sorted(r["predicted_quali"] for r in res) == list(range(1, len(res) + 1)))   # True
for r in res[:6]: print(r["driver"], r["win_probability"], r["predicted_quali"])
print(e.get_state()[1].features("Qatar Grand Prix", "VER", "Red Bull Racing")["trk_visits"])   # 4
print(e.base_tracker.driver_features("VER"), e.get_state()[0].driver_features("VER"))         # these should differ