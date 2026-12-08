"""Backtest one season with models trained only on the seasons before it.

    python training/backtest_data.py [season]      (default: latest season in the CSV)

Writes frontend/backtest.json and prints the full results.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from features import FEATURES, PRE_FEATURES, QUALI_FEATURES, build_frame, build_prequali_frame, load_history

base, _ = build_frame(load_history(ROOT / "backend" / "data" / "f1_multiyear.csv"))
frame, _ = build_prequali_frame(base)
season = int(sys.argv[1]) if len(sys.argv) > 1 else int(frame["Year"].max())
train, test = frame[frame["Year"] < season], frame[frame["Year"] == season].copy()


def predict(cols, model, target):
    med = train["team_form_points"].median()
    sc = StandardScaler().fit(train[cols].fillna({"team_form_points": med}))
    model.fit(sc.transform(train[cols].fillna({"team_form_points": med})), train[target])
    X = sc.transform(test[cols].fillna({"team_form_points": med}))
    return model.predict_proba(X)[:, 1] if target == "Winner" else model.predict(X)


def per_race(p):
    s = pd.Series(np.clip(p, 1e-4, None), index=test.index)
    return s / s.groupby(test["race_id"]).transform("sum")


test["p"] = per_race(predict(FEATURES, LogisticRegression(C=0.5, max_iter=3000), "Winner"))
test["p_pre"] = per_race(predict(PRE_FEATURES, LogisticRegression(C=0.5, max_iter=3000), "Winner"))
test["q"] = predict(QUALI_FEATURES, Ridge(alpha=10.0), "QualiPosition")

races, leader, loss, loss_pre, pre_hits, mae = [], 0, [], [], 0, []
for _, g in test.groupby("race_order"):
    g = g.sort_values("p", ascending=False)
    winner = g[g["Winner"] == 1].iloc[0]
    pole = g.loc[g["GridPosition"].idxmin()]
    pick = g.iloc[0]
    rank = list(g["Abbreviation"]).index(winner["Abbreviation"]) + 1
    races.append({
        "race": str(g["Race"].iloc[0]),
        "model_pick": str(pick["Abbreviation"]),
        "winner": str(winner["Abbreviation"]),
        "pole": str(pole["Abbreviation"]),
        "winner_rank": rank,
        "model_ok": bool(pick["Abbreviation"] == winner["Abbreviation"]),
        "pole_ok": bool(pole["Abbreviation"] == winner["Abbreviation"]),
    })
    leader += int(g.loc[g["StandingPoints"].idxmax(), "Winner"])
    loss.append(-np.log(winner["p"]))
    loss_pre.append(-np.log(winner["p_pre"]))
    pre_hits += int(g.loc[g["p_pre"].idxmax(), "Winner"])
    mae.append((g["q"].rank(method="first") - g["QualiPosition"]).abs().mean())

n = len(races)
summary = {
    "races": n,
    "model_hits": sum(r["model_ok"] for r in races),
    "pole_hits": sum(r["pole_ok"] for r in races),
    "top3_hits": sum(r["winner_rank"] <= 3 for r in races),
}
out = ROOT / "frontend" / "backtest.json"
out.write_text(json.dumps({"season": season, "summary": summary, "races": races}, ensure_ascii=False, indent=1),
               encoding="utf-8")

print(f"{season}: trained on {int(train['Year'].min())}-{season - 1}, {n} races")
print(f"after qualifying : {summary['model_hits']}/{n} winners, pole sitter {summary['pole_hits']}/{n}, "
      f"top 3 {summary['top3_hits']}/{n}, log loss {np.mean(loss):.3f}")
print(f"before qualifying: {pre_hits}/{n} winners, championship leader {leader}/{n}, "
      f"log loss {np.mean(loss_pre):.3f}")
print(f"qualifying order : average error {np.mean(mae):.2f} places")
print(f"random guess log loss: {np.log(test.groupby('race_id').size().mean()):.2f}")
print("saved", out)
