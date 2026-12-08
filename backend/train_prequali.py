"""Train the pre-qualifying models.

    python train_prequali.py [path/to/f1_multiyear.csv] [output_dir]      (features.py in the same folder)

1. Honest evaluation: each test season (2022 onwards) is predicted by models trained only on earlier seasons.
2. Checks that the live-serving feature code gives exactly the same features as training.
3. Final fit on every season. Writes model_prequali.json (race winner before qualifying),
   model_quali.json (expected qualifying position) and prequali_metrics.json.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from features import (PRE_FEATURES, QUALI_FEATURES, LABELS, FormTracker, QualiTrackTracker, build_frame,
                      build_prequali_frame, history_rows, load_history, past_circuit, pre_feature_dict)

warnings.filterwarnings("ignore")
CSV = sys.argv[1] if len(sys.argv) > 1 else "f1_multiyear.csv"
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else ".")
OUT.mkdir(parents=True, exist_ok=True)
C_RACE, ALPHA_QUALI = 0.5, 10.0

hist = load_history(CSV)
base, _ = build_frame(hist)
frame, _ = build_prequali_frame(base)
TEST_YEARS = list(range(2022, int(frame["Year"].max()) + 1))
POST_LOGLOSS = json.loads((OUT / "model_metrics.json").read_text())["held_out_race_logloss"]
print(f"Loaded {len(frame)} driver-rows from {frame['race_id'].nunique()} races")


def fit(train, cols, kind):
    med = float(train["team_form_points"].median())
    X = train[cols].fillna({"team_form_points": med})
    sc = StandardScaler().fit(X)
    if kind == "race":
        m = LogisticRegression(C=C_RACE, max_iter=3000).fit(sc.transform(X), train["Winner"])
    else:
        m = Ridge(alpha=ALPHA_QUALI).fit(sc.transform(X), train["QualiPosition"])
    return sc, m, med


def raw_predict(sc, m, med, test, cols, kind):
    X = test[cols].fillna({"team_form_points": med})
    Z = sc.transform(X)
    return m.predict_proba(Z)[:, 1] if kind == "race" else m.predict(Z)


def normalise(f, p):
    s = pd.Series(np.clip(p, 1e-4, None), index=f.index)
    return s / s.groupby(f["race_id"]).transform("sum")


# ── 1. Held-out evaluation ────────────────────────────────────
race_parts, quali_parts = [], []
for yr in TEST_YEARS:
    train, test = frame[frame["Year"] < yr], frame[frame["Year"] == yr]
    sc, m, med = fit(train, PRE_FEATURES, "race")
    race_parts.append(test.assign(p=normalise(test, raw_predict(sc, m, med, test, PRE_FEATURES, "race"))))
    sc, m, med = fit(train, QUALI_FEATURES, "quali")
    pred = pd.Series(raw_predict(sc, m, med, test, QUALI_FEATURES, "quali"), index=test.index)
    quali_parts.append(test.assign(pq=pred.groupby(test["race_id"]).rank(method="first")))
race_h, quali_h = pd.concat(race_parts), pd.concat(quali_parts)

races = race_h.groupby("race_id")
n_races = races.ngroups
win_acc = np.mean([r.loc[r["p"].idxmax(), "Winner"] for _, r in races])
leader = np.mean([r.loc[r["StandingPoints"].idxmax(), "Winner"] for _, r in races])
logloss = -np.mean([np.log(r.loc[r["Winner"] == 1, "p"].iloc[0]) for _, r in races])
bins = pd.cut(race_h["p"], [0, .02, .05, .1, .2, .4, .7, 1.0])
calib = (race_h.groupby(bins, observed=True)
         .agg(n=("p", "size"), predicted=("p", "mean"), actual=("Winner", "mean")).round(3))

mae, rho, pole, top3 = [], [], [], []
for _, g in quali_h.groupby("race_id"):
    mae.append((g["pq"] - g["QualiPosition"]).abs().mean())
    rho.append(g["pq"].corr(g["QualiPosition"], method="spearman"))
    pole.append(float(g.loc[g["pq"].idxmin(), "QualiPosition"] == 1))
    top3.append(len(set(g.index[g["pq"] <= 3]) & set(g.index[g["QualiPosition"] <= 3])) / 3)

print(f"\nPRE-QUALIFYING RACE FORECAST, unseen seasons {TEST_YEARS} ({n_races} races)")
print(f"  winner picked correctly : {100 * win_acc:.1f}%   (championship leader: {100 * leader:.1f}%)")
print(f"  race log loss           : {logloss:.3f}   (after qualifying: {POST_LOGLOSS}; random guess ~ {np.log(20):.2f})")
print("\n  Calibration (predicted vs actual win rate):")
print(calib.to_string())
print(f"\nQUALIFYING PREDICTION, same seasons")
print(f"  average position error  : {np.mean(mae):.2f}")
print(f"  rank correlation        : {np.nanmean(rho):.3f}")
print(f"  pole sitter picked      : {100 * np.mean(pole):.1f}%")
print(f"  top-3 overlap           : {100 * np.mean(top3):.1f}%")

# ── 2. Serving path must equal training path ──────────────────
sc, m, med = fit(frame, PRE_FEATURES, "race")
ft, qt = FormTracker(), QualiTrackTracker()
checked = bad = 0
for ro, race in hist.groupby("race_order"):
    circuit = past_circuit(race["Race"].iloc[0], race["Year"].iloc[0])
    if ro in (30, 90, 140, 165):
        ranks = race["StandingPoints"].rank(ascending=False, method="min").values
        for (_, r), rk in zip(race.iterrows(), ranks):
            d = pre_feature_dict(ft, qt, circuit, r["Abbreviation"], r["TeamName"],
                                 r["StandingPoints"], r["Rainfall"], rk, med)
            row = frame[(frame["race_order"] == ro) & (frame["Abbreviation"] == r["Abbreviation"])].iloc[0]
            for f in set(PRE_FEATURES + QUALI_FEATURES):
                exp = row[f] if not pd.isna(row[f]) else med
                if not np.isclose(d[f], exp):
                    bad += 1
                checked += 1
    ft.update_race(history_rows(race))
    qt.update_race(circuit, [{"driver": a, "team": t, "quali": q, "position": p}
                             for a, t, q, p in zip(race["Abbreviation"], race["TeamName"],
                                                   race["QualiPosition"], race["Position"])])
print(f"\nServing path vs training path: {bad} mismatches out of {checked} feature values")

# ── 3. Final models on all seasons ────────────────────────────
def spec(sc_, m_, med_, cols, extra):
    return {"features": cols, "coef": m_.coef_.ravel().tolist(), "intercept": float(np.ravel(m_.intercept_)[0]),
            "mean": sc_.mean_.tolist(), "scale": sc_.scale_.tolist(), "team_median": med_,
            "meta": {"trained_through": int(frame["Year"].max()), **extra}}


sc_r, m_r, med_r = fit(frame, PRE_FEATURES, "race")
sc_q, m_q, med_q = fit(frame, QUALI_FEATURES, "quali")
(OUT / "model_prequali.json").write_text(json.dumps(spec(sc_r, m_r, med_r, PRE_FEATURES, {"C": C_RACE}), indent=2))
(OUT / "model_quali.json").write_text(json.dumps(spec(sc_q, m_q, med_q, QUALI_FEATURES, {"alpha": ALPHA_QUALI}), indent=2))

metrics = {
    "held_out_seasons": f"{TEST_YEARS[0]}-{TEST_YEARS[-1]} (each trained only on earlier seasons)",
    "held_out_races": int(n_races),
    "prequali_winner_accuracy": round(100 * win_acc, 1),
    "championship_leader_accuracy": round(100 * leader, 1),
    "prequali_race_logloss": round(float(logloss), 3),
    "postqualifying_race_logloss": POST_LOGLOSS,
    "quali_avg_position_error": round(float(np.mean(mae)), 2),
    "quali_rank_correlation": round(float(np.nanmean(rho)), 3),
    "quali_pole_picked": round(100 * float(np.mean(pole)), 1),
    "quali_top3_overlap": round(100 * float(np.mean(top3)), 1),
    "note": "Forecasts made before qualifying are much less certain than after it. Track history adds little (about 2 earlier visits per driver per circuit).",
}
(OUT / "prequali_metrics.json").write_text(json.dumps(metrics, indent=2))

for title, cols, sc_, m_ in (("Race forecast", PRE_FEATURES, sc_r, m_r), ("Qualifying", QUALI_FEATURES, sc_q, m_q)):
    Z = sc_.transform(frame[cols].fillna({"team_form_points": med_r}))
    imp = np.abs(Z * m_.coef_.ravel()).mean(axis=0)
    print(f"\nMost influential features, {title}:")
    for f, v in sorted(zip(cols, imp), key=lambda kv: -kv[1]):
        print(f"  {LABELS[f]:44s} {v:.3f}")
print(f"\nSaved to {OUT.resolve()}: model_prequali.json, model_quali.json, prequali_metrics.json")
