"""Can we forecast qualifying and the race BEFORE qualifying, using recent form and track history?

    python prequali_experiment.py [path/to/f1_multiyear.csv]     (features.py must be in the same folder)

Every feature uses only races that finished before the race being predicted.
Each test season (2022-2025) is predicted by models trained only on earlier seasons.
"""
import sys
import warnings
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from features import FEATURES, build_frame, canon_team, load_history

warnings.filterwarnings("ignore")
CSV = sys.argv[1] if len(sys.argv) > 1 else "f1_multiyear.csv"
TEST_YEARS = [2022, 2023, 2024, 2025]
K = 2.0  # shrinkage: with few visits to a circuit, the track effect is pulled towards zero

frame, _ = build_frame(load_history(CSV))
frame["team_c"] = frame["TeamName"].map(canon_team)


# ── Quali form + track history (walk the races in order, prior races only) ─────
def add_track_features(f):
    dq = defaultdict(lambda: deque(maxlen=5))        # driver's last 5 quali positions
    tq = defaultdict(lambda: deque(maxlen=5))        # team's mean quali per race, last 5
    trk_d = defaultdict(lambda: defaultdict(list))   # circuit -> driver -> [(quali_resid, finish_resid)]
    trk_t = defaultdict(lambda: defaultdict(list))   # circuit -> team   -> [quali_resid]
    parts = []
    for _, race in f.groupby("race_order", sort=True):
        race = race.copy()
        circ = race["Race"].iloc[0]
        q5, tq5, dq_res, df_res, tt_res, visits = [], [], [], [], [], []
        for _, r in race.iterrows():
            d, t = r["Abbreviation"], r["team_c"]
            q5.append(np.mean(dq[d]) if dq[d] else 11.0)
            tq5.append(np.mean(tq[t]) if tq[t] else 11.0)
            h = trk_d[circ][d]
            n = len(h)
            dq_res.append(sum(x[0] for x in h) / (n + K))
            df_res.append(sum(x[1] for x in h) / (n + K))
            visits.append(n)
            th = trk_t[circ][t]
            tt_res.append(sum(th) / (len(th) + K))
        race["q_form5"], race["team_q_form5"] = q5, tq5
        race["trk_q_resid_s"], race["trk_f_resid_s"] = dq_res, df_res
        race["trk_team_q_resid_s"], race["trk_visits"] = tt_res, visits
        parts.append(race)
        # update state with this race's results
        team_means = race.groupby("team_c")["QualiPosition"].mean()
        team_form_before = dict(zip(race["team_c"], race["team_q_form5"]))
        for _, r in race.iterrows():
            d, t = r["Abbreviation"], r["team_c"]
            trk_d[circ][d].append((r["QualiPosition"] - r["q_form5"], r["Position"] - r["driver_form_finish"]))
            dq[d].append(r["QualiPosition"])
        for t, m in team_means.items():
            trk_t[circ][t].append(m - team_form_before[t])
            tq[t].append(m)
    return pd.concat(parts).reset_index(drop=True)


frame = add_track_features(frame)
frame["team_form_points"] = frame["team_form_points"]            # may be NaN for new teams, filled per fold
frame["stand_rank"] = frame.groupby("race_id")["StandingPoints"].rank(ascending=False, method="min")

FORM = ["driver_form_finish", "driver_form_points", "driver_win_rate10", "team_form_points", "StandingPoints"]
QFORM = ["q_form5", "team_q_form5"]
TRACK = ["trk_q_resid_s", "trk_f_resid_s", "trk_team_q_resid_s"]
QUALI_NO_TRACK = QFORM + FORM + ["stand_rank"]
QUALI_TRACK = QUALI_NO_TRACK + TRACK


def prep(train, test, cols):
    med = train["team_form_points"].median()
    Xtr = train[cols].fillna({"team_form_points": med})
    Xte = test[cols].fillna({"team_form_points": med})
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte)


# ── Qualifying prediction ─────────────────────────────────────
def quali_predict(train, test, cols):
    Xtr, Xte = prep(train, test, cols)
    m = Ridge(alpha=10.0).fit(Xtr, train["QualiPosition"])
    return m.predict(Xte)


def rank_in_race(frame_, values):
    s = pd.Series(values, index=frame_.index)
    return s.groupby(frame_["race_id"]).rank(method="first")


def quali_metrics(test, pred_rank):
    t = test.assign(pr=pred_rank)
    mae, rho, pole, top3 = [], [], [], []
    for _, g in t.groupby("race_id"):
        mae.append((g["pr"] - g["QualiPosition"]).abs().mean())
        rho.append(g["pr"].corr(g["QualiPosition"], method="spearman"))
        pole.append(float(g.loc[g["pr"].idxmin(), "QualiPosition"] == 1))
        top3.append(len(set(g.loc[g["pr"] <= 3].index) & set(g.loc[g["QualiPosition"] <= 3].index)) / 3)
    return np.mean(mae), np.nanmean(rho), 100 * np.mean(pole), 100 * np.mean(top3)


qrows = {}
for name in ["Championship order", "Recent quali form", "Ridge, no track history", "Ridge + track history"]:
    qrows[name] = []
for yr in TEST_YEARS:
    train, test = frame[frame["Year"] < yr], frame[frame["Year"] == yr]
    preds = {
        "Championship order": rank_in_race(test, test["stand_rank"].values),
        "Recent quali form": rank_in_race(test, test["q_form5"].values),
        "Ridge, no track history": rank_in_race(test, quali_predict(train, test, QUALI_NO_TRACK)),
        "Ridge + track history": rank_in_race(test, quali_predict(train, test, QUALI_TRACK)),
    }
    for k, v in preds.items():
        qrows[k].append((test["race_id"].nunique(),) + quali_metrics(test, v))

print("\nQUALIFYING PREDICTION on unseen seasons 2022-2025 (92 races)")
print(f"{'method':28s} {'avg position error':>19s} {'rank corr':>10s} {'pole picked %':>14s} {'top-3 overlap %':>16s}")
for k, rows in qrows.items():
    w = np.array([r[0] for r in rows], float)
    vals = [np.average([r[i] for r in rows], weights=w) for i in range(1, 5)]
    print(f"{k:28s} {vals[0]:19.2f} {vals[1]:10.3f} {vals[2]:14.1f} {vals[3]:16.1f}")


# ── Race winner forecast ──────────────────────────────────────
def normalise(f, p):
    s = pd.Series(np.clip(p, 1e-4, None), index=f.index)
    return s / s.groupby(f["race_id"]).transform("sum")


def race_eval(test, p):
    t = test.assign(p=normalise(test, p))
    top1, ll = [], []
    for _, g in t.groupby("race_id"):
        top1.append(float(g.loc[g["p"].idxmax(), "Winner"] == 1))
        ll.append(-np.log(g.loc[g["Winner"] == 1, "p"].iloc[0]))
    return len(top1), np.mean(top1), np.mean(ll)


def logit(train, test, cols):
    Xtr, Xte = prep(train, test, cols)
    m = LogisticRegression(C=0.5, max_iter=3000).fit(Xtr, train["Winner"])
    return m.predict_proba(Xte)[:, 1]


PRE = FORM + QFORM + ["Rainfall"]
PRE_T = PRE + TRACK
res = defaultdict(list)
for yr in TEST_YEARS:
    train, test = frame[frame["Year"] < yr].copy(), frame[frame["Year"] == yr].copy()
    n_ = test["race_id"].nunique()
    out = {}
    # baselines
    out["Baseline: championship leader"] = (test["StandingPoints"].values + 1e-3 * (30 - test["stand_rank"].values)) ** 2
    out["Baseline: best recent quali form"] = np.exp(-test["q_form5"].values)
    # pre-qualifying models (no grid, no quali needed)
    out["Pre-quali: form only"] = logit(train, test, PRE)
    out["Pre-quali: form + track history"] = logit(train, test, PRE_T)
    # two-stage: predict the grid first, then the race from the predicted grid
    for tag, qcols in [("no track", QUALI_NO_TRACK), ("with track", QUALI_TRACK)]:
        Xtr, Xte = prep(train, test, qcols)
        m = Ridge(alpha=10.0).fit(Xtr, train["QualiPosition"])
        for d, X in ((train, Xtr), (test, Xte)):
            d["pred_grid"] = rank_in_race(d, m.predict(X))
            d["pred_pole"] = (d["pred_grid"] == 1).astype(int)
            d["pred_front"] = (d["pred_grid"] <= 2).astype(int)
        out[f"Two-stage: predicted grid, {tag}"] = logit(train, test, ["pred_grid", "pred_pole", "pred_front"] + FORM + ["Rainfall"])
    # reference: the deployed model, which is given the REAL qualifying result
    out["Reference: real qualifying known (v2)"] = logit(train, test, FEATURES)
    for k, v in out.items():
        res[k].append(race_eval(test, v))

print("\nRACE WINNER FORECAST on unseen seasons 2022-2025 (92 races)")
print(f"{'model':42s} {'winner picked %':>16s} {'race log loss':>14s}")
for k, rows in res.items():
    w = np.array([r[0] for r in rows], float)
    acc = 100 * np.average([r[1] for r in rows], weights=w)
    ll = np.average([r[2] for r in rows], weights=w)
    llv = "n/a" if k.startswith("Baseline") else f"{ll:.3f}"
    print(f"{k:42s} {acc:16.1f} {llv:>14s}")
print("\n(random guess among ~20 drivers: log loss about 3.0)")

# how much does track history alone matter? mean visits per row in test years
print("\nAverage earlier visits to the circuit per driver-row (2022-2025):",
      round(frame[frame['Year'].isin(TEST_YEARS)]['trk_visits'].mean(), 2))
