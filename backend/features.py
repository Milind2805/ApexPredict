"""Shared feature engineering + tiny linear model for the F1 Race Winner Predictor.

Used by BOTH train_v2.py (training) and core.py (serving), so a feature can never
be computed one way in training and another way in production.

Only numpy/pandas are needed at serving time (no scikit-learn).
"""
import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

# Order matters: this is the column order the model was trained on.
FEATURES = [
    "GridPosition", "QualiPosition", "pole", "front_row", "StandingPoints",
    "driver_form_finish", "driver_form_points", "driver_win_rate10",
    "team_form_points", "Rainfall",
]
# Friendly names shown in the "What drove this prediction" chart and the Model tab.
LABELS = {
    "GridPosition": "Grid position",
    "QualiPosition": "Qualifying position",
    "pole": "Starting on pole",
    "front_row": "Starting on front row",
    "StandingPoints": "Championship points",
    "driver_form_finish": "Driver's recent finishes",
    "driver_form_points": "Driver's recent points",
    "driver_win_rate10": "Driver's recent win rate",
    "team_form_points": "Team's recent points",
    "Rainfall": "Wet race",
}

# Defaults for a driver with no history (rookie) - same values used in training.
DEFAULT_FINISH = 10.0
DEFAULT_POINTS = 0.0
DEFAULT_WIN_RATE = 0.0


def canon_team(name: str) -> str:
    """Collapse renamed teams so form carries over (Racing Point -> Aston Martin, etc.)."""
    n = str(name).lower().strip()
    if "red bull" in n:
        return "Red Bull"
    for key, canon in [("ferrari", "Ferrari"), ("mercedes", "Mercedes"), ("mclaren", "McLaren"),
                       ("aston martin", "Aston Martin"), ("racing point", "Aston Martin"),
                       ("alpine", "Alpine"), ("renault", "Alpine"), ("williams", "Williams"),
                       ("haas", "Haas"), ("cadillac", "Cadillac")]:
        if key in n:
            return canon
    if any(k in n for k in ("alphatauri", "toro rosso", "racing bulls")) or n == "rb" or n.startswith("rb "):
        return "Racing Bulls"
    if any(k in n for k in ("sauber", "alfa romeo", "audi")):
        return "Sauber"
    return str(name)


# ── Form tracking (identical code path for training and serving) ──────────────
class FormTracker:
    """Rolling recent-form state. Call update_race() AFTER a race has finished."""

    def __init__(self):
        self._driver = defaultdict(lambda: deque(maxlen=10))  # (position, points)
        self._team = defaultdict(lambda: deque(maxlen=5))     # mean points per team-race

    def driver_features(self, code: str):
        h = self._driver.get(code)
        if not h:
            return DEFAULT_FINISH, DEFAULT_POINTS, DEFAULT_WIN_RATE
        last5 = list(h)[-5:]
        return (float(np.mean([p for p, _ in last5])),
                float(np.mean([pts for _, pts in last5])),
                float(np.mean([1.0 if p == 1 else 0.0 for p, _ in h])))

    def team_form(self, team: str):
        """Mean recent points per car for the team, or None if the team has no history."""
        h = self._team.get(canon_team(team))
        return float(np.mean(h)) if h else None

    def update_race(self, rows):
        """rows: iterable of dicts with driver, team, position, points for ONE finished race."""
        by_team = defaultdict(list)
        for r in rows:
            pos, pts = r["position"], r["points"]
            if pos is None or pd.isna(pos):
                continue
            pts = 0.0 if pts is None or pd.isna(pts) else float(pts)
            self._driver[r["driver"]].append((float(pos), pts))
            by_team[canon_team(r["team"])].append(pts)
        for team, pts in by_team.items():
            self._team[team].append(float(np.mean(pts)))


# ── Training data ─────────────────────────────────────────────
def load_history(csv_path) -> pd.DataFrame:
    """Read f1_multiyear.csv, keep only usable races, add race_order / Winner."""
    df = pd.read_csv(csv_path)
    df["race_idx"] = df.groupby("Year", sort=False)["Race"].transform(lambda s: pd.factorize(s)[0])
    df = df.sort_values(["Year", "race_idx"], kind="stable").reset_index(drop=True)
    df["race_id"] = df["Year"].astype(str) + "|" + df["race_idx"].astype(str)
    df = df.dropna(subset=["Position"]).copy()
    df["Winner"] = (df["Position"] == 1).astype(int)
    ok = df.groupby("race_id")["Winner"].sum().eq(1)          # races with exactly one winner
    df = df[df["race_id"].isin(ok[ok].index)].copy()
    df["GridPosition"] = df["GridPosition"].fillna(20).replace(0, 20)   # 0 = pit-lane start
    df["QualiPosition"] = df["QualiPosition"].fillna(df["GridPosition"])
    df["race_order"] = df["race_id"].map({r: i for i, r in enumerate(df["race_id"].drop_duplicates())})
    return df.sort_values("race_order", kind="stable").reset_index(drop=True)


def history_rows(df: pd.DataFrame):
    """Rows -> dicts for FormTracker.update_race."""
    return [{"driver": a, "team": t, "position": p, "points": pts}
            for a, t, p, pts in zip(df["Abbreviation"], df["TeamName"], df["Position"], df["Points"])]


def build_frame(df: pd.DataFrame):
    """Compute model features for every row by walking races in order (prior races only).

    Returns (frame, tracker) - the tracker holds the form state after the last race,
    which is exactly what the live app needs to predict the next one.
    """
    tracker = FormTracker()
    parts = []
    for _, race in df.groupby("race_order", sort=True):
        f = race.copy()
        feats = [tracker.driver_features(a) for a in f["Abbreviation"]]
        f["driver_form_finish"] = [x[0] for x in feats]
        f["driver_form_points"] = [x[1] for x in feats]
        f["driver_win_rate10"] = [x[2] for x in feats]
        f["team_form_points"] = [tracker.team_form(t) for t in f["TeamName"]]   # NaN if unknown
        parts.append(f)
        tracker.update_race(history_rows(race))
    out = pd.concat(parts)
    out["pole"] = (out["GridPosition"] == 1).astype(int)
    out["front_row"] = (out["GridPosition"] <= 2).astype(int)
    out["Rainfall"] = out["Rainfall"].fillna(0).astype(int)
    return out.reset_index(drop=True), tracker


# ── Tiny logistic model (numpy only) ──────────────────────────
class LinearModel:
    def __init__(self, spec: dict):
        self.features = spec["features"]
        self.coef = np.array(spec["coef"], dtype=float)
        self.intercept = float(spec["intercept"])
        self.mean = np.array(spec["mean"], dtype=float)
        self.scale = np.array(spec["scale"], dtype=float)
        self.team_median = float(spec["team_median"])
        self.meta = spec.get("meta", {})

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def _z(self, x):
        return (np.asarray(x, dtype=float) - self.mean) / self.scale

    def predict_proba(self, X) -> np.ndarray:
        """X: (n, n_features) in FEATURES order. Returns P(win) per row."""
        z = self._z(np.atleast_2d(X))
        return 1.0 / (1.0 + np.exp(-(z @ self.coef + self.intercept)))

    def contributions(self, x) -> dict:
        """Exact per-feature contribution to the log-odds, relative to an average row."""
        z = self._z(np.asarray(x, dtype=float))
        return {LABELS[f]: float(c * v) for f, c, v in zip(self.features, self.coef, z)}


def feature_row(grid, quali, standing_points, rainfall, driver_feats, team_form, team_median):
    """One driver's feature vector in FEATURES order (single source of truth for serving)."""
    finish, points, win_rate = driver_feats
    tf = team_median if team_form is None else team_form
    return [float(grid), float(quali), 1.0 if grid == 1 else 0.0, 1.0 if grid <= 2 else 0.0,
            float(standing_points), finish, points, win_rate, tf, float(bool(rainfall))]


# ══════════════════════════════════════════════════════════════
# Pre-qualifying forecast: qualifying form and circuit history
# (additive: nothing above this line changes)
# ══════════════════════════════════════════════════════════════
FORM_COLS = ["driver_form_finish", "driver_form_points", "driver_win_rate10", "team_form_points", "StandingPoints"]
QFORM_COLS = ["q_form5", "team_q_form5"]
TRACK_COLS = ["trk_q_resid_s", "trk_f_resid_s", "trk_team_q_resid_s"]
PRE_FEATURES = FORM_COLS + QFORM_COLS + ["Rainfall"] + TRACK_COLS          # race winner, before qualifying
QUALI_FEATURES = QFORM_COLS + FORM_COLS + ["stand_rank"] + TRACK_COLS      # qualifying position

LABELS.update({
    "q_form5": "Driver's recent qualifying",
    "team_q_form5": "Team's recent qualifying",
    "stand_rank": "Championship rank",
    "trk_q_resid_s": "Driver's qualifying history at this track",
    "trk_f_resid_s": "Driver's race history at this track",
    "trk_team_q_resid_s": "Team's qualifying history at this track",
})


# Same circuit, different race names across seasons: merge them so track history is not split.
CIRCUIT_ALIAS = {
    "Brazilian Grand Prix": "São Paulo Grand Prix",        # Interlagos
    "Styrian Grand Prix": "Austrian Grand Prix",           # Red Bull Ring
    "70th Anniversary Grand Prix": "British Grand Prix",   # Silverstone
    "Barcelona-Catalunya Grand Prix": "Barcelona Grand Prix",
}


def canon_circuit(name: str) -> str:
    return CIRCUIT_ALIAS.get(name, name)


def past_circuit(name: str, year: int) -> str:
    """Race names that moved to a different track, so history stays with the right one."""
    if name == "Spanish Grand Prix" and year < 2026:       # Barcelona until 2025, Madrid since
        return "Barcelona Grand Prix"
    if name == "Bahrain Grand Prix" and year == 2026:      # 2026 race was held at Sepang
        return "Malaysian Grand Prix"
    return name


class QualiTrackTracker:
    """Recent qualifying form and per-circuit history. Same code path for training and serving.

    A circuit "residual" is how much better or worse a driver did at that circuit than their own
    form going in (position minus their recent average). Averages over few visits are shrunk
    towards zero by K, so one visit cannot dominate.
    """
    K = 2.0
    DEFAULT_QUALI = 11.0

    def __init__(self):
        self._dq = defaultdict(lambda: deque(maxlen=5))   # driver's last 5 qualifying positions
        self._dp = defaultdict(lambda: deque(maxlen=5))   # driver's last 5 finishing positions
        self._tq = defaultdict(lambda: deque(maxlen=5))   # team's mean qualifying position per race
        self._trk_d = defaultdict(lambda: defaultdict(list))   # circuit -> driver -> [(quali_resid, finish_resid)]
        self._trk_t = defaultdict(lambda: defaultdict(list))   # circuit -> team -> [quali_resid]

    def _mean(self, store, key, default):
        h = store.get(key)
        return float(np.mean(h)) if h else default

    def features(self, circuit, driver, team) -> dict:
        circuit = canon_circuit(circuit)
        t = canon_team(team)
        hd = self._trk_d.get(circuit, {}).get(driver, [])
        ht = self._trk_t.get(circuit, {}).get(t, [])
        return {
            "q_form5": self._mean(self._dq, driver, self.DEFAULT_QUALI),
            "team_q_form5": self._mean(self._tq, t, self.DEFAULT_QUALI),
            "trk_q_resid_s": sum(x[0] for x in hd) / (len(hd) + self.K),
            "trk_f_resid_s": sum(x[1] for x in hd) / (len(hd) + self.K),
            "trk_team_q_resid_s": sum(ht) / (len(ht) + self.K),
            "trk_visits": len(hd),
        }

    def update_race(self, circuit, rows):
        """rows: dicts with driver, team, quali, position for ONE finished race."""
        circuit = canon_circuit(circuit)
        rows = [r for r in rows if not (pd.isna(r["quali"]) or pd.isna(r["position"]))]
        by_team = defaultdict(list)
        for r in rows:                                    # residuals use the state BEFORE this race
            d, t = r["driver"], canon_team(r["team"])
            q_before = self._mean(self._dq, d, self.DEFAULT_QUALI)
            f_before = self._mean(self._dp, d, DEFAULT_FINISH)
            self._trk_d[circuit][d].append((float(r["quali"]) - q_before, float(r["position"]) - f_before))
            by_team[t].append(float(r["quali"]))
        for t, qs in by_team.items():
            m = float(np.mean(qs))
            self._trk_t[circuit][t].append(m - self._mean(self._tq, t, self.DEFAULT_QUALI))
        for r in rows:
            self._dq[r["driver"]].append(float(r["quali"]))
            self._dp[r["driver"]].append(float(r["position"]))
        for t, qs in by_team.items():
            self._tq[t].append(float(np.mean(qs)))


def build_prequali_frame(frame: pd.DataFrame):
    """Add qualifying-form and track-history columns to build_frame()'s output (prior races only).

    Returns (frame, tracker); the tracker holds the state after the last race.
    """
    qt = QualiTrackTracker()
    parts = []
    for _, race in frame.groupby("race_order", sort=True):
        race = race.copy()
        circuit = past_circuit(race["Race"].iloc[0], race["Year"].iloc[0])
        feats = [qt.features(circuit, a, t) for a, t in zip(race["Abbreviation"], race["TeamName"])]
        for k in ("q_form5", "team_q_form5", "trk_q_resid_s", "trk_f_resid_s", "trk_team_q_resid_s", "trk_visits"):
            race[k] = [f[k] for f in feats]
        parts.append(race)
        qt.update_race(circuit, [{"driver": a, "team": t, "quali": q, "position": p}
                                 for a, t, q, p in zip(race["Abbreviation"], race["TeamName"],
                                                       race["QualiPosition"], race["Position"])])
    out = pd.concat(parts).reset_index(drop=True)
    out["stand_rank"] = out.groupby("race_id")["StandingPoints"].rank(ascending=False, method="min")
    return out, qt


def pre_feature_dict(form_tracker, quali_tracker, circuit, driver, team,
                     standing_points, rainfall, stand_rank, team_median) -> dict:
    """All pre-qualifying features for one driver, by name (single source of truth for serving)."""
    finish, points, win_rate = form_tracker.driver_features(driver)
    tf = form_tracker.team_form(team)
    d = {"driver_form_finish": finish, "driver_form_points": points, "driver_win_rate10": win_rate,
         "team_form_points": team_median if tf is None else tf,
         "StandingPoints": float(standing_points), "Rainfall": float(bool(rainfall)),
         "stand_rank": float(stand_rank)}
    d.update({k: v for k, v in quali_tracker.features(circuit, driver, team).items() if k != "trk_visits"})
    return d


def to_row(model, d: dict):
    """Pick the values a model needs, in the order it was trained on."""
    return [d[f] for f in model.features]


class LinearRegressor(LinearModel):
    """Same stored format as LinearModel, but returns a number (e.g. expected qualifying position)."""

    def predict(self, X) -> np.ndarray:
        z = self._z(np.atleast_2d(X))
        return z @ self.coef + self.intercept
