# ApexPredict

**An F1 race winner predictor.** ApexPredict estimates each driver's chance of winning the next Formula 1 Grand Prix, explains the estimate, and lets you test "what if" scenarios. The models are simple, transparent regressions trained on 2019–2026 races and kept current with live 2027 results.

**Live app:** https://apexpredict-app-fronte.vercel.app
**API:** https://apexpredict-app.onrender.com/docs  *(free tier, the first request can take about 30 seconds to wake the server)*

---

## What it does

| Tab / feature | What you get |
|---|---|
| **Next race** | One click predicts the upcoming Grand Prix for the whole grid. It pulls the calendar, qualifying results, standings and a weather forecast automatically. Before qualifying it shows a **pre-qualifying forecast** (recent form, recent qualifying and past results at that track) plus a predicted qualifying order; once qualifying results exist it switches to the sharper post-qualifying prediction automatically. |
| **Custom scenario** | Pick any race, driver and conditions, then see the win probability and a chart of which factors pushed it up or down. |
| **Head-to-head** | Compare two drivers on the same grid and conditions. |
| **Race simulator** | Win probability for every car on an editable grid. Probabilities add up to 100% across the field. |
| **Season projection** | Monte Carlo simulation of the remaining races, giving projected points, a likely range and title odds. |
| **Backtest** | The model trained on 2019–2025, then asked to pick every 2026 winner, shown race by race next to the "pick the pole sitter" baseline. |

## How it works

1. **Data.** Race results, grid and qualifying positions, rain flag and championship points for 2019–2026 (175 races, 3,541 driver entries). 2019–2025 was collected with [FastF1](https://docs.fastf1.dev/); 2026 comes from [f1db](https://github.com/f1db/f1db), with weather from [TracingInsights](https://github.com/TracingInsights).
2. **Features (10).** Grid position, qualifying position, on pole, on front row, championship points before the race, the driver's average finish and points over the last 5 races, the driver's win rate over the last 10, the team's average points over the last 5, and a wet-race flag. Every "recent form" feature uses **only earlier races**.
3. **Model.** Logistic regression on standardised features. Predictions are normalised within each race so the field adds up to 100%. This is the **post-qualifying** model, used once the real grid is known.
4. **Pre-qualifying models.** Before qualifying there is no grid, so two further models use only information that exists beforehand: a logistic regression for the race winner and a ridge regression for the expected qualifying position. Their inputs add the driver's and team's recent qualifying form and **circuit history** (how a driver and team performed at that circuit compared with their own form going in, shrunk towards zero when there are few visits). Renamed circuits such as Brazil / São Paulo are merged so their history is not split, and races that moved track (the Spanish GP to Madrid, the 2026 Bahrain GP to Sepang) are kept apart.
5. **Explanations.** For a linear model, each feature's contribution to the log-odds is exact (coefficient × standardised value), so the "What drove this prediction" chart adds up to the prediction.
6. **Live form.** The backend rebuilds the recent-form state from the CSV and then applies every 2027 race result from the [Jolpica F1 API](https://github.com/jolpica/jolpica-f1), cached for six hours. If the API is unreachable it falls back to end-of-2026 form.
7. **Shared feature code.** `features.py` is used by both the training script and the live API, so a feature can never be calculated one way in training and another way in production.

## Results

Evaluated honestly: for each test season the model is trained **only on earlier seasons**, then scored per race (did it rank the winner first, and how much probability did it give the real winner?).

**Held-out seasons 2022–2025 (92 races)**

| | Winner picked | Race log loss (lower is better) | Brier score |
|---|---|---|---|
| Always pick the pole sitter | 55.4% | n/a | n/a |
| Version 1 (XGBoost + SMOTE, driver/team/circuit IDs) | 48.9% | 1.637 | 0.035 |
| **Version 2 (this repo)** | **58.7%** | **1.129** | **0.027** |

A random guess among 20 drivers scores a race log loss of about 3.0.

With 2026 added, over **2022–2026 (115 races)** version 2 picks 60.0% of winners (pole sitter 57.4%), with log loss 1.119 and Brier 0.027.

**Calibration (held-out):** when the model says about 53%, the driver wins about 60% of the time; when it says about 76%, about 86%. It over-predicts in the 2–5% range.

**2026 backtest (23 races, new regulations, model trained on 2019–2025 only):**

| | Winners picked | Race log loss |
|---|---|---|
| After qualifying | 15 / 23 (pole sitter: 15 / 23), winner in top 3: 21 / 23 | 1.077 |
| Before qualifying | 6 / 23 (championship leader: 10 / 23) | 1.912 |

**2025 backtest (24 races):** the model picked 14 winners (58.3%), the pole sitter won 16 (66.7%), and the winner was inside the model's top three in all 24.

**Before qualifying (2022–2026, 115 unseen races):**

| | Result |
|---|---|
| Race winner forecast | 44.3% picked (championship leader: 48.7%), race log loss 1.541 |
| After qualifying, for comparison | 60.0% picked, race log loss 1.119 |
| Qualifying order forecast | average error 3.16 positions, rank correlation 0.723, top-3 overlap 56.5% |

Qualifying is the most informative single input, so forecasts made before it are much less certain, and the app says so. Circuit history adds very little (about two earlier visits per driver per circuit): log loss improved only from 1.460 to 1.451 in testing on 2022–2025. Predicting the grid first and feeding it into the race model was worse than forecasting the race directly, so the app does not do that.

**How to read this.** Pole position is a very strong predictor, and with 24 races one race moves a hit rate by about 4 points. As a single "pick the winner" the model roughly matches the pole sitter. What it adds is a calibrated probability for every driver, which is where the improvement in log loss comes from.

### Version history

Version 1 reported **96.4% test accuracy**, which was misleading: only 5% of entries are winners, so predicting "nobody wins" scores 95%. The random row-level split also put rows from the same race in both train and test. When rebuilt with season-held-out evaluation, version 1 picked the winner less often than the pole sitter. Version 2 replaces it with recent-form features, drops the label-encoded IDs, removes SMOTE, and uses a simpler model that is better calibrated.

## Limitations

- About 115 test races is a small sample.
- Championship points in the training data count Grands Prix only, while the live app uses official standings, which include sprints. On the 2026 backtest this changed log loss by 0.002. Differences of a few points in winner accuracy are within noise.
- The post-qualifying model does not use the circuit, temperatures, tyre strategy, penalties or safety cars (only the wet-race flag comes from conditions). Circuit history appears only in the pre-qualifying models.
- New drivers get neutral "rookie" form until they have results, and a new team uses the median team form.
- Before qualifying, the forecast is much less certain than after it, and the predicted qualifying order is typically about three places off.
- Predictions are statistical estimates, not guarantees.

## API

| Endpoint | Purpose |
|---|---|
| `GET /health`, `GET /meta` | Health check, lists of drivers, teams, circuits and seasons |
| `POST /predict` | Win probability for one driver |
| `POST /explain` | Probability plus per-feature contributions |
| `POST /compare` | Two drivers on the same grid |
| `GET /grid/{season}` | Default grid with live standings |
| `POST /simulate` | Normalised win probabilities for a full grid (real qualifying grid) |
| `POST /forecast` | Pre-qualifying win chances and expected qualifying order for a full grid |
| `POST /season-projection` | Monte Carlo season projection |
| `GET /season/{year}/drivers`, `/constructors` | Season analytics |
| `GET /model/importance`, `/model/shap`, `/model/metrics` | Model details |

Interactive docs are at `/docs` on the API.

## Run it locally

```bash
git clone https://github.com/Milind2805/ApexPredict.git
cd ApexPredict

# Backend
cd backend
pip install -r requirements.txt
uvicorn main:app --reload          # http://127.0.0.1:8000

# Frontend (second terminal): open frontend/index.html with Live Server,
# and set the API constant near the top of the script to http://127.0.0.1:8000
```

**Retrain the model** (needs scikit-learn; not required to run the app):

```bash
cd backend
pip install scikit-learn
python train_v2.py data/f1_multiyear.csv data
```

This writes `model_v2.json`, the importance and SHAP files, and `model_metrics.json`, and prints the held-out results.

**Retrain the pre-qualifying models:**

```bash
cd backend
python train_prequali.py data/f1_multiyear.csv data
```

This writes `model_prequali.json`, `model_quali.json` and `prequali_metrics.json`, prints the held-out results, and checks that the live-serving features match training exactly.

**Compare models on unseen seasons** (needs scikit-learn, xgboost and imbalanced-learn):

```bash
python model_experiment.py backend/data/f1_multiyear.csv
```

**Regenerate the Backtest tab** (run from the project root, needs scikit-learn):

```bash
python training/backtest_data.py          # latest season in the CSV, or pass a year
```

**Add a finished season** (run the backtest for the new season before retraining the app's models):

```bash
git clone --depth 1 https://github.com/f1db/f1db ../f1db
git clone --depth 1 https://github.com/TracingInsights/2027 ../ti2027
pip install pyyaml
python training/add_season.py 2027 ../f1db ../ti2027
python training/backtest_data.py 2027
cd backend
python train_v2.py data/f1_multiyear.csv data
python train_prequali.py data/f1_multiyear.csv data
```

Then add the new grid to `backend/data/default_grids.json` and set `SEASON` in `frontend/index.html`.

## Project structure

```
backend/
  main.py          FastAPI routes
  core.py          prediction, simulation, season projection, live form
  features.py      shared feature engineering and the small linear model
  train_v2.py      held-out evaluation and final training (post-qualifying model)
  train_prequali.py  training for the pre-qualifying race and qualifying models
  data/            model_v2.json, model_prequali.json, model_quali.json, f1_multiyear.csv, default_grids.json, metrics and importance files
frontend/
  index.html       the whole UI (vanilla JavaScript)
  backtest.json    2025 backtest results
training/
  add_season.py    appends a finished season to the CSV
  backtest_data.py regenerates backtest.json
  ...              earlier experiments
```

## Tech stack

Python, FastAPI, pandas, NumPy, scikit-learn (training only), vanilla JavaScript, deployed on Render (API) and Vercel (frontend).

## Data sources and credits

- [FastF1](https://docs.fastf1.dev/) for historical race and qualifying data
- [Jolpica F1 API](https://github.com/jolpica/jolpica-f1) (Ergast-compatible) for the live calendar, results and standings
- [Open-Meteo](https://open-meteo.com/) for race-day weather forecasts

Built by [Milind Kumar Singh](https://github.com/Milind2805).
