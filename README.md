# House Price Predictor (California)

[![CI](https://github.com/rishPhoneix/house-price-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/rishPhoneix/house-price-predictor/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rishPhoneix/house-price-predictor/blob/main/task1_ml_linear_regression.ipynb)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://house-price-predictor-w6dhp3vvgpkzpfsx7ztpxd.streamlit.app/)

Predicts California median house value from block-group features. It started as a scikit-learn `LinearRegression`
notebook (Task 1) and grew into a small full project: three models, a multi-tab web app, a REST API, a training
pipeline, tests, CI and Docker.

**Live demo:** https://house-price-predictor-w6dhp3vvgpkzpfsx7ztpxd.streamlit.app/
_(Free-tier apps sleep after inactivity. If it asks, click "Yes, get this app back up" and wait a moment.)_

## What the app does
| Tab | Features |
|---|---|
| **Predict** | Choose a model; city presets or custom coordinates; prediction with an **80% range**; a chart of **what moved the price**; a **nearby actual prices** map |
| **Compare models** | Test metrics side by side, plus every model's prediction for your current inputs |
| **Batch (CSV)** | Download a template, upload a CSV, get predictions and ranges back as a CSV; bad rows are skipped and reported, never fatal |
| **Model card** | Intended use, data, limits, metrics, training date and library versions |

### Map and accessibility
- **No clicking required.** Pick a city preset or type coordinates, so the map is never the only way to set a location.
- **Text alternative for everything on the map:** a one-sentence summary (for example "Among the 15 closest block groups... values range from $X to $Y") and a sortable table of the nearby blocks, which can be downloaded as CSV.
- **"Show map" switch** for screen readers and slow connections.
- **Works when map tiles are unreachable:** the street map uses an inline style so data points still draw if tiles fail, and a **Plain (no internet tiles)** background labels nearby cities instead. No API key or token is needed anywhere.
- Colour-blind-safe colours (Viridis for price; blue/orange for up/down effects), no information carried by colour alone, and a layout that fits phone screens.

## Models and results
Real results from the notebook (California Housing, 80/20 split, `random_state=42`), from the original run:

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Baseline LinearRegression | 0.533 (about $53,300) | 0.746 | 0.576 |
| LinearRegression + feature engineering | 0.491 | 0.676 | 0.652 |
| HistGradientBoosting | 0.310 | 0.464 | 0.836 |

Train R² 0.613 vs test R² 0.576: both low and close together, so the linear model **underfits**.

> **Numbers to refresh after your next run.** Two things changed since those figures were produced, so re-run once and update this table from `model/metrics.json`:
> 1. Cross-validation now uses **shuffled** folds (the data is ordered by location). The earlier unshuffled figure was 0.553 ± 0.062.
> 2. The feature engineering now learns its outlier caps on the training data only (previously it recomputed them on whatever data it was given, which differed between training, testing and single-row prediction). Scores should barely move, but they are not guaranteed identical.

Prediction ranges are built from out-of-fold errors on the training data only; `train.py` reports how often the range contained the truth on the untouched test set (target: 80%).

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py                  # trains all models; needs internet once to fetch the dataset
streamlit run app.py
```
`train.py` writes `model/models.pkl`, `model/metrics.json` and `model/reference_sample.csv` (a 2,500-row sample of the public dataset used for the nearby-prices map). Skipping it is fine: **if `models.pkl` is missing the app trains itself on first launch** (about 30 seconds), and if even that is impossible it falls back to the original `model/linear_regression.pkl` (baseline only) with a clear notice.

**Command line**
```bash
python predict.py --model gbm --MedInc 8.3 --HouseAge 41 --AveRooms 6.9 --AveBedrms 1.0 \
                  --Population 322 --AveOccup 2.5 --Latitude 37.88 --Longitude -122.23
```

**REST API**
```bash
pip install -r requirements-api.txt
uvicorn api:app --port 8000          # interactive docs at http://localhost:8000/docs
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"model":"gbm","explain":true,"MedInc":8.3,"HouseAge":41,"AveRooms":6.9,"AveBedrms":1.0,
       "Population":322,"AveOccup":2.5,"Latitude":37.88,"Longitude":-122.23}'
```
Endpoints: `GET /health`, `GET /models`, `POST /predict` (optional per-feature effects), `POST /predict/batch` (up to 1,000 rows). Inputs are validated and out-of-range values return HTTP 422.

**Docker** (not yet built or run by the author of this change, so treat as untested)
```bash
docker build -t house-price .
docker run -p 8501:8501 house-price                                                   # web app
docker run -p 8000:8000 house-price uvicorn api:app --host 0.0.0.0 --port 8000        # API
docker compose up --build                                                             # both
```

## Deployment (Streamlit Community Cloud)
Branch `main`, main file `app.py`, Python 3.12. No secrets, tokens or map keys are needed.
- `requirements.txt` pins `scikit-learn==1.6.1` and `streamlit==1.68.0`. Pickled models can break across scikit-learn versions: **train with the pinned version** (a venv from `requirements.txt`, not a newer Colab runtime). If a committed `models.pkl` cannot be loaded the app says so and retrains instead of crashing.
- If you commit `model/models.pkl`, also commit `model/reference_sample.csv`, or the map section will show a notice instead.
- Set `HPP_AUTO_TRAIN=0` to disable first-launch training, or `HPP_MODEL_DIR` to read models from another folder.

## Tests and CI
```bash
pip install -r requirements-dev.txt
pytest -q --cov=hpp
```
39 tests cover the library, batch validation, the API, the Streamlit app (headless), and the fallbacks (corrupt model file, legacy-only folder, training failure). Tests train on synthetic stand-in data so they need no network. GitHub Actions (`.github/workflows/ci.yml`) runs them on every push and pull request and checks that the app starts.

## Project structure
```
├── app.py                     # Streamlit app (4 tabs)
├── api.py                     # FastAPI service
├── predict.py                 # command-line predictor
├── train.py                   # trains all models, writes model/ artifacts
├── hpp/                       # shared library: spec, data, features, modeling, explain, geo, store, batch, pipeline
├── tests/                     # pytest suite
├── task1_ml_linear_regression.ipynb   # EDA, training, experiments, PDF report generation
├── task1_report.pdf           # 3-page report (generated by the notebook)
├── model/                     # linear_regression.pkl (+ models.pkl, metrics.json, reference_sample.csv after training)
├── figures/                   # plots saved by the notebook
├── scripts/make_screenshots.py
├── Dockerfile, docker-compose.yml, .github/workflows/ci.yml, .streamlit/config.toml
└── requirements*.txt
```

## Dataset
California Housing (built into scikit-learn): 20,640 block groups, 8 numeric features (1990 census). The target `MedHouseVal` is the median house value in units of $100,000, capped at about $500k.

| Feature | Meaning |
|---|---|
| MedInc | Median income (x $10,000) |
| HouseAge | Median house age |
| AveRooms / AveBedrms | Average rooms / bedrooms per household |
| Population | Block group population |
| AveOccup | Average household members |
| Latitude / Longitude | Location |

## Exploratory plots
| | |
|---|---|
| ![Correlations](figures/correlation.png) | ![House value by location](figures/geo.png) |
| ![Distributions](figures/distributions.png) | ![Model diagnostics](figures/model_diagnostics.png) |

App screenshots are not included yet: run `python scripts/make_screenshots.py` against the app **with real models** and add the images from `docs/` here.

## Model card
- **Intended use:** educational demo of a regression workflow. It estimates the *median* value of a census block group, not the price of any individual home.
- **Data limits:** 1990 prices, so not representative of today's market; the target is capped at $500k.
- **Known weaknesses:** linear models underfit and can output negative values (the app clips to $0 to $500,000 and warns); errors are larger for expensive areas; the prediction range has the same width everywhere; inputs far outside the typical ranges are unreliable (the app warns).
- **Explanations** swap one input at a time for the typical value. This is exact for the baseline linear model and an approximation for the others (effects need not sum to the total).

## Improvement ideas
Location features (distance to coast or city centres), spatial cross-validation, quantile regression for ranges that widen where the model is less certain, SHAP for the boosted model.
