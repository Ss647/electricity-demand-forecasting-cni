# Hourly Electricity Demand Forecasting in New Zealand's Central North Island

An hourly electricity-demand forecasting project for the Central North Island (CNI), New Zealand. The project combines Electricity Authority (EA) electricity-market data with weather observations from NIWA and compares statistical and machine-learning forecasting approaches.

> **Project status:** Model development and the 2025 held-out test evaluation are complete. A companion Streamlit application provides interactive exploration of the exported results.

## Project overview

Electricity demand varies with historical consumption, time of day, day of week, season, weather conditions and electricity-system activity. This project investigates how accurately hourly CNI electricity demand can be forecast one hour ahead using historical demand, temporal, weather and electricity-market predictors.

The workflow includes data preparation and integration, exploratory data analysis, feature engineering, sequential feature selection, chronological model validation, hyperparameter tuning, final test evaluation and an interactive Streamlit application.

## Study details

| Item | Description |
|---|---|
| Region | Central North Island (CNI), New Zealand |
| Study period | January 2021 – December 2025 |
| Original electricity resolution | Half-hourly |
| Weather resolution | Hourly |
| Modelling resolution | Hourly |
| Weather station | Taupō Airport (TAUPO AERO AWS) |
| Forecasting setup | Rolling one-hour-ahead modelling experiment |

## Data sources

### Electricity data — Electricity Authority (EA)

Electricity demand, generation and wholesale electricity price data were obtained for the CNI region. The original half-hourly electricity observations were processed and aggregated to hourly resolution to align with the weather observations.

Source: [Electricity Authority](https://www.ea.govt.nz/) and its electricity market information resources.

### Weather data — NIWA

The weather variables used in the modelling were obtained from two NIWA station data files for Taupō Airport:

- **ScreenObservations.csv:** air temperature (dry bulb) and relative humidity.
- **Wind.csv:** wind speed.

The project did **not** use `Rain.csv` or `Temperature.csv` as separate input files. The air-temperature and humidity predictors came from the screen-observation data.

Source and access information: [NIWA / Earth Sciences New Zealand climate data](https://niwa.co.nz/climate-and-weather/climate-data/national-climate-database/climate-station-dailyhourly-data).

The original NIWA files are not included in this repository. Users should obtain the relevant station data directly and follow the licence or data-access terms applicable to their download. See [`data/README.md`](data/README.md) before redistributing raw or processed weather observations.

## Methodology

### Data preparation and feature engineering

- Align electricity and weather records using timestamps, using UTC for the integration key and New Zealand local time for calendar interpretation.
- Aggregate half-hourly electricity data to hourly resolution.
- Create temporal predictors, including cyclical encodings for hour, weekday and month, weekend and public-holiday indicators.
- Create lagged predictors for demand, weather, generation and wholesale electricity price.
- Retain missing target observations as missing rather than imputing the target; modelling datasets use consistent complete-case rows.

The weather variables used as forecasting predictors were created from the original non-interpolated observation series and shifted to prior-hour values. The actual publication/availability timing of each lagged input remains an operational consideration and should be verified before deployment claims are made.

### Candidate feature configurations

Three feature configurations were compared:

| Configuration | Number of predictors | Description |
|---|---:|---|
| Model A – Core | 7 | Historical-demand and core temporal predictors |
| Model B – Selected | 14 | Predictors selected through Sequential Forward Feature Selection |
| Model C – All features | 17 | All candidate predictors |

Sequential Forward Feature Selection used Linear Regression and the 2021–2023 training period with 2024 validation. Random Forest feature importance is a separate model-based measure; it should not be interpreted as causal influence.

### Models and benchmarks

The project compares:

- Persistence (one-hour) benchmark
- Daily seasonal-naive (24-hour) benchmark
- Weekly seasonal-naive (168-hour) benchmark
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Stacking Regressor

Decision Tree and Random Forest hyperparameters were tuned using `GridSearchCV` with chronological `TimeSeriesSplit` cross-validation.

### Chronological evaluation

| Dataset | Period | Purpose |
|---|---|---|
| Initial training | 2021–2023 | Feature selection and model development |
| Validation | 2024 | Feature/model comparison and hyperparameter selection |
| Final training | 2021–2024 | Retrain selected models |
| Final test | 2025 | Held-out final evaluation |

The 2025 test period was not used for feature selection or hyperparameter tuning.

## Final 2025 test results

The best-performing model in the final test comparison was Random Forest using all 17 candidate features.

| Model | Feature configuration | Test R² | Test MAE (GWh) | Test RMSE (GWh) |
|---|---|---:|---:|---:|
| Random Forest | All features (17) | **0.993318** | **0.009861** | **0.013885** |
| Stacking Regressor | All features (17) | 0.993158 | 0.010077 | 0.014051 |
| Decision Tree | Core (7) | 0.986821 | 0.013754 | 0.019500 |
| Linear Regression | Selected (14) | 0.958884 | 0.025305 | 0.034443 |

The models outperformed the simple persistence and seasonal-naive benchmarks on the 2025 test observations. These scores describe performance on this specific regional dataset and test period; they do not by themselves establish operational readiness or performance in other regions.

## Streamlit application

The companion Streamlit application contains three pages:

1. **Demand Explorer** — explore 2021–2025 demand by selected years or date range, at hourly, daily-total or monthly-average frequency; compare seasonal, local-clock-hour and weekday/weekend profiles; inspect electricity-system and weather indicators.
2. **Forecast Performance** — select a model or benchmark and a date range within the 2025 test period; view recalculated metrics, actual-versus-predicted demand and prediction-error diagnostics.
3. **Feature Explorer** — inspect the Sequential Forward Feature Selection path, predictor descriptions and individual or grouped Random Forest feature importance.

The app reads prepared CSV/JSON exports and does not retrain the models when dashboard controls are changed. The predictor-count control explores the saved feature-selection results; it does not train a new model for every slider position.

## Repository contents

```text
.
├── README.md
├── requirements.txt
├── streamlit_app.py
├── notebook_export_cell.py
├── notebooks/
│   └── electricity_demand_forecasting.ipynb
├── streamlit_data/          # generated locally; not included in the public repository
└── data/
    └── README.md
```
The dashboard data files are generated locally by running the notebook export script. They are not included in this repository because they contain processed data derived from NIWA weather observations, which are subject to data-use and redistribution conditions.

## Run the project locally

### 1. Prepare the source data

Obtain the CNI electricity data from the EA and the Taupō Airport screen-observation and wind data from NIWA, following the relevant access and reuse conditions. Place the files in the locations expected by the notebook or update the notebook paths accordingly.

### 2. Run the notebook

Open the Jupyter notebook in `notebooks/` and execute the cells in order. The notebook performs data preparation, EDA, feature engineering, model selection, model training and final evaluation.

### 3. Export dashboard data

Run the dashboard export code from `notebook_export_cell.py` in a new cell at the end of the completed notebook, in the same active kernel. It creates the `streamlit_data/` folder containing the six CSV/JSON files required by the application.

### 4. Install packages

From the repository root, run:

```bash
python -m pip install -r requirements.txt
```

### 5. Launch Streamlit

```bash
python -m streamlit run streamlit_app.py
```

Streamlit will display a local address, normally `http://localhost:8501`.

## Evaluation metrics

- **R²:** proportion of variation in the target explained by the model on the evaluation sample.
- **MAE:** average absolute prediction error, in GWh.
- **MSE:** average squared prediction error, in GWh².
- **RMSE:** square root of MSE, in GWh; larger errors receive more weight than under MAE.


## Live Interactive Dashboard

Explore the interactive dashboard:

[Open the CNI Electricity Demand Dashboard](https://electricity-demand-forecasting-cni-hse3lrrnzgfkgyxegm4yvc.streamlit.app/)

The dashboard allows users to explore historical electricity demand, compare forecasting models, and investigate feature selection and model performance.


## Limitations and future work

- Taupō Airport is one representative weather station and may not describe weather variation across the entire CNI region.
- Complete-case modelling excludes observations with missing required values.
- The availability/publication timing of lagged weather, generation and final wholesale-price data must be checked against the intended forecast issue time.
- Weekly and daily seasonal-naive lags are elapsed UTC-hour lags and do not always correspond to the same local clock hour across daylight-saving transitions.
- The study covers one region and a rolling one-hour-ahead forecasting setup.

Future work could incorporate additional weather stations and regions, test longer forecasting horizons, assess peak-demand errors, improve model interpretability and establish a real-time pipeline using only information demonstrably available at forecast time.

## Acknowledgements

Electricity data are attributed to the Electricity Authority of New Zealand. Weather observations are attributed to NIWA / Earth Sciences New Zealand, Taupō Airport (TAUPO AERO AWS). Please retain the relevant source acknowledgements and licence notices when using or discussing these data.
