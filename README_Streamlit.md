# CNI Electricity Demand Analytics – Streamlit App

Interactive companion application for the Central North Island (CNI) hourly electricity-demand forecasting project.

## Pages

1. **Demand Explorer** – select one or more years (2021–2025) or a custom date range; inspect hourly demand, daily total energy, monthly average hourly demand, seasonal profiles, local-clock-hour profiles, and weekday/weekend patterns. The system and weather indicator panel supports hourly, daily and monthly views with aggregation appropriate to each variable.
2. **Forecast Performance** – switch between Linear Regression, Decision Tree, Random Forest, Stacking and three simple benchmarks. Select any date range in the 2025 test period, including a single day. The dashboard recalculates metrics for the selected hourly observations and allows the main actual-versus-predicted chart to be displayed hourly, as daily totals or as monthly average hourly demand.
3. **Feature Explorer** – inspect the 1–17 Sequential Forward Feature Selection path, predictor descriptions, individual Random Forest importance and grouped importance for cyclical feature pairs (hour, weekday and month).

The app reads exported CSV/JSON files. It does not retrain models when a user changes a dashboard control. This keeps interactions fast and avoids using the 2025 test set for further model tuning.

## 1. Export the notebook data

1. Open the completed Jupyter notebook and run it from the first cell to the last.
2. Add the code from `notebook_export_cell.py` as a new code cell at the end of the notebook.
3. Run that cell. It creates a `streamlit_data/` folder containing:
   - `historical_demand.csv`
   - `predictions_2025.csv`
   - `test_model_metrics.csv`
   - `feature_selection_path.csv`
   - `rf_feature_importance.csv`
   - `feature_sets.json`
4. Copy the generated `streamlit_data/` folder into this application folder, alongside `streamlit_app.py`.

The export cell uses notebook variables created by the final model-evaluation section. It must be run in that notebook kernel, not as a standalone terminal script.

## 2. Install dependencies

From this project directory, run:

```powershell
python -m pip install -r requirements.txt
```

## 3. Run the app

```powershell
python -m streamlit run streamlit_app.py
```

Streamlit will print a local URL (normally `http://localhost:8501`) and open the application in your browser.

## Important interpretation notes

- The 2025 Forecast Performance page displays final held-out test predictions. Date filtering recalculates metrics on the selected hourly observations. R² can be unstable for very short date ranges, such as a single day; interpret MAE and RMSE alongside the graph.
- When the main forecast chart is displayed as daily totals or monthly averages, the metric cards and residual diagnostics remain calculated from the underlying hourly observations.
- Generation is summed for daily and monthly totals. Price and weather measurements are averaged when displayed at daily or monthly frequency. Monthly average hourly generation is also available as a separate option.
- The feature-selection path comes from Sequential Forward Feature Selection using Linear Regression on the 2024 validation period. It does not represent a newly trained Random Forest for each slider value.
- Random Forest feature importance is impurity-based and describes how the fitted model used predictors to reduce prediction error at tree splits; it does not establish causality. Grouped cyclical importance adds the sine and cosine importance scores for hour, weekday and month.
- The 2024 validation period informed feature selection and model choices. The 2025 period was reserved for final testing.
- The application is an analytical research prototype, not a live operational forecasting service. Availability timing for lagged weather, generation and wholesale-price predictors should be verified before operational claims are made.
- The original NIWA weather files and generated dashboard data are kept locally and are not included in this public repository in accordance with the applicable data-use and redistribution conditions.
