# Dashboard data export
# Run this cell at the END of the completed notebook, after final predictions and metrics exist.

from pathlib import Path
import json
import numpy as np
import pandas as pd

export_dir = Path("streamlit_data")
export_dir.mkdir(exist_ok=True)

# 1. Historical hourly data for the Demand Explorer
history_columns = [
    "timestamp_nz",
    "Demand (GWh)",
    "Generation (GWh)",
    "Price ($/MWh)",
    "Air temperature (dry bulb) [Deg C]",
    "Relative humidity [%]",
    "Speed [m/s]",
]
history_columns = [col for col in history_columns if col in df.columns]
historical_export = df[history_columns].copy()
historical_export.to_csv(export_dir / "historical_demand.csv", index=False)

# 2. Final 2025 predictions, aligned to the same complete test rows
final_columns = candidate_features + ["Demand (GWh)"]
test_aligned = (
    test_df.sort_values("timestamp_utc")
    [["timestamp_utc", "timestamp_nz", *final_columns]]
    .replace([np.inf, -np.inf], np.nan)
    .dropna(subset=final_columns)
    .reset_index(drop=True)
)

assert len(test_aligned) == len(y_test_final) == len(rf_predictions)
assert np.allclose(test_aligned["Demand (GWh)"].to_numpy(), y_test_final.to_numpy())

prediction_export = test_aligned[["timestamp_utc", "timestamp_nz"]].copy()
prediction_export["Actual demand (GWh)"] = y_test_final.to_numpy()

prediction_column_names = {
    "Linear Regression": "Predicted - Linear Regression (GWh)",
    "Decision Tree": "Predicted - Decision Tree (GWh)",
    "Random Forest": "Predicted - Random Forest (GWh)",
    "Stacking Regressor": "Predicted - Stacking Regressor (GWh)",
}
for model_name, output_column in prediction_column_names.items():
    prediction_export[output_column] = np.asarray(final_model_predictions[model_name])

baseline_columns = {
    "Persistence (1-hour)": "Baseline - Persistence (1-hour) (GWh)",
    "Daily Seasonal Naive (24-hour)": "Baseline - Daily Seasonal Naive (24-hour) (GWh)",
    "Weekly Seasonal Naive (168-hour)": "Baseline - Weekly Seasonal Naive (168-hour) (GWh)",
}
for source_column, output_column in baseline_columns.items():
    source_lag = {
        "Persistence (1-hour)": "demand_lag_1",
        "Daily Seasonal Naive (24-hour)": "demand_lag_24",
        "Weekly Seasonal Naive (168-hour)": "demand_lag_168",
    }[source_column]
    prediction_export[output_column] = test_aligned[source_lag].to_numpy()

prediction_export.to_csv(export_dir / "predictions_2025.csv", index=False)

# 3. Final 2025 evaluation metrics
final_comparison.to_csv(export_dir / "test_model_metrics.csv", index=False)

# 4. Sequential Forward Feature Selection path (1–17 predictors)
sffs_results_df.to_csv(export_dir / "feature_selection_path.csv", index=False)

# 5. Random Forest feature importance from the final fitted Random Forest
rf_importance_export = pd.DataFrame({
    "Feature": rf_features,
    "Importance": rf_final.feature_importances_,
}).sort_values("Importance", ascending=False)
rf_importance_export.to_csv(export_dir / "rf_feature_importance.csv", index=False)

# 6. Feature configurations used in the modelling experiments
feature_sets_export = {
    name: list(features)
    for name, features in model_feature_sets.items()
}
with open(export_dir / "feature_sets.json", "w", encoding="utf-8") as f:
    json.dump(feature_sets_export, f, indent=2)

print("Dashboard data exported to:", export_dir.resolve())
for path in sorted(export_dir.iterdir()):
    if path.is_file():
        print(f"{path.name}: {path.stat().st_size / 1024:.1f} KB")
