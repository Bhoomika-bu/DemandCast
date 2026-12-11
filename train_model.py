import pandas as pd
import json
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "02_Dataset" / "demand_data.csv"

data = pd.read_csv(DATA_PATH)
data["date"] = pd.to_datetime(data["date"])

data["day"] = data["date"].dt.day
data["month"] = data["date"].dt.month
data["day_of_week"] = data["date"].dt.dayofweek

features = [
    "promotion", "holiday", "inventory",
    "lag_1", "rolling_mean_7",
    "day", "month", "day_of_week"
]

X = data[features]
y = data["sales"]

X_train = X.iloc[:-30]
X_test = X.iloc[-30:]
y_train = y.iloc[:-30]
y_test = y.iloc[-30:]

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
wmape = (
    abs(y_test.values - predictions).sum()
    / abs(y_test.values).sum()
) * 100

metrics = {
    "MAE": float(mae),
    "RMSE": float(rmse),
    "WMAPE": float(wmape)
}

joblib.dump(model, BASE_DIR / "demand_model.pkl")

results = pd.DataFrame({
    "Actual_Sales": y_test.values,
    "Predicted_Sales": predictions
})

results.to_csv(BASE_DIR / "forecast_results.csv", index=False)

with open(BASE_DIR / "model_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("DemandCast model trained successfully!")
print("Model Evaluation:", metrics)