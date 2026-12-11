import pandas as pd
import numpy as np
from pathlib import Path

np.random.seed(42)

dates = pd.date_range(start="2024-01-01", periods=730, freq="D")

data = pd.DataFrame({
    "date": dates,
    "promotion": np.random.randint(0, 2, 730),
    "holiday": np.random.randint(0, 2, 730)
})

trend = np.linspace(100, 180, 730)
weekly = 15 * np.sin(2 * np.pi * np.arange(730) / 7)
yearly = 20 * np.sin(2 * np.pi * np.arange(730) / 365)

data["sales"] = (
    trend + weekly + yearly
    + data["promotion"] * 25
    + data["holiday"] * 15
    + np.random.normal(0, 8, 730)
).round().clip(1)

data["inventory"] = np.random.randint(50, 300, 730)

data["lag_1"] = data["sales"].shift(1)
data["rolling_mean_7"] = data["sales"].rolling(7).mean()

data = data.dropna()

folder = Path(__file__).resolve().parent.parent / "02_Dataset"
folder.mkdir(exist_ok=True)

data.to_csv(folder / "demand_data.csv", index=False)

print("DemandCast dataset created successfully!")
print(data.head())