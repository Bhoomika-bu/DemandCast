import streamlit as st
import pandas as pd
import joblib
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "02_Dataset" / "demand_data.csv"

st.set_page_config(
    page_title="DemandCast",
    page_icon="📈",
    layout="wide"
)

st.title("📈 DemandCast")
st.subheader("AI-Based Demand Forecasting & Inventory Intelligence")

data = pd.read_csv(DATA_PATH)
data["date"] = pd.to_datetime(data["date"])

model = joblib.load(BASE_DIR / "demand_model.pkl")

with open(BASE_DIR / "model_metrics.json") as file:
    metrics = json.load(file)

st.write(
    "Forecast product demand using historical sales, "
    "promotions, holidays and inventory information."
)

st.header("Historical Sales Overview")

st.line_chart(
    data.set_index("date")["sales"].tail(90)
)

st.header("Model Performance")

c1, c2, c3 = st.columns(3)
c1.metric("MAE", f"{metrics['MAE']:.2f}")
c2.metric("RMSE", f"{metrics['RMSE']:.2f}")
c3.metric("WMAPE", f"{metrics['WMAPE']:.2f}%")

st.header("Generate Future Demand Forecast")

col1, col2 = st.columns(2)

with col1:
    days = st.selectbox("Forecast Period", [7, 14, 30])
    promotion = st.selectbox("Promotion Planned?", [0, 1])

with col2:
    holiday = st.selectbox("Holiday?", [0, 1])
    inventory = st.number_input(
        "Available Inventory",
        min_value=1,
        value=100
    )

if st.button("Generate Forecast"):
    history = data["sales"].astype(float).tolist()
    last_date = data["date"].max()
    forecast_data = []

    for i in range(1, days + 1):
        future_date = last_date + pd.Timedelta(days=i)

        input_data = pd.DataFrame([{
            "promotion": promotion,
            "holiday": holiday,
            "inventory": inventory,
            "lag_1": history[-1],
            "rolling_mean_7": sum(history[-7:]) / 7,
            "day": future_date.day,
            "month": future_date.month,
            "day_of_week": future_date.dayofweek
        }])

        prediction = max(0, float(model.predict(input_data)[0]))
        history.append(prediction)

        forecast_data.append({
            "Date": future_date,
            "Predicted Demand": round(prediction, 2)
        })

    forecast_df = pd.DataFrame(forecast_data)

    st.success("Demand forecast generated successfully!")

    st.dataframe(forecast_df, use_container_width=True)

    st.subheader("Future Demand Chart")
    st.line_chart(
        forecast_df.set_index("Date")["Predicted Demand"]
    )

    st.download_button(
        "Download Forecast CSV",
        forecast_df.to_csv(index=False),
        file_name="demand_forecast.csv",
        mime="text/csv"
    )

st.caption("DemandCast - Demand Forecasting Prototype")