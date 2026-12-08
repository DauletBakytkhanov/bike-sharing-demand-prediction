import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from features import FEATURES, build_features

MODEL_PATH = Path(__file__).parent.parent / "reports" / "best_bike_demand_model.joblib"

SEASONS = {1: "Winter", 2: "Spring", 3: "Summer", 4: "Fall"}
WEATHER = {1: "Clear", 2: "Mist / cloudy", 3: "Light rain / snow", 4: "Heavy rain / snow"}

st.set_page_config(page_title="Bike Demand Forecast", page_icon="🚲", layout="wide")


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    explainer = shap.TreeExplainer(model.named_steps["model"])
    return model, explainer


model, explainer = load_model()
base_value = float(np.ravel(explainer.expected_value)[0])

st.title("Hourly Bike-Sharing Demand Forecast")
st.caption("Team 25 · XGBoost + SHAP")

st.sidebar.header("Input")
date = st.sidebar.date_input("Date", datetime.date(2012, 6, 15))
hour = st.sidebar.slider("Hour", 0, 23, 8)
holiday = st.sidebar.checkbox("Holiday")
season = st.sidebar.selectbox("Season", list(SEASONS), index=1, format_func=SEASONS.get)
weather = st.sidebar.selectbox("Weather", list(WEATHER), format_func=WEATHER.get)
temp = st.sidebar.slider("Temperature, °C", -8, 39, 22)
atemp = st.sidebar.slider("Feels like, °C", -16, 50, 22)
hum = st.sidebar.slider("Humidity, %", 0, 100, 55)
wind = st.sidebar.slider("Wind speed, km/h", 0, 67, 10)

weekday = (date.weekday() + 1) % 7
workingday = int(weekday not in (0, 6) and not holiday)

row = pd.DataFrame([{
    "yr": int(date.year >= 2012),
    "mnth": date.month,
    "hr": hour,
    "holiday": int(holiday),
    "weekday": weekday,
    "workingday": workingday,
    "weathersit": weather,
    "season": season,
    "temp": temp / 41,
    "atemp": atemp / 50,
    "hum": hum / 100,
    "windspeed": wind / 67,
}])
X = build_features(row)

pred = max(float(model.predict(X)[0]), 0)

col1, col2, col3 = st.columns(3)
col1.metric("Predicted rentals", f"{pred:.0f} bikes/hour")
col2.metric("Average hour", f"{base_value:.0f} bikes/hour")
col3.metric("Rush hour", "Yes" if X["rush_hour"].iloc[0] == 1 else "No")

st.subheader("SHAP explanation")

X_scaled = model.named_steps["preprocessor"].transform(X)
shap_values = explainer.shap_values(X_scaled)[0]

explanation = shap.Explanation(
    values=shap_values,
    base_values=base_value,
    data=X.iloc[0].values,
    feature_names=FEATURES,
)
fig = plt.figure()
shap.plots.waterfall(explanation, max_display=12, show=False)
st.pyplot(fig, clear_figure=True)

top3 = pd.Series(shap_values, index=FEATURES).sort_values(key=abs, ascending=False).head(3)
parts = [f"{name} ({value:+.0f})" for name, value in top3.items()]
st.write(f"Top factors compared to an average hour ({base_value:.0f} bikes): " + ", ".join(parts))

with st.expander("About the model"):
    st.write(
        "XGBoost (700 trees, max_depth 7, learning_rate 0.05) trained on the UCI Bike Sharing "
        "dataset (Washington D.C., 2011-2012). Test RMSE 37.38, R² 0.956."
    )
