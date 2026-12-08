import numpy as np
import pandas as pd

FEATURES = [
    "yr", "holiday", "workingday", "temp", "atemp", "hum", "windspeed",
    "sin_hour", "cos_hour", "sin_month", "cos_month",
    "weekday_0", "weekday_1", "weekday_2", "weekday_3", "weekday_4", "weekday_5", "weekday_6",
    "season_1", "season_2", "season_3", "season_4",
    "weather_1", "weather_2", "weather_3", "weather_4",
    "rush_hour", "temp_hum",
]


def build_features(df):
    X = df[["yr", "holiday", "workingday", "temp", "atemp", "hum", "windspeed"]].copy()

    X["sin_hour"] = np.sin(2 * np.pi * df["hr"] / 24)
    X["cos_hour"] = np.cos(2 * np.pi * df["hr"] / 24)
    X["sin_month"] = np.sin(2 * np.pi * (df["mnth"] - 1) / 12)
    X["cos_month"] = np.cos(2 * np.pi * (df["mnth"] - 1) / 12)

    for i in range(7):
        X[f"weekday_{i}"] = (df["weekday"] == i).astype(int)
    for i in range(1, 5):
        X[f"season_{i}"] = (df["season"] == i).astype(int)
        X[f"weather_{i}"] = (df["weathersit"] == i).astype(int)

    rush = df["hr"].between(7, 9) | df["hr"].between(16, 19)
    X["rush_hour"] = ((df["workingday"] == 1) & rush).astype(int)
    X["temp_hum"] = df["temp"] * df["hum"]

    return X[FEATURES]
