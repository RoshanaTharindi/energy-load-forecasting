import pandas as pd

TARGET_COL = "Load Demand (kW)"

# Extracts time-based features from the timestamp
def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    
    # Extracts the hour of the day (0-23)
    df["hour"] = df["timestamp"].dt.hour
    # Extracts the day of the week (0=Monday, 6=Sunday)
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    # Extracts the month (1-12)
    df["month"] = df["timestamp"].dt.month
    # Marks weekends as 1, weekdays as 0
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)  # Sat=5, Sun=6
    return df

# Creates lag features
def create_lag_features(df: pd.DataFrame, lags=[1, 24, 168]) -> pd.DataFrame:
    for lag in lags:
        df[f"lag_{lag}"] = df[TARGET_COL].shift(lag)
    return df

# Creates rolling mean and std features for different window sizes
def create_rolling_features(df: pd.DataFrame, windows=[3, 6, 24]) -> pd.DataFrame:
    for w in windows:
        df[f"rolling_mean_{w}"] = df[TARGET_COL].shift(1).rolling(window=w).mean()
        df[f"rolling_std_{w}"] = df[TARGET_COL].shift(1).rolling(window=w).std()
    return df

# Creates interaction terms between weather variables
def create_weather_interactions(df: pd.DataFrame) -> pd.DataFrame:
    #Temperature × Humidity (heat index effect)
    if "Temperature (°C)" in df.columns and "Humidity (%)" in df.columns:
        df["temp_humidity"] = df["Temperature (°C)"] * df["Humidity (%)"]
    return df

# Run all feature engineering steps in order
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = create_time_features(df)
    df = create_lag_features(df)
    df = create_rolling_features(df)
    df = create_weather_interactions(df)

    # Drop rows with NaN introduced by lag/rolling
    df = df.dropna().reset_index(drop=True)

    print(f"[features] Shape after feature engineering: {df.shape}")
    return df
