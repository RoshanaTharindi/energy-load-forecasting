import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor


# -------------------------
# Evaluation Utility
# -------------------------

# Evaluate model performance using MAE, RMSE, MAPE
def evaluate_model(y_true, y_pred, model_name="Model"):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

    print(f"[{model_name}] MAE: {mae:.2f}, RMSE: {rmse:.2f}, MAPE: {mape:.2f}%")
    return {"model": model_name, "MAE": mae, "RMSE": rmse, "MAPE": mape}


# -------------------------
# Baseline: Persistence
# -------------------------
def persistence_model(test_df: pd.DataFrame, target_col="Load Demand (kW)"):
    y_true = test_df[target_col].values
    y_pred = test_df["lag_1"].values
    return evaluate_model(y_true, y_pred, model_name="Persistence"), y_true, y_pred


# -------------------------
# Linear Regression
# -------------------------
def train_linear_regression(train_df, test_df, features, target_col="Load Demand (kW)"):
    X_train, y_train = train_df[features], train_df[target_col]
    X_test, y_test = test_df[features], test_df[target_col]

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = evaluate_model(y_test, y_pred, model_name="Linear Regression")
    return model, metrics, y_test, y_pred


# -------------------------
# Random Forest
# -------------------------
def train_random_forest(train_df, test_df, features, target_col="Load Demand (kW)"):
    X_train, y_train = train_df[features], train_df[target_col]
    X_test, y_test = test_df[features], test_df[target_col]

    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = evaluate_model(y_test, y_pred, model_name="Random Forest")
    return model, metrics, y_test, y_pred


# -------------------------
# XGBoost
# -------------------------
def train_xgboost(train_df, test_df, features, target_col="Load Demand (kW)"):
    X_train, y_train = train_df[features], train_df[target_col]
    X_test, y_test = test_df[features], test_df[target_col]

    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = evaluate_model(y_test, y_pred, model_name="XGBoost")
    return model, metrics, y_test, y_pred
