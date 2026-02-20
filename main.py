from src.data_loader import load_data
from src.data_preprocessor import handle_missing_values, remove_duplicates, treat_outliers
from src.eda import (
    summary_statistics,
    plot_load_distribution,
    plot_time_series,
    boxplots_by_time,
    correlation_analysis,
    correlation_heatmap,
    anova_test,
    kruskal_test
)
from src.features import engineer_features
from src.train_test_splitter import train_test_split
from src.models import (
    persistence_model,
    train_linear_regression,
    train_random_forest,
    train_xgboost,
)
from src.evaluation import (
    plot_predictions,
    plot_error_distribution,
    plot_model_comparison
)


def main():
    # Step 1: Load data
    df = load_data("data/load_forecasting_dataset_corrected.csv")

    # Step 2: Data Preprocessing
    df = handle_missing_values(df)
    df = remove_duplicates(df)
    df = treat_outliers(df, "Load Demand (kW)")

    # Step 3: EDA
    summary_statistics(df)
    
    plot_load_distribution(df, save_path="outputs/plots/load_distribution.png")
    plot_time_series(df, save_path="outputs/plots/time_series.png")
    boxplots_by_time(df, save_path="outputs/plots/boxplots.png")
    correlation_analysis(df)
    correlation_heatmap(df, save_path="outputs/plots/correlation_heatmap.png")

    anova_test(df, "day_of_week")
    anova_test(df, "month")
    kruskal_test(df, "hour")

    # Step 4: Feature Engineering
    df = engineer_features(df)

    # Step 5: Train-Test Split
    train, test = train_test_split(df, train_ratio=0.8)

    # Step 6: Modeling
    model_results = []

    # Persistence
    metrics_persistence, y_true_p, y_pred_p = persistence_model(test)
    model_results.append((metrics_persistence, y_true_p, y_pred_p))

    # Feature list
    features = [
        "hour", "day_of_week", "month", "is_weekend",
        "lag_1", "lag_24", "lag_168",
        "rolling_mean_3", "rolling_mean_6", "rolling_mean_24",
        "rolling_std_3", "rolling_std_6", "rolling_std_24",
        "Temperature (°C)", "Humidity (%)", "Wind Speed (m/s)",
        "Rainfall (mm)", "Solar Irradiance (W/m²)"
    ]
    features = [f for f in features if f in train.columns]

    # Linear Regression
    _, metrics_lr, y_test_lr, y_pred_lr = train_linear_regression(train, test, features)
    model_results.append((metrics_lr, y_test_lr, y_pred_lr))

    # Random Forest
    _, metrics_rf, y_test_rf, y_pred_rf = train_random_forest(train, test, features)
    model_results.append((metrics_rf, y_test_rf, y_pred_rf))

    # XGBoost
    _, metrics_xgb, y_test_xgb, y_pred_xgb = train_xgboost(train, test, features)
    model_results.append((metrics_xgb, y_test_xgb, y_pred_xgb))

    # Step 7: Evaluation
    for metrics, y_true, y_pred in model_results:
        plot_predictions(
            y_true, y_pred,
            title=f"{metrics['model']} Predictions",
            save_path=f"outputs/plots/{metrics['model'].lower().replace(' ', '_')}_predictions.png"
        )
        plot_error_distribution(
            y_true, y_pred,
            title=f"{metrics['model']} Error Distribution",
            save_path=f"outputs/plots/{metrics['model'].lower().replace(' ', '_')}_errors.png"
        )

    metrics_only = [m for m, _, _ in model_results]
    plot_model_comparison(metrics_only, save_path="outputs/plots/model_comparison.png")


if __name__ == "__main__":
    main()
