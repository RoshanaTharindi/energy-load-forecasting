import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Predictions vs Actual
def plot_predictions(y_true, y_pred, title="Model Predictions", save_path=None, n_points=200):
    plt.figure(figsize=(12, 6))

    y_true_vals = y_true[:n_points] if isinstance(y_true, (list, np.ndarray)) else y_true.values[:n_points]
    y_pred_vals = y_pred[:n_points] if isinstance(y_pred, (list, np.ndarray)) else y_pred.values[:n_points]

    plt.plot(range(len(y_true_vals)), y_true_vals, label="Actual", linewidth=2)
    plt.plot(range(len(y_pred_vals)), y_pred_vals, label="Predicted", linestyle="--")

    plt.title(title)
    plt.xlabel("Time steps (hours)")
    plt.ylabel("Load Demand (kW)")
    plt.legend()
    plt.grid(True)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()



# Error distribution
def plot_error_distribution(y_true, y_pred, title="Error Distribution", save_path=None):
    errors = y_true - y_pred
    plt.figure(figsize=(8, 5))
    sns.histplot(errors, bins=30, kde=True, color="red")
    plt.title(title)
    plt.xlabel("Prediction Error (kW)")
    plt.ylabel("Frequency")

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

# Model comparison
def plot_model_comparison(metrics_list, save_path=None):
    
    df = pd.DataFrame(metrics_list)

    df = df[df["model"].str.lower() != "persistence"]

    if df.empty:
        print("[plot_model_comparison] No models to compare (after excluding Persistence).")
        return

    plt.figure(figsize=(10, 6))
    df.set_index("model")[["MAE", "RMSE", "MAPE"]].plot(kind="bar", figsize=(10, 6))
    plt.title("Model Comparison (Excluding Persistence Model)")
    plt.ylabel("Error Value")
    plt.grid(axis="y")

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"[plot_model_comparison] Plot saved at: {save_path}")

    plt.show()

