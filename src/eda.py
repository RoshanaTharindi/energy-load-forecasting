import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, f_oneway, kruskal

TARGET_COL = "Load Demand (kW)"


# -----------------------------
# Utility
# -----------------------------
def _save_and_show(save_path):
    """Helper: save to file (if given) AND show plot."""
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    
# -----------------------------
# Summary Statistics
# -----------------------------
def summary_statistics(df: pd.DataFrame):
    print("\n--- Dataset Info ---")
    print(df.info())

    print("\n--- Descriptive Statistics ---")
    print(df.describe(include="all").transpose())
    

# -----------------------------
# Visualization Functions
# -----------------------------

#Distribution of load demand
def plot_load_distribution(df: pd.DataFrame, save_path=None):
    plt.figure(figsize=(8, 4))
    sns.histplot(df[TARGET_COL], bins=50, kde=True)
    plt.title("Distribution of Load Demand")
    plt.xlabel("Load Demand (kW)")
    plt.ylabel("Frequency")
    _save_and_show(save_path)

# Plot demand over time (full + zoomed window)
def plot_time_series(df: pd.DataFrame, save_path=None):
    # Full plot demand over time - for long-term patterns
    plt.figure(figsize=(12, 4))
    plt.plot(df["timestamp"], df[TARGET_COL])
    plt.title("Load Demand Over Time")
    plt.xlabel("Time")
    plt.ylabel("Load Demand (kW)")
    _save_and_show(save_path.replace(".png", "_full.png") if save_path else None)

    # Zoom into first 1000 records - for short-term patterns
    plt.figure(figsize=(12, 4))
    plt.plot(df["timestamp"].iloc[:1000], df[TARGET_COL].iloc[:1000])
    plt.title("Load Demand (First 1000 Records)")
    plt.xlabel("Time")
    plt.ylabel("Load Demand (kW)")
    _save_and_show(save_path.replace(".png", "_zoom.png") if save_path else None)

# Boxplots of demand
def boxplots_by_time(df: pd.DataFrame, save_path=None):
    
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["month"] = df["timestamp"].dt.month

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Boxplot for demand by hour
    sns.boxplot(data=df, x="hour", y=TARGET_COL, ax=axes[0])
    axes[0].set_title("Load Demand by Hour")

    # Boxplot for demand by Weekday
    sns.boxplot(data=df, x="day_of_week", y=TARGET_COL, ax=axes[1])
    axes[1].set_title("Load Demand by Weekday")

    # Boxplot for demand by Month
    sns.boxplot(data=df, x="month", y=TARGET_COL, ax=axes[2])
    axes[2].set_title("Load Demand by Month")

    plt.tight_layout()
    _save_and_show(save_path)

# Compute correlation between demand and numeric features
def correlation_analysis(df: pd.DataFrame):
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if TARGET_COL in numeric_cols:
        numeric_cols.remove(TARGET_COL)

    print("\n--- Correlation with Load Demand ---")
    for col in numeric_cols:
        if df[col].notna().sum() > 0:
            corr, p = pearsonr(df[TARGET_COL].dropna(), df[col].dropna())
            print(f"{col}: correlation={corr:.3f}, p-value={p:.5f}")

# Correlation heatmap of all numeric features
def correlation_heatmap(df: pd.DataFrame, save_path=None):
    plt.figure(figsize=(10, 8))
    corr_matrix = df.select_dtypes(include="number").corr()
    sns.heatmap(corr_matrix, annot=True, fmt=".4f", cmap="coolwarm", cbar=True)
    plt.title("Correlation Heatmap of Features")
    _save_and_show(save_path)


# -----------------------------
# Hypothesis Testing Functions
# -----------------------------

# ANOVA test for differences across groups (weekday, month, etc.)
def anova_test(df: pd.DataFrame, group_col: str):
    groups = [df[df[group_col] == g][TARGET_COL].dropna() for g in df[group_col].unique()]
    f, p = f_oneway(*groups)
    print(f"\nANOVA for {group_col}: F={f:.3f}, p-value={p:.5f}")
    if p < 0.05:
        print("Significant differences detected (reject H0)")
    else:
        print("No significant difference (fail to reject H0)")

# Kruskal-Wallis test (non-parametric)
def kruskal_test(df: pd.DataFrame, group_col: str):
    groups = [df[df[group_col] == g][TARGET_COL].dropna() for g in df[group_col].unique()]
    stat, p = kruskal(*groups)
    print(f"\nKruskal-Wallis for {group_col}: H={stat:.3f}, p-value={p:.5f}")
    if p < 0.05:
        print("Significant differences detected (reject H0)")
    else:
        print("No significant difference (fail to reject H0)")
