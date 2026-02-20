import numpy as np
import pandas as pd

from src.data_loader import TARGET_COL

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    
    df = df.copy()
    
    # Identify numerical columns (temperature, humidity etc)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Excludes the target column
    if TARGET_COL in numeric_cols:
        numeric_cols.remove(TARGET_COL)
        
    # Identify categorical columns (holiday, event type)
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    # Fill missing numerical values with median
    for col in numeric_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # Fill missing categorical values with mode
    for col in cat_cols:
        if df[col].isna().any():
            mode_val = df[col].mode(dropna=True)
            df[col] = df[col].fillna(mode_val.iloc[0] if not mode_val.empty else "Unknown")
            
    # Fill missing values of the target column with forward-fill then backward-fill
    if df[TARGET_COL].isna().any():
        df = df.sort_values("timestamp")
        df[TARGET_COL] = df[TARGET_COL].ffill().bfill()

    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    
    # Remove fully duplicated rows
    df = df.drop_duplicates().copy()

    # Remove duplicate timestamps
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last") #Keeps only the last record

    # Reset index
    return df.reset_index(drop=True)


def treat_outliers(df: pd.DataFrame, col: str, window: int = 96, thresh: float = 4.0) -> pd.DataFrame:
    """
    Detect & winsorize outliers in a numeric column using rolling median + MAD.
    window: rolling window size (≈ 1 day if 15-min data = 96 steps)
    thresh: threshold in MAD units
    """
    df = df.copy()
    
    # Compute rolling median
    roll_median = df[col].rolling(window, min_periods=max(3, window//4)).median()
    
    # Compute rolling MAD
    mad = (df[col] - roll_median).abs().rolling(window, min_periods=max(3, window//4)).median()
    mad_scaled = 1.4826 * mad
    # If MAD = 0 (flat data), replace with the smallest non-zero MAD
    mad_scaled = mad_scaled.replace(0, mad_scaled[mad_scaled > 0].min() or 1.0)

    # Compute robust z-scores
    rzs = (df[col] - roll_median) / mad_scaled
    # Mark as outlier if it’s more than thresh units away
    outliers = rzs.abs() > thresh

    # Winsorization - capping outliers
    upper = roll_median + thresh * mad_scaled
    lower = roll_median - thresh * mad_scaled

    # Replaces outliers with the nearest acceptable boundary
    df.loc[outliers & (df[col] > upper), col] = upper[outliers & (df[col] > upper)]
    df.loc[outliers & (df[col] < lower), col] = lower[outliers & (df[col] < lower)]

    return df
