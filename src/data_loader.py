import pandas as pd

TARGET_COL = "Load Demand (kW)"
TS_COL = "Timestamp"

def load_data(path: str) -> pd.DataFrame:
    
    #Load the dataset and parse the timestamp
    df = pd.read_csv(path)
    
    # Parse timestamps - Convert timestamp strings into datetime objects
    df["timestamp"] = pd.to_datetime(df[TS_COL], dayfirst=True, errors="coerce") #coerce - Handles invalid/unparseable dates and convert to NaT

    # Drop rows where timestamp or target is missing.
    df = df.dropna(subset=["timestamp", TARGET_COL]).copy()

    # Sort by timestamp
    df = df.sort_values("timestamp").reset_index(drop=True)
    
    return df