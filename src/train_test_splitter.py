import pandas as pd

def train_test_split(df: pd.DataFrame, train_ratio: float = 0.8):
    
    # Determine train size
    train_size = int(len(df) * train_ratio)
    
    # Split chronologically
    train_df = df.iloc[:train_size].copy()
    test_df = df.iloc[train_size:].copy()
    
    print(f"[split] Train size: {train_df.shape}, Test size: {test_df.shape}")
    print(f"[split] Train starts: {train_df['timestamp'].iloc[0]} → ends: {train_df['timestamp'].iloc[-1]}")
    print(f"[split] Test starts: {test_df['timestamp'].iloc[0]} → ends: {test_df['timestamp'].iloc[-1]}")
    
    return train_df, test_df
