import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import os
import sys

def load_and_merge_data(ohlcv_path, cei_path):
    """
    Loads, merges, and sorts the primary OHLCV and CEI datasets.
    """
    try:
        ohlcv = pd.read_csv(ohlcv_path)
        cei = pd.read_csv(cei_path)
    except FileNotFoundError:
        print("---! INSTRUCTIONS !---")
        print(f"Error: Could not find '{ohlcv_path}' or '{cei_path}'.")
        print("Please create these dummy files to run the training script:")
        print("1. Create 'data/raw/binance_ohlcv.csv' with [timestamp, open, high, low, close, volume]")
        print("2. Create 'data/processed/cei.csv' with [timestamp, cei_value]")
        print("   (Ensure both files have at least ~1000 rows of fake data)")
        print("----------------------")
        sys.exit(1)
    
    # Simple data cleaning
    ohlcv = ohlcv.dropna()
    cei = cei.dropna()
    
    # Merge data on timestamp (assuming timestamps are compatible)
    data = pd.merge(ohlcv, cei, on='timestamp', how='inner')
    data = data.sort_values('timestamp').reset_index(drop=True)
    return data

def feature_engineer_for_gru(data: pd.DataFrame, lookback_window: int):
    """
    Engineers the features (X) and target (y) for the GRU model.
    """
    # 1. Calculate Log Returns
    data['log_return'] = np.log(data['close'] / data['close'].shift(1))
    
    # 2. Calculate Realized Volatility (Target Variable 'y')
    data['realized_vol'] = data['log_return'].rolling(window=lookback_window).std() * np.sqrt(lookback_window)
    
    # 3. Define our Features (X)
    data['cei_value'] = data['cei_value']
    data['hist_vol'] = data['realized_vol'].shift(1) # Use past vol to predict future
    data['volume'] = data['volume']
    
    # 4. Create the target 'y'
    data['target_vol'] = data['realized_vol'].shift(-1)
    
    # Drop rows with NaN values created by rolling/shifting
    data = data.dropna()
    
    feature_cols = ['cei_value', 'hist_vol', 'volume']
    target_col = 'target_vol'
    
    return data, feature_cols, target_col

def create_gru_sequences(X_data, y_data, lookback_window: int):
    """
    Transforms the data into 3D sequences (windows) for the GRU.
    [samples, timesteps, features]
    """
    X_seq, y_seq = [], []
    for i in range(len(X_data) - lookback_window):
        X_seq.append(X_data[i:(i + lookback_window)])
        y_seq.append(y_data[i + lookback_window])
    return np.array(X_seq), np.array(y_seq)

def get_gru_training_data(ohlcv_path, cei_path, lookback_window, test_split_size=0.2):
    """
    Main utility function to run the full data prep pipeline.
    Loads, engineers, scales, and sequences the data for training.
    """
    # 1. Load and Feature Engineer
    raw_data = load_and_merge_data(ohlcv_path, cei_path)
    data, feature_cols, target_col = feature_engineer_for_gru(raw_data, lookback_window)
    
    if len(data) < (lookback_window * 2): # Need at least 2 full sequences
        print(f"Error: Not enough data. Need > {lookback_window * 2} rows, found {len(data)}.")
        sys.exit(1)

    # 2. Separate Features (X) and Target (y)
    X = data[feature_cols]
    y = data[[target_col]] # Keep as DataFrame

    # 3. Scale Data
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y).flatten() # Flatten y for sequencing
    
    # 4. Create Time-Series Sequences
    X_seq, y_seq = create_gru_sequences(X_scaled, y_scaled, lookback_window)
    
    if len(X_seq) == 0:
        print("Error: Failed to create sequences. Is LOOKBACK_WINDOW larger than your dataset?")
        sys.exit(1)
        
    # 5. Split Data (Train/Validation)
    # We must not shuffle time-series data
    split_index = int(len(X_seq) * (1 - test_split_size))
    
    X_train, X_val = X_seq[:split_index], X_seq[split_index:]
    y_train, y_val = y_seq[:split_index], y_seq[split_index:]

    print(f"Data preparation complete.")
    print(f"  Total Sequences: {len(X_seq)}")
    print(f"  Train Sequences: {len(X_train)}")
    print(f"  Valid Sequences: {len(X_val)}")
    
    # Return everything needed for training
    return X_train, y_train, X_val, y_val, scaler_X, scaler_y, feature_cols

# --- Example Usage ---
if __name__ == "__main__":
    print("Testing Data Loader Utility...")
    
    # Define paths (relative to the root xai_crypto_engine directory)
    OHLCV_FILE = 'data/raw/binance_ohlcv.csv'
    CEI_FILE = 'data/processed/cei.csv'
    LOOKBACK = 60
    
    # This function does everything!
    X_train, y_train, X_val, y_val, sc_X, sc_y, features = get_gru_training_data(
        OHLCV_FILE, CEI_FILE, LOOKBACK
    )
    
    print("\n--- Output Shapes ---")
    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"X_val shape:   {X_val.shape}")
    print(f"y_val shape:   {y_val.shape}")
    print(f"Features:      {features}")