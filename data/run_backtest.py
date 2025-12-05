import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import sys
import os
from tqdm import tqdm

# --- 0. Setup Environment ---
# Add src directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Suppress all logging for a clean output
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
tf.get_logger().setLevel('ERROR')
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

# --- 1. Import All Our Modules ---
from src.utils.data_loader import get_gru_training_data, feature_engineer_for_gru, load_and_merge_data, create_gru_sequences
from src.layer_4_prediction.model_builder import build_gru_model
from src.layer_5_hedging.hedging_logic import get_target_hedge_ratio

# --- 2. Define Constants ---
LOOKBACK_WINDOW = 60
OHLCV_FILE = 'data/raw/binance_ohlcv.csv'
CEI_FILE = 'data/processed/cei.csv'
TRAIN_SPLIT_RATIO = 0.7 # 70% for training, 30% for backtesting

# --- 3. Performance Metrics Function (from your Table V) ---

def calculate_performance_metrics(returns_series: pd.Series, risk_free_rate=0.0):
    """
    Calculates the key performance metrics from your paper (Table V).
    Assumes returns are log returns (e.g., per-minute).
    """
    # Calculate intervals per year (for annualization)
    intervals_per_year = 60 * 24 * 365 # 60 min/hr, 24 hr/day, 365 days/yr
    
    # 1. Cumulative Return
    cumulative_return = np.exp(returns_series.sum()) - 1
    
    # 2. Annualized Volatility
    annualized_volatility = returns_series.std() * np.sqrt(intervals_per_year)
    
    # 3. Annualized Return
    annualized_return = returns_series.mean() * intervals_per_year
    
    # 4. Sharpe Ratio
    sharpe_ratio = (annualized_return - risk_free_rate) / annualized_volatility
    
    # 5. Maximum Drawdown (MDD)
    cumulative_wealth = (1 + returns_series).cumprod()
    rolling_max = cumulative_wealth.cummax()
    drawdown = (cumulative_wealth - rolling_max) / rolling_max
    max_drawdown = drawdown.min()
    
    return {
        "Sharpe Ratio": sharpe_ratio,
        "Max Drawdown": max_drawdown,
        "Volatility (Ann.)": annualized_volatility,
        "Cumulative Return": cumulative_return,
    }

# --- 4. Main Backtesting Function ---

def run_backtest():
    """
    Runs the full backtest:
    1. Loads and prepares all historical data.
    2. Splits into Train and Test sets.
    3. Trains the GRU model on the Train set.
    4. Loops through the Test set to simulate trading.
    5. Reports final performance metrics.
    """
    print("--- Starting Backtest Engine ---")
    
    # --- 1. Load and Prepare Data ---
    # We use our utility functions to load, merge, and engineer features
    print(f"Loading data from {OHLCV_FILE} and {CEI_FILE}...")
    raw_data = load_and_merge_data(OHLCV_FILE, CEI_FILE)
    data, feature_cols, target_col = feature_engineer_for_gru(raw_data, LOOKBACK_WINDOW)
    
    if len(data) < 200:
        print("Error: Not enough data for a backtest. Please generate more dummy data.")
        return
        
    print(f"Data prepared. Total {len(data)} timesteps.")

    # --- 2. Split Data (Train/Test) ---
    split_index = int(len(data) * TRAIN_SPLIT_RATIO)
    
    train_df = data.iloc[:split_index]
    backtest_df = data.iloc[split_index:]
    
    print(f"Training set: {len(train_df)} timesteps")
    print(f"Backtest set: {len(backtest_df)} timesteps (out-of-sample)")
    
    # --- 3. Scale Data (Post-Split) ---
    # Initialize new scalers. It's critical to fit them ONLY on the training data.
    from sklearn.preprocessing import MinMaxScaler
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    
    # Fit and transform the training data
    X_train_scaled = scaler_X.fit_transform(train_df[feature_cols])
    y_train_scaled = scaler_y.fit_transform(train_df[[target_col]]).flatten()
    
    # Transform the backtest data using the already-fitted scaler
    X_backtest_scaled = scaler_X.transform(backtest_df[feature_cols])
    
    # --- 4. Train the GRU Model ---
    print("\nTraining GRU model on 70% of data...")
    X_train_seq, y_train_seq = create_gru_sequences(X_train_scaled, y_train_scaled, LOOKBACK_WINDOW)
    
    # Build and train
    model = build_gru_model(LOOKBACK_WINDOW, len(feature_cols))
    model.fit(X_train_seq, y_train_seq, epochs=10, batch_size=32, verbose=0) # Quick train
    print("Model training complete.")

    # --- 5. Run Backtest Loop ---
    print("\nRunning backtest simulation on 30% of data...")
    
    # We will store our P&L here
    portfolio_log_returns = []
    
    # Loop through every timestep in the backtest set
    # We start at LOOKBACK_WINDOW to ensure we have enough history
    for i in tqdm(range(LOOKBACK_WINDOW, len(backtest_df))):
        
        # --- a. Get Data for this Timestep ---
        current_cei = backtest_df['cei_value'].iloc[i]
        
        # Get the (60, 3) lookback sequence from the pre-scaled data
        lookback_data_scaled = X_backtest_scaled[i-LOOKBACK_WINDOW : i]
        
        # --- b. Run Prediction Pipeline (Layers 4 & 5) ---
        # Scale, reshape, and predict
        input_sequence = lookback_data_scaled.reshape(1, LOOKBACK_WINDOW, len(feature_cols))
        
        pred_vol_scaled = model.predict(input_sequence, verbose=0)
        predicted_volatility = scaler_y.inverse_transform(pred_vol_scaled)[0][0]
        
        # Get hedge ratio
        hedge_ratio = get_target_hedge_ratio(current_cei, predicted_volatility)
        
        # --- c. Calculate Portfolio P&L ---
        # Get the asset's actual return for this minute
        asset_log_return = backtest_df['log_return'].iloc[i] # Use the engineered log return
        
        # This is the core hedging logic:
        # If we are 80% hedged, we only feel 20% of the move.
        portfolio_pnl = (1.0 - hedge_ratio) * asset_log_return # This logic is correct
        portfolio_log_returns.append(portfolio_pnl)
        
    print("Backtest loop complete.")

    # --- 6. Report Final Metrics ---
    print("\n--- Backtest Performance Metrics (Out-of-Sample) ---")
    
    # Calculate metrics for our strategy
    strategy_returns = pd.Series(portfolio_log_returns)
    strategy_metrics = calculate_performance_metrics(strategy_returns)
    
    # Calculate metrics for the benchmark (Buy & Hold)
    # We use the same engineered 'log_return' column for a fair comparison.
    benchmark_returns_series = backtest_df['log_return'].iloc[LOOKBACK_WINDOW:].reset_index(drop=True)
    benchmark_metrics = calculate_performance_metrics(benchmark_returns_series)

    # Print the final comparison table (like your Table V)
    results = pd.DataFrame([benchmark_metrics, strategy_metrics], 
                           index=["Buy & Hold (Benchmark)", "XAI-Driven Hedged"])
    
    print(results[['Sharpe Ratio', 'Max Drawdown', 'Volatility (Ann.)', 'Cumulative Return']].to_string())
    

# --- 6. Run the Script ---
if __name__ == "__main__":
    # Ensure our dummy data exists
    if not os.path.exists(OHLCV_FILE) or not os.path.exists(CEI_FILE):
        print("Data files not found. Running 'generate_raw_data.py' first...")
        import generate_raw_data # This assumes the script is in the same dir
        generate_raw_data.main()
        
    run_backtest()