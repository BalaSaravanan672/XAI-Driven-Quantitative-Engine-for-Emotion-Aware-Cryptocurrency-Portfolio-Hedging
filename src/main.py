import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import sys
import os

# --- 0. Setup Environment ---
# Suppress all logging for a clean output
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
tf.get_logger().setLevel('ERROR')

# --- 1. Import All Our Modules (Layers 2-5) ---
print("Loading all pipeline components...")

# Layer 2: Analysis
from src.layer_2_analysis.text_pipeline import process_text_pipeline
from src.layer_2_analysis.cv_pipeline import process_cv_pipeline

# Layer 3: Fusion
from src.layer_3_fusion.cei_calculator import (
    process_text_inputs,
    process_video_inputs,
    calculate_cei
)

# Layer 4: Prediction (Load trained models)
try:
    GRU_MODEL = tf.keras.models.load_model('models/gru/volatility_predictor.h5')
    SCALER_X = joblib.load('models/gru/scaler_X.joblib')
    SCALER_Y = joblib.load('models/gru/scaler_Y.joblib')
except (IOError, ImportError) as e:
    print(f"Error loading models or scalers: {e}")
    print("Please run 'python src/layer_4_prediction/train.py' first.")
    sys.exit(1)

# Layer 5: Hedging & XAI
from src.layer_5_hedging.hedging_logic import get_target_hedge_ratio
from src.layer_5_hedging.xai_explainer import explain_prediction, FEATURE_NAMES

print("All components loaded successfully.")

# --- 2. Main Simulation Function ---

def run_simulation_timestep():
    """
    Runs a single, end-to-end simulation of the XAI Hedging Engine
    for one new timestep.
    """
    print("\n" + "="*50)
    print("RUNNING NEW SIMULATION TIMESTEP")
    print("="*50)

    # --- LAYER 1: DATA ACQUISITION (Simulated) ---
    print("\n--- Layer 1: Acquiring Data... ---")
    # We will simulate this by loading our static sample files.
    # In a real system, this would be a live API call.
    try:
        sample_tweets_df = pd.read_csv('data/raw/sample_tweets.csv')
        sample_video_path = 'data/raw/videos/sample_video_1.mp4'
        # We need historical market data to build the GRU input sequence
        market_data_df = pd.read_csv('data/raw/binance_ohlcv.csv')
        cei_data_df = pd.read_csv('data/processed/cei.csv')
        
        # We only use the *first 100 tweets* for this simulation run
        sim_tweets = sample_tweets_df['text'].head(100).tolist()
        # And just the *last 60 minutes* of market data
        historical_market_data = market_data_df.tail(60)

        print(f"Loaded {len(sim_tweets)} sample tweets.")
        print(f"Loaded video: {sample_video_path}")
        print(f"Loaded {len(historical_market_data)} historical market intervals.")

    except FileNotFoundError:
        print("Error: Could not find raw data files in 'data/raw/'")
        print("Please create 'sample_tweets.csv', 'binance_ohlcv.csv', and 'videos/sample_video_1.mp4'")
        return

    # --- LAYER 2: MULTIMODAL ANALYSIS ---
    print("\n--- Layer 2: Running Multimodal Analysis... ---")
    
    # Run NLP Pipeline [cite: 50, 51]
    text_results_df = process_text_pipeline(sim_tweets)
    print(f"Text analysis complete. Avg. Sentiment (S_text): {text_results_df['s_text'].mean():.4f}")
    
    # Run CV Pipeline [cite: 53, 54]
    cv_results = process_cv_pipeline(sample_video_path)
    print(f"Video analysis complete. Fear: {cv_results.get('video_fear_score', 0):.4f}, Greed: {cv_results.get('video_greed_score', 0):.4f}")

    # --- LAYER 3: CEI FUSION ---
    print("\n--- Layer 3: Fusing into Crowd Emotion Index (CEI)... ---")
    
    # Calculate historical social volume stats dynamically for the Z-Score.
    # This makes the simulation more realistic than using hardcoded values.
    tweets_with_dt = sample_tweets_df.copy()
    tweets_with_dt['timestamp'] = pd.to_datetime(tweets_with_dt['timestamp'], unit='s')
    tweets_per_minute = tweets_with_dt.resample('1min', on='timestamp').size()
    hist_mean_vol = tweets_per_minute.mean()
    hist_std_vol = tweets_per_minute.std()
    
    # Process inputs
    norm_sent, norm_pol, norm_vol = process_text_inputs(
        text_results_df, hist_mean_vol, hist_std_vol
    )
    norm_fear, norm_greed = process_video_inputs(cv_results)
    
    # Calculate final CEI [cite: 61, 62]
    current_cei = calculate_cei(norm_sent, norm_pol, norm_fear, norm_greed, norm_vol)
    print(f"CEI calculation complete.")
    print(f"*** CURRENT CEI: {current_cei:.2f} ***")

    # --- LAYER 4: VOLATILITY PREDICTION (GRU) ---
    print("\n--- Layer 4: Predicting Volatility (GRU)... ---")
    
    # 1. Prepare the GRU input sequence (Shape: [1, 60, 3])
    # We will construct a realistic sequence from our historical data.
    
    # Merge historical market and CEI data
    merged_history = pd.merge(market_data_df, cei_data_df, on='timestamp', how='inner').tail(120)
    
    # Engineer features just like in training
    merged_history['log_return'] = np.log(merged_history['close'] / merged_history['close'].shift(1))
    merged_history['hist_vol'] = merged_history['log_return'].rolling(window=60).std() * np.sqrt(60)
    merged_history = merged_history.dropna()
    
    # Take the last 60 steps for our sequence
    sequence_df = merged_history[['cei_value', 'hist_vol', 'volume']].tail(60)
    
    # Replace the last CEI value with our newly calculated one
    sequence_df.iloc[-1, sequence_df.columns.get_loc('cei_value')] = current_cei
    
    # Scale the entire sequence and reshape for the GRU
    full_sequence_scaled = SCALER_X.transform(sequence_df)
    full_sequence_scaled = full_sequence_scaled.reshape(1, 60, 3)
    
    print(f"Input sequence (1, 60, 3) prepared.")

    # --- LAYER 5: XAI HEDGING ENGINE ---
    print("\n--- Layer 5: Generating Decision & Explanation... ---")
    
    # 1. Get Prediction & SHAP Explanation [cite: 86, 116]
    # This function calls model.predict() and shap.DeepExplainer
    predicted_volatility, shap_values = explain_prediction(full_sequence_scaled)
    
    print(f"GRU Volatility Prediction: {predicted_volatility*100:.2f}%")
    
    # 2. Get Hedging Decision [cite: 110]
    target_hedge_ratio = get_target_hedge_ratio(current_cei, predicted_volatility)
    
    # 3. Output the Final Audit Log [cite: 88]
    print("\n" + "*"*50)
    print("      --- FINAL AUDITABLE DECISION ---")
    print(f"  Current CEI:             {current_cei:.2f}")
    print(f"  Predicted Volatility:    {predicted_volatility*100:.2f}%")
    print(f"  ACTION:                  SET HEDGE RATIO TO {target_hedge_ratio*100:.0f}%")
    print("*"*50)
    
    # 4. Print the XAI Explanation [cite: 148]
    print("\n      --- XAI (SHAP) EXPLANATION ---")
    print("  (Why did the model predict this volatility?)")
    
    avg_shap_contributions = np.mean(shap_values[0], axis=0)
    for name, contribution in zip(FEATURE_NAMES, avg_shap_contributions):
        print(f"    - {name}: {contribution:.4f} (Contribution)")

    print("="*50)
    print("SIMULATION TIMESTEP COMPLETE")
    print("="*50)

# --- 3. Run the Simulation ---
if __name__ == "__main__":
    run_simulation_timestep()