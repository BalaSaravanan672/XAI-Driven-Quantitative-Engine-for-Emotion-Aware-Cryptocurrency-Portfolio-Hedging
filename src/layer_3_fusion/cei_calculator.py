import pandas as pd
import numpy as np

# --- 1. Define Weights from Table II ---
# We define the weights exactly as specified in your paper.
WEIGHTS = {
    "text_sentiment": 0.30,
    "text_polarity": 0.25,
    "video_fear": 0.25,
    "video_greed": 0.10,
    "social_volume": 0.10
}

# --- 2. Helper Functions to Process Inputs ---

def process_text_inputs(sentiment_df: pd.DataFrame, historical_mean_volume: float, historical_std_volume: float):
    """
    Calculates and normalizes all text-based components
    (Sentiment, Polarity, and Volume) for the CEI.
    """
    if sentiment_df.empty:
        # Return neutral values if no tweets
        return 0.5, 0.5, 0.5  # 0.5 is the normalized "neutral" (0-1 range)

    # --- Component 1: Text Sentiment Score ---
    # Paper: "Volume-weighted average of normalized tweet sentiment (Ppos - Pneg)"
    # Our 's_text' is already (Ppos - Pneg), so we take the mean.
    avg_text_sentiment = sentiment_df['s_text'].mean()
    # Normalize from [-1, 1] to [0, 1]
    norm_text_sentiment = (avg_text_sentiment + 1) / 2.0

    # --- Component 2: Text Polarity Ratio ---
    # Paper: "Ratio of negative-to-positive tweet volume, normalized"
    # We define 'negative' as s_text < -0.1 (to avoid neutral)
    # and 'positive' as s_text > 0.1
    num_negative = (sentiment_df['s_text'] < -0.1).sum()
    num_positive = (sentiment_df['s_text'] > 0.1).sum()

    if num_positive > 0:
        polarity_ratio = num_negative / num_positive
    else:
        polarity_ratio = 1.0 if num_negative > 0 else 0.0
    
    # Normalize the ratio (0 to infinity) to a [0, 1] scale
    # This logistic function scales it: 0->0.5, 1->0.73, 5->0.99
    norm_text_polarity = 1 / (1 + np.exp(-polarity_ratio + 1)) 

    # --- Component 5: Social Volume Spike ---
    # Paper: "Z-score of content volume relative to historical mean"
    current_volume = len(sentiment_df)
    
    if historical_std_volume > 0:
        z_score = (current_volume - historical_mean_volume) / historical_std_volume
    else:
        z_score = 0.0
    
    # Normalize Z-score (e.g., -3 to +3) to [0, 1]
    norm_social_volume = (np.clip(z_score, -3, 3) + 3) / 6.0
    
    return norm_text_sentiment, norm_text_polarity, norm_social_volume

def process_video_inputs(cv_results: dict):
    """
    Fetches and normalizes all video-based components for the CEI.
    """
    # Our cv_pipeline already provides scores in [0, 1] range.
    norm_video_fear = cv_results.get("video_fear_score", 0.0)
    norm_video_greed = cv_results.get("video_greed_score", 0.0)
    
    return norm_video_fear, norm_video_greed


# --- 3. The Final CEI Calculation Function ---

def calculate_cei(
    norm_text_sentiment: float,
    norm_text_polarity: float,
    norm_video_fear: float,
    norm_video_greed: float,
    norm_social_volume: float
) -> float:
    """
    Calculates the final Crowd Emotion Index (CEI) using the
    weighted-sum logic from your paper's Table II.
    
    All inputs are assumed to be normalized to a [0, 1] range.
    The output will be a final index from 0 to 100.
    """
    
    # Apply weights
    cei_raw = (
        (norm_text_sentiment * WEIGHTS["text_sentiment"]) +
        (norm_text_polarity * WEIGHTS["text_polarity"]) +
        (norm_video_fear * WEIGHTS["video_fear"]) +
        (norm_video_greed * WEIGHTS["video_greed"]) +
        (norm_social_volume * WEIGHTS["social_volume"])
    )
    
    # Scale from [0, 1] to the final [0, 100] index
    cei_final = cei_raw * 100.0
    
    return cei_final

# --- 4. Example Usage ---
if __name__ == "__main__":
    print("Testing CEI Fusion Logic...")
    
    # --- 1. Simulate inputs from Layer 2 ---
    
    # a) Simulated output from text_pipeline.py
    sim_text_data = {
        's_text': [-0.9, -0.8, -0.95, 0.2, 0.1] # 3 neg, 2 pos
    }
    sim_sentiment_df = pd.DataFrame(sim_text_data)
    
    # b) Simulated historical data for volume z-score
    sim_hist_mean_vol = 10.0  # Avg 10 tweets/min
    sim_hist_std_vol = 2.0    # Std dev of 2
    # Our current volume is 5 (len(sim_text_data)), so z-score = (5-10)/2 = -2.5
    
    # c) Simulated output from cv_pipeline.py
    sim_cv_results = {
        "video_fear_score": 0.85,  # High fear
        "video_greed_score": 0.10  # Low greed
    }
    
    # --- 2. Run the processing functions ---
    
    norm_sent, norm_pol, norm_vol = process_text_inputs(
        sim_sentiment_df, 
        sim_hist_mean_vol, 
        sim_hist_std_vol
    )
    
    norm_fear, norm_greed = process_video_inputs(sim_cv_results)
    
    print("\n--- Normalized Components (0-1) ---")
    print(f"Norm Text Sentiment: {norm_sent:.4f}")
    print(f"Norm Text Polarity:  {norm_pol:.4f}")
    print(f"Norm Social Volume:  {norm_vol:.4f}")
    print(f"Norm Video Fear:     {norm_fear:.4f}")
    print(f"Norm Video Greed:    {norm_greed:.4f}")

    # --- 3. Run the final CEI calculation ---
    
    final_cei = calculate_cei(
        norm_sent,
        norm_pol,
        norm_fear,
        norm_greed,
        norm_vol
    )
    
    print("\n---------------------------------")
    print(f"FINAL CROWD EMOTION INDEX (CEI): {final_cei:.2f}")
    print("---------------------------------")
    print("\nThis value (0-100) is the input for the GRU model.")