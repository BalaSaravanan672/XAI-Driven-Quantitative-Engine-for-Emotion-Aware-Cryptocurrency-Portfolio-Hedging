import pandas as pd

def get_target_hedge_ratio(cei_level: float, predicted_volatility: float) -> float:
    """
    Determines the optimal target hedge ratio (H_target) based on the
    rules-based framework from the research paper (Section III-C-2).

    Args:
        cei_level (float): The Crowd Emotion Index (0-100).
        predicted_volatility (float): The GRU's predicted volatility
                                      (e.g., 0.05 for 5%).

    Returns:
        float: The target hedge ratio (e.g., 0.8 for 80%).
    """
    
    # --- Rules from Paper [cite: 111, 113, 115] ---
    
    # Rule 1: Extreme Fear & High Volatility
    if cei_level < 20 and predicted_volatility > 0.05:
        return 0.8  # [cite: 111]
        
    # Rule 2: Extreme Greed & High Volatility
    if cei_level > 80 and predicted_volatility > 0.05:
        return 0.6  # [cite: 113]
    
    # Rule 3: Neutral Sentiment & Low Volatility
    if (40 < cei_level < 60) and predicted_volatility < 0.02:
        return 0.1  # [cite: 115]
    
    # --- Default Rules (to cover gaps) ---
    
    # Default for any high volatility
    if predicted_volatility > 0.05:
        return 0.5 # Default hedge in high-vol
    
    # Default for any low volatility
    if predicted_volatility < 0.02:
        return 0.0 # No hedge in low-vol
    
    # Default for moderate conditions
    return 0.25