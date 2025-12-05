import pandas as pd
import numpy as np
import os
def main():
    print("--- Starting Raw Data Generation ---")

    # --- 1. Define Settings ---
    N_SAMPLES = 2000      # We need ~1000+ for the GRU, let's make 2000
    START_PRICE = 40000   # Starting price for our simulated BTC
    TIMESTEP = "1min"     # 1-minute intervals

    # --- 2. Create Shared Timestamps ---
    # All data will share this timestamp index for easy merging
    timestamps = pd.date_range(
        end=pd.Timestamp.now(),
        periods=N_SAMPLES,
        freq=TIMESTEP
    )
    print(f"Generated {N_SAMPLES} timestamps ending at {timestamps[-1]}")

    # --- 3. Generate Market Data (binance_ohlcv.csv) ---
    # We'll simulate a Geometric Brownian Motion (GBM) for a realistic price path
    print("Generating Market (OHLCV) Data...")
    mu = 0.00001  # Small upward drift
    sigma = 0.005 # Volatility (0.5% per minute)

    # Generate random returns
    returns = np.random.normal(loc=mu, scale=sigma, size=N_SAMPLES)

    # Create the price path
    price_path = START_PRICE * (1 + returns).cumprod()

    # Create the OHLCV DataFrame
    market_df = pd.DataFrame(index=timestamps)
    market_df['timestamp'] = market_df.index.astype(np.int64) // 10**9
    market_df['close'] = price_path
    market_df['open'] = market_df['close'].shift(1)
    market_df['high'] = np.maximum(market_df['open'], market_df['close']) * (1 + np.random.uniform(0, 0.005, N_SAMPLES))
    market_df['low'] = np.minimum(market_df['open'], market_df['close']) * (1 - np.random.uniform(0, 0.005, N_SAMPLES))
    market_df['volume'] = np.random.randint(100, 5000, N_SAMPLES)

    # Handle the first row (which will have NaNs from shifting)
    market_df.iloc[0, market_df.columns.get_loc('open')] = START_PRICE
    market_df.iloc[0, market_df.columns.get_loc('high')] = START_PRICE * 1.002
    market_df.iloc[0, market_df.columns.get_loc('low')] = START_PRICE * 0.998

    # --- 4. Generate Tweet Data (sample_tweets.csv) ---
    print("Generating Tweet Data...")
    TWEET_TEMPLATES = [
        "BTC is flying! To the moon! 🚀🚀 #bitcoin",
        "Looks like $ETH is finding a floor here. Cautiously bullish.",
        "This market is dead. Just chopping around, so boring.",
        "Selling all my $BTC. This is a scam, it's crashing!",
        "FOMO is kicking in hard, just bought more #crypto",
        "What a disaster. My portfolio is rekt. #dumpit",
        "Just read a great whitepaper for a new L2. Very interesting tech.",
        "Whales are accumulating, I can feel it. Big move coming.",
        "This is a bear market rally. Don't be fooled. Selling here.",
        "Diamond hands! 💎🙌 Will never sell my stack."
    ]

    tweets_df = pd.DataFrame(index=timestamps)
    tweets_df['timestamp'] = tweets_df.index.astype(np.int64) // 10**9
    tweets_df['text'] = np.random.choice(TWEET_TEMPLATES, size=N_SAMPLES)

    # --- 5. Generate CEI Data (cei.csv) ---
    # This is a *placeholder* file for training the GRU.
    # Our cei_calculator.py would NORMALLY create this.
    print("Generating (Placeholder) CEI Data...")
    cei_df = pd.DataFrame()
    cei_df['timestamp'] = market_df['timestamp'] # Use the same integer timestamps
    # Generate CEI values from a Beta distribution to make it look "real"
    # (tends to cluster around 0.5, i.e., 50)
    cei_df['cei_value'] = np.random.beta(a=2.0, b=2.0, size=N_SAMPLES) * 100

    # --- 6. Save Files to Disk ---
    print("Saving files to disk...")

    # Ensure directories exist
    os.makedirs('data/raw', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)

    # Save
    market_df.to_csv('data/raw/binance_ohlcv.csv', index=False)
    tweets_df.to_csv('data/raw/sample_tweets.csv', index=False)
    cei_df.to_csv('data/processed/cei.csv', index=False)

    print("\n--- Data Generation Complete! ---")
    print(f"  -> data/raw/binance_ohlcv.csv ({len(market_df)} rows)")
    print(f"  -> data/raw/sample_tweets.csv ({len(tweets_df)} rows)")
    print(f"  -> data/processed/cei.csv ({len(cei_df)} rows)")

if __name__ == "__main__":
    main()