import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import os
import sys
import joblib

from .model_builder import build_gru_model # Use relative import for sibling module
from ..utils.data_loader import get_gru_training_data # Use relative import to go up one level

# --- 2. Define Constants (from Table III) ---
LOOKBACK_WINDOW = 60  #
TRAINING_EPOCHS = 50  #
BATCH_SIZE = 32

OHLCV_FILE = 'data/raw/binance_ohlcv.csv'
CEI_FILE = 'data/processed/cei.csv'
MODEL_SAVE_PATH = 'models/gru/volatility_predictor.h5'

# --- 3. Main Training Execution ---

def main():
    print("Starting GRU model training...")

    # Ensure the directory for saving the model exists
    model_dir = os.path.dirname(MODEL_SAVE_PATH)
    os.makedirs(model_dir, exist_ok=True)
    
    # 1. Load and process data (using our new utility)
    # This one function does all the loading, engineering, scaling, and splitting!
    X_train, y_train, X_val, y_val, scaler_X, scaler_y, feature_cols = get_gru_training_data(
        OHLCV_FILE,
        CEI_FILE,
        LOOKBACK_WINDOW
    )
    
    NUM_FEATURES = len(feature_cols)

    # 2. Build and Train Model
    print("\nBuilding model from Table III specs...")
    model = build_gru_model(LOOKBACK_WINDOW, NUM_FEATURES)
    model.summary()
    
    # Add callbacks for robust training
    early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    model_checkpoint = ModelCheckpoint(MODEL_SAVE_PATH, monitor='val_loss', save_best_only=True)
    
    print("Starting training...")
    history = model.fit(
        X_train, y_train,
        epochs=TRAINING_EPOCHS,  #
        batch_size=BATCH_SIZE,
        validation_data=(X_val, y_val),
        callbacks=[early_stopping, model_checkpoint],
        verbose=1
    )
    
    print("\n--- Training Complete ---")
    print(f"Model saved to {MODEL_SAVE_PATH}")
    
    # 3. Save the scalers for use in production
    joblib.dump(scaler_X, 'models/gru/scaler_X.joblib')
    joblib.dump(scaler_y, 'models/gru/scaler_Y.joblib')
    
    # Save the training data (or a sample) as a background for SHAP
    np.save('models/gru/shap_background.npy', X_train[:100]) # Save 100 samples
    
    print("Scalers and SHAP background saved.")

if __name__ == "__main__":
    main()