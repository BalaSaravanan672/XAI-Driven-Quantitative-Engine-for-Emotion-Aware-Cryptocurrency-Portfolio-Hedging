import shap
import numpy as np
import tensorflow as tf
import joblib
import os
import sys

# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
tf.get_logger().setLevel('ERROR')

# Define feature names (must match the order from train.py)
FEATURE_NAMES = ['cei_value', 'hist_vol', 'volume']

def explain_prediction(input_sequence_scaled: np.ndarray):
    """
    Generates a volatility prediction and a SHAP explanation
    for a given input sequence.
    
    This implements the "XAI-Driven Decision Flow"[cite: 117].
    
    Args:
        input_sequence_scaled (np.ndarray): A single input sequence,
            shape (1, 60, 3), already scaled.
            
    Returns:
        tuple: (predicted_volatility, shap_values)
    """
    # --- LAZY LOAD MODELS ---
    # Load models and data here to avoid errors when this module is imported
    # before the models have been trained.
    try:
        model = tf.keras.models.load_model('models/gru/volatility_predictor.h5')
        scaler_y = joblib.load('models/gru/scaler_Y.joblib')
        shap_background = np.load('models/gru/shap_background.npy')
    except (IOError, ImportError) as e:
        print(f"Critical Error: Could not load model/scalers for explanation: {e}")
        print("Please ensure 'python src/layer_4_prediction/train.py' has been run successfully.")
        sys.exit(1)
        
    # --- Initialize SHAP KernelExplainer ---
    # KernelExplainer is model-agnostic and avoids the gradient issues seen
    # with DeepExplainer and recent TensorFlow versions.
    
    # 1. Define a prediction function for the explainer.
    #    It must take a numpy array and return a numpy array.
    def predict_fn(x):
        # The input 'x' from KernelExplainer will be (n_samples, n_features),
        # which is (N, 60*3) in our case. We need to reshape it for the GRU.
        n_samples = x.shape[0]
        reshaped_x = x.reshape(n_samples, 60, 3) # Reshape to (N, 60, 3)
        return model.predict(reshaped_x, verbose=0)

    # 2. Summarize the background data. KernelExplainer can be slow, so we
    #    use k-means to create a smaller, representative background set.
    background_summary = shap.kmeans(shap_background.reshape(-1, 60 * 3), 10)

    explainer = shap.KernelExplainer(predict_fn, background_summary)
    
    # 1. Get GRU Prediction [cite: 83]
    pred_scaled = model.predict(input_sequence_scaled, verbose=0)
    
    # 2. Inverse-transform the prediction to be human-readable
    predicted_volatility = scaler_y.inverse_transform(pred_scaled)[0][0]
    
    # 3. Generate SHAP Explanations [cite: 86]
    # This calculates the contribution of each feature at each timestep
    # We must reshape our single input sequence for the KernelExplainer
    input_reshaped = input_sequence_scaled.reshape(1, -1) # Shape (1, 180)
    shap_values_flat = explainer.shap_values(input_reshaped)
    shap_values = shap_values_flat.reshape(1, 60, 3) # Reshape back to original
    
    return predicted_volatility, shap_values

# --- Example Usage ---
if __name__ == "__main__":
    print("\n--- Testing XAI Explainer ---")
    
    # We need the background data to run a test
    SHAP_BACKGROUND = np.load('models/gru/shap_background.npy')

    # 1. Simulate a new input sequence (1 sample, 60 timesteps, 3 features)
    # In a real system, this would be the *actual* last 60 minutes of data
    # We just use the first sample from our background data as a test
    new_input = SHAP_BACKGROUND[0:1] # Shape (1, 60, 3)
    
    # 2. Run the explainer
    print("Generating prediction and explanation...")
    vol_pred, shap_values = explain_prediction(new_input)
    
    print("\n--- GRU Prediction ---")
    print(f"Predicted Volatility: {vol_pred*100:.2f}%")
    
    # 3. Summarize the SHAP explanation
    # SHAP values for a GRU are complex (samples, timesteps, features)
    # We can average the contributions across all 60 timesteps
    # to see which *feature* was most important overall.
    
    # shap_values[0] is for the 1 sample, shape is (1, 60, 3)
    # Let's average across the 60 timesteps (axis=0 for the inner array)
    avg_shap_contributions = np.mean(shap_values[0], axis=0)
    
    print("\n--- SHAP Explanation Summary ---")
    print("Average contribution of each feature to the prediction:")
    
    for name, contribution in zip(FEATURE_NAMES, avg_shap_contributions):
        print(f"  - {name}: {contribution:.4f}")
        
    print("\n(A positive value means it pushed the prediction higher, negative means lower)")
    print("This explanation can be saved to the 'AUDIT LOG'.") # [cite: 88]
    
    # You can also generate plots (this will open a window)
    # shap.force_plot(explainer.expected_value[0], shap_values[0][0], new_input[0], feature_names=FEATURE_NAMES)