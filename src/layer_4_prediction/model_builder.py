import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Input
from tensorflow.keras.optimizers import Adam
import os

# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

def build_gru_model(lookback_window: int, num_features: int) -> Sequential:
    """
    Builds and compiles the GRU volatility prediction model
    based on the exact specifications from Table III.
    
    Args:
        lookback_window (int): The number of past timesteps (e.g., 60).
        num_features (int): The number of input features (CEI, hist. vol, etc.).
    
    Returns:
        Sequential: A compiled, untrained Keras model.
    """
    
    # --- Define Model Architecture (from Table III) ---
    
    model = Sequential(name="GRU_Volatility_Predictor")
    
    # Input shape is (timesteps, features)
    input_shape = (lookback_window, num_features)
    
    # First GRU Layer
    model.add(GRU(
        units=64, 
        activation='tanh', 
        return_sequences=True, # Must be True to stack GRU layers
        input_shape=input_shape,
        name="GRU_Layer_1"
    )) #
    
    # Second GRU Layer
    model.add(GRU(
        units=32, 
        activation='tanh', 
        return_sequences=False, # False on the last recurrent layer
        name="GRU_Layer_2"
    )) #
    
    # Output Layer
    model.add(Dense(
        units=1, 
        activation='linear', # 'linear' for a regression task (predicting volatility)
        name="Output_Layer"
    )) #
    
    # --- Define Optimizer and Loss (from Table III) ---
    
    # Learning Rate: 10e-4
    optimizer = Adam(learning_rate=1e-4) #
    
    # Loss Function: Mean Squared Error
    loss_function = 'mean_squared_error' #
    
    # Compile the model
    model.compile(
        optimizer=optimizer,
        loss=loss_function
    )
    
    return model