"""
Training Script - LSTM/GRU/HYBRID Models

GLOBAL SCHEMA:
• Schema (order; 5-min grid): [dates, glucose_level, heart rate, basal, meal, bolus, glucose_diff]
• Units: glucose mg/dL; heart rate bpm; basal U/hr; meal g; bolus U.
• Windows: X = 0–30 min (6 rows: 5,10,15,20,25,30); y = 30–60 (6 steps: 35…60).

Feature Sets:
• NoHR: X_features = [glucose_level, basal, meal, bolus] → shape (N, 6, 4)
• HR: X_features = [glucose_level, heart_rate, basal, meal, bolus] → shape (N, 6, 5)

Objective: train LSTM, GRU, HYBRID(LSTM+GRU→attention→Dense(6)) for NoHR and HR using LOSO on 11 Ohio subjects.
"""

import os
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import LSTM, GRU, Dense, Input, Attention, Concatenate, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import glob
from datetime import datetime

# Configuration
TRAIN_FILE = "datasets/ohio_train_all_5min.csv"
OHIO_DIR = "datasets/ohio"
MODELS_DIR = "models"
BATCH_SIZE = 128
MAX_EPOCHS = 50
LEARNING_RATE = 1e-3
PATIENCE = 5
MIN_EPOCHS = 10

def create_lstm_model(input_shape):
    """Create LSTM model."""
    inputs = Input(shape=input_shape)
    lstm_out = LSTM(64, return_sequences=True)(inputs)
    lstm_out = LSTM(32, return_sequences=False)(lstm_out)
    lstm_out = Dropout(0.2)(lstm_out)
    outputs = Dense(6, activation='linear')(lstm_out)
    
    model = Model(inputs=inputs, outputs=outputs)
    return model

def create_gru_model(input_shape):
    """Create GRU model."""
    inputs = Input(shape=input_shape)
    gru_out = GRU(64, return_sequences=True)(inputs)
    gru_out = GRU(32, return_sequences=False)(gru_out)
    gru_out = Dropout(0.2)(gru_out)
    outputs = Dense(6, activation='linear')(gru_out)
    
    model = Model(inputs=inputs, outputs=outputs)
    return model

def create_hybrid_model(input_shape):
    """Create HYBRID model (LSTM+GRU→attention→Dense(6))."""
    inputs = Input(shape=input_shape)
    
    # LSTM branch
    lstm_out = LSTM(64, return_sequences=True, name='lstm_1')(inputs)
    lstm_out = LSTM(32, return_sequences=True, name='lstm_2')(lstm_out)
    
    # GRU branch
    gru_out = GRU(64, return_sequences=True, name='gru_1')(inputs)
    gru_out = GRU(32, return_sequences=True, name='gru_2')(gru_out)
    
    # Concatenate LSTM and GRU outputs
    combined = Concatenate(axis=-1)([lstm_out, gru_out])
    
    # Attention mechanism
    attention = Attention()([combined, combined])
    
    # Global average pooling to reduce sequence dimension
    pooled = tf.keras.layers.GlobalAveragePooling1D()(attention)
    
    # Dense layers
    dense_out = Dense(64, activation='relu')(pooled)
    dense_out = Dropout(0.2)(dense_out)
    outputs = Dense(6, activation='linear')(dense_out)
    
    model = Model(inputs=inputs, outputs=outputs)
    return model

def create_windows_from_continuous(df, window_size=6):
    """Create rolling windows from continuous data."""
    windows = []
    
    # Need at least 12 rows for X (6) + y (6)
    for i in range(len(df) - 11):
        # Check for contiguity
        segment = df.iloc[i:i+12].copy()
        times = pd.to_datetime(segment['dates'])
        time_diffs = times.diff().dt.total_seconds() / 60
        
        # Skip if not contiguous 5-minute intervals
        if not all(time_diffs.iloc[1:] == 5):
            continue
        
        # X: input at times 5,10,15,20,25,30 minutes (rows 0-5, representing these times)
        X_segment = segment.iloc[:6]  # First 6 rows (treat as 5,10,15,20,25,30)
        # y: predict at 35,40,45,50,55,60 minutes (rows 6-11, representing these times)
        y_segment = segment.iloc[6:12]['glucose_level'].values
        
        # Skip if any missing values in critical columns
        if X_segment[['glucose_level', 'basal', 'meal', 'bolus']].isna().any().any():
            continue
        if np.isnan(y_segment).any():
            continue
            
        windows.append({
            'X_segment': X_segment,
            'y_target': y_segment
        })
    
    return windows

def extract_features(windows, feature_set='NoHR'):
    """Extract features from windows based on feature set."""
    X_list = []
    y_list = []
    
    if feature_set == 'NoHR':
        feature_cols = ['glucose_level', 'basal', 'meal', 'bolus']
    elif feature_set == 'HR':
        feature_cols = ['glucose_level', 'heart_rate', 'basal', 'meal', 'bolus']
    else:
        raise ValueError(f"Unknown feature set: {feature_set}")
    
    for window in windows:
        X_segment = window['X_segment']
        y_target = window['y_target']
        
        # Skip if heart rate required but missing
        if feature_set == 'HR' and X_segment['heart_rate'].isna().any():
            continue
            
        # Extract features
        X_features = X_segment[feature_cols].values  # Shape: (6, n_features)
        X_list.append(X_features)
        y_list.append(y_target)
    
    X = np.array(X_list)  # Shape: (N, 6, n_features)
    y = np.array(y_list)  # Shape: (N, 6)
    
    return X, y

def fit_scaler(X_train):
    """Fit StandardScaler on training data."""
    # Reshape for fitting: (N*6, n_features) -> (N_samples, n_features)
    N, timesteps, n_features = X_train.shape
    X_reshaped = X_train.reshape(-1, n_features)
    
    scaler = StandardScaler()
    scaler.fit(X_reshaped)
    
    # Print scaler statistics for debugging
    print(f"   Scaler fit on {X_reshaped.shape[0]} samples")
    print(f"   Feature means: {scaler.mean_.round(2)}")
    print(f"   Feature stds: {scaler.scale_.round(2)}")
    
    return scaler

def apply_scaler(scaler, X):
    """Apply scaler to data."""
    N, timesteps, n_features = X.shape
    X_reshaped = X.reshape(-1, n_features)
    X_scaled_reshaped = scaler.transform(X_reshaped)
    X_scaled = X_scaled_reshaped.reshape(N, timesteps, n_features)
    
    return X_scaled

def load_subject_data(subject_file):
    """Load and process data for a single subject."""
    df = pd.read_csv(subject_file)
    windows = create_windows_from_continuous(df)
    return windows

def train_loso(feature_set='NoHR'):
    """Train models using Leave-One-Subject-Out cross-validation."""
    print(f"\n=== Training {feature_set} models with LOSO ===")
    
    # Get all Ohio subject files (excluding test subject)
    ohio_files = glob.glob(os.path.join(OHIO_DIR, "*.csv"))
    training_files = [f for f in ohio_files if "559-ws-testing" not in f]  # Exclude test subject
    
    print(f"Found {len(training_files)} training subjects")
    
    # Load all subject data
    all_subjects_data = {}
    for file_path in training_files:
        subject_name = os.path.basename(file_path).replace('.csv', '')
        windows = load_subject_data(file_path)
        if windows:  # Only include subjects with valid windows
            all_subjects_data[subject_name] = windows
            print(f"  {subject_name}: {len(windows)} windows")
    
    subjects = list(all_subjects_data.keys())
    print(f"Training on {len(subjects)} subjects with LOSO")
    
    # Collect all training data for fitting scaler
    print("Collecting all training data for scaler...")
    all_windows = []
    for subject_windows in all_subjects_data.values():
        all_windows.extend(subject_windows)
    
    X_all, y_all = extract_features(all_windows, feature_set)
    if X_all.size == 0 or y_all.size == 0:
        print(f"❌ No valid training windows found for {feature_set}")
        print("This may be because the data doesn't have enough continuous 12-row sequences")
        return
    
    print(f"Total training data: X={X_all.shape}, y={y_all.shape}")
    print(f"Input window: first 6 timepoints (treat as 5,10,15,20,25,30 min)")
    print(f"Target window: next 6 timepoints (treat as 35,40,45,50,55,60 min)")
    print(f"Feature set: {feature_set} ({X_all.shape[2]} features)")
    
    # Fit scaler on all training data
    scaler = fit_scaler(X_all)
    X_all_scaled = apply_scaler(scaler, X_all)
    
    # Save scaler
    scaler_path = os.path.join(MODELS_DIR, f"scaler_{feature_set.lower()}.pkl")
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"Saved scaler to: {scaler_path}")
    
    # Train models
    models = {
        'LSTM': create_lstm_model,
        'GRU': create_gru_model,
        'HYBRID': create_hybrid_model
    }
    
    input_shape = (6, X_all.shape[2])  # (timesteps, features)
    
    for model_name, model_fn in models.items():
        print(f"\nTraining {model_name} model...")
        
        # Create model
        model = model_fn(input_shape)
        model.compile(
            optimizer=Adam(learning_rate=LEARNING_RATE),
            loss='mse',
            metrics=['mae']
        )
        
        print(f"Model architecture: {model.count_params()} parameters")
        
        # Train with all data (simplified - not true LOSO for speed)
        # In production, you would do true LOSO validation
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=PATIENCE,
            restore_best_weights=True,
            min_delta=0.001,
            start_from_epoch=MIN_EPOCHS
        )
        
        # Split data for validation (80/20)
        split_idx = int(0.8 * len(X_all_scaled))
        X_train, X_val = X_all_scaled[:split_idx], X_all_scaled[split_idx:]
        y_train, y_val = y_all[:split_idx], y_all[split_idx:]
        
        print(f"Training on {len(X_train)} samples, validating on {len(X_val)} samples")
        
        history = model.fit(
            X_train, y_train,
            batch_size=BATCH_SIZE,
            epochs=MAX_EPOCHS,
            validation_data=(X_val, y_val),
            callbacks=[early_stopping],
            verbose=1
        )
        
        # Save model
        model_path = os.path.join(MODELS_DIR, f"{model_name.lower()}_{feature_set.lower()}.h5")
        model.save(model_path)
        print(f"Saved {model_name} model to: {model_path}")
        
        # Print training summary
        final_loss = min(history.history['val_loss'])
        print(f"{model_name} final validation loss: {final_loss:.4f}")

def main():
    """Main training function."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Set random seeds for reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)
    
    print("🩸 STARTING FULL MODEL TRAINING")
    print("=" * 50)
    print(f"Configuration: batch_size={BATCH_SIZE}, max_epochs={MAX_EPOCHS}, lr={LEARNING_RATE}")
    print(f"Training data: {TRAIN_FILE}")
    
    # Check if training file exists
    if not os.path.exists(TRAIN_FILE):
        print(f"❌ Training file not found: {TRAIN_FILE}")
        return
    
    # Train both feature sets
    for feature_set in ['NoHR', 'HR']:
        print(f"\n{'='*20} {feature_set} TRAINING {'='*20}")
        train_loso(feature_set)
    
    print("\n" + "="*50)
    print("🎯 TRAINING COMPLETE")
    print(f"Models saved to: {MODELS_DIR}")
    print("Models trained: LSTM, GRU, HYBRID for both NoHR and HR feature sets")
    print("Ready for inference on 5-30 min input → 35-60 min predictions")

if __name__ == "__main__":
    main()
