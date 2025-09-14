"""
Windowing Script - Build Feature Windows and Scalers

GLOBAL SCHEMA:
• Schema (order; 5-min grid): [dates, glucose_level, heart rate, basal, meal, bolus, glucose_diff]
• Units: glucose mg/dL; heart rate bpm; basal U/hr; meal g; bolus U.
• Windows: X = 0–30 min (6 rows: 5,10,15,20,25,30); y = 30–60 (6 steps: 35…60).

Feature Sets:
• NoHR: X_features = [glucose_level, basal, meal, bolus] → shape (N, 6, 4)
• HR: X_features = [glucose_level, heart_rate, basal, meal, bolus] → shape (N, 6, 5)
• Targets: y = glucose at [35,40,45,50,55,60] → (N, 6)

Objective: produce two feature sets and targets; keep scalers.
"""

import os
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
import glob

# Configuration
TRAIN_FILE = "datasets/ohio_train_all_5min.csv"
OHIO_SEGMENTS_DIR = "datasets/ohio_segments_30min"
HUPA_SEGMENTS_DIR = "datasets/hupa_segments_30min"
MODELS_DIR = "models"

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

def create_windows_from_segments(segments_dir):
    """Create windows from pre-segmented files (30-min segments)."""
    windows = []
    
    segment_files = glob.glob(os.path.join(segments_dir, "*.csv"))
    
    for segment_file in segment_files:
        df = pd.read_csv(segment_file)
        
        # Validate segment has exactly 6 rows
        if len(df) != 6:
            continue
            
        # Check for contiguity
        times = pd.to_datetime(df['dates'])
        time_diffs = times.diff().dt.total_seconds() / 60
        if not all(time_diffs.iloc[1:] == 5):
            continue
        
        # Skip if any missing values in critical columns
        if df[['glucose_level', 'basal', 'meal', 'bolus']].isna().any().any():
            continue
            
        windows.append({
            'X_segment': df,
            'y_target': None,  # No future target available for test segments
            'filename': os.path.basename(segment_file)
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
        
        # Add target if available
        if y_target is not None:
            y_list.append(y_target)
    
    X = np.array(X_list)  # Shape: (N, 6, n_features)
    y = np.array(y_list) if y_list else None  # Shape: (N, 6)
    
    return X, y

def fit_scaler(X_train):
    """Fit StandardScaler on training data."""
    # Reshape for fitting: (N*6, n_features) -> (N_samples, n_features)
    N, timesteps, n_features = X_train.shape
    X_reshaped = X_train.reshape(-1, n_features)
    
    scaler = StandardScaler()
    scaler.fit(X_reshaped)
    
    return scaler

def apply_scaler(scaler, X):
    """Apply scaler to data."""
    N, timesteps, n_features = X.shape
    X_reshaped = X.reshape(-1, n_features)
    X_scaled_reshaped = scaler.transform(X_reshaped)
    X_scaled = X_scaled_reshaped.reshape(N, timesteps, n_features)
    
    return X_scaled

def main():
    """Main windowing function."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    print("Loading training data...")
    if not os.path.exists(TRAIN_FILE):
        print(f"ERROR: Training file not found: {TRAIN_FILE}")
        return
    
    train_df = pd.read_csv(TRAIN_FILE)
    print(f"Loaded {len(train_df)} training rows")
    print(f"Columns: {list(train_df.columns)}")
    
    # Create windows from continuous training data
    print("Creating training windows...")
    train_windows = create_windows_from_continuous(train_df)
    print(f"Created {len(train_windows)} training windows")
    
    # Process both feature sets
    for feature_set in ['NoHR', 'HR']:
        print(f"\nProcessing {feature_set} feature set...")
        
        # Extract training features
        X_train, y_train = extract_features(train_windows, feature_set)
        print(f"Training data shape: X={X_train.shape}, y={y_train.shape}")
        
        # Fit and save scaler
        scaler = fit_scaler(X_train)
        scaler_path = os.path.join(MODELS_DIR, f"scaler_{feature_set.lower()}.pkl")
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
        print(f"Saved scaler to: {scaler_path}")
        
        # Apply scaling to training data
        X_train_scaled = apply_scaler(scaler, X_train)
        
        # Save training data
        train_data_path = os.path.join(MODELS_DIR, f"train_data_{feature_set.lower()}.npz")
        np.savez(train_data_path, X=X_train_scaled, y=y_train)
        print(f"Saved training data to: {train_data_path}")
        
        # Process test segments (Ohio)
        if os.path.exists(OHIO_SEGMENTS_DIR):
            print(f"Processing Ohio test segments for {feature_set}...")
            ohio_windows = create_windows_from_segments(OHIO_SEGMENTS_DIR)
            
            if ohio_windows:
                X_ohio, _ = extract_features(ohio_windows, feature_set)
                if X_ohio.size > 0:
                    X_ohio_scaled = apply_scaler(scaler, X_ohio)
                    
                    # Save Ohio test data
                    ohio_data_path = os.path.join(MODELS_DIR, f"ohio_test_data_{feature_set.lower()}.npz")
                    filenames = [w['filename'] for w in ohio_windows if len(extract_features([w], feature_set)[0]) > 0]
                    np.savez(ohio_data_path, X=X_ohio_scaled, filenames=filenames)
                    print(f"Saved Ohio test data: {X_ohio_scaled.shape} - {ohio_data_path}")
        
        # Process test segments (HUPA)
        if os.path.exists(HUPA_SEGMENTS_DIR):
            print(f"Processing HUPA test segments for {feature_set}...")
            hupa_windows = create_windows_from_segments(HUPA_SEGMENTS_DIR)
            
            if hupa_windows:
                X_hupa, _ = extract_features(hupa_windows, feature_set)
                if X_hupa.size > 0:
                    X_hupa_scaled = apply_scaler(scaler, X_hupa)
                    
                    # Save HUPA test data
                    hupa_data_path = os.path.join(MODELS_DIR, f"hupa_test_data_{feature_set.lower()}.npz")
                    filenames = [w['filename'] for w in hupa_windows if len(extract_features([w], feature_set)[0]) > 0]
                    np.savez(hupa_data_path, X=X_hupa_scaled, filenames=filenames)
                    print(f"Saved HUPA test data: {X_hupa_scaled.shape} - {hupa_data_path}")
    
    print(f"\nWindowing complete!")
    print(f"Scalers and data saved to: {MODELS_DIR}")
    print(f"Feature sets processed: NoHR (4 features), HR (5 features)")

if __name__ == "__main__":
    main()
