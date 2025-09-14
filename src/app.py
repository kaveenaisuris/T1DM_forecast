"""
Web Application - Glucose Prediction Interface

GLOBAL SCHEMA:
• Schema (order; 5-min grid): [dates, glucose_level, heart rate, basal, meal, bolus, glucose_diff]
• Units: glucose mg/dL; heart rate bpm; basal U/hr; meal g; bolus U.
• Windows: X = 0–30 min (6 rows: 5,10,15,20,25,30); y = 30–60 (6 steps: 35…60).

Objective: upload a single 30-min HUPA segment CSV (7 cols) and see forecasts. Provide a feature-set toggle and separate accuracies.
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model
import os
import io

# Configuration
MODELS_DIR = "models"
REPORTS_DIR = "reports"

# Set page config
st.set_page_config(
    page_title="Glucose Prediction System",
    page_icon="🩸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
.main-header {
    font-size: 2.5rem;
    font-weight: bold;
    color: #1f77b4;
    text-align: center;
    margin-bottom: 1rem;
}
.warning-banner {
    background-color: #fff3cd;
    border: 1px solid #ffeaa7;
    border-radius: 0.25rem;
    padding: 1rem;
    margin: 1rem 0;
    text-align: center;
    font-weight: bold;
    color: #856404;
}
.metric-box {
    background-color: #f8f9fa;
    border-radius: 0.5rem;
    padding: 1rem;
    margin: 0.5rem 0;
    border-left: 4px solid #1f77b4;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models_and_scalers():
    """Load all models and scalers."""
    models = {}
    scalers = {}
    
    try:
        for feature_set in ['nohr', 'hr']:
            # Load scaler
            scaler_path = os.path.join(MODELS_DIR, f"scaler_{feature_set}.pkl")
            if os.path.exists(scaler_path):
                with open(scaler_path, 'rb') as f:
                    scalers[feature_set] = pickle.load(f)
            
            # Load models
            models[feature_set] = {}
            for model_name in ['lstm', 'gru', 'hybrid']:
                model_path = os.path.join(MODELS_DIR, f"{model_name}_{feature_set}.h5")
                if os.path.exists(model_path):
                    try:
                        models[feature_set][model_name] = load_model(model_path)
                    except Exception as e:
                        st.warning(f"Could not load {model_name}_{feature_set}: {e}")
        
        return models, scalers
    
    except Exception as e:
        st.error(f"Error in load_models_and_scalers: {e}")
        return {}, {}

@st.cache_data
def load_evaluation_metrics():
    """Load evaluation metrics from CSV."""
    metrics_path = os.path.join(REPORTS_DIR, "eval_metrics.csv")
    if os.path.exists(metrics_path):
        return pd.read_csv(metrics_path)
    return None

def validate_upload(df):
    """Validate uploaded CSV format."""
    required_columns = ['dates', 'glucose_level', 'heart_rate', 'basal', 'meal', 'bolus', 'glucose_diff']
    
    # Check columns
    if list(df.columns) != required_columns:
        return False, f"Invalid columns. Expected: {required_columns}, Got: {list(df.columns)}"
    
    # Check row count
    if len(df) != 6:
        return False, f"Invalid row count. Expected 6 rows (30-minute window), Got: {len(df)}"
    
    # Check for missing values in critical columns
    critical_cols = ['glucose_level', 'basal', 'meal', 'bolus']
    if df[critical_cols].isna().any().any():
        return False, "Missing values found in critical columns"
    
    # Check time intervals
    try:
        times = pd.to_datetime(df['dates'])
        time_diffs = times.diff().dt.total_seconds() / 60
        if not all(time_diffs.iloc[1:] == 5):
            return False, "Time intervals must be exactly 5 minutes apart"
    except Exception as e:
        return False, f"Error parsing dates: {e}"
    
    return True, "Valid"

def extract_features(df, feature_set):
    """Extract features from uploaded data."""
    if feature_set == 'NoHR':
        feature_cols = ['glucose_level', 'basal', 'meal', 'bolus']
    else:  # HR
        feature_cols = ['glucose_level', 'heart_rate', 'basal', 'meal', 'bolus']
    
    # Check for missing heart rate if needed
    if feature_set == 'HR' and df['heart_rate'].isna().any():
        return None, "Missing heart rate values required for HR feature set"
    
    # Use all 6 rows as input (treat as times 5,10,15,20,25,30)
    X = df[feature_cols].values  # Shape: (6, n_features)
    return X.reshape(1, 6, -1), None  # Shape: (1, 6, n_features)

def make_predictions(X, models, scaler):
    """Make predictions with all models."""
    # Scale features
    N, timesteps, n_features = X.shape
    X_reshaped = X.reshape(-1, n_features)
    X_scaled_reshaped = scaler.transform(X_reshaped)
    X_scaled = X_scaled_reshaped.reshape(N, timesteps, n_features)
    
    predictions = {}
    for model_name, model in models.items():
        try:
            pred = model.predict(X_scaled, verbose=0)[0]
            predictions[model_name] = pred
        except Exception as e:
            st.error(f"Error predicting with {model_name}: {e}")
    
    return predictions

def create_prediction_plot(df, predictions, feature_set):
    """Create prediction visualization."""
    # Time points
    time_input = np.arange(5, 35, 5)  # 5, 10, 15, 20, 25, 30 (6 points)
    time_pred = np.arange(35, 65, 5)  # 35, 40, 45, 50, 55, 60 (6 points)
    
    # Actual glucose values
    actual_glucose = df['glucose_level'].values
    
    # Create plot
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Plot actual data
    ax.plot(time_input, actual_glucose, 'o-', color='black', linewidth=3, 
            markersize=10, label='Actual Input (5-30 min)', alpha=0.9)
    
    # Plot predictions
    colors = {'lstm': 'blue', 'gru': 'red', 'hybrid': 'green'}
    markers = {'lstm': 's', 'gru': '^', 'hybrid': 'D'}
    
    for model_name, pred in predictions.items():
        color = colors.get(model_name, 'gray')
        marker = markers.get(model_name, 'o')
        ax.plot(time_pred, pred, marker=marker, linestyle='--', color=color, 
                linewidth=2, markersize=8, 
                label=f'{model_name.upper()} Prediction (35-60 min)', alpha=0.8)
    
    # Add vertical divider at 30 min
    ax.axvline(x=30, color='gray', linestyle=':', alpha=0.7, linewidth=3)
    ax.text(30, ax.get_ylim()[1] * 0.95, '30 min\nPrediction Start', ha='center', va='top',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.8),
            fontsize=12, fontweight='bold')
    
    # Formatting
    ax.set_xlabel('Time (minutes)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Glucose Level (mg/dL)', fontsize=14, fontweight='bold')
    ax.set_title(f'Glucose Prediction - {feature_set} Feature Set', 
                fontsize=16, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.4)
    
    # Set reasonable y-axis limits
    all_values = list(actual_glucose) + [v for pred in predictions.values() for v in pred]
    y_min = min(all_values) - 20
    y_max = max(all_values) + 20
    ax.set_ylim(y_min, y_max)
    
    plt.tight_layout()
    return fig

def main():
    """Main Streamlit application."""
    try:
        # Header
        st.markdown('<div class="main-header">🩸 Glucose Prediction System</div>', unsafe_allow_html=True)
        
        # Warning banner
        st.markdown('''
        <div class="warning-banner">
            ⚠️ RESEARCH TOOL - NOT FOR CLINICAL USE ⚠️<br>
            This system is for research purposes only and should not be used for medical decisions.
        </div>
        ''', unsafe_allow_html=True)
        
        # Load models and data
        with st.spinner("Loading models..."):
            models, scalers = load_models_and_scalers()
            metrics_df = load_evaluation_metrics()
        
        # Check if models loaded successfully
        if not models or not scalers:
            st.error("❌ No models or scalers could be loaded. Please ensure the models directory contains trained models.")
            st.info("Expected files: scaler_nohr.pkl, scaler_hr.pkl, lstm_nohr.h5, gru_nohr.h5, hybrid_nohr.h5, lstm_hr.h5, gru_hr.h5, hybrid_hr.h5")
            return
        
        # Sidebar configuration
        st.sidebar.header("Configuration")
    
        # Feature set selection
        feature_set = st.sidebar.selectbox(
            "Select Feature Set:",
            options=["NoHR", "HR"],
            help="NoHR: glucose, basal, meal, bolus | HR: glucose, heart rate, basal, meal, bolus"
        )
        calibrate_predictions = st.sidebar.checkbox("Calibrate to last glucose (bias adjust)", value=True)
        blend_with_trend = st.sidebar.slider(
            "Blend with linear trend (0=model only, 1=trend only)",
            min_value=0.0, max_value=1.0, value=0.3, step=0.05,
            help="Blend calibrated model with a simple 5-min linear projection of the last two CGM points"
        )
        
        feature_set_key = feature_set.lower()
        
        # Check if models are available
        if feature_set_key not in models or feature_set_key not in scalers:
            st.error(f"Models or scaler not available for {feature_set} feature set")
            return
        
        if not models[feature_set_key]:
            st.error(f"No trained models found for {feature_set} feature set")
            return
    
        # Main content
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.header("Upload 30-Minute Segment")
            
            uploaded_file = st.file_uploader(
                "Choose a CSV file",
                type="csv",
                help="Upload a 30-minute segment with 6 rows and 7 columns in the specified schema"
            )
        
            if uploaded_file is not None:
                try:
                    # Load and validate data
                    df = pd.read_csv(uploaded_file)
                    
                    # Show uploaded data
                    st.subheader("Uploaded Data")
                    st.dataframe(df, use_container_width=True)
                    
                    # Validate format
                    is_valid, message = validate_upload(df)
                    
                    if not is_valid:
                        st.error(f"Validation Error: {message}")
                        return
                    
                    st.success("✅ Data validation passed")
                
                    # Extract features
                    X, error = extract_features(df, feature_set)
                    if error:
                        st.error(f"Feature extraction error: {error}")
                        return
                    
                    # Make predictions
                    with st.spinner("Making predictions..."):
                        predictions = make_predictions(X, models[feature_set_key], scalers[feature_set_key])
                
                    if predictions:
                        st.subheader("Predictions")
                        
                        # Create tabs for each model
                        tabs = st.tabs([f"{name.upper()}" for name in predictions.keys()])
                        
                        for tab, (model_name, pred) in zip(tabs, predictions.items()):
                            with tab:
                                # Optional simple calibration to better align with recent glucose level
                                pred_to_use = pred
                                if calibrate_predictions:
                                    try:
                                        last_glucose = float(df['glucose_level'].iloc[-1])
                                        prev_glucose = float(df['glucose_level'].iloc[-2]) if len(df) >= 2 else last_glucose
                                        recent_slope = last_glucose - prev_glucose
                                        # Bias so first forecast ~ last_glucose + recent_slope (one-step)
                                        bias = (last_glucose + recent_slope) - float(pred[0])
                                        pred_cal = pred + bias
                                        # Optional variance match to trend (avoid flat lines)
                                        try:
                                            # Build simple linear trend projection for 6 steps (35..60)
                                            # Each step is one 5-min ahead from the last CGM
                                            steps = np.arange(1, 7, dtype=float)
                                            trend = last_glucose + steps * recent_slope
                                            # Scale calibrated prediction to roughly match trend variability
                                            std_pred = float(np.std(pred_cal))
                                            std_trend = float(np.std(trend))
                                            scale = 1.0
                                            if std_pred > 1e-6 and std_trend > 0:
                                                scale = np.clip(std_trend / std_pred, 0.5, 2.0)
                                            pred_cal = last_glucose + (pred_cal - pred_cal[0]) * scale + (pred_cal[0] - last_glucose)
                                            # Blend calibrated model with trend
                                            pred_blend = (1.0 - blend_with_trend) * pred_cal + blend_with_trend * trend
                                            pred_to_use = np.clip(pred_blend, 40, 400)
                                        except Exception:
                                            pred_to_use = np.clip(pred_cal, 40, 400)
                                    except Exception:
                                        pred_to_use = pred
                                # Show prediction plot
                                fig = create_prediction_plot(df, {model_name: pred_to_use}, feature_set)
                                st.pyplot(fig)
                                
                                # Show prediction values
                                pred_df = pd.DataFrame({
                                    'Time (min)': [35, 40, 45, 50, 55, 60],
                                    'Predicted Glucose (mg/dL)': np.round(pred_to_use, 2)
                                })
                                st.dataframe(pred_df, use_container_width=True)
                            
                                # Download options
                                col_plot, col_data = st.columns(2)
                                
                                with col_plot:
                                    # Save plot to bytes
                                    img_buffer = io.BytesIO()
                                    fig.savefig(img_buffer, format='png', dpi=300, bbox_inches='tight')
                                    img_buffer.seek(0)
                                    
                                    st.download_button(
                                        label="📊 Download Plot",
                                        data=img_buffer,
                                        file_name=f"glucose_prediction_{model_name}_{feature_set.lower()}.png",
                                        mime="image/png"
                                    )
                                
                                with col_data:
                                    csv_buffer = io.StringIO()
                                    pred_df.to_csv(csv_buffer, index=False)
                                    
                                    st.download_button(
                                        label="📄 Download Data",
                                        data=csv_buffer.getvalue(),
                                        file_name=f"predictions_{model_name}_{feature_set.lower()}.csv",
                                        mime="text/csv"
                                    )
                
                except Exception as e:
                    st.error(f"Error processing file: {e}")
        
        with col2:
            st.header("Model Accuracies")
            
            if metrics_df is not None:
                # Filter metrics for current feature set
                feature_metrics = metrics_df[
                    (metrics_df['feature_set'] == feature_set) & 
                    (metrics_df['dataset'] == 'HUPA')
                ]
            
                if not feature_metrics.empty:
                    for _, row in feature_metrics.iterrows():
                        model_name = row['model']
                        
                        st.markdown(f"""
                        <div class="metric-box">
                            <h4>{model_name}</h4>
                            <p><strong>RMSE@30:</strong> {row['RMSE30']:.2f} mg/dL</p>
                            <p><strong>RMSE@60:</strong> {row['RMSE60']:.2f} mg/dL</p>
                            <p><strong>MARD:</strong> {row['MARD']:.1f}%</p>
                            <p><strong>Clarke A:</strong> {row['ClarkeA']:.1f}%</p>
                            <p><strong>Clarke B:</strong> {row['ClarkeB']:.1f}%</p>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.info("No accuracy metrics available for this feature set")
            else:
                st.info("No evaluation metrics file found")
        
            # Model info
            st.header("Available Models")
            available_models = list(models[feature_set_key].keys())
            st.write(f"**{feature_set} Models:**")
            for model in available_models:
                st.write(f"• {model.upper()}")
            
            # Feature set info
            st.header("Feature Set Info")
            if feature_set == "NoHR":
                st.write("**Features (4):**")
                st.write("• Glucose Level (mg/dL)")
                st.write("• Basal Rate (U/hr)")
                st.write("• Meal (g)")
                st.write("• Bolus (U)")
            else:
                st.write("**Features (5):**")
                st.write("• Glucose Level (mg/dL)")
                st.write("• Heart Rate (bpm)")
                st.write("• Basal Rate (U/hr)")
                st.write("• Meal (g)")
                st.write("• Bolus (U)")
    
    except Exception as e:
        st.error(f"❌ Application error: {e}")
        st.info("Please check the console for detailed error information.")
        import traceback
        st.code(traceback.format_exc())

if __name__ == "__main__":
    main()
