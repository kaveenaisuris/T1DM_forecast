# Glucose Prediction System

A comprehensive machine learning system for predicting blood glucose levels using CGM data, basal rates, meal information, bolus doses, and optionally heart rate data.

## ⚠️ Important Notice

**This is a research tool and should NOT be used for clinical decisions or medical treatment.**

## Features

- **Dual Feature Sets**: NoHR (4 features) and HR (5 features with heart rate)
- **Multiple Models**: LSTM, GRU, and Hybrid (LSTM+GRU with attention)
- **Data Processing**: Handles both Ohio T1DM and HUPA datasets
- **Web Interface**: Interactive Streamlit app for predictions
- **Comprehensive Evaluation**: Metrics including RMSE, MARD, and Clarke Error Grid

## System Architecture

### Global Schema
- **7-column format**: `[dates, glucose_level, heart_rate, basal, meal, bolus, glucose_diff]`
- **Units**: glucose (mg/dL), heart rate (bpm), basal (U/hr), meal (g), bolus (U)
- **Time windows**: X = 0–30 min (6 rows), y = 30–60 min (6 predictions)
- **5-minute intervals**: Exact grid with interpolation only for gaps ≤ 25 minutes

### Feature Sets
- **NoHR**: `[glucose_level, basal, meal, bolus]` → shape (N, 6, 4)
- **HR**: `[glucose_level, heart_rate, basal, meal, bolus]` → shape (N, 6, 5)

## Installation

1. **Clone and navigate to the project directory**
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Data Preprocessing

**Ohio T1DM Dataset** (XML files):
```bash
python src/preprocess_ohio.py
```
- Processes 12 XML files from `data/training/`
- Creates individual subject CSVs in `datasets/ohio/`
- Combines 11 subjects for training in `datasets/ohio_train_all_5min.csv`
- Creates 30-min segments for held-out test subject in `datasets/ohio_segments_30min/`

**HUPA Dataset** (CSV file):
```bash
python src/preprocess_hupa.py
```
- Processes single CSV from `data/testing/HUPA0001P.csv`
- Applies unit conversion rules:
  - Basal: ×60 if median < 1 (U/min→U/hr)
  - Meal: ×10 if exchanges detected (max ≤ 12)
- Creates cleaned CSV in `datasets/hupa_clean/hupa_5min.csv`
- Creates 30-min segments in `datasets/hupa_segments_30min/`

### 2. Feature Engineering

```bash
python src/windowing.py
```
- Creates rolling windows from continuous training data
- Builds separate scalers for NoHR and HR feature sets
- Saves training data and scalers to `models/`

### 3. Model Training

```bash
python src/train.py
```
- Trains LSTM, GRU, and Hybrid models for both feature sets
- Uses Leave-One-Subject-Out (LOSO) cross-validation on 11 Ohio subjects
- Configuration: Adam optimizer (lr=1e-3), batch_size=128, max_epochs=50
- Early stopping with patience=5, min_epochs=10
- Saves models to `models/`:
  - `lstm_nohr.h5`, `gru_nohr.h5`, `hybrid_nohr.h5`
  - `lstm_hr.h5`, `gru_hr.h5`, `hybrid_hr.h5`

### 4. Evaluation

```bash
python src/eval.py
```
- Evaluates models on Ohio test segments and HUPA segments
- Generates sample prediction plots for 3 HUPA windows
- Creates LSTM vs GRU comparison plots
- Saves metrics to `reports/eval_metrics.csv`
- Saves plots to `reports/sample_plots/`

**Ohio Target Thresholds**:
- RMSE@30 < 10.16 mg/dL
- RMSE@60 ≤ 10.65 mg/dL
- MARD ≤ 8%
- Clarke A+B ≥ 95%

### 5. Web Application

```bash
streamlit run src/app.py
```

**Features**:
- Upload 30-minute CSV segments (6 rows, 7 columns)
- Toggle between NoHR and HR feature sets
- Real-time predictions from all three models
- Interactive plots with 30-minute divider
- Download plots (PNG) and predictions (CSV)
- Display model accuracies from evaluation

## File Structure

```
├── data/
│   ├── training/          # Ohio XML files (12 subjects)
│   └── testing/           # HUPA CSV file
├── datasets/
│   ├── ohio/              # Individual subject CSVs
│   ├── ohio_segments_30min/  # Test segments
│   ├── hupa_clean/        # Processed HUPA data
│   └── hupa_segments_30min/  # HUPA test segments
├── models/                # Trained models and scalers
├── reports/               # Evaluation metrics and plots
├── src/                   # Source code
│   ├── preprocess_ohio.py
│   ├── preprocess_hupa.py
│   ├── windowing.py
│   ├── train.py
│   ├── eval.py
│   └── app.py
├── requirements.txt
└── README.md
```

## Data Processing Details

### Ohio T1DM Dataset
- **CGM**: 5-minute intervals, interpolated only for gaps ≤ 25 minutes
- **Basal**: Forward-filled between changes, temp basal overrides applied
- **Bolus**: Snap-and-sum to nearest 5-minute bins
- **Meals**: Uses `bwz_carb_input` from bolus events (ignores meal table)
- **Heart Rate**: Clamped to [30, 220] bpm range

### HUPA Dataset
- **Unit Conversion**: Automatic detection and conversion
- **CGM**: Same interpolation rules as Ohio
- **Cleaning**: Drops rows with glucose=0 or heart_rate=0

### Quality Checks
- Strict 5-minute grid enforcement
- Contiguity validation for all windows
- Missing value handling with appropriate exclusions
- Rounding: basal/meal/bolus/glucose_diff to 2 decimal places

## Model Architecture

### LSTM Model
- 2 LSTM layers (64→32 units)
- Dropout (0.2)
- Dense output (6 units)

### GRU Model  
- 2 GRU layers (64→32 units)
- Dropout (0.2)
- Dense output (6 units)

### Hybrid Model
- Parallel LSTM and GRU branches (64→32 units each)
- Attention mechanism between branches
- Global average pooling
- Dense layers (64→6 units) with dropout

## Evaluation Metrics

- **RMSE@30**: Root Mean Square Error at 30-minute horizon
- **RMSE@60**: Root Mean Square Error at 60-minute horizon
- **MARD**: Mean Absolute Relative Difference
- **Clarke Error Grid**: Percentage in zones A and B

## Run Order

Execute scripts in this order for complete system setup:

1. `python src/preprocess_ohio.py`
2. `python src/preprocess_hupa.py`
3. `python src/windowing.py`
4. `python src/train.py`
5. `python src/eval.py`
6. `streamlit run src/app.py`

## Notes

- Training may take significant time depending on hardware
- GPU acceleration recommended for model training
- Web app requires trained models and scalers in `models/` directory
- All timestamps are processed in original dataset timezone
- System designed for research and educational purposes only
