"""
HUPA CSV Preprocessing Script

GLOBAL SCHEMA:
• Schema (order; 5-min grid): [dates, glucose_level, heart rate, basal, meal, bolus, glucose_diff]
• Units: glucose mg/dL; heart rate bpm; basal U/hr; meal g; bolus U.
• Windows: X = 0–30 min (6 rows: 5,10,15,20,25,30); y = 30–60 (6 steps: 35…60).
• Impulses: meal/bolus snap-and-sum to nearest 5-min bin; never interpolate.
• CGM: resample to exact 5-min grid; interpolate only if gap ≤ 25 min; never across warm-up/replacement; then drop glucose_level==0.
• Heart rate: clamp to [30, 220]; drop heart rate==0 rows.
• Basal: forward-fill between changes; convert temp-basal totals to U/hr over their interval.
• glucose_diff: compute g(t) − g(t−5) from unrounded CGM; then round diff to 2-dp.
• Rounding: basal/meal/bolus/glucose_diff → 2-dp; CGM & HR → integers.

HUPA Unit Rules:
• Basal: if median(basal) < 1 → ×60 (U/min→U/hr); else keep as is
• Meal: if values look like "exchanges" (small integers, max ≤ 12) → ×10 to grams; else keep grams

Objective: align the single HUPA CSV to the same 7-col schema; then make 30-min segments.
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Configuration
INPUT_FILE = "data/testing/HUPA0001P.csv"
OUTPUT_DIR = "datasets/hupa_clean"
SEGMENTS_DIR = "datasets/hupa_segments_30min"

def create_5min_grid(start_time, end_time):
    """Create exact 5-minute grid."""
    # Round start time to nearest 5-minute mark
    start_rounded = start_time.replace(second=0, microsecond=0)
    minute = start_rounded.minute
    minute_rounded = (minute // 5) * 5
    start_rounded = start_rounded.replace(minute=minute_rounded)
    
    # Generate 5-minute intervals
    times = []
    current = start_rounded
    while current <= end_time:
        times.append(current)
        current += timedelta(minutes=5)
    
    return pd.DatetimeIndex(times)

def interpolate_cgm(df, max_gap_minutes=25):
    """Interpolate CGM values only if gap ≤ 25 minutes."""
    df = df.copy()
    df['time_diff'] = df.index.to_series().diff().dt.total_seconds() / 60
    
    # Identify gaps > 25 minutes
    large_gaps = df['time_diff'] > max_gap_minutes
    
    # Get the glucose column (could be named differently)
    glucose_col = df.columns[0] if 'glucose_level' not in df.columns else 'glucose_level'
    
    # Only interpolate where gaps are ≤ 25 minutes
    interpolated = df[glucose_col].interpolate(method='time', limit_area='inside')
    
    # Restore NaN for large gaps
    for i in range(len(df)):
        if large_gaps.iloc[i]:
            # Find the start of this gap
            gap_start = i - 1
            while gap_start >= 0 and pd.isna(df.iloc[gap_start][glucose_col]):
                gap_start -= 1
            
            # Set values in gap to NaN
            if gap_start >= 0:
                interpolated.iloc[gap_start+1:i+1] = np.nan
    
    return interpolated

def snap_to_5min_bins(events_df, time_col, value_col, grid):
    """Snap events to nearest 5-minute bins and sum values."""
    result = pd.Series(0.0, index=grid)
    
    for _, row in events_df.iterrows():
        event_time = row[time_col]
        value = row[value_col]
        
        if pd.isna(value) or value == 0:
            continue
            
        # Find nearest 5-minute bin
        time_diffs = np.abs((grid - event_time).total_seconds())
        nearest_idx = np.argmin(time_diffs)
        nearest_time = grid[nearest_idx]
        
        # Only snap if within 2.5 minutes
        if time_diffs[nearest_idx] <= 150:  # 2.5 minutes in seconds
            result[nearest_time] += value
    
    return result

def apply_hupa_unit_rules(df):
    """Apply HUPA-specific unit conversion rules."""
    df = df.copy()
    
    # Basal unit conversion
    median_basal = df['basal_rate'].median()
    basal_multiplied = False
    
    if median_basal < 1:
        df['basal_rate'] = df['basal_rate'] * 60
        basal_multiplied = True
        print(f"Basal rates multiplied by 60 (U/min→U/hr). New median: {df['basal_rate'].median():.3f}")
    else:
        print(f"Basal rates kept as-is (already U/hr). Median: {median_basal:.3f}")
    
    # Meal unit conversion (check if values look like exchanges)
    meal_values = df['carb_input'][df['carb_input'] > 0]
    meal_multiplied = False
    
    if len(meal_values) > 0:
        max_meal = meal_values.max()
        # Check if values look like exchanges (mostly small integers, max ≤ 12)
        is_mostly_integers = (meal_values % 1 == 0).mean() > 0.8  # 80% are integers
        is_small_values = max_meal <= 12
        
        if is_mostly_integers and is_small_values:
            df['carb_input'] = df['carb_input'] * 10
            meal_multiplied = True
            print(f"Meal values multiplied by 10 (exchanges→grams). Max was {max_meal}, now {df['carb_input'].max()}")
        else:
            print(f"Meal values kept as-is (already grams). Max: {max_meal}")
    else:
        print("No meal values found")
    
    return df, basal_multiplied, meal_multiplied

def process_hupa_csv(csv_path):
    """Process the HUPA CSV file."""
    print(f"Processing {csv_path}...")
    
    # Load CSV
    df = pd.read_csv(csv_path, delimiter=';')
    print(f"Loaded {len(df)} rows with columns: {list(df.columns)}")
    
    # Parse datetime
    df['time'] = pd.to_datetime(df['time'])
    
    # Apply HUPA unit rules
    df, basal_multiplied, meal_multiplied = apply_hupa_unit_rules(df)
    
    # Create 5-minute grid
    start_time = df['time'].min()
    end_time = df['time'].max()
    grid = create_5min_grid(start_time, end_time)
    
    # Initialize result DataFrame
    result = pd.DataFrame(index=grid)
    result.index.name = 'dates'
    
    # Map glucose values to grid
    glucose_df = df.set_index('time')[['glucose']].rename(columns={'glucose': 'glucose_level'})
    cgm_resampled = glucose_df.reindex(grid)
    cgm_interpolated = interpolate_cgm(cgm_resampled)
    result['glucose_level'] = cgm_interpolated.round().astype('Int64')
    
    # Map heart rate values to grid
    hr_df = df.set_index('time')[['heart_rate']]
    # Clamp heart rate to [30, 220]
    hr_df['heart_rate'] = hr_df['heart_rate'].clip(30, 220)
    hr_resampled = hr_df.reindex(grid)
    hr_interpolated = hr_resampled['heart_rate'].interpolate(method='time', limit_area='inside')
    result['heart_rate'] = hr_interpolated.round().astype('Int64')
    
    # Process basal rates (forward fill)
    basal_df = df[df['basal_rate'].notna()].copy()
    basal_series = pd.Series(np.nan, index=grid)
    
    for _, row in basal_df.iterrows():
        event_time = row['time']
        rate = row['basal_rate']
        # Apply rate from this time forward
        mask = grid >= event_time
        basal_series[mask] = rate
    
    result['basal'] = basal_series.round(2)
    
    # Process meal impulses (snap to bins)
    meal_df = df[df['carb_input'] > 0].copy() if 'carb_input' in df.columns else pd.DataFrame()
    if not meal_df.empty:
        meal_series = snap_to_5min_bins(meal_df, 'time', 'carb_input', grid)
        result['meal'] = meal_series.round(2)
    else:
        result['meal'] = 0.0
    
    # Process bolus impulses (snap to bins)
    bolus_df = df[df['bolus_volume_delivered'] > 0].copy() if 'bolus_volume_delivered' in df.columns else pd.DataFrame()
    if not bolus_df.empty:
        bolus_series = snap_to_5min_bins(bolus_df, 'time', 'bolus_volume_delivered', grid)
        result['bolus'] = bolus_series.round(2)
    else:
        result['bolus'] = 0.0
    
    # Calculate glucose_diff (before rounding glucose)
    glucose_unrounded = cgm_interpolated
    glucose_diff = glucose_unrounded.diff(periods=1)  # g(t) - g(t-5min)
    result['glucose_diff'] = glucose_diff.round(2)
    
    # Drop rows with glucose_level == 0 or heart_rate == 0
    initial_rows = len(result)
    mask = (result['glucose_level'] != 0) & (result['glucose_level'].notna())
    mask = mask & (result['heart_rate'] != 0) & (result['heart_rate'].notna())
    result = result[mask].copy()
    
    rows_dropped = initial_rows - len(result)
    print(f"Dropped {rows_dropped} rows due to glucose_level==0 or heart_rate==0")
    
    # Reset index to make dates a column
    result = result.reset_index()
    
    # Ensure column order: [dates, glucose_level, heart rate, basal, meal, bolus, glucose_diff]
    columns = ['dates', 'glucose_level', 'heart_rate', 'basal', 'meal', 'bolus', 'glucose_diff']
    result = result[columns]
    
    return result, basal_multiplied, meal_multiplied

def create_30min_segments(df, output_dir):
    """Create 30-minute (6 row) rolling windows."""
    os.makedirs(output_dir, exist_ok=True)
    
    segments_created = 0
    for i in range(len(df) - 5):  # Need 6 consecutive rows
        segment = df.iloc[i:i+6].copy()
        
        # Check for contiguity (each row should be 5 minutes apart)
        times = pd.to_datetime(segment['dates'])
        time_diffs = times.diff().dt.total_seconds() / 60
        
        # Skip if not contiguous 5-minute intervals
        if not all(time_diffs.iloc[1:] == 5):
            continue
        
        # Create filename with t0 timestamp
        t0 = times.iloc[0].strftime('%Y-%m-%d_%H-%M')
        filename = f"hupa__t0={t0}.csv"
        filepath = os.path.join(output_dir, filename)
        
        segment.to_csv(filepath, index=False)
        segments_created += 1
    
    print(f"Created {segments_created} 30-minute segments")
    return segments_created

def main():
    """Main processing function."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(SEGMENTS_DIR, exist_ok=True)
    
    # Process HUPA CSV
    df, basal_multiplied, meal_multiplied = process_hupa_csv(INPUT_FILE)
    
    # Save cleaned 5-minute CSV
    output_path = os.path.join(OUTPUT_DIR, "hupa_5min.csv")
    df.to_csv(output_path, index=False)
    
    # Print summary
    meal_count = (df['meal'] > 0).sum()
    bolus_count = (df['bolus'] > 0).sum()
    median_basal = df['basal'].median()
    
    print(f"\nHUPA Processing Summary:")
    print(f"  Final dataset: {len(df)} rows")
    print(f"  Meals > 0: {meal_count}")
    print(f"  Boluses > 0: {bolus_count}")
    print(f"  Post-conversion median basal: {median_basal:.3f} U/hr")
    print(f"  Basal ×60 applied: {basal_multiplied}")
    print(f"  Meal exchanges→×10 applied: {meal_multiplied}")
    print(f"  Saved to: {output_path}")
    
    # Create 30-minute segments
    segments_created = create_30min_segments(df, SEGMENTS_DIR)
    print(f"  30-minute segments saved to: {SEGMENTS_DIR}")
    
    print(f"\nHUPA processing complete!")

if __name__ == "__main__":
    main()
