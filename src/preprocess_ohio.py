"""
OHIO XML Preprocessing Script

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
• Targets (report pass/fail) on Ohio: RMSE@30 < 10.16 mg/dL; RMSE@60 ≤ 10.65 mg/dL; MARD ≤ 8%; Clarke A+B ≥ 95%.

Objective: parse 12 XML from data/training/; save 5-min CSVs in 7-col schema; combine 11 for training; make 30-min segments only for the 1 held-out Ohio XML.
"""

import os
import argparse
import pandas as pd
import numpy as np
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
import glob

# Configuration
TEST_SUBJECT_NAME = "559-ws-testing"  # Held-out subject for Ohio testing
XML_DIR = "data/training"
OUTPUT_DIR = "datasets/ohio"
SEGMENTS_DIR = "datasets/ohio_segments_30min"

def parse_datetime(ts_str):
    """Parse datetime string from XML format."""
    return pd.to_datetime(ts_str, format='%d-%m-%Y %H:%M:%S')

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
    
    # Only interpolate where gaps are ≤ 25 minutes
    interpolated = df['glucose_level'].interpolate(method='time', limit_area='inside')
    
    # Restore NaN for large gaps
    for i in range(len(df)):
        if large_gaps.iloc[i]:
            # Find the start of this gap
            gap_start = i - 1
            while gap_start >= 0 and pd.isna(df.iloc[gap_start]['glucose_level']):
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
        
        # Find nearest 5-minute bin
        time_diffs = np.abs((grid - event_time).total_seconds())
        nearest_idx = np.argmin(time_diffs)
        nearest_time = grid[nearest_idx]
        
        # Only snap if within 2.5 minutes
        if time_diffs[nearest_idx] <= 150:  # 2.5 minutes in seconds
            result[nearest_time] += value
    
    return result

def process_temp_basal(temp_basal_events):
    """Convert temp basal events to U/hr rates over their intervals."""
    temp_rates = []
    
    for _, event in temp_basal_events.iterrows():
        start_time = event['ts_begin']
        end_time = event['ts_end']
        rate = event['rate']  # Already in U/hr
        
        temp_rates.append({
            'start': start_time,
            'end': end_time,
            'rate': rate
        })
    
    return temp_rates

def forward_fill_basal(basal_events, temp_basal_rates, grid):
    """Forward fill basal rates with temp basal overrides."""
    result = pd.Series(np.nan, index=grid)
    
    # Sort basal events by time
    basal_events = basal_events.sort_values('ts')
    
    # Apply base basal rates
    current_rate = None
    for _, event in basal_events.iterrows():
        event_time = event['ts']
        rate = event['rate']
        
        # Apply rate from this time forward
        mask = grid >= event_time
        result[mask] = rate
        current_rate = rate
    
    # Apply temporary basal overrides
    for temp_rate in temp_basal_rates:
        start_time = temp_rate['start']
        end_time = temp_rate['end']
        rate = temp_rate['rate']
        
        # Override basal rate in this time range
        mask = (grid >= start_time) & (grid <= end_time)
        result[mask] = rate
    
    return result

def process_ohio_xml(xml_path):
    """Process a single Ohio XML file."""
    print(f"Processing {xml_path}...")
    
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    # Extract patient info
    patient_id = root.get('id')
    
    # Parse glucose levels
    glucose_events = []
    for event in root.find('glucose_level').findall('event'):
        ts = parse_datetime(event.get('ts'))
        value = float(event.get('value'))
        glucose_events.append({'ts': ts, 'glucose_level': value})
    
    glucose_df = pd.DataFrame(glucose_events).set_index('ts').sort_index()
    
    # Parse basal rates
    basal_events = []
    for event in root.find('basal').findall('event'):
        ts = parse_datetime(event.get('ts'))
        rate = float(event.get('value'))
        basal_events.append({'ts': ts, 'rate': rate})
    
    basal_df = pd.DataFrame(basal_events)
    
    # Parse temp basal (if exists)
    temp_basal_rates = []
    temp_basal_elem = root.find('temp_basal')
    if temp_basal_elem is not None:
        temp_basal_events = []
        for event in temp_basal_elem.findall('event'):
            ts_begin = parse_datetime(event.get('ts_begin'))
            ts_end = parse_datetime(event.get('ts_end'))
            rate = float(event.get('value'))
            temp_basal_events.append({
                'ts_begin': ts_begin,
                'ts_end': ts_end,
                'rate': rate
            })
        
        if temp_basal_events:
            temp_basal_df = pd.DataFrame(temp_basal_events)
            temp_basal_rates = process_temp_basal(temp_basal_df)
    
    # Parse bolus events (extract bwz_carb_input as meal)
    bolus_events = []
    meal_events = []
    for event in root.find('bolus').findall('event'):
        ts = parse_datetime(event.get('ts_begin'))
        dose = float(event.get('dose', 0))
        carb_input = float(event.get('bwz_carb_input', 0))
        
        if dose > 0:
            bolus_events.append({'ts': ts, 'bolus': dose})
        if carb_input > 0:
            meal_events.append({'ts': ts, 'meal': carb_input})
    
    bolus_df = pd.DataFrame(bolus_events) if bolus_events else pd.DataFrame(columns=['ts', 'bolus'])
    meal_df = pd.DataFrame(meal_events) if meal_events else pd.DataFrame(columns=['ts', 'meal'])
    
    # Parse heart rate (if available)
    heart_rate_events = []
    hr_elem = root.find('basis_heart_rate')
    if hr_elem is not None:
        for event in hr_elem.findall('event'):
            ts = parse_datetime(event.get('ts'))
            value = float(event.get('value'))
            # Clamp heart rate to [30, 220]
            value = max(30, min(220, value))
            heart_rate_events.append({'ts': ts, 'heart_rate': value})
    
    heart_rate_df = pd.DataFrame(heart_rate_events).set_index('ts').sort_index() if heart_rate_events else None
    
    # Create 5-minute grid
    start_time = glucose_df.index.min()
    end_time = glucose_df.index.max()
    grid = create_5min_grid(start_time, end_time)
    
    # Initialize result DataFrame
    result = pd.DataFrame(index=grid)
    result.index.name = 'dates'
    
    # Process CGM data
    cgm_resampled = glucose_df.reindex(grid)
    cgm_interpolated = interpolate_cgm(cgm_resampled)
    result['glucose_level'] = cgm_interpolated.round().astype('Int64')
    
    # Process heart rate
    if heart_rate_df is not None:
        hr_resampled = heart_rate_df.reindex(grid)
        hr_interpolated = hr_resampled['heart_rate'].interpolate(method='time', limit_area='inside')
        result['heart_rate'] = hr_interpolated.round().astype('Int64')
    else:
        result['heart_rate'] = pd.Series(dtype='Int64', index=grid)
    
    # Process basal rates
    basal_series = forward_fill_basal(basal_df, temp_basal_rates, grid)
    result['basal'] = basal_series.round(2)
    
    # Process meal impulses (snap to bins)
    meal_series = snap_to_5min_bins(meal_df, 'ts', 'meal', grid)
    result['meal'] = meal_series.round(2)
    
    # Process bolus impulses (snap to bins)
    bolus_series = snap_to_5min_bins(bolus_df, 'ts', 'bolus', grid)
    result['bolus'] = bolus_series.round(2)
    
    # Calculate glucose_diff (before rounding glucose)
    glucose_unrounded = cgm_interpolated
    glucose_diff = glucose_unrounded.diff(periods=1)  # g(t) - g(t-5min)
    result['glucose_diff'] = glucose_diff.round(2)
    
    # Drop rows with glucose_level == 0 or heart_rate == 0
    mask = (result['glucose_level'] != 0) & (result['glucose_level'].notna())
    if heart_rate_df is not None:
        mask = mask & (result['heart_rate'] != 0) & (result['heart_rate'].notna())
    
    result = result[mask].copy()
    
    # Reset index to make dates a column
    result = result.reset_index()
    
    # Ensure column order: [dates, glucose_level, heart rate, basal, meal, bolus, glucose_diff]
    columns = ['dates', 'glucose_level', 'heart_rate', 'basal', 'meal', 'bolus', 'glucose_diff']
    result = result[columns]
    
    return result, patient_id

def create_30min_segments(df, subject_name, output_dir):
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
        filename = f"{subject_name}__t0={t0}.csv"
        filepath = os.path.join(output_dir, filename)
        
        segment.to_csv(filepath, index=False)
        segments_created += 1
    
    print(f"Created {segments_created} 30-minute segments for {subject_name}")
    return segments_created

def main():
    """Main processing function."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(SEGMENTS_DIR, exist_ok=True)
    
    parser = argparse.ArgumentParser(description="Preprocess Ohio XML files")
    parser.add_argument("--only_subject", type=str, default=None,
                        help="Process a single subject by base name (e.g., 559-ws-training)")
    args = parser.parse_args()
    
    # Get all XML files
    xml_files = glob.glob(os.path.join(XML_DIR, "*.xml"))
    xml_files.sort()

    single_mode = False
    if args.only_subject:
        target = os.path.join(XML_DIR, f"{args.only_subject}.xml")
        if not os.path.exists(target):
            print(f"❌ Subject XML not found: {target}")
            return
        xml_files = [target]
        single_mode = True
    
    print(f"Found {len(xml_files)} XML file(s)")
    print(f"Test subject: {TEST_SUBJECT_NAME}")
    
    training_dfs = []
    test_df = None
    
    for xml_file in xml_files:
        filename = os.path.basename(xml_file)
        subject_name = filename.replace('.xml', '')
        
        # Process XML file
        df, patient_id = process_ohio_xml(xml_file)
        
        # Save individual CSV
        output_path = os.path.join(OUTPUT_DIR, f"{subject_name}.csv")
        df.to_csv(output_path, index=False)
        
        # Print summary
        meal_count = (df['meal'] > 0).sum()
        bolus_count = (df['bolus'] > 0).sum()
        median_basal = df['basal'].median()
        print(f"  {subject_name}: {len(df)} rows, {meal_count} meals, {bolus_count} boluses, median basal {median_basal:.3f} U/hr")
        
        # Separate training and test subjects
        if subject_name == TEST_SUBJECT_NAME:
            test_df = df
            # Create 30-minute segments only for test subject
            create_30min_segments(df, subject_name, SEGMENTS_DIR)
        else:
            training_dfs.append(df)
    
    # Combine training subjects (skip in single-file mode)
    if training_dfs and not single_mode:
        combined_df = pd.concat(training_dfs, ignore_index=True)
        combined_path = "datasets/ohio_train_all_5min.csv"
        combined_df.to_csv(combined_path, index=False)
        
        print(f"\nCombined training file: {len(combined_df)} rows from {len(training_dfs)} subjects")
        print(f"Saved to: {combined_path}")
    
    print(f"\nProcessing complete!")
    print(f"Individual CSVs saved to: {OUTPUT_DIR}")
    print(f"30-minute segments (test only) saved to: {SEGMENTS_DIR}")

if __name__ == "__main__":
    main()
