#!/usr/bin/env python3
"""Debug calibration issue."""

import pandas as pd
import numpy as np
from pathlib import Path

# Load the CSV file
ref_df = pd.read_csv('test_data/reference_points.csv')
print("CSV data:")
print(ref_df.head())

# Convert to tuples as CLI does
reference_temps = [(row['x'], row['y'], row['temperature']) for _, row in ref_df.iterrows()]
print(f"\nReference temperatures: {reference_temps}")

# Load thermal data
import rasterio
with rasterio.open('test_data/mock_satellite.tif') as src:
    thermal_array = src.read(1).astype(float)

print(f"\nThermal data shape: {thermal_array.shape}")
print(f"Temperature range: {thermal_array.min():.2f} to {thermal_array.max():.2f}")

# Test indexing
for i, (x, y, temp) in enumerate(reference_temps[:3]):
    print(f"Point {i}: x={x}, y={y}, temp={temp}")
    if 0 <= x < thermal_array.shape[1] and 0 <= y < thermal_array.shape[0]:
        thermal_value = thermal_array[y, x]
        print(f"  Thermal value at ({x}, {y}): {thermal_value}")
    else:
        print(f"  Point ({x}, {y}) is out of bounds!")
