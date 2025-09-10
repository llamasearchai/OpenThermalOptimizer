#!/usr/bin/env python3
"""Generate mock thermal data for testing OpenThermalOptimizer."""

import numpy as np
import rasterio
from rasterio.transform import from_bounds
import os

def generate_mock_thermal_data(output_path: str, width: int = 500, height: int = 500):
    """Generate mock thermal data with realistic features."""

    # Create base temperature field (20-40°C range)
    base_temp = np.random.normal(25, 5, (height, width))

    # Add thermal plumes (hot regions)
    for i in range(3):
        center_y = np.random.randint(100, height-100)
        center_x = np.random.randint(100, width-100)
        radius = np.random.randint(20, 50)

        y_coords, x_coords = np.ogrid[:height, :width]
        dist_from_center = np.sqrt((x_coords - center_x)**2 + (y_coords - center_y)**2)

        # Create plume with temperature increase
        plume_mask = dist_from_center <= radius
        plume_intensity = np.exp(-dist_from_center[plume_mask] / (radius/3))
        base_temp[plume_mask] += plume_intensity * np.random.uniform(10, 25)

    # Add some noise
    noise = np.random.normal(0, 1, (height, width))
    thermal_data = base_temp + noise

    # Ensure realistic temperature range
    thermal_data = np.clip(thermal_data, -10, 100)

    # Convert to float32 (typical for thermal data)
    thermal_data = thermal_data.astype(np.float32)

    # Save as GeoTIFF
    transform = from_bounds(-180, -90, 180, 90, width, height)

    with rasterio.open(
        output_path,
        'w',
        driver='GTiff',
        height=height,
        width=width,
        count=1,
        dtype=thermal_data.dtype,
        crs='EPSG:4326',
        transform=transform,
    ) as dst:
        dst.write(thermal_data, 1)

    print(f"✓ Generated mock thermal data: {output_path}")
    print(f"  - Temperature range: {thermal_data.min():.1f}°C to {thermal_data.max():.1f}°C")
    return thermal_data

def generate_mock_reference_points(output_path: str, thermal_data: np.ndarray):
    """Generate mock reference temperature measurements."""

    height, width = thermal_data.shape
    n_points = 10

    points = []
    for i in range(n_points):
        # Random positions
        x = np.random.randint(0, width)
        y = np.random.randint(0, height)

        # Get temperature at that location
        temp = thermal_data[y, x]

        # Add some measurement error
        measured_temp = temp + np.random.normal(0, 2)

        points.append({
            'x': x,
            'y': y,
            'temperature': round(measured_temp, 2)
        })

    # Save as CSV
    import csv
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['x', 'y', 'temperature'])
        writer.writeheader()
        writer.writerows(points)

    print(f"✓ Generated {n_points} mock reference points: {output_path}")

def main():
    """Generate mock data for testing."""

    print("🔥 Generating mock thermal data for OpenThermalOptimizer testing...")

    # Create test data directory
    os.makedirs('test_data', exist_ok=True)

    # Generate satellite thermal data
    satellite_data = generate_mock_thermal_data('test_data/mock_satellite.tif')

    # Generate reference points for calibration
    generate_mock_reference_points('test_data/reference_points.csv', satellite_data)

    # Generate ground camera data (simpler format)
    ground_data = generate_mock_thermal_data('test_data/mock_ground_camera.tif', 640, 480)

    print("\n📁 Mock data files created:")
    print("  - test_data/mock_satellite.tif (satellite thermal data)")
    print("  - test_data/reference_points.csv (calibration reference points)")
    print("  - test_data/mock_ground_camera.tif (ground camera data)")

    print("\n🚀 Ready for testing! Use these files with OpenThermalOptimizer CLI commands.")

if __name__ == '__main__':
    main()
