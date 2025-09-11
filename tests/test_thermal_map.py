"""Tests for thermal mapping."""

import numpy as np
import pytest

from openthermaloptimizer.processing.thermal_map import ThermalMapper


class TestThermalMapper:
    """Test thermal mapping functionality."""

    def test_thermal_mapper_initialization(self, config):
        """Test thermal mapper initialization."""
        mapper = ThermalMapper(config.processing.model_dump())

        assert mapper.config is not None

    def test_create_thermal_map(self, config, sample_thermal_data):
        """Test thermal map creation."""
        mapper = ThermalMapper(config.processing.model_dump())

        thermal_map = mapper.create_thermal_map(sample_thermal_data)

        required_keys = [
            'temperature_data', 'metrics', 'hotspots', 'plumes',
            'contours', 'timestamp'
        ]

        for key in required_keys:
            assert key in thermal_map

        assert thermal_map['temperature_data'].shape == sample_thermal_data.shape
        assert 'mean_temperature' in thermal_map['metrics']
        assert 'max_temperature' in thermal_map['metrics']
        assert 'hot_spot_count' in thermal_map['metrics']

    def test_detect_hotspots_statistical(self, config, sample_thermal_data):
        """Test statistical hotspot detection."""
        mapper = ThermalMapper(config.processing.model_dump())

        hotspots = mapper.detect_hotspots(sample_thermal_data, method='statistical')

        assert isinstance(hotspots, list)

        # Should detect some hotspots in our test data
        if len(hotspots) > 0:
            hotspot = hotspots[0]
            required_keys = ['id', 'centroid', 'area', 'max_temperature', 'mean_temperature', 'intensity']

            for key in required_keys:
                assert key in hotspot

            assert isinstance(hotspot['centroid'], tuple)
            assert len(hotspot['centroid']) == 2

    def test_detect_thermal_plumes(self, config, sample_thermal_data):
        """Test thermal plume detection."""
        mapper = ThermalMapper(config.processing.model_dump())

        plumes = mapper.detect_thermal_plumes(sample_thermal_data)

        assert isinstance(plumes, list)

        if len(plumes) > 0:
            plume = plumes[0]
            required_keys = [
                'id', 'centroid', 'area', 'max_temperature', 'mean_temperature',
                'temperature_range', 'direction', 'extent'
            ]

            for key in required_keys:
                assert key in plume

    def test_create_temperature_contours(self, config, sample_thermal_data):
        """Test temperature contour creation."""
        mapper = ThermalMapper(config.processing.model_dump())

        contours = mapper.create_temperature_contours(sample_thermal_data)

        assert isinstance(contours, list)

        if len(contours) > 0:
            contour = contours[0]
            required_keys = ['level', 'coordinates', 'length', 'area']

            for key in required_keys:
                assert key in contour

            assert isinstance(contour['coordinates'], list)

    def test_merge_thermal_maps(self, config, sample_thermal_data):
        """Test thermal map merging."""
        mapper = ThermalMapper(config.processing.model_dump())

        # Create multiple thermal maps
        thermal_maps = []
        for i in range(3):
            thermal_map = mapper.create_thermal_map(sample_thermal_data + np.random.normal(0, 1, sample_thermal_data.shape))
            thermal_maps.append(thermal_map)

        # Test different merge methods
        merged_max = mapper.merge_thermal_maps(thermal_maps, method='maximum')
        merged_min = mapper.merge_thermal_maps(thermal_maps, method='minimum')
        merged_avg = mapper.merge_thermal_maps(thermal_maps, method='weighted_average')

        for merged_map in [merged_max, merged_min, merged_avg]:
            assert 'temperature_data' in merged_map
            assert 'metrics' in merged_map
            assert 'hotspots' in merged_map
            assert 'plumes' in merged_map
            assert 'contours' in merged_map

        # Check that source maps count is correct
        assert merged_avg['source_maps'] == len(thermal_maps)

    def test_calculate_thermal_metrics(self, sample_thermal_data):
        """Test thermal metrics calculation."""
        from openthermaloptimizer.utils import calculate_thermal_metrics

        metrics = calculate_thermal_metrics(sample_thermal_data)

        required_keys = [
            'mean_temperature', 'max_temperature', 'min_temperature',
            'std_temperature', 'thermal_range', 'hot_spot_count'
        ]

        for key in required_keys:
            assert key in metrics
            assert isinstance(metrics[key], (int, float))
            if not np.isnan(metrics[key]):
                assert np.isfinite(metrics[key])

    def test_hotspot_detection_clustering(self, config, sample_thermal_data):
        """Test clustering-based hotspot detection."""
        mapper = ThermalMapper(config.processing.model_dump())

        hotspots = mapper.detect_hotspots(sample_thermal_data, method='clustering')

        assert isinstance(hotspots, list)

        if len(hotspots) > 0:
            hotspot = hotspots[0]
            assert 'coordinates' in hotspot
            assert isinstance(hotspot['coordinates'], list)
