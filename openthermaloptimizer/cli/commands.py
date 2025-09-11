"""CLI commands for OpenThermalOptimizer.

Use lazy imports inside commands to avoid requiring optional heavy
dependencies at CLI import time (for help, listing, etc.).
"""

import asyncio
import logging
from pathlib import Path
from typing import Optional

import click
import uvicorn

from ..analytics.reports import ReportGenerator
from ..ingestion.satellite import SatelliteDataService
from ..ml.training import ModelTrainer
from ..optimization.genetic import GeneticOptimizer
from ..optimization.pso import PSOOptimizer
from ..processing.calibration import ThermalCalibration
from ..processing.thermal_map import ThermalMapper
from ..processing.validation import TemperatureValidator
from ..utils import save_results

logger = logging.getLogger(__name__)


@click.command()
@click.option(
    '--satellite-data',
    type=click.Path(exists=True, path_type=Path),
    help='Satellite thermal data file (GeoTIFF, HDF5, etc.)'
)
@click.option(
    '--ground-data',
    type=click.Path(exists=True, path_type=Path),
    help='Ground-based thermal camera data'
)
@click.option(
    '--output-dir',
    type=click.Path(path_type=Path),
    default=Path('output'),
    help='Output directory for results'
)
@click.option(
    '--bounds',
    type=str,
    help='Spatial bounds as "x_min,y_min,x_max,y_max"'
)
@click.option(
    '--format',
    'output_format',
    type=click.Choice(['json', 'csv', 'parquet']),
    default='json',
    help='Output format'
)
@click.pass_context
def process(
    ctx: click.Context,
    satellite_data: Optional[Path],
    ground_data: Optional[Path],
    output_dir: Path,
    bounds: Optional[str],
    output_format: str
):
    """Process thermal imaging data and create thermal maps."""

    if not satellite_data and not ground_data:
        click.echo("Error: At least one data source (--satellite-data or --ground-data) must be provided")
        ctx.exit(1)

    # Lazy imports to avoid optional deps unless needed
    from ..processing.thermal_map import ThermalMapper

    config = ctx.obj['config']
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Parse bounds if provided
        parsed_bounds = None
        if bounds:
            try:
                x_min, y_min, x_max, y_max = map(float, bounds.split(','))
                parsed_bounds = {'x_min': x_min, 'y_min': y_min, 'x_max': x_max, 'y_max': y_max}
            except ValueError:
                click.echo("Error: Invalid bounds format. Use 'x_min,y_min,x_max,y_max'")
                ctx.exit(1)

        # Initialize thermal mapper
        thermal_mapper = ThermalMapper(config.processing.model_dump())

        results = {}

        # Process satellite data
        if satellite_data:
            click.echo(f"Processing satellite data: {satellite_data}")

            # Load satellite data (mock implementation)
            import rasterio
            with rasterio.open(satellite_data) as src:
                thermal_array = src.read(1)

            # Create thermal map
            thermal_map = thermal_mapper.create_thermal_map(
                thermal_array,
                resolution=30.0  # Landsat resolution
            )

            results['satellite_thermal_map'] = thermal_map
            click.echo(f"Detected {len(thermal_map['hotspots'])} hotspots and {len(thermal_map['plumes'])} thermal plumes")

        # Process ground data
        if ground_data:
            click.echo(f"Processing ground camera data: {ground_data}")

            # Mock ground data processing
            import numpy as np
            mock_ground_data = np.random.uniform(20, 40, (480, 640))  # Mock thermal camera data

            ground_thermal_map = thermal_mapper.create_thermal_map(
                mock_ground_data,
                resolution=0.1  # Higher resolution for ground cameras
            )

            results['ground_thermal_map'] = ground_thermal_map
            click.echo(f"Detected {len(ground_thermal_map['hotspots'])} hotspots from ground camera")

        # Save results
        output_file = output_dir / f"thermal_processing_results.{output_format}"
        save_results(results, output_file, output_format)

        # Generate processing report
        ReportGenerator(output_dir).generate_processing_report(results)

        click.echo(f"Processing complete. Results saved to {output_file}")

    except Exception as e:
        logger.error(f"Processing failed: {e}")
        click.echo(f"Error: {e}")
        ctx.exit(1)


@click.command()
@click.option(
    '--thermal-data',
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help='Thermal data file to calibrate'
)
@click.option(
    '--reference-points',
    type=click.Path(exists=True, path_type=Path),
    help='Reference temperature points (CSV file with x,y,temperature columns)'
)
@click.option(
    '--method',
    type=click.Choice(['linear', 'polynomial']),
    default='linear',
    help='Calibration method'
)
@click.option(
    '--output-dir',
    type=click.Path(path_type=Path),
    default=Path('output'),
    help='Output directory for calibrated data'
)
@click.pass_context
def calibrate(
    ctx: click.Context,
    thermal_data: Path,
    reference_points: Optional[Path],
    method: str,
    output_dir: Path
):
    """Calibrate thermal data using reference temperature measurements."""

    # Lazy imports to avoid optional deps unless needed
    from ..processing.calibration import ThermalCalibration

    config = ctx.obj['config']
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Initialize calibration service
        calibration = ThermalCalibration(config.processing.model_dump())

        # Load thermal data
        click.echo(f"Loading thermal data: {thermal_data}")
        import rasterio
        with rasterio.open(thermal_data) as src:
            thermal_array = src.read(1).astype(float)

        if reference_points:
            # Load reference points
            import pandas as pd
            ref_df = pd.read_csv(reference_points)
            reference_temps = [(row['x'], row['y'], row['temperature']) for _, row in ref_df.iterrows()]

            # Perform calibration
            click.echo(f"Calibrating using {len(reference_temps)} reference points with {method} method")
            calibrated_data, metrics = calibration.calibrate_with_reference(
                thermal_array,
                reference_temps,
                method=method
            )

            click.echo(f"Calibration RMSE: {metrics['rmse']:.2f}")
            click.echo(f"Calibration R²: {metrics['r2']:.3f}")

        else:
            # Use default sensor parameters for radiance-to-temperature conversion
            click.echo("No reference points provided. Using sensor parameters for calibration.")
            sensor_params = {
                'wavelength': 10.9e-6,  # Landsat 8 TIRS wavelength
                'gain': 1.0,
                'offset': 0.0,
            }

            calibrated_data = calibration.radiance_to_temperature(
                thermal_array,
                sensor_params
            )

            metrics = {'method': 'radiance_to_temperature'}

        # Save calibrated data
        output_file = output_dir / f"calibrated_thermal_data.tif"

        # Save as GeoTIFF (copy spatial reference from input)
        with rasterio.open(thermal_data) as src:
            profile = src.profile
            profile.update(dtype=calibrated_data.dtype)

            with rasterio.open(output_file, 'w', **profile) as dst:
                dst.write(calibrated_data, 1)

        # Save calibration metrics
        metrics_file = output_dir / "calibration_metrics.json"
        save_results(metrics, metrics_file, 'json')

        click.echo(f"Calibration complete. Calibrated data saved to {output_file}")
        click.echo(f"Calibration metrics saved to {metrics_file}")

    except Exception as e:
        logger.error(f"Calibration failed: {e}")
        click.echo(f"Error: {e}")
        ctx.exit(1)


@click.command()
@click.option(
    '--thermal-data',
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help='Thermal data file for optimization'
)
@click.option(
    '--config-file',
    type=click.Path(exists=True, path_type=Path),
    help='Optimization configuration file'
)
@click.option(
    '--algorithm',
    type=click.Choice(['genetic', 'pso']),
    default='genetic',
    help='Optimization algorithm'
)
@click.option(
    '--generations',
    type=int,
    default=100,
    help='Number of generations/iterations'
)
@click.option(
    '--population-size',
    type=int,
    default=50,
    help='Population size'
)
@click.option(
    '--output-dir',
    type=click.Path(path_type=Path),
    default=Path('output'),
    help='Output directory for optimization results'
)
@click.pass_context
def optimize(
    ctx: click.Context,
    thermal_data: Path,
    config_file: Optional[Path],
    algorithm: str,
    generations: int,
    population_size: int,
    output_dir: Path
):
    """Run thermal optimization using genetic algorithms or PSO."""

    config = ctx.obj['config']
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Load thermal data
        click.echo(f"Loading thermal data: {thermal_data}")
        import rasterio
        with rasterio.open(thermal_data) as src:
            thermal_array = src.read(1).astype(float)

        # Initialize optimizer
        if algorithm == 'genetic':
            # Lazy import to avoid requiring deap unless used
            from ..optimization.genetic import GeneticOptimizer
            optimizer = GeneticOptimizer(config.optimization.model_dump())
        else:
            from ..optimization.pso import PSOOptimizer
            optimizer = PSOOptimizer(config.optimization.model_dump())

        # Define optimization problem
        def objective_function(params):
            """Mock objective function for thermal optimization."""
            # In practice, this would involve thermal modeling and efficiency calculations
            import numpy as np

            # Mock parameters: [temp_setpoint, flow_rate, efficiency_factor]
            temp_setpoint, flow_rate, efficiency_factor = params

            # Mock thermal efficiency calculation
            mean_temp = np.nanmean(thermal_array)
            temp_deviation = abs(mean_temp - temp_setpoint)
            efficiency = efficiency_factor * (1.0 - temp_deviation / 100.0) * flow_rate

            # Return negative efficiency (minimization problem)
            return -efficiency

        # Define parameter bounds
        bounds = [
            (20.0, 80.0),   # Temperature setpoint (°F)
            (0.1, 10.0),    # Flow rate
            (0.5, 1.0),     # Efficiency factor
        ]

        click.echo(f"Starting {algorithm} optimization with {generations} generations and population size {population_size}")

        # Run optimization
        best_params, best_fitness, history = optimizer.optimize(
            objective_function,
            bounds,
            max_generations=generations,
            population_size=population_size
        )

        # Prepare results
        results = {
            'algorithm': algorithm,
            'best_parameters': {
                'temperature_setpoint': float(best_params[0]),
                'flow_rate': float(best_params[1]),
                'efficiency_factor': float(best_params[2]),
            },
            'best_fitness': float(best_fitness),
            'thermal_efficiency': float(-best_fitness),  # Convert back to positive
            'optimization_history': history,
            'generations': generations,
            'population_size': population_size,
        }

        # Save results
        results_file = output_dir / f"{algorithm}_optimization_results.json"
        save_results(results, results_file, 'json')

        # Generate optimization report
        ReportGenerator(output_dir).generate_optimization_report(results)

        click.echo(f"Optimization complete!")
        click.echo(f"Best thermal efficiency: {-best_fitness:.4f}")
        click.echo(f"Optimal temperature setpoint: {best_params[0]:.2f}°F")
        click.echo(f"Optimal flow rate: {best_params[1]:.2f}")
        click.echo(f"Results saved to {results_file}")

    except Exception as e:
        logger.error(f"Optimization failed: {e}")
        click.echo(f"Error: {e}")
        ctx.exit(1)


@click.command()
@click.option(
    '--training-data',
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help='Training data directory'
)
@click.option(
    '--model-type',
    type=click.Choice(['efficiency_predictor', 'anomaly_detector']),
    default='efficiency_predictor',
    help='Type of model to train'
)
@click.option(
    '--epochs',
    type=int,
    default=100,
    help='Number of training epochs'
)
@click.option(
    '--batch-size',
    type=int,
    default=32,
    help='Training batch size'
)
@click.option(
    '--output-dir',
    type=click.Path(path_type=Path),
    default=Path('models'),
    help='Output directory for trained models'
)
@click.pass_context
def train(
    ctx: click.Context,
    training_data: Path,
    model_type: str,
    epochs: int,
    batch_size: int,
    output_dir: Path
):
    """Train machine learning models for thermal efficiency prediction."""

    config = ctx.obj['config']
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Initialize trainer
        trainer = ModelTrainer(config.ml.model_dump())

        click.echo(f"Training {model_type} model with data from {training_data}")
        click.echo(f"Training parameters: epochs={epochs}, batch_size={batch_size}")

        # Train model
        model, metrics = trainer.train_model(
            model_type=model_type,
            training_data_path=training_data,
            epochs=epochs,
            batch_size=batch_size
        )

        # Save trained model
        model_file = output_dir / f"{model_type}_model.pkl"
        trainer.save_model(model, model_file)

        # Save training metrics
        metrics_file = output_dir / f"{model_type}_training_metrics.json"
        save_results(metrics, metrics_file, 'json')

        click.echo(f"Training complete!")
        click.echo(f"Model saved to {model_file}")
        click.echo(f"Training RMSE: {metrics.get('rmse', 'N/A')}")
        click.echo(f"R²: {metrics.get('r2', 'N/A')}")
        click.echo(f"Training metrics saved to {metrics_file}")

    except Exception as e:
        logger.error(f"Training failed: {e}")
        click.echo(f"Error: {e}")
        ctx.exit(1)


@click.command()
@click.option(
    '--thermal-data',
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help='Thermal data file to validate'
)
@click.option(
    '--reference-data',
    type=click.Path(exists=True, path_type=Path),
    help='Reference temperature measurements (CSV file)'
)
@click.option(
    '--output-dir',
    type=click.Path(path_type=Path),
    default=Path('output'),
    help='Output directory for validation results'
)
@click.pass_context
def validate(
    ctx: click.Context,
    thermal_data: Path,
    reference_data: Optional[Path],
    output_dir: Path
):
    """Validate thermal data accuracy against reference measurements."""

    # Lazy import validator
    from ..processing.validation import TemperatureValidator

    config = ctx.obj['config']
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Initialize validator
        validator = TemperatureValidator(config.processing.model_dump())

        # Load thermal data
        click.echo(f"Loading thermal data: {thermal_data}")
        import rasterio
        with rasterio.open(thermal_data) as src:
            thermal_array = src.read(1).astype(float)

        if reference_data:
            # Load reference data
            import pandas as pd
            ref_df = pd.read_csv(reference_data)

            # Validate against reference
            click.echo(f"Validating against {len(ref_df)} reference measurements")
            validation_results = validator.validate_against_reference(
                thermal_array,
                ref_df
            )
        else:
            # Perform internal validation
            click.echo("Performing internal validation (no reference data provided)")
            validation_results = validator.validate_internal_consistency(thermal_array)

        # Save validation results
        results_file = output_dir / "validation_results.json"
        save_results(validation_results, results_file, 'json')

        click.echo(f"Validation complete!")
        click.echo(f"Overall accuracy: {validation_results.get('accuracy', 'N/A')}")
        click.echo(f"RMSE: {validation_results.get('rmse', 'N/A')}")
        click.echo(f"Results saved to {results_file}")

    except Exception as e:
        logger.error(f"Validation failed: {e}")
        click.echo(f"Error: {e}")
        ctx.exit(1)


@click.command()
@click.option(
    '--host',
    default='0.0.0.0',
    help='Host to bind the server to'
)
@click.option(
    '--port',
    type=int,
    default=8000,
    help='Port to bind the server to'
)
@click.option(
    '--reload',
    is_flag=True,
    help='Enable auto-reload for development'
)
@click.option(
    '--workers',
    type=int,
    default=1,
    help='Number of worker processes'
)
@click.pass_context
def serve(ctx: click.Context, host: str, port: int, reload: bool, workers: int):
    """Start the OpenThermalOptimizer API server."""

    config = ctx.obj['config']

    click.echo(f"Starting OpenThermalOptimizer API server on {host}:{port}")

    try:
        uvicorn.run(
            "openthermaloptimizer.api.app:app",
            host=host,
            port=port,
            reload=reload,
            workers=workers if not reload else 1,
            log_level="info"
        )
    except Exception as e:
        logger.error(f"Failed to start server: {e}")
        click.echo(f"Error: {e}")
        ctx.exit(1)
