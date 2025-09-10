"""FastAPI application for OpenThermalOptimizer with OpenAI Agents integration."""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import uvicorn

from ..agents import ThermalOptimizationAgent
from ..config import config
from ..processing.thermal_map import ThermalMapper
from ..processing.calibration import ThermalCalibration
from ..optimization.genetic import GeneticOptimizer
from ..utils import save_results

logger = logging.getLogger(__name__)

# Create FastAPI application
app = FastAPI(
    title="OpenThermalOptimizer API",
    description="AI-powered thermal imaging data processing and optimization system",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Initialize AI agents
thermal_agent = ThermalOptimizationAgent()


# Pydantic models for API requests/responses
class ThermalDataRequest(BaseModel):
    """Request model for thermal data processing."""
    data_path: str = Field(..., description="Path to thermal data file")
    bounds: Optional[Dict[str, float]] = Field(None, description="Spatial bounds for processing")
    resolution: float = Field(1.0, description="Spatial resolution in meters")


class OptimizationRequest(BaseModel):
    """Request model for thermal optimization."""
    thermal_data_path: str = Field(..., description="Path to thermal data")
    constraints: Dict[str, Any] = Field(..., description="Optimization constraints")
    algorithm: str = Field("genetic", description="Optimization algorithm")
    generations: int = Field(100, description="Number of generations")


class AgentOptimizationRequest(BaseModel):
    """Request model for AI agent optimization."""
    thermal_data_path: str = Field(..., description="Path to thermal data")
    constraints: Dict[str, Any] = Field(..., description="Optimization constraints")
    optimization_target: str = Field("efficiency", description="Optimization target")


class ThermalMetrics(BaseModel):
    """Response model for thermal metrics."""
    mean_temperature: float
    max_temperature: float
    min_temperature: float
    std_temperature: float
    thermal_range: float
    hot_spot_count: int


class ThermalMapResponse(BaseModel):
    """Response model for thermal map."""
    temperature_data: List[List[float]]
    metrics: ThermalMetrics
    hotspots: List[Dict[str, Any]]
    plumes: List[Dict[str, Any]]
    contours: List[Dict[str, Any]]
    timestamp: Optional[datetime]


class OptimizationResponse(BaseModel):
    """Response model for optimization results."""
    algorithm: str
    best_parameters: Dict[str, float]
    best_fitness: float
    thermal_efficiency: float
    optimization_history: List[Dict[str, Any]]
    generations: int
    population_size: int


class AgentResponse(BaseModel):
    """Response model for AI agent interactions."""
    response: str
    success: bool
    execution_time: Optional[float]


# Health check endpoint
@app.get("/health", summary="Health Check", description="Check if the API is running")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


# Thermal data processing endpoints
@app.post(
    "/thermal/process",
    response_model=ThermalMapResponse,
    summary="Process Thermal Data",
    description="Process thermal imaging data and create thermal maps"
)
async def process_thermal_data(request: ThermalDataRequest):
    """Process thermal data and create thermal maps."""
    try:
        # Initialize thermal mapper
        thermal_mapper = ThermalMapper(config.processing.dict())

        # Load and process thermal data
        import rasterio
        import numpy as np

        with rasterio.open(request.data_path) as src:
            thermal_array = src.read(1).astype(float)

        # Create thermal map
        thermal_map = thermal_mapper.create_thermal_map(
            thermal_array,
            resolution=request.resolution
        )

        # Convert numpy arrays to lists for JSON serialization
        thermal_map['temperature_data'] = thermal_map['temperature_data'].tolist()

        return ThermalMapResponse(**thermal_map)

    except Exception as e:
        logger.error(f"Thermal processing failed: {e}")
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")


@app.post(
    "/thermal/calibrate",
    summary="Calibrate Thermal Data",
    description="Calibrate thermal data using reference measurements"
)
async def calibrate_thermal_data(
    thermal_file: UploadFile = File(...),
    reference_file: Optional[UploadFile] = File(None),
    method: str = "linear"
):
    """Calibrate thermal data."""
    try:
        # Save uploaded files temporarily
        temp_dir = Path("temp")
        temp_dir.mkdir(exist_ok=True)

        thermal_path = temp_dir / thermal_file.filename
        with open(thermal_path, "wb") as f:
            content = await thermal_file.read()
            f.write(content)

        reference_path = None
        if reference_file:
            reference_path = temp_dir / reference_file.filename
            with open(reference_path, "wb") as f:
                content = await reference_file.read()
                f.write(content)

        # Initialize calibration
        calibration = ThermalCalibration(config.processing.dict())

        # Load thermal data
        import rasterio
        with rasterio.open(thermal_path) as src:
            thermal_array = src.read(1).astype(float)

        if reference_path:
            # Load reference points
            import pandas as pd
            ref_df = pd.read_csv(reference_path)
            reference_temps = [(row['x'], row['y'], row['temperature']) for _, row in ref_df.iterrows()]

            # Perform calibration
            calibrated_data, metrics = calibration.calibrate_with_reference(
                thermal_array,
                reference_temps,
                method=method
            )
        else:
            # Use sensor parameters
            sensor_params = {
                'wavelength': 10.9e-6,
                'gain': 1.0,
                'offset': 0.0,
            }
            calibrated_data = calibration.radiance_to_temperature(thermal_array, sensor_params)
            metrics = {'method': 'radiance_to_temperature'}

        # Save calibrated data
        output_path = Path("output") / f"calibrated_{thermal_file.filename}"
        output_path.parent.mkdir(exist_ok=True)

        with rasterio.open(thermal_path) as src:
            profile = src.profile
            profile.update(dtype=calibrated_data.dtype)

            with rasterio.open(output_path, 'w', **profile) as dst:
                dst.write(calibrated_data, 1)

        # Cleanup temp files
        thermal_path.unlink()
        if reference_path:
            reference_path.unlink()

        return {
            "calibrated_data_path": str(output_path),
            "calibration_metrics": metrics,
            "method": method
        }

    except Exception as e:
        logger.error(f"Calibration failed: {e}")
        raise HTTPException(status_code=500, detail=f"Calibration failed: {str(e)}")


@app.post(
    "/thermal/optimize",
    response_model=OptimizationResponse,
    summary="Optimize Thermal Parameters",
    description="Run thermal optimization using genetic algorithms or PSO"
)
async def optimize_thermal(request: OptimizationRequest):
    """Run thermal optimization."""
    try:
        # Load thermal data
        import rasterio
        import numpy as np

        with rasterio.open(request.thermal_data_path) as src:
            thermal_array = src.read(1).astype(float)

        # Initialize optimizer
        if request.algorithm == 'genetic':
            optimizer = GeneticOptimizer(config.optimization.dict())
        else:
            # Import PSO optimizer if available
            try:
                from ..optimization.pso import PSOOptimizer
                optimizer = PSOOptimizer(config.optimization.dict())
            except ImportError:
                raise HTTPException(status_code=400, detail="PSO algorithm not available")

        # Define optimization problem
        def objective_function(params):
            temp_setpoint, flow_rate, efficiency_factor = params
            mean_temp = np.nanmean(thermal_array)
            temp_deviation = abs(mean_temp - temp_setpoint)
            efficiency = efficiency_factor * (1.0 - temp_deviation / 100.0) * flow_rate
            return -efficiency

        # Define bounds
        bounds = [
            (request.constraints.get('temp_min', 20.0), request.constraints.get('temp_max', 80.0)),
            (request.constraints.get('flow_min', 0.1), request.constraints.get('flow_max', 10.0)),
            (request.constraints.get('efficiency_min', 0.5), request.constraints.get('efficiency_max', 1.0)),
        ]

        # Run optimization
        best_params, best_fitness, history = optimizer.optimize(
            objective_function,
            bounds,
            max_generations=request.generations,
            population_size=50
        )

        result = OptimizationResponse(
            algorithm=request.algorithm,
            best_parameters={
                'temperature_setpoint': float(best_params[0]),
                'flow_rate': float(best_params[1]),
                'efficiency_factor': float(best_params[2]),
            },
            best_fitness=float(best_fitness),
            thermal_efficiency=float(-best_fitness),
            optimization_history=history,
            generations=request.generations,
            population_size=50
        )

        return result

    except Exception as e:
        logger.error(f"Optimization failed: {e}")
        raise HTTPException(status_code=500, detail=f"Optimization failed: {str(e)}")


# AI Agent endpoints
@app.post(
    "/agents/thermal-analyze",
    response_model=AgentResponse,
    summary="AI Thermal Analysis",
    description="Use AI agent to analyze thermal data and provide insights"
)
async def agent_thermal_analysis(thermal_data_path: str):
    """Use AI agent for thermal data analysis."""
    try:
        import time
        start_time = time.time()

        result = await thermal_agent.analyze_thermal_data(thermal_data_path)

        execution_time = time.time() - start_time

        return AgentResponse(
            response=result.get('analysis', 'Analysis completed'),
            success=result.get('success', False),
            execution_time=execution_time
        )

    except Exception as e:
        logger.error(f"AI analysis failed: {e}")
        raise HTTPException(status_code=500, detail=f"AI analysis failed: {str(e)}")


@app.post(
    "/agents/thermal-optimize",
    response_model=AgentResponse,
    summary="AI Thermal Optimization",
    description="Use AI agent for intelligent thermal optimization"
)
async def agent_thermal_optimization(request: AgentOptimizationRequest):
    """Use AI agent for thermal optimization."""
    try:
        import time
        start_time = time.time()

        result = await thermal_agent.optimize_thermal_process(
            request.thermal_data_path,
            request.constraints
        )

        execution_time = time.time() - start_time

        return AgentResponse(
            response=result.get('optimization_result', 'Optimization completed'),
            success=result.get('success', False),
            execution_time=execution_time
        )

    except Exception as e:
        logger.error(f"AI optimization failed: {e}")
        raise HTTPException(status_code=500, detail=f"AI optimization failed: {str(e)}")


# Results retrieval endpoints
@app.get(
    "/thermal/results/{job_id}",
    summary="Get Processing Results",
    description="Retrieve thermal processing results by job ID"
)
async def get_thermal_results(job_id: str):
    """Get thermal processing results."""
    # This would typically retrieve from a database or cache
    # For now, return a placeholder response
    return {
        "job_id": job_id,
        "status": "completed",
        "message": "Results retrieval not yet implemented"
    }


# Batch processing endpoints
@app.post(
    "/thermal/batch-process",
    summary="Batch Process Thermal Data",
    description="Process multiple thermal data files in batch"
)
async def batch_process_thermal_data(
    background_tasks: BackgroundTasks,
    data_paths: List[str],
    output_dir: str = "output/batch"
):
    """Batch process multiple thermal data files."""
    try:
        # Add batch processing task to background
        background_tasks.add_task(process_batch_files, data_paths, output_dir)

        return {
            "message": f"Batch processing started for {len(data_paths)} files",
            "output_directory": output_dir,
            "status": "processing"
        }

    except Exception as e:
        logger.error(f"Batch processing failed: {e}")
        raise HTTPException(status_code=500, detail=f"Batch processing failed: {str(e)}")


# Utility functions
async def process_batch_files(data_paths: List[str], output_dir: str):
    """Process batch files in background."""
    try:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        thermal_mapper = ThermalMapper(config.processing.dict())

        results = []
        for i, data_path in enumerate(data_paths):
            try:
                import rasterio

                with rasterio.open(data_path) as src:
                    thermal_array = src.read(1).astype(float)

                thermal_map = thermal_mapper.create_thermal_map(thermal_array)
                thermal_map['file_path'] = data_path

                results.append(thermal_map)

                # Save individual results
                result_file = output_path / f"result_{i}.json"
                save_results(thermal_map, result_file, 'json')

            except Exception as e:
                logger.error(f"Failed to process {data_path}: {e}")
                continue

        # Save batch summary
        summary_file = output_path / "batch_summary.json"
        summary = {
            "total_files": len(data_paths),
            "processed_files": len(results),
            "timestamp": datetime.now().isoformat(),
            "results": results
        }
        save_results(summary, summary_file, 'json')

        logger.info(f"Batch processing completed: {len(results)}/{len(data_paths)} files processed")

    except Exception as e:
        logger.error(f"Batch processing error: {e}")


# Error handlers
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )


# Startup and shutdown events
@app.on_event("startup")
async def startup_event():
    """Application startup event."""
    logger.info("OpenThermalOptimizer API starting up")


@app.on_event("shutdown")
async def shutdown_event():
    """Application shutdown event."""
    logger.info("OpenThermalOptimizer API shutting down")


if __name__ == "__main__":
    uvicorn.run(
        "openthermaloptimizer.api.app:app",
        host=config.api.host,
        port=config.api.port,
        reload=config.api.reload,
        workers=config.api.workers
    )
