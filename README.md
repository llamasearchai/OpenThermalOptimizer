# OpenThermalOptimizer

An OpenAI Agents SDK integrated thermal data processing and optimization toolkit. It ingests thermal imagery (satellite and ground), calibrates and maps temperatures, detects hotspots and plumes, and optimizes process parameters. It includes a FastAPI service, CLI, observability (Prometheus), and optional PSO/GA optimization.

## Features

- **Multi-source Data Ingestion**: Satellite thermal data (ECOSTRESS, Landsat, ASTER) and ground-based thermal cameras
- **Advanced Image Processing**: OpenCV, scikit-image, scipy for thermal mapping and validation
- **Heat Transfer Modeling**: Lightweight 2D diffusion model (vectorized upgrade planned); optional FEniCS/PyBaMM integrations (extras)
- **Optimization Algorithms**: Genetic algorithms and particle swarm optimization (PSO)
- **Real-time Control**: SCADA and industrial control system integration
- **Machine Learning**: Predictive models for thermal efficiency
- **Predictive Maintenance**: Thermal signature analysis for equipment health
- **Environmental Impact**: Thermal discharge optimization and sustainability reporting
- **Weather Integration**: Proactive thermal management based on forecasts
- **AI Agent Integration**: Optional OpenAI Agents SDK integration (future)

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/llamasearchai/openthermaloptimizer.git
cd openthermaloptimizer

# Install with uv (recommended)
uv pip install -e .

# Or with pip
pip install -e .

Optional extras (heavy deps, install as needed):

- Geo/rasters: `rasterio`, `xarray`, `netcdf4`, `h5py`, `shapely`
- Optimization: `pyswarms`
- Modeling: `fenics`, `pybamm`
- Control: `opcua`, `pymodbus`
- Workers: `celery`, `redis`
```

### Docker Setup

```bash
# Build and run with docker-compose
docker-compose up --build

# Development environment
docker-compose -f docker/docker-compose.dev.yml up
```

### CLI Usage

```bash
# Process thermal data
oto process --satellite-data data/ecostress.tif --ground-data data/thermal_cam.mp4

# Run optimization
oto optimize --config config/optimization.yaml

# Start API server
oto serve --host 0.0.0.0 --port 8000

# Note: training and agent subcommands are planned for a future release
```

## Development

### Setup Development Environment

```bash
# Install development dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Run with tox
tox

# Code formatting
black openthermaloptimizer/
isort openthermaloptimizer/
```

### Testing

```bash
# Run all tests
pytest

# Run specific test module
pytest tests/test_processing/

# Run with coverage
pytest --cov=openthermaloptimizer

### Security & Observability

- API key auth (optional):
  - `API_REQUIRE_API_KEY=true`
  - `API_API_KEY=your-secret`
- Metrics: `API_ENABLE_METRICS=true` and scrape `/metrics` (Prometheus format)
- Request limits: `API_REQUEST_MAX_SIZE_MB` (default 50)
- Timeouts: `API_REQUEST_TIMEOUT_SEC` (default 60)
- Rate limiting: `API_RATE_LIMIT_PER_MINUTE` (default 120, in-memory per-process)

### Configuration (env vars)

- Service: `API_HOST`, `API_PORT`, `API_WORKERS`, `API_RELOAD`
- Auth: `API_REQUIRE_API_KEY`, `API_API_KEY`
- Limits: `API_REQUEST_MAX_SIZE_MB`, `API_REQUEST_TIMEOUT_SEC`, `API_RATE_LIMIT_PER_MINUTE`
- Data: `DATA_DIR`, `OUTPUT_DIR`, `LOG_DIR`
- Integrations: `ECOSTRESS_API_KEY`, `LANDSAT_API_KEY`, `ASTER_API_KEY`, `OPENWEATHER_API_KEY`
```

## OpenAI Agents Integration

OpenThermalOptimizer will integrate with the OpenAI Agents SDK to provide intelligent thermal optimization workflows (planned):

### Agent Capabilities

- **Thermal Analysis Agent**: Analyzes thermal data and identifies optimization opportunities
- **Optimization Agent**: Uses AI to guide optimization algorithms and parameter selection
- **Maintenance Agent**: Predicts equipment issues based on thermal signatures
- **Control Agent**: Makes real-time adjustments to thermal systems

### Example Usage

```python
from openthermaloptimizer.agents import ThermalOptimizationAgent  # future
```

## API Documentation

### REST API Endpoints

- `GET /health` - Health check endpoint
- `POST /thermal/process` - Process thermal data
- `POST /thermal/optimize` - Run thermal optimization
- `GET /thermal/results/{job_id}` - Get optimization results
- `POST /agents/thermal-optimize` - AI agent thermal optimization

### FastAPI Integration

```python
from fastapi import FastAPI
from openthermaloptimizer.api.app import app

# The app includes all thermal optimization endpoints
# Start with: uvicorn openthermaloptimizer.api.app:app --host 0.0.0.0 --port 8000
```

## Architecture

### Core Components

1. **Data Ingestion Layer**: Handles multiple thermal data sources
2. **Processing Layer**: Image calibration, alignment, and thermal mapping
3. **Modeling Layer**: Lightweight heat transfer model and plume detection
4. **Optimization Layer**: Genetic algorithms and PSO for parameter optimization
5. **Control Layer**: Real-time SCADA and industrial control integration
6. **ML Layer**: (planned) Predictive models for thermal efficiency and maintenance
7. **Analytics Layer**: (planned) Reporting and visualization of thermal data
8. **AI Agents Layer**: (planned) OpenAI Agents SDK integration for intelligent workflows

### Data Flow

```
Thermal Data Sources → Ingestion → Processing → Modeling → Optimization → Control → Analytics
                                      ↓
                              AI Agents Integration
```

## Configuration

The system uses a comprehensive configuration system with support for:

- Environment variables
- Configuration files (JSON/YAML)
- External API integrations (weather/satellite)

## Release & Publishing

See `RELEASE.md` for versioning, tagging, builds, and distribution. TL;DR:

- Bump version in `openthermaloptimizer/__init__.py` and `pyproject.toml`
- Tag: `git tag -a vX.Y.Z -m "Release vX.Y.Z" && git push --tags`
- Build: `python -m build` (or `uv build`) and upload via `twine`
- Docker: `scripts/build_docker.sh` to build/tag dev and prod images

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## License

MIT License - see [LICENSE](LICENSE) file for details.
