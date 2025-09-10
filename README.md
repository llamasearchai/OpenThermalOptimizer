# OpenThermalOptimizer

A comprehensive Python-based optimization system for processing thermal imaging data, environmental conditions, and operational parameters to map thermal plumes and maximize process efficiency through intelligent thermal management and real-time adjustments.

## Features

- **Multi-source Data Ingestion**: Satellite thermal data (ECOSTRESS, Landsat, ASTER) and ground-based thermal cameras
- **Advanced Image Processing**: OpenCV, scikit-image, scipy for thermal mapping and validation
- **Heat Transfer Modeling**: FEniCS and PyBaMM integration for thermal process simulation
- **Optimization Algorithms**: Genetic algorithms and particle swarm optimization
- **Real-time Control**: SCADA and industrial control system integration
- **Machine Learning**: Predictive models for thermal efficiency
- **Predictive Maintenance**: Thermal signature analysis for equipment health
- **Environmental Impact**: Thermal discharge optimization and sustainability reporting
- **Weather Integration**: Proactive thermal management based on forecasts
- **AI Agent Integration**: OpenAI Agents SDK for intelligent thermal optimization workflows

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

# Use AI agent for thermal optimization
oto agent optimize --thermal-data data/thermal.tif --optimization-target efficiency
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
```

## OpenAI Agents Integration

OpenThermalOptimizer integrates with the OpenAI Agents SDK to provide intelligent thermal optimization workflows:

### Agent Capabilities

- **Thermal Analysis Agent**: Analyzes thermal data and identifies optimization opportunities
- **Optimization Agent**: Uses AI to guide optimization algorithms and parameter selection
- **Maintenance Agent**: Predicts equipment issues based on thermal signatures
- **Control Agent**: Makes real-time adjustments to thermal systems

### Example Usage

```python
from openthermaloptimizer.agents import ThermalOptimizationAgent

# Initialize agent
agent = ThermalOptimizationAgent()

# Run thermal optimization workflow
result = await agent.optimize_thermal_process(
    thermal_data="data/thermal.tif",
    constraints={"max_temp": 100, "efficiency_target": 0.95}
)

print(f"Optimal parameters: {result['parameters']}")
print(f"Expected efficiency: {result['efficiency']}")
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
3. **Modeling Layer**: Heat transfer simulation and thermal plume detection
4. **Optimization Layer**: Genetic algorithms and PSO for parameter optimization
5. **Control Layer**: Real-time SCADA and industrial control integration
6. **ML Layer**: Predictive models for thermal efficiency and maintenance
7. **Analytics Layer**: Reporting and visualization of thermal data
8. **AI Agents Layer**: OpenAI Agents SDK integration for intelligent workflows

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
- Database connections (PostgreSQL, Redis)
- External API integrations (OpenAI, weather APIs, satellite APIs)

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## License

MIT License - see [LICENSE](LICENSE) file for details.
