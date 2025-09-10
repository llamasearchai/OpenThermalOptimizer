#!/bin/bash
set -e

echo "Setting up OpenThermalOptimizer development environment..."

# Check if Python 3.9+ is available
python_version=$(python3 --version 2>&1 | awk '{print $2}' | cut -d. -f1,2)
required_version="3.9"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
    echo "Error: Python 3.9+ is required. Found: $python_version"
    exit 1
fi

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install uv for faster package management
echo "Installing uv..."
pip install uv

# Install dependencies with uv
echo "Installing dependencies..."
uv pip install -r requirements-dev.txt

# Install the package in development mode
echo "Installing OpenThermalOptimizer in development mode..."
uv pip install -e .

# Install pre-commit hooks
echo "Installing pre-commit hooks..."
pre-commit install

# Create necessary directories
echo "Creating directories..."
mkdir -p data/{satellite,ground,weather,training}
mkdir -p logs
mkdir -p models
mkdir -p output
mkdir -p temp

# Run initial tests
echo "Running initial tests..."
pytest tests/ -v --tb=short

echo "Development environment setup complete!"
echo ""
echo "To activate the environment, run:"
echo "  source venv/bin/activate"
echo ""
echo "To run the CLI, use:"
echo "  oto --help"
echo ""
echo "To start the API server, use:"
echo "  oto serve"
echo ""
echo "To run tests, use:"
echo "  pytest"
