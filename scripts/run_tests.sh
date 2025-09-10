#!/bin/bash
set -e

echo "Running OpenThermalOptimizer test suite..."

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Run linting
echo "Running code linting..."
black --check openthermaloptimizer tests
isort --check-only openthermaloptimizer tests
flake8 openthermaloptimizer tests

# Run type checking
echo "Running type checking..."
mypy openthermaloptimizer

# Run unit tests with coverage
echo "Running unit tests..."
pytest tests/ \
    --cov=openthermaloptimizer \
    --cov-report=term-missing \
    --cov-report=html \
    --cov-report=xml \
    --junit-xml=test-results.xml \
    -v

# Run integration tests if they exist
if [ -d "tests/integration" ]; then
    echo "Running integration tests..."
    pytest tests/integration/ -v -m integration
fi

echo "All tests completed successfully!"
