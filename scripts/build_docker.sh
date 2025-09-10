#!/bin/bash
set -e

echo "Building OpenThermalOptimizer Docker images..."

# Build development image
echo "Building development image..."
docker build -f docker/Dockerfile --target development -t openthermaloptimizer:dev .

# Build production image
echo "Building production image..."
docker build -f docker/Dockerfile --target production -t openthermaloptimizer:latest .

# Tag with version
VERSION=$(python -c "import openthermaloptimizer; print(openthermaloptimizer.__version__)")
docker tag openthermaloptimizer:latest openthermaloptimizer:$VERSION

echo "Docker images built successfully!"
echo "Available images:"
docker images openthermaloptimizer
