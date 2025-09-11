#!/usr/bin/env bash
set -euo pipefail

VERSION=${1:-}
if [[ -z "${VERSION}" ]]; then
  echo "Usage: $0 <version> (e.g., 0.1.1)" >&2
  exit 1
fi

echo "Preparing release v${VERSION}..."

# Ensure working tree is clean
if [[ -n "$(git status --porcelain)" ]]; then
  echo "Working tree not clean. Commit or stash changes first." >&2
  exit 1
fi

# Update tags and create release tag
git tag -a "v${VERSION}" -m "Release v${VERSION}"
git push --tags

echo "Building Python package..."
python -m pip install --upgrade build twine >/dev/null
python -m build
twine check dist/*

echo "Built distributions in ./dist:" && ls -lh dist

echo "To upload to PyPI:"
echo "  twine upload dist/*"

echo "Building Docker images..."
./scripts/build_docker.sh

echo "To push Docker images (example):"
echo "  docker tag openthermaloptimizer:latest your-registry/openthermaloptimizer:${VERSION}"
echo "  docker push your-registry/openthermaloptimizer:${VERSION}"
echo "  docker push your-registry/openthermaloptimizer:latest"

echo "Release prep complete. Draft a GitHub release for v${VERSION}."

