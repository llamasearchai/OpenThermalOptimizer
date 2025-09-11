# Release Guide

This guide outlines how to tag, build, and publish OpenThermalOptimizer.

## 1) Prepare the Release

- Choose the next semantic version (e.g., `0.1.1`):
  - Patch: bug fixes
  - Minor: backward-compatible features
  - Major: breaking changes
- Update version in:
  - `openthermaloptimizer/__init__.py` (`__version__`)
  - `pyproject.toml` (`[project].version`)
- Update `CHANGELOG.md` (create if missing)

## 2) Tag the Release

```bash
git add -A
git commit -m "chore(release): v0.1.1"
git tag -a v0.1.1 -m "Release v0.1.1"
git push origin main --tags
```

## 3) Build and Publish Python Package

```bash
python -m pip install --upgrade build twine
python -m build
twine check dist/*
twine upload dist/*
```

## 4) Build and Publish Docker Images

```bash
./scripts/build_docker.sh
# optionally push to registry
docker tag openthermaloptimizer:latest your-registry/openthermaloptimizer:0.1.1
docker push your-registry/openthermaloptimizer:0.1.1
docker push your-registry/openthermaloptimizer:latest
```

## 5) Create GitHub Release

- Draft a GitHub release for `v0.1.1`
- Attach changelog, highlights, and assets if needed

## 6) Post-Release

- Monitor CI, issues, and user feedback
- Plan next milestones (tests, features, docs)

