"""Simple report generation utilities."""

from pathlib import Path
from typing import Any, Dict
import json


class ReportGenerator:
    """Generate summary reports for processing and optimization results."""

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_processing_report(self, processing_results: Dict[str, Any]) -> Path:
        """Write a concise processing summary JSON report."""
        summary = {}
        for key, value in processing_results.items():
            if isinstance(value, dict):
                metrics = value.get("metrics") or {}
                summary[key] = {
                    "shape": list(value.get("temperature_data", []))[:2] if isinstance(value.get("temperature_data"), list) else None,
                    "metrics": metrics,
                    "hotspots": len(value.get("hotspots", [])),
                    "plumes": len(value.get("plumes", [])),
                }
        out = self.output_dir / "processing_summary.json"
        with out.open("w") as f:
            json.dump(summary, f, indent=2)
        return out

    def generate_optimization_report(self, optimization_results: Dict[str, Any]) -> Path:
        """Write optimization outcome summary JSON report."""
        fields = [
            "algorithm",
            "best_parameters",
            "best_fitness",
            "thermal_efficiency",
            "generations",
            "population_size",
        ]
        summary = {k: optimization_results.get(k) for k in fields}
        out = self.output_dir / "optimization_summary.json"
        with out.open("w") as f:
            json.dump(summary, f, indent=2)
        return out
