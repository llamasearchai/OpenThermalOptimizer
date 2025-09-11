"""Thermal optimization agent using OpenAI Agents SDK."""

import asyncio
import logging
from typing import Any, Dict, List, Optional

from openai import OpenAI
from openai_agents import Agent, AgentRuntime, function_tool

from ..config import config
from ..processing.thermal_map import ThermalMapper
from ..optimization.genetic import GeneticOptimizer
from ..utils import calculate_thermal_metrics

logger = logging.getLogger(__name__)


class ThermalOptimizationAgent:
    """AI agent for intelligent thermal optimization using OpenAI Agents SDK."""

    def __init__(self, openai_config: Optional[Dict[str, Any]] = None):
        """Initialize the thermal optimization agent."""
        self.openai_config = openai_config or config.openai.model_dump()
        self.client = OpenAI(api_key=self.openai_config.get('api_key'))

        # Initialize thermal processing components
        self.thermal_mapper = ThermalMapper(config.processing.model_dump())
        self.optimizer = GeneticOptimizer(config.optimization.model_dump())

        # Create the agent
        self.agent = self._create_agent()

    def _create_agent(self) -> Agent:
        """Create the OpenAI agent with thermal optimization capabilities."""

        @function_tool
        def analyze_thermal_data(data_path: str) -> Dict[str, Any]:
            """Analyze thermal data and extract key insights."""
            try:
                import rasterio
                import numpy as np

                with rasterio.open(data_path) as src:
                    thermal_array = src.read(1).astype(float)

                # Create thermal map
                thermal_map = self.thermal_mapper.create_thermal_map(thermal_array)

                # Calculate metrics
                metrics = thermal_map['metrics']

                return {
                    'metrics': metrics,
                    'hotspots_count': len(thermal_map['hotspots']),
                    'plumes_count': len(thermal_map['plumes']),
                    'recommendations': self._generate_analysis_recommendations(thermal_map)
                }

            except Exception as e:
                return {'error': f'Failed to analyze thermal data: {str(e)}'}

        @function_tool
        def optimize_thermal_parameters(
            thermal_data: List[float],
            constraints: Dict[str, Any]
        ) -> Dict[str, Any]:
            """Optimize thermal system parameters using AI-guided optimization."""
            try:
                import numpy as np

                # Convert to numpy array
                thermal_array = np.array(thermal_data)

                # Define optimization bounds based on constraints
                bounds = [
                    (constraints.get('temp_min', 20.0), constraints.get('temp_max', 80.0)),
                    (constraints.get('flow_min', 0.1), constraints.get('flow_max', 10.0)),
                    (constraints.get('efficiency_min', 0.5), constraints.get('efficiency_max', 1.0)),
                ]

                # AI-guided objective function
                def objective_function(params):
                    temp_setpoint, flow_rate, efficiency_factor = params

                    # Calculate thermal efficiency based on current data
                    mean_temp = np.nanmean(thermal_array)
                    temp_deviation = abs(mean_temp - temp_setpoint)

                    # Efficiency calculation with AI insights
                    efficiency = (
                        efficiency_factor *
                        (1.0 - temp_deviation / 100.0) *
                        flow_rate *
                        (1.0 - len(thermal_array[thermal_array > temp_setpoint + 10]) / len(thermal_array))
                    )

                    return -efficiency  # Minimize negative efficiency

                # Run optimization
                best_params, best_fitness, _ = self.optimizer.optimize(
                    objective_function,
                    bounds,
                    max_generations=50,
                    population_size=30
                )

                return {
                    'optimal_temperature': float(best_params[0]),
                    'optimal_flow_rate': float(best_params[1]),
                    'optimal_efficiency_factor': float(best_params[2]),
                    'expected_efficiency': float(-best_fitness),
                    'optimization_confidence': self._calculate_optimization_confidence(best_params, thermal_array)
                }

            except Exception as e:
                return {'error': f'Failed to optimize parameters: {str(e)}'}

        @function_tool
        def detect_anomalies(thermal_data: List[float], baseline_data: Optional[List[float]] = None) -> Dict[str, Any]:
            """Detect thermal anomalies using AI analysis."""
            try:
                import numpy as np

                thermal_array = np.array(thermal_data)

                if baseline_data:
                    baseline_array = np.array(baseline_data)
                    anomalies = self._detect_baseline_anomalies(thermal_array, baseline_array)
                else:
                    anomalies = self._detect_statistical_anomalies(thermal_array)

                return {
                    'anomalies_detected': len(anomalies),
                    'anomaly_locations': anomalies,
                    'severity_score': self._calculate_anomaly_severity(thermal_array, anomalies),
                    'recommendations': self._generate_anomaly_recommendations(anomalies)
                }

            except Exception as e:
                return {'error': f'Failed to detect anomalies: {str(e)}'}

        @function_tool
        def predict_thermal_trends(historical_data: List[List[float]], forecast_steps: int = 24) -> Dict[str, Any]:
            """Predict thermal trends using AI forecasting."""
            try:
                import numpy as np
                from sklearn.linear_model import LinearRegression

                # Simple trend analysis (can be enhanced with more sophisticated ML)
                historical_array = np.array(historical_data)

                # Calculate trends for key metrics
                trends = {}
                predictions = {}

                for i, data in enumerate(historical_array.T):
                    if len(data) > 5:  # Need minimum data points
                        X = np.arange(len(data)).reshape(-1, 1)
                        model = LinearRegression().fit(X, data)

                        # Predict future values
                        future_X = np.arange(len(data), len(data) + forecast_steps).reshape(-1, 1)
                        future_predictions = model.predict(future_X)

                        trends[f'channel_{i}'] = {
                            'slope': float(model.coef_[0]),
                            'intercept': float(model.intercept_),
                            'trend_direction': 'increasing' if model.coef_[0] > 0 else 'decreasing'
                        }

                        predictions[f'channel_{i}'] = future_predictions.tolist()

                return {
                    'trends': trends,
                    'predictions': predictions,
                    'forecast_periods': forecast_steps,
                    'insights': self._analyze_trends(trends)
                }

            except Exception as e:
                return {'error': f'Failed to predict trends: {str(e)}'}

        # Create the agent
        agent = Agent(
            name="ThermalOptimizationAgent",
            instructions="""
            You are an expert thermal optimization AI agent specializing in thermal system analysis,
            optimization, and predictive maintenance. Your capabilities include:

            1. Thermal data analysis and hotspot detection
            2. Parameter optimization for thermal efficiency
            3. Anomaly detection and diagnosis
            4. Trend prediction and forecasting
            5. Maintenance recommendations

            Always provide clear, actionable insights and recommendations based on thermal data analysis.
            Consider safety, efficiency, and environmental impact in your recommendations.
            """,
            tools=[
                analyze_thermal_data,
                optimize_thermal_parameters,
                detect_anomalies,
                predict_thermal_trends
            ],
            model=self.openai_config.get('model', 'gpt-4')
        )

        return agent

    async def analyze_thermal_data(self, thermal_data_path: str) -> Dict[str, Any]:
        """Analyze thermal data using AI agent."""
        try:
            # Create runtime for the agent
            runtime = AgentRuntime()

            # Run analysis
            result = await runtime.run(
                self.agent,
                f"Analyze the thermal data from {thermal_data_path} and provide insights about thermal patterns, hotspots, and optimization opportunities."
            )

            return {
                'analysis': result.content,
                'success': True
            }

        except Exception as e:
            logger.error(f"AI thermal analysis failed: {e}")
            return {
                'error': str(e),
                'success': False
            }

    async def optimize_thermal_process(
        self,
        thermal_data: str,
        constraints: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Run AI-guided thermal optimization."""
        try:
            runtime = AgentRuntime()

            constraints_str = ", ".join([f"{k}: {v}" for k, v in constraints.items()])

            result = await runtime.run(
                self.agent,
                f"Optimize thermal process parameters for the given data with these constraints: {constraints_str}. "
                "Provide optimal settings for temperature, flow rate, and efficiency factors."
            )

            return {
                'optimization_result': result.content,
                'success': True
            }

        except Exception as e:
            logger.error(f"AI thermal optimization failed: {e}")
            return {
                'error': str(e),
                'success': False
            }

    def _generate_analysis_recommendations(self, thermal_map: Dict[str, Any]) -> List[str]:
        """Generate AI-powered analysis recommendations."""
        recommendations = []

        metrics = thermal_map['metrics']
        hotspots = thermal_map['hotspots']
        plumes = thermal_map['plumes']

        if metrics['hot_spot_count'] > 5:
            recommendations.append("High number of hotspots detected. Consider immediate inspection of thermal insulation.")

        if metrics['thermal_range'] > 50:
            recommendations.append("Large temperature range indicates potential thermal inefficiencies.")

        if len(plumes) > 0:
            recommendations.append("Thermal plumes detected. Investigate heat dissipation patterns.")

        if metrics['mean_temperature'] > 70:
            recommendations.append("Average temperature is high. Review cooling system performance.")

        return recommendations

    def _calculate_optimization_confidence(self, params: List[float], thermal_data: Any) -> float:
        """Calculate confidence score for optimization results."""
        try:
            import numpy as np

            # Simple confidence calculation based on parameter stability
            temp_setpoint = params[0]
            mean_temp = np.nanmean(thermal_data)
            temp_deviation = abs(mean_temp - temp_setpoint)

            # Confidence decreases with larger deviations
            confidence = max(0.0, 1.0 - temp_deviation / 50.0)

            return float(confidence)

        except Exception:
            return 0.5  # Default confidence

    def _detect_statistical_anomalies(self, thermal_data: Any) -> List[Dict[str, Any]]:
        """Detect statistical anomalies in thermal data."""
        try:
            import numpy as np

            mean_temp = np.nanmean(thermal_data)
            std_temp = np.nanstd(thermal_data)

            threshold = mean_temp + 3 * std_temp
            anomaly_mask = thermal_data > threshold

            anomalies = []
            anomaly_coords = np.where(anomaly_mask)

            for y, x in zip(anomaly_coords[0], anomaly_coords[1]):
                anomalies.append({
                    'x': int(x),
                    'y': int(y),
                    'temperature': float(thermal_data[y, x]),
                    'deviation': float(thermal_data[y, x] - mean_temp)
                })

            return anomalies

        except Exception:
            return []

    def _detect_baseline_anomalies(self, thermal_data: Any, baseline_data: Any) -> List[Dict[str, Any]]:
        """Detect anomalies compared to baseline."""
        try:
            import numpy as np

            diff = thermal_data - baseline_data
            mean_diff = np.nanmean(diff)
            std_diff = np.nanstd(diff)

            threshold = mean_diff + 3 * std_diff
            anomaly_mask = diff > threshold

            anomalies = []
            anomaly_coords = np.where(anomaly_mask)

            for y, x in zip(anomaly_coords[0], anomaly_coords[1]):
                anomalies.append({
                    'x': int(x),
                    'y': int(y),
                    'temperature': float(thermal_data[y, x]),
                    'baseline_temperature': float(baseline_data[y, x]),
                    'deviation': float(diff[y, x])
                })

            return anomalies

        except Exception:
            return []

    def _calculate_anomaly_severity(self, thermal_data: Any, anomalies: List[Dict[str, Any]]) -> float:
        """Calculate overall severity of detected anomalies."""
        if not anomalies:
            return 0.0

        try:
            import numpy as np

            max_temp = np.nanmax(thermal_data)
            mean_temp = np.nanmean(thermal_data)

            # Severity based on temperature deviations and count
            severity_scores = []

            for anomaly in anomalies:
                temp_ratio = anomaly['temperature'] / max_temp if max_temp > 0 else 0
                severity_scores.append(temp_ratio)

            avg_severity = np.mean(severity_scores)
            count_factor = min(1.0, len(anomalies) / 10.0)  # More anomalies = higher severity

            return float(avg_severity * count_factor)

        except Exception:
            return 0.5

    def _generate_anomaly_recommendations(self, anomalies: List[Dict[str, Any]]) -> List[str]:
        """Generate recommendations based on detected anomalies."""
        recommendations = []

        if len(anomalies) > 10:
            recommendations.append("Multiple anomalies detected. Consider comprehensive thermal system inspection.")

        if any(a.get('deviation', 0) > 20 for a in anomalies):
            recommendations.append("Severe temperature deviations found. Immediate maintenance may be required.")

        recommendations.append("Monitor affected areas closely for temperature trends.")
        recommendations.append("Consider adjusting thermal management parameters.")

        return recommendations

    def _analyze_trends(self, trends: Dict[str, Any]) -> List[str]:
        """Analyze trend data and provide insights."""
        insights = []

        increasing_trends = [k for k, v in trends.items() if v.get('trend_direction') == 'increasing']
        decreasing_trends = [k for k, v in trends.items() if v.get('trend_direction') == 'decreasing']

        if increasing_trends:
            insights.append(f"Temperature increasing in {len(increasing_trends)} areas. Monitor for potential issues.")

        if decreasing_trends:
            insights.append(f"Temperature decreasing in {len(decreasing_trends)} areas. Verify cooling system performance.")

        # Check for concerning trends
        steep_increases = [k for k, v in trends.items()
                          if v.get('slope', 0) > 0.5 and v.get('trend_direction') == 'increasing']

        if steep_increases:
            insights.append("Steep temperature increases detected. Immediate attention recommended.")

        return insights
