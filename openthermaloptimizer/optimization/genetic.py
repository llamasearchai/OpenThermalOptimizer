"""Genetic algorithm optimization for thermal systems."""

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from deap import algorithms, base, creator, tools

from ..exceptions import OptimizationError

logger = logging.getLogger(__name__)


class GeneticOptimizer:
    """Genetic algorithm optimizer for thermal system parameters."""

    def __init__(self, config: Dict[str, Any]):
        """Initialize the genetic optimizer."""
        self.config = config
        self._setup_deap()

    def _setup_deap(self):
        """Setup DEAP framework for genetic algorithms."""
        # Create fitness and individual classes if they don't exist
        if not hasattr(creator, 'FitnessMin'):
            creator.create('FitnessMin', base.Fitness, weights=(-1.0,))
        if not hasattr(creator, 'Individual'):
            creator.create('Individual', list, fitness=creator.FitnessMin)

    def optimize(
        self,
        objective_function: Callable[[List[float]], float],
        bounds: List[Tuple[float, float]],
        max_generations: int = 100,
        population_size: int = 50,
        crossover_prob: float = 0.8,
        mutation_prob: float = 0.1,
        **kwargs
    ) -> Tuple[List[float], float, List[Dict[str, Any]]]:
        """Run genetic algorithm optimization.

        Args:
            objective_function: Function to minimize
            bounds: List of (min, max) tuples for each parameter
            max_generations: Maximum number of generations
            population_size: Population size
            crossover_prob: Crossover probability
            mutation_prob: Mutation probability

        Returns:
            Tuple of (best_parameters, best_fitness, history)
        """
        try:
            # Setup toolbox
            toolbox = base.Toolbox()

            # Register parameter generators
            for i, (min_val, max_val) in enumerate(bounds):
                toolbox.register(f'attr_{i}', np.random.uniform, min_val, max_val)

            # Register individual and population
            toolbox.register('individual', tools.initCycle, creator.Individual,
                           [getattr(toolbox, f'attr_{i}') for i in range(len(bounds))], n=1)
            toolbox.register('population', tools.initRepeat, list, toolbox.individual)

            # Register genetic operators
            toolbox.register('evaluate', lambda ind: (objective_function(ind),))
            toolbox.register('mate', tools.cxBlend, alpha=0.5)
            toolbox.register('mutate', self._mutate_individual, bounds=bounds, mu=0, sigma=1, indpb=0.1)
            toolbox.register('select', tools.selTournament, tournsize=3)

            # Initialize population
            population = toolbox.population(n=population_size)

            # Evaluate initial population
            fitnesses = list(map(toolbox.evaluate, population))
            for ind, fit in zip(population, fitnesses):
                ind.fitness.values = fit

            # Track optimization history
            history = []

            # Evolution loop
            for generation in range(max_generations):
                # Select the next generation individuals
                offspring = toolbox.select(population, len(population))
                offspring = list(map(toolbox.clone, offspring))

                # Apply crossover and mutation
                for child1, child2 in zip(offspring[::2], offspring[1::2]):
                    if np.random.random() < crossover_prob:
                        toolbox.mate(child1, child2)
                        del child1.fitness.values
                        del child2.fitness.values

                for mutant in offspring:
                    if np.random.random() < mutation_prob:
                        toolbox.mutate(mutant)
                        del mutant.fitness.values

                # Evaluate individuals with invalid fitness
                invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
                fitnesses = map(toolbox.evaluate, invalid_ind)
                for ind, fit in zip(invalid_ind, fitnesses):
                    ind.fitness.values = fit

                # Replace population
                population[:] = offspring

                # Record generation statistics
                fits = [ind.fitness.values[0] for ind in population]
                best_fitness = min(fits)
                avg_fitness = np.mean(fits)
                std_fitness = np.std(fits)

                history.append({
                    'generation': generation,
                    'best_fitness': best_fitness,
                    'avg_fitness': avg_fitness,
                    'std_fitness': std_fitness,
                    'best_individual': population[np.argmin(fits)].copy()
                })

                # Early stopping if convergence is reached
                if generation > 10:
                    recent_best = [h['best_fitness'] for h in history[-10:]]
                    if max(recent_best) - min(recent_best) < self.config.get('convergence_threshold', 1e-6):
                        logger.info(f"Convergence reached at generation {generation}")
                        break

            # Get best individual
            best_ind = tools.selBest(population, 1)[0]
            best_params = list(best_ind)
            best_fitness = best_ind.fitness.values[0]

            logger.info(f"Optimization completed. Best fitness: {best_fitness}")

            return best_params, best_fitness, history

        except Exception as e:
            raise OptimizationError(f"Genetic optimization failed: {e}")

    def _mutate_individual(self, individual, bounds: List[Tuple[float, float]], mu: float, sigma: float, indpb: float):
        """Mutate an individual with bounds checking."""
        for i in range(len(individual)):
            if np.random.random() < indpb:
                # Gaussian mutation
                individual[i] += np.random.normal(mu, sigma)

                # Clamp to bounds
                min_val, max_val = bounds[i]
                individual[i] = np.clip(individual[i], min_val, max_val)

        return individual,

    def multi_objective_optimize(
        self,
        objective_functions: List[Callable[[List[float]], float]],
        bounds: List[Tuple[float, float]],
        weights: Optional[List[float]] = None,
        **kwargs
    ) -> List[Tuple[List[float], List[float]]]:
        """Run multi-objective genetic optimization."""
        try:
            if weights is None:
                weights = [-1.0] * len(objective_functions)  # Minimize all objectives

            # Setup multi-objective fitness
            if not hasattr(creator, 'FitnessMulti'):
                creator.create('FitnessMulti', base.Fitness, weights=tuple(weights))
            if not hasattr(creator, 'IndividualMulti'):
                creator.create('IndividualMulti', list, fitness=creator.FitnessMulti)

            # Setup toolbox for multi-objective
            toolbox = base.Toolbox()

            for i, (min_val, max_val) in enumerate(bounds):
                toolbox.register(f'attr_{i}', np.random.uniform, min_val, max_val)

            toolbox.register('individual', tools.initCycle, creator.IndividualMulti,
                           [getattr(toolbox, f'attr_{i}') for i in range(len(bounds))], n=1)
            toolbox.register('population', tools.initRepeat, list, toolbox.individual)

            def evaluate_multi(ind):
                return [obj(ind) for obj in objective_functions]

            toolbox.register('evaluate', evaluate_multi)
            toolbox.register('mate', tools.cxBlend, alpha=0.5)
            toolbox.register('mutate', self._mutate_individual, bounds=bounds, mu=0, sigma=1, indpb=0.1)
            toolbox.register('select', tools.selNSGA2)

            # Run NSGA-II algorithm
            population = toolbox.population(n=kwargs.get('population_size', 50))

            # Evaluate initial population
            fitnesses = list(map(toolbox.evaluate, population))
            for ind, fit in zip(population, fitnesses):
                ind.fitness.values = fit

            # Evolution
            max_generations = kwargs.get('max_generations', 100)
            for gen in range(max_generations):
                offspring = algorithms.varAnd(population, toolbox, cxpb=0.8, mutpb=0.1)
                fits = toolbox.map(toolbox.evaluate, offspring)
                for fit, ind in zip(fits, offspring):
                    ind.fitness.values = fit
                population = toolbox.select(population + offspring, len(population))

            # Return Pareto front
            pareto_front = tools.sortNondominated(population, len(population), first_front_only=True)[0]

            results = []
            for ind in pareto_front:
                results.append((list(ind), list(ind.fitness.values)))

            return results

        except Exception as e:
            raise OptimizationError(f"Multi-objective optimization failed: {e}")

    def optimize_with_constraints(
        self,
        objective_function: Callable[[List[float]], float],
        bounds: List[Tuple[float, float]],
        constraints: List[Callable[[List[float]], bool]],
        **kwargs
    ) -> Tuple[List[float], float, List[Dict[str, Any]]]:
        """Run constrained genetic optimization."""
        try:
            def constrained_objective(ind):
                # Check constraints
                if not all(constraint(ind) for constraint in constraints):
                    return float('inf')  # Penalize invalid solutions

                return objective_function(ind)

            # Run standard optimization with constrained objective
            return self.optimize(constrained_objective, bounds, **kwargs)

        except Exception as e:
            raise OptimizationError(f"Constrained optimization failed: {e}")
