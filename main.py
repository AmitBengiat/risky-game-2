# library imports
import os
import json
import numpy as np
from datetime import datetime
import pickle

# project imports
from simulator import Simulator, MultiSimulator
from ploter import Ploter
from utils import Utils


class Main:
    """
    Main entry point for running network co-authorship simulations.
    """

    # Constants
    RESULTS_PATH = os.path.join(os.path.dirname(__file__), "results")
    DATA_PATH = os.path.join(os.path.dirname(__file__), "data")

    def __init__(self):
        """Initialize main runner and create necessary directories."""
        # Create necessary directories if they don't exist
        for path in [self.RESULTS_PATH, self.DATA_PATH]:
            os.makedirs(path, exist_ok=True)

        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def run_single_simulation(self):
        """Run a single simulation with default parameters."""
        print("\n" + "=" * 50)
        print("Running Single Simulation")
        print("=" * 50)

        # Create simulator with default parameters
        sim = Simulator(
            n_agents=100,
            n_steps=360,
            papers_per_round_min=0,
            papers_per_round_max=100,
            lambda_friendship=3.0,
            lambda_clique=3.0,
            max_clique_size=5,
            exploration_mean=0.5,
            exploration_std=0.2,
            rate_per_agent=0.001
        )

        # Run simulation
        results = sim.run()

        # Save results
        output_file = os.path.join(self.DATA_PATH, f"single_sim_{self.timestamp}.json")
        with open(output_file, 'w') as f:
            # Convert numpy types for JSON serialization
            json.dump(self._convert_for_json(results), f, indent=2)

        print(f"\nResults saved to: {output_file}")

        # Generate plots
        self._generate_single_simulation_plots(results)

        # Print summary
        self._print_simulation_summary(results)

        return results

    def run_parameter_study(self):
        """Run parameter sweep study to explore parameter effects."""
        print("\n" + "=" * 50)
        print("Running Parameter Study")
        print("=" * 50)

        # Define parameter ranges to explore
        param_ranges = {
            'n_agents': [50, 100, 200],
            'exploration_mean': [0.2, 0.5, 0.8],
            'lambda_friendship': [2.0, 3.0, 4.0],
            'max_clique_size': [3, 5, 7]
        }

        # Fixed parameters for all runs
        fixed_params = {
            'n_steps': 100,
            'papers_per_round_min': 1,
            'papers_per_round_max': 3,
            'lambda_clique': 3.0,
            'exploration_std': 0.2,
            'rate_per_agent': 0.001
        }

        # Generate all parameter combinations
        all_params = []
        import itertools
        param_names = list(param_ranges.keys())
        param_values = list(param_ranges.values())

        for combo in itertools.product(*param_values):
            params = dict(zip(param_names, combo))
            params.update(fixed_params)
            all_params.append(params)

        print(f"Running {len(all_params)} parameter combinations...")
        print(f"Each with 5 repetitions = {len(all_params) * 5} total simulations")

        all_results = []

        # Run simulations for each parameter combination
        for i, params in enumerate(all_params):
            print(f"\nParameter set {i + 1}/{len(all_params)}: {params}")

            set_results = []
            for rep in range(5):
                print(f"  Repetition {rep + 1}/5")
                sim = Simulator(**params)
                results = sim.run()
                set_results.append(results)

            # Aggregate results for this parameter set
            aggregated = self._aggregate_simulation_results(set_results)
            aggregated['parameters'] = params
            all_results.append(aggregated)

        # Save all results
        output_file = os.path.join(self.DATA_PATH, f"param_study_{self.timestamp}.pkl")
        with open(output_file, 'wb') as f:
            pickle.dump(all_results, f)

        print(f"\nParameter study results saved to: {output_file}")

        # Generate comparative plots
        self._generate_parameter_study_plots(all_results)

        return all_results

    def run_network_evolution_study(self):
        """Study network evolution over time with longer simulation."""
        print("\n" + "=" * 50)
        print("Running Network Evolution Study")
        print("=" * 50)

        # Run longer simulation to observe network evolution
        sim = Simulator(
            n_agents=30,
            n_steps=500,
            papers_per_round_min=2,
            papers_per_round_max=4,
            lambda_friendship=3.0,
            lambda_clique=3.0,
            max_clique_size=6,
            exploration_mean=0.5,
            exploration_std=0.3,
            rate_per_agent=0.001
        )

        results = sim.run()

        # Save results
        output_file = os.path.join(self.DATA_PATH, f"network_evolution_{self.timestamp}.json")
        with open(output_file, 'w') as f:
            json.dump(self._convert_for_json(results), f, indent=2)

        print(f"\nResults saved to: {output_file}")

        # Generate network evolution plots
        ploter = Ploter()
        ploter.plot_network_evolution(
            results['history']['network_states'],
            save_path=os.path.join(self.RESULTS_PATH, f"network_evolution_{self.timestamp}.pdf")
        )

        ploter.plot_friendship_snapshots(
            results['history']['friendship_evolution'],
            save_path=os.path.join(self.RESULTS_PATH, f"friendship_snapshots_{self.timestamp}.pdf")
        )

        return results

    def _aggregate_simulation_results(self, sim_results):
        """
        Aggregate results from multiple simulation runs.

        Args:
            sim_results: List of simulation results

        Returns:
            Aggregated statistics
        """
        aggregated = {
            'n_simulations': len(sim_results),
            'completion_rate': {
                'mean': np.mean([r['summary']['completion_rate'] for r in sim_results]),
                'std': np.std([r['summary']['completion_rate'] for r in sim_results]),
                'min': np.min([r['summary']['completion_rate'] for r in sim_results]),
                'max': np.max([r['summary']['completion_rate'] for r in sim_results])
            },
            'avg_utility': {
                'mean': np.mean([r['summary']['avg_final_utility'] for r in sim_results]),
                'std': np.std([r['summary']['avg_final_utility'] for r in sim_results])
            },
            'ultimatum_stats': {
                'total_mean': np.mean([r['ultimatum_stats']['total_ultimatums'] for r in sim_results]),
                'acceptance_rate_mean': np.mean([r['ultimatum_stats']['acceptance_rate'] for r in sim_results]),
                'termination_rate_mean': np.mean([r['ultimatum_stats']['termination_rate'] for r in sim_results])
            },
            'network_density': {
                'mean': np.mean([r['summary']['final_network_density'] for r in sim_results]),
                'std': np.std([r['summary']['final_network_density'] for r in sim_results])
            }
        }

        return aggregated

    def _generate_single_simulation_plots(self, results):
        """Generate plots for single simulation results."""
        ploter = Ploter()

        # Utility distribution
        final_utilities = results['history']['agent_utilities'][-1]['utilities']
        ploter.plot_utility_distribution(
            final_utilities,
            save_path=os.path.join(self.RESULTS_PATH, f"utility_dist_{self.timestamp}.pdf")
        )

        # Network metrics over time
        ploter.plot_network_metrics(
            results['history']['network_states'],
            save_path=os.path.join(self.RESULTS_PATH, f"network_metrics_{self.timestamp}.pdf")
        )

        # Paper outcomes
        ploter.plot_paper_outcomes(
            results['papers'],
            save_path=os.path.join(self.RESULTS_PATH, f"paper_outcomes_{self.timestamp}.pdf")
        )

        # Ultimatum analysis
        if results['ultimatum_stats']['total_ultimatums'] > 0:
            ploter.plot_ultimatum_analysis(
                results['papers'],
                save_path=os.path.join(self.RESULTS_PATH, f"ultimatum_analysis_{self.timestamp}.pdf")
            )

    def _generate_parameter_study_plots(self, all_results):
        """Generate plots for parameter study results."""
        ploter = Ploter()

        # Extract data for plotting
        param_values = {}
        metrics = {}

        for result in all_results:
            params = result['parameters']
            for param, value in params.items():
                if param not in param_values:
                    param_values[param] = []
                param_values[param].append(value)

            for metric in ['completion_rate', 'avg_utility', 'network_density']:
                if metric not in metrics:
                    metrics[metric] = []
                metrics[metric].append(result[metric]['mean'])

        # Plot parameter effects
        ploter.plot_parameter_effects(
            param_values,
            metrics,
            save_path=os.path.join(self.RESULTS_PATH, f"param_effects_{self.timestamp}.pdf")
        )

    def _print_simulation_summary(self, results):
        """Print summary of simulation results to console."""
        print("\n" + "=" * 50)
        print("SIMULATION SUMMARY")
        print("=" * 50)

        summary = results['summary']
        print(f"\nPapers:")
        print(f"  Started:   {summary['total_papers_started']}")
        print(f"  Completed: {summary['papers_completed']}")
        print(f"  Terminated: {summary['papers_terminated']}")
        print(f"  Active:    {summary['papers_active']}")
        print(f"  Completion Rate: {summary['completion_rate']:.2%}")

        print(f"\nUltimatums:")
        ult_stats = results['ultimatum_stats']
        print(f"  Total:     {ult_stats['total_ultimatums']}")
        print(f"  Accepted:  {ult_stats['accepted']}")
        print(f"  Withdrawn: {ult_stats['withdrawn']}")
        print(f"  Terminated: {ult_stats['terminated']}")
        if ult_stats['total_ultimatums'] > 0:
            print(f"  Acceptance Rate:  {ult_stats['acceptance_rate']:.2%}")
            print(f"  Termination Rate: {ult_stats['termination_rate']:.2%}")

        print(f"\nNetwork:")
        print(f"  Final Density: {summary['final_network_density']:.3f}")
        print(f"  Avg Final Utility: {summary['avg_final_utility']:.2f}")

    def _convert_for_json(self, obj):
        """
        Convert numpy / complex types to JSON-safe types.
        Works only on export, doesn't change anything in the simulation logic.
        """
        import numpy as np

        # None stays None
        if obj is None:
            return None

        # All numpy scalar types (int64, float64, bool_, etc.)
        if isinstance(obj, np.generic):
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.bool_):
                return bool(obj)
            # General fallback
            return obj.item()

        # Numpy arrays -> regular list (then run conversion on each item)
        if isinstance(obj, np.ndarray):
            return self._convert_for_json(obj.tolist())

        # dict – convert both keys and values
        if isinstance(obj, dict):
            new_dict = {}
            for key, value in obj.items():
                # Convert key to normal type
                if isinstance(key, np.generic):
                    key = self._convert_for_json(key)
                elif not isinstance(key, (str, int, float, bool)) and key is not None:
                    key = str(key)

                new_dict[key] = self._convert_for_json(value)
            return new_dict

        # Lists / tuples / sets – convert to list of mapped items
        if isinstance(obj, (list, tuple, set)):
            return [self._convert_for_json(item) for item in obj]

        # Everything else – keep as is (regular str, int, float, etc.)
        return obj

    def run_all(self):
        """Run all simulation studies."""
        print("\n" + "=" * 60)
        print("NETWORK CO-AUTHORSHIP MODEL - FULL SIMULATION SUITE")
        print("=" * 60)

        # Run single simulation
        single_results = self.run_single_simulation()

        # Run parameter study
        param_results = self.run_parameter_study()

        # Run network evolution study
        evolution_results = self.run_network_evolution_study()

        print("\n" + "=" * 60)
        print("ALL SIMULATIONS COMPLETED")
        print(f"Results saved in: {self.RESULTS_PATH}")
        print(f"Data saved in: {self.DATA_PATH}")
        print("=" * 60)

        return {
            'single': single_results,
            'parameter_study': param_results,
            'network_evolution': evolution_results
        }


if __name__ == "__main__":
    main = Main()

    # Run specific simulation based on command line argument or run all
    import sys

    if len(sys.argv) > 1:
        if sys.argv[1] == "single":
            main.run_single_simulation()
        elif sys.argv[1] == "param":
            main.run_parameter_study()
        elif sys.argv[1] == "evolution":
            main.run_network_evolution_study()
        else:
            print(f"Unknown option: {sys.argv[1]}")
            print("Options: single, param, evolution, or no argument for all")
    else:
        # Run all simulations
        main.run_all()