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
            n_agents=10000,
            n_steps=1565,
            papers_per_round_min=0,
            papers_per_round_max=99999,
            lambda_friendship=3.0,
            lambda_clique=3.0,
            max_clique_size=15,
            exploration_mean=0.05,
            exploration_std=0.02,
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

    def run_multi_simulation(self):
        """
        Run the same simulation k times and save an aggregated result.
        """
        print("\n" + "=" * 50)
        print("Running Multi Simulation")
        print("=" * 50)

        # Request k from user
        while True:
            try:
                k_str = input("Enter number of simulations to run (k): ")
                k = int(k_str)
                if k <= 0:
                    raise ValueError
                break
            except ValueError:
                print("Please enter a positive integer for k.")

        all_results = []

        for i in range(k):
            print(f"\n--- Simulation {i + 1}/{k} ---")

            # Same config as run_single_simulation
            sim = Simulator(
                n_agents=200,
                n_steps=1565,
                papers_per_round_min=0,
                papers_per_round_max=100,
                lambda_friendship=3.0,
                lambda_clique=3.0,
                max_clique_size=5,
                exploration_mean=0.05,
                exploration_std=0.02,
                rate_per_agent=0.001,
            )

            results = sim.run()
            all_results.append(results)

        # Aggregation - average over all runs
        aggregated = self._aggregate_multi_run_results(all_results)

        # Save to file - same format as single (json)
        output_file = os.path.join(
            self.DATA_PATH, f"multi_sim_{k}_{self.timestamp}.json"
        )
        with open(output_file, "w") as f:
            json.dump(self._convert_for_json(aggregated), f, indent=2)

        print(f"\nAggregated multi-simulation results saved to: {output_file}")

        # Use same plot and summary functions as single
        self._generate_single_simulation_plots(aggregated)
        self._print_simulation_summary(aggregated)

        return aggregated

    def _aggregate_multi_run_results(self, sim_results):
        """
        Aggregate k simulation results into a single 'fake single' result:
        - Keep config from first run + add n_runs
        - summary: average all numerical fields
        - ultimatum_stats: average all numerical fields
        - history / papers: take from first run (just to keep same structure as single)
        """
        if not sim_results:
            raise ValueError("No simulation results to aggregate")

        k = len(sim_results)

        # config - same as single, with small field indicating how many runs
        base_config = dict(sim_results[0].get("config", {}))
        base_config["n_runs"] = k

        # Averages for summary
        summary_keys = sim_results[0]["summary"].keys()
        summary_avg = {}
        for key in summary_keys:
            values = [r["summary"][key] for r in sim_results]
            # If it's a number - calculate average, otherwise take first value
            if isinstance(values[0], (int, float, np.number)):
                summary_avg[key] = float(np.mean(values))
            else:
                summary_avg[key] = values[0]

        # Averages for ultimatum_stats
        ult_keys = sim_results[0]["ultimatum_stats"].keys()
        ult_avg = {}
        for key in ult_keys:
            values = [r["ultimatum_stats"][key] for r in sim_results]
            if isinstance(values[0], (int, float, np.number)):
                ult_avg[key] = float(np.mean(values))
            else:
                ult_avg[key] = values[0]

        aggregated = {
            "config": base_config,
            "summary": summary_avg,
            # Take history and papers from first run - structure stays exactly like single
            "history": sim_results[0]["history"],
            "papers": sim_results[0]["papers"],
            "ultimatum_stats": ult_avg,
        }

        return aggregated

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

        # dict - convert both keys and values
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

        # Lists / tuples / sets - convert to list of mapped items
        if isinstance(obj, (list, tuple, set)):
            return [self._convert_for_json(item) for item in obj]

        # Everything else - keep as is (regular str, int, float, etc.)
        return obj


if __name__ == "__main__":
    main = Main()

    # Run specific simulation based on command line argument
    import sys

    if len(sys.argv) > 1:
        option = sys.argv[1].lower()

        if option == "single":
            main.run_single_simulation()
        elif option in ("multi", "multy"):
            # Run a Multi Simulation (k runs)
            main.run_multi_simulation()
        else:
            print(f"Unknown option: {sys.argv[1]}")
            print("Options:")
            print("  python main.py single   # Run a Single Simulation")
            print("  python main.py multi    # Run a Multi Simulation (k runs)")
    else:
        print("Please choose mode:")
        print("  python main.py single   # Run a Single Simulation")
        print("  python main.py multi    # Run a Multi Simulation (k runs)")