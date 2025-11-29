# Extended Network Co-authorship Model

An extended implementation of the model from "Academic co-authorship is a risky game" paper with added friendship networks and network dynamics.

## Model Description

This extended model includes the following features:

### 1. Dual Network Structure
- **Friendship Network**: A persistent weighted graph representing relationships between researchers
- **Collaboration Network**: A dynamic network of active cliques (papers in progress)

### 2. Clique Formation Mechanism
- Exploration vs. Exploitation strategy for partner selection
- Poisson-distributed clique sizes
- Path-strength based partner selection

### 3. Dynamic Feedback
- Successful paper completion strengthens friendships
- Withdrawn ultimatums weaken relationships
- Failed papers due to ultimatums destroy relationships with network-wide impact

### 4. Multi-Paper Management
- Researchers can work on multiple papers concurrently
- Limited capacity per researcher
- Competition for time and attention

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

## Basic Usage

### Run a Single Simulation
```python
python main.py single
```

### Run Parameter Study
```python
python main.py param
```

### Run Network Evolution Study
```python
python main.py evolution
```

### Run All Simulations
```python
python main.py
```

## Advanced Usage

### Custom Simulation
```python
from simulator import Simulator

# Create simulation with custom parameters
sim = Simulator(
    n_agents=30,                    # Number of researchers
    n_steps=200,                     # Number of time steps
    papers_per_round_min=1,          # Minimum new papers per round
    papers_per_round_max=4,          # Maximum new papers per round
    lambda_friendship=3.0,           # Friendship network density
    lambda_clique=3.0,              # Average clique size
    max_clique_size=6,              # Maximum clique size
    exploration_mean=0.5,           # Mean exploration rate
    exploration_std=0.2             # Exploration rate standard deviation
)

# Run simulation
results = sim.run()

# Analyze results
print(f"Completion rate: {results['summary']['completion_rate']:.2%}")
print(f"Average utility: {results['summary']['avg_final_utility']:.2f}")
print(f"Ultimatum acceptance rate: {results['ultimatum_stats']['acceptance_rate']:.2%}")
```

### Network Analysis
```python
from network import Network
from utils import Utils

# Create network
network = Network(n_agents=20)
network.initialize_friendship_network(lambda_degree=3.0)

# Calculate metrics
metrics = Utils.calculate_network_metrics(network.friendship_graph)
print(f"Network density: {metrics['density']:.3f}")
print(f"Average clustering: {metrics['avg_clustering']:.3f}")
```

### Ultimatum Pattern Analysis
```python
from utils import Utils

# Analyze ultimatum patterns
ultimatum_patterns = Utils.analyze_ultimatum_patterns(
    results['papers']['completed'][0]['ultimatum_history']
)
print(f"Success rate by position: {ultimatum_patterns['by_position']}")
```

## File Structure

```
extended_model_english/
│
├── agent.py              # Extended Agent class with exploration parameter
├── network.py            # Network management (friendship and collaboration)
├── population.py         # Population management with clique formation
├── paper.py             # Individual paper collaboration management
├── simulator.py         # Main simulator class
├── utils.py             # Utility functions
├── ploter.py            # Visualization functions
├── main.py              # Main entry point
├── requirements.txt     # Python dependencies
└── README.md            # This file
```

## Output

Results are saved in:
- `results/` - Plots and visualizations
- `data/` - Raw simulation data (JSON/pickle format)

## Key Parameters

### Network Parameters
- `lambda_friendship`: Friendship network density (expected number of friends)
- `mu_weight`, `sigma_weight`: Parameters for friendship weight distribution

### Behavior Parameters
- `exploration_mean`: Average tendency to explore new partners
- `exploration_std`: Variance in exploration tendency

### Collaboration Parameters
- `lambda_clique`: Average team size (Poisson parameter)
- `max_clique_size`: Maximum team size
- `papers_per_round`: Range of new papers formed per round

### Feedback Parameters
- `delta_success`: Friendship strengthening on success
- `delta_withdraw`: Friendship weakening on withdrawal
- `gamma`, `theta`, `alpha`: Network penalty parameters

## Available Analyses

1. **Utility Distribution**: Inequality analysis (Gini coefficient, Lorenz curve)
2. **Network Metrics**: Density, clustering, connected components
3. **Ultimatum Analysis**: Patterns, success rates, timing
4. **Parameter Effects**: Impact of parameters on performance
5. **Network Evolution**: Dynamic changes over time

## Mathematical Model

The model implements the equations from the paper, including:

### Recursive Update Rule for Friendship Weights
After paper termination by agent i:
```
w_{ij}^{(t+1)} = (1 - φ_{ij}^{(t)}) * w_{ij}^{(t)}
```
where:
```
φ_{ij}^{(t)} = [γ + θ * max_contribution] * exp(-α * d_G(j, clique))
```

### Exploration vs. Exploitation
With probability e_i, agent i selects from all reachable agents:
```
P(j | exploration, i) = d_G(i,j) / Σ_k d_G(i,k)
```

### Utility Calculation
Agent i's utility for position j in paper m:
```
U_i,m = u^0_{i,m} * u^1_{i,m}(j)
```

## Possible Extensions

1. Add different researcher types (junior/senior)
2. Implement more detailed reputation model
3. Add competition for limited resources
4. Implement agent learning and adaptation
5. Add hierarchical network structures

## Bibliography

Based on:
- Lazebnik, T., Beck, S., & Shami, L. (2023). "Academic co-authorship is a risky game"

## License

MIT License

## Contact

For questions and feedback: [Insert contact information]