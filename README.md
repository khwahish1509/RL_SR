# RL-SR-IDP: Adaptive Framework for Modeling Intrinsically Disordered Proteins

> **Integrating Reinforcement Learning and Symbolic Regression for Alpha-Synuclein Modeling in Parkinson's Disease Research**

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Overview

This framework implements a "stencil"-like adaptive system that combines **Reinforcement Learning (RL)** and **Symbolic Regression (SR)** to model the dynamic behaviors of intrinsically disordered proteins (IDPs), with a focus on alpha-synuclein for Parkinson's disease research.

### Key Features

- **🧬 IDP-Specific Modeling**: Specialized environments for alpha-synuclein conformational dynamics
- **🤖 RL-Driven Exploration**: Intelligent sampling of high-dimensional protein spaces using PPO/SAC/DQN
- **📐 Symbolic Regression**: Interpretable mathematical equations describing protein behaviors
- **🔄 Adaptive Feedback Loop**: SR-derived equations refine RL reward functions iteratively
- **🔬 Multi-Agent System**: Three specialized agents for docking, conformationalexploration, and drug discovery
- **🎨 Gemini Integration**: Multimodal AI analysis of protein visualizations and trajectories

## Quick Start

### Installation

```bash
# Clone repository
git clone <your-repo-url>
cd RL_SR

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install in development mode
pip install -e .
```

### Run Toy Example

```bash
# Simple 2D docking demonstration
python examples/toy_docking.py
```

This trains an RL agent to dock a point ligand to the origin and fits an SR equation predicting rewards from positions.

### Run Docking Optimization

```bash
# Protein-ligand docking with simplified environment
python examples/docking_optimization.py
```

## Architecture

```
RL_SR/
├── src/
│   ├── environments/      # Gymnasium environments
│   │   ├── protein_docking_env.py
│   │   ├── conformational_explorer_env.py
│   │   └── drug_discovery_env.py
│   ├── agents/            # RL training infrastructure
│   │   └── rl_trainer.py
│   ├── sr/                # Symbolic regression
│   │   ├── symbolic_regressor.py
│   │   ├── feature_extractor.py
│   │   └── feedback_loop.py
│   ├── utils/             # Utilities
│   │   ├── protein_utils.py
│   │   ├── visualization.py
│   │   └── gemini_integration.py
│   └── config.py          # Configuration
├── examples/              # Usage examples
├── tests/                 # Unit tests
├── data/                  # Datasets
└── docs/                  # Documentation
```

## Core Components

### 1. Gymnasium Environments

#### Protein Docking Environment
```python
from src.environments import ProteinDockingEnv

env = ProteinDockingEnv(
    state_dim=10,
    action_dim=6,  # 3D translation + rotation
    target_affinity=-58.0  # kcal/mol
)
```

#### Conformational Explorer
```python
from src.environments import ConformationalExplorerEnv

env = ConformationalExplorerEnv(
    state_dim=50,
    action_dim=10,
    n_residues=140  # Alpha-synuclein length
)
```

### 2. RL Training

```python
from src.agents import RLTrainer

trainer = RLTrainer(env, algorithm="PPO", config={
    "learning_rate": 3e-4,
    "n_steps": 2048,
    "batch_size": 64,
})

trainer.train(total_timesteps=100000)
metrics = trainer.evaluate(n_episodes=20)
```

### 3. Symbolic Regression

```python
from src.sr import SymbolicRegressor, FeatureExtractor

# Extract features from RL data
extractor = FeatureExtractor()
features, names = extractor.extract_docking_features(poses)

# Fit equation
sr = SymbolicRegressor()
sr.fit(features, affinities, feature_names=names)

print(f"Equation: {sr.get_equation_string()}")
print(f"R² = {sr.r2_score:.4f}")
```

### 4. RL-SR Feedback Loop

```python
from src.sr import RLSRFeedbackLoop

feedback = RLSRFeedbackLoop(extractor, sr_config={...})

while feedback.should_continue():
    # 1. Collect RL trajectories
    states, actions, rewards = collect_rollouts(env, agent)
    
    # 2. Fit SR equation
    features, targets, names = feedback.collect_rl_data(states, actions, rewards)
    sr_model = feedback.fit_sr_equation(features, targets, names)
    
    # 3. Update RL reward with SR equation
    new_reward_fn = feedback.create_sr_reward_function(sr_model)
    # env.set_reward_function(new_reward_fn)  # Update environment
    
    feedback.update_iteration(np.mean(rewards))
```

## Configuration

Create a `.env` file based on `.env.example`:

```bash
# Gemini API (optional)
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-pro

# Computational
DEVICE=cpu  # or cuda
N_ENVS=4
RANDOM_SEED=42
```

Customize hyperparameters in `src/config.py` or via YAML:

```python
from src.config import Config

config = Config(config_path="custom_config.yaml")
```

## Research Context

### Alpha-Synuclein & Parkinson's Disease

Alpha-synuclein is a 140-residue intrinsically disordered protein that aggregates into amyloid fibrils in Parkinson's disease. This framework models:

- **Conformational dynamics**: Sampling disorder-to-order transitions
- **Aggregation mechanisms**: Exploring precursor states (NAC region V66, A89)
- **Drug discovery**: Optimizing inhibitors targeting key interactions

### Key Metrics & Targets

| Metric | Target | Source |
|--------|--------|--------|
| Docking RMSD | 2.5-6.3 Å | RL-MLZerD benchmarks |
| SR R² (affinity) | > 0.82 | PLANET multi-objective |
| SR R² (conformational) | > 0.95 | Energy landscape models |
| Binding affinity | -58 kcal/mol | MM-PBSA calculations |

## Dependencies

- **RL**: stable-baselines3, gymnasium
- **SR**: pysr (requires Julia)
- **Protein**: mdanalysis, biopython
- **Molecular**: rdkit
- **Visualization**: matplotlib, seaborn, plotly
- **AI**: google-generativeai (Gemini)

See `requirements.txt` for full list.

## Citation

If you use this framework, please cite:

```bibtex
@software{rl_sr_idp_2024,
  title = {RL-SR-IDP: Adaptive Framework for Modeling Intrinsically Disordered Proteins},
  author = {Khwahish Vaid},
  year = {2024},
  url = {<your-repo-url>}
}
```

### Related Papers

- [Reinforcement learning to boost molecular docking](https://pubs.rsc.org/en/content/articlelanding/2021/cp/d0cp06378a) (2021)
- [RL-MLZerD: Multimeric protein docking](https://www.frontiersin.org/journals/molecular-biosciences/articles/10.3389/fmolb.2022.969394/full) (2022)
- [Physically interpretable interatomic potentials via SR and RL](https://www.nature.com/articles/s41524-025-01952-4) (2025)

## License

MIT License - see LICENSE file

## Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## Roadmap

- [ ] Integration with actual MD engines (GROMACS, OpenMM)
- [ ] AutoDock Vina/UCSF DOCK integration for real docking
- [ ] PED00006 ensemble loading and analysis
- [ ] Graph neural networks for drug discovery agent
- [ ] Enhanced sampling methods (MetaD, REMD) integration
- [ ] Web interface for visualization and analysis

## Contact

Questions? Open an issue or reach out!

---

**Disclaimer**: This is a research tool. Results should be validated experimentally before drawing conclusions for drug discovery or disease mechanisms.
