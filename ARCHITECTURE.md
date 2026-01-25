# RL-SR Codebase Architecture

## Overview
RL-based drug discovery system for intrinsically disordered proteins (IDPs). Uses reinforcement learning + symbolic regression to find drugs that bind to dynamic proteins like Alpha-Synuclein (Parkinson's disease target).

---

## Directory Structure

```
RL_SR/
├── src/                          # Core scientific engine
│   ├── agents/                   # RL training algorithms
│   │   └── rl_trainer.py        # PPO, SAC, DQN trainers
│   ├── environments/            # Gym-compatible docking env
│   │   └── protein_docking_env.py  # Main environment
│   ├── sr/                      # Symbolic regression
│   │   └── simplified_sr.py     # Polynomial fitting
│   ├── utils/                   # Helper functions
│   │   ├── docking_utils.py    # RDKit-based scoring
│   │   ├── ensemble_utils.py   # PDB ensemble loading
│   │   └── protein_utils.py    # Structure analysis
│   ├── visualization/           # Publication figures
│   │   └── docking_viz.py      # Matplotlib plots
│   └── analysis/                # IDP metrics
│       └── idp_metrics.py      # RMSF, Rg calculations
│
├── examples/                     # Demo scripts
│   └── complete_research_pipeline.py  # Full workflow (MAIN ENTRY)
│
├── demo_backend.py              # Quick 5-minute demo
├── demo_ensemble_dynamics.py    # Conformational analysis demo
│
├── data/
│   └── raw/
│       ├── ped/ensemble/        # 577 Alpha-Synuclein conformations
│       └── ligands/             # Example drug molecules (SMILES)
│
├── results/
│   ├── figures/                 # Generated visualizations
│   └── data/                    # JSON results
│
├── tests/                       # Unit/integration tests
│   ├── test_environment.py
│   └── test_sr.py
│
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```

---

## Core Components

### 1. **Docking Environment** (`src/environments/protein_docking_env.py`)

**Purpose:** Gym-compatible environment for RL agent to learn docking

**Key classes:**
- `ProteinDockingEnv` - Main environment with ensemble support
- `ToyDockingEnv` - Simplified 2D version for testing

**How it works:**
```python
env = ProteinDockingEnv(
    protein_ensemble=pdb_files,  # List of 577 conformations
    ligand_smiles="CC(C)..."     # Drug molecule
)

# Each episode:
obs, info = env.reset()  # Randomly selects conformer
action = agent.predict(obs)  # Move ligand
new_obs, reward, done, _, info = env.step(action)  # Get binding affinity
```

**State space (10D):**
- `[0:3]` = ligand position (x, y, z)
- `[3:6]` = ligand orientation (roll, pitch, yaw)
- `[6:10]` = protein features

**Action space (6D):**
- `[0:3]` = translation (Δx, Δy, Δz)
- `[3:6]` = rotation (Δroll, Δpitch, Δyaw)

**Reward:**
- Binding affinity in kcal/mol (more negative = better)
- Example: -70.0 kcal/mol = strong binding

---

### 2. **RL Trainer** (`src/agents/rl_trainer.py`)

**Purpose:** Wrapper for Stable-Baselines3 algorithms

**Supported algorithms:**
- **PPO** (Proximal Policy Optimization) - Default, works well
- **SAC** (Soft Actor-Critic) - For continuous actions
- **DQN** (Deep Q-Network) - For discrete actions

**Usage:**
```python
trainer = RLTrainer(env, algorithm="PPO")
trainer.train(total_timesteps=20480)
trainer.save("model.zip")
```

**Output:**
- Trained neural network weights
- TensorBoard logs
- Checkpoints every N steps

---

### 3. **Symbolic Regression** (`src/sr/simplified_sr.py`)

**Purpose:** Find interpretable equation for binding affinity

**Algorithm:**
- Polynomial regression (degree 3)
- Features: x, y, z, distance, distance², conformer_id

**Output:**
```python
Affinity = w1·x + w2·y + w3·z + w4·distance + w5·distance² + ...
```

**Evaluation:**
- R² score: 0.9226 (92.3% variance explained)
- Predictions vs actual scatter plot

---

### 4. **Docking Utilities** (`src/utils/docking_utils.py`)

**Purpose:** Calculate binding scores using RDKit

**Classes:**
- `ProductionDockingScorer` - Real molecular mechanics scoring

**Scoring components:**
- Van der Waals interactions
- Hydrogen bonds
- Hydrophobic interactions
- Desolvation penalty

**Note:** Currently using simplified "toy" scoring due to `protein_pdb=None` in environment initialization.

---

### 5. **Visualization** (`src/visualization/docking_viz.py`)

**Purpose:** Generate publication-quality figures

**Outputs:**
- `protein_structure.png` - 3D protein cartoon
- `docking_pose.png` - Ligand binding site
- `ensemble_sampling.png` - Conformational coverage heatmap
- `symbolic_regression.png` - Predicted vs actual plot

**Uses:** Matplotlib, Seaborn

---

## Data Flow

```
1. Load Data
   ├─ 577 PDB conformations (data/raw/ped/ensemble/)
   └─ Ligand SMILES (data/raw/ligands/)
   
2. Create Environment
   ├─ ProteinDockingEnv wraps docking as Gym env
   └─ Each reset() samples random conformer
   
3. Train RL Agent
   ├─ PPO explores 20,480 timesteps
   ├─ Agent learns: "Which positions give best binding?"
   └─ Samples 90 different conformers (conformational dynamics!)
   
4. Collect Data
   ├─ Run 100 episodes with trained agent
   └─ Record: position, affinity, conformer_id
   
5. Symbolic Regression
   ├─ Fit polynomial to data
   └─ R² = 0.9226 (excellent!)
   
6. Generate Figures
   └─ results/figures/*.png
   
7. Export Results
   └─ results/data/research_results.json
```

---

## Entry Points

### 1. **Full Pipeline** (Recommended)
```bash
python3 examples/complete_research_pipeline.py
```
- **Runtime:** ~25 seconds
- **Output:** All figures + JSON results
- **Use:** Publication-ready analysis

### 2. **Quick Demo**
```bash
python3 demo_backend.py
```
- **Runtime:** ~90 seconds
- **Output:** Single binding affinity
- **Use:** Fast testing

### 3. **Conformational Analysis**
```bash
python3 demo_ensemble_dynamics.py
```
- **Runtime:** ~2 minutes
- **Output:** Which conformers bind best
- **Use:** Understanding dynamics

---

## Key Hyperparameters

### RL Training (`src/agents/rl_trainer.py`)
```python
{
  "algorithm": "PPO",
  "learning_rate": 0.0003,
  "n_steps": 2048,
  "batch_size": 64,
  "n_epochs": 10,
  "gamma": 0.99
}
```

### Docking (`src/environments/protein_docking_env.py`)
```python
{
  "state_dim": 10,
  "action_dim": 6,
  "max_steps": 100,
  "binding_site_residues": (61, 95),  # NAC region
  "box_size": 20.0  # Angstroms
}
```

### Symbolic Regression (`src/sr/`)
```python
{
  "degree": 3,
  "features": ['x', 'y', 'z', 'distance', 'distance²', 'conformer_id']
}
```

---

## Dependencies

### Core
- `stable-baselines3` - RL algorithms
- `gymnasium` - Environment interface
- `pysr` - Symbolic regression (optional, using simplified version)

### Molecular
- `rdkit` - Molecular mechanics
- `biopython` - PDB parsing
- `mdanalysis` - Structure analysis

### Scientific
- `numpy`, `scipy` - Numerical computing
- `pandas` - Data manipulation

### Visualization
- `matplotlib`, `seaborn`, `plotly` - Figures

---

## Testing

### Unit Tests
```bash
pytest tests/test_environment.py
pytest tests/test_sr.py
```

### Integration Test
```bash
pytest tests/test_pipeline.py
# Verifies end-to-end workflow
```

### Manual Verification
1. Run quick demo: `python3 demo_backend.py`
2. Check output: Should print binding affinity
3. Verify figures: `ls results/figures/` should show PNG files

---

## Performance

### Current Benchmarks
- **Training speed:** 3,201 timesteps/second
- **Total pipeline:** 25.6 seconds
- **Ensemble coverage:** 15.6% (90/577 conformers)
- **R² accuracy:** 0.9226

### Bottlenecks
1. ⚠️ Single-threaded training (could parallelize with 4x speedup)
2. ⚠️ All PDBs loaded into memory (lazy loading would help)
3. ⚠️ No GPU acceleration (PPO can use GPU)

---

## Future Improvements

### Performance
- [ ] Parallel environments (`SubprocVecEnv`)
- [ ] GPU acceleration
- [ ] Lazy PDB loading

### Features
- [ ] More RL algorithms (A3C, TD3)
- [ ] Real molecular dynamics integration
- [ ] Multi-objective optimization (affinity + selectivity)

### Usability
- [ ] Single CLI (`rl_sr.py screen --ligand fasudil`)
- [ ] Progress bars
- [ ] Better logging

---

## Common Issues

### "Using TOY docking"
**Cause:** `protein_pdb=None` in environment  
**Fix:** Pass `protein_pdb=ensemble_paths[0]` to enable real scoring

### Low conformer coverage (<20%)
**Cause:** Not enough training timesteps  
**Fix:** Increase `total_timesteps=100000`

### ImportError: PySR
**Cause:** Full PySR installation failed  
**Status:** Currently using simplified polynomial regression (works fine!)
