#!/usr/bin/env python3
"""
ENSEMBLE DOCKING: Drug discovery with protein conformational dynamics.

Upgrades production_drug_discovery.py to use multiple protein conformations.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import json
from src.environments import ProteinDockingEnv
from src.agents import RLTrainer
from src.sr import SimplifiedSymbolicRegressor
from src.utils.ensemble_utils import load_ensemble, create_simple_ensemble
from src.config import Config

def main():
    print("=" * 70)
    print("ENSEMBLE DOCKING: Alpha-Synuclein with Protein Dynamics")
    print("=" * 70)
    
    config = Config()
    
    # Step 1: Load or create ensemble
    ensemble_dir = config.RAW_DATA_DIR / "ped" / "ensemble"
    base_pdb = config.RAW_DATA_DIR / "ped" / "alpha_synuclein.pdb"
    
    if ensemble_dir.exists() and len(list(ensemble_dir.glob("*.pdb"))) > 0:
        print(f"\n📂 Loading ensemble from {ensemble_dir}...")
        ensemble_paths = load_ensemble(str(ensemble_dir))
    else:
        print(f"\n🔧 Creating simple ensemble (20 conformers)...")
        print(f"   Base structure: {base_pdb}")
        ensemble_paths = create_simple_ensemble(
            str(base_pdb), 
            n_conformers=20,
            output_dir=str(ensemble_dir)
        )
    
    print(f"   ✅ Using {len(ensemble_paths)} protein conformations")
    
    # Step 2: Load ligands
    ligands_file = config.RAW_DATA_DIR / "ligands" / "example_ligands.json"
    with open(ligands_file, 'r') as f:
        ligands = json.load(f)
    
    print(f"\n💊 Testing with {len(ligands)} drug molecules")
    print(f"   (Each drug tested against ALL {len(ensemble_paths)} conformations)")
    
    # Step 3: Create environment with ensemble
    ligand_smiles = ligands['fasudil']
    
    print(f"\n🤖 Creating RL environment with ENSEMBLE...")
    env= ProteinDockingEnv(
        protein_ensemble=ensemble_paths,  # ← Multiple structures!
        ligand_smiles=ligand_smiles,
        state_dim=10,
        action_dim=6,
        target_affinity=-40.0
    )
    
    print(f"   • Each episode uses a RANDOM protein conformation")
    print(f"   • Agent learns to dock across ALL shapes")
    
    # Step 4: Train RL agent
    print(f"\n🚀 Training RL agent on ensemble...")
    trainer = RLTrainer(env, algorithm="PPO", config={
        'learning_rate': 3e-4,
        'n_steps': 2048,
    })
    
    print(f"   Training for 20,000 timesteps (more for ensemble diversity)...")
    trainer.train(total_timesteps=20000)
    print(f"   ✅ Training complete!")
    
    # Step 5: Collect data
    print(f"\n📈 Collecting ensemble trajectory data...")
    states, rewards, conformer_indices = [], [], []
    
    for episode in range(100):  # More episodes for diversity
        obs, info = env.reset()
        conformer_idx = info.get('conformer_id', 0)
        
        done = False
        while not done:
            action, _ = trainer.model.predict(obs, deterministic=False)
            next_obs, reward, terminated, truncated, info = env.step(action)
            
            states.append(obs)
            rewards.append(reward)
            conformer_indices.append(conformer_idx)
            
            obs = next_obs
            done = terminated or truncated
    
    states = np.array(states)
    rewards = np.array(rewards)
    conformer_indices = np.array(conformer_indices)
    
    unique_conformers = len(np.unique(conformer_indices))
    print(f"   • Collected {len(states)} samples")
    print(f"   • Sampled {unique_conformers}/{len(ensemble_paths)} conformations")
    print(f"   • Reward range: [{rewards.min():.2f}, {rewards.max():.2f}]")
    
    # Step 6: Enhanced SR with ensemble awareness
    print(f"\n🔬 Fitting symbolic regression...")
    
    # Extract features
    features = []
    for i, state in enumerate(states):
        x, y, z = state[0], state[1], state[2]
        distance = np.linalg.norm([x, y, z])
        conformer_id = conformer_indices[i]
        
        features.append([
            x, y, z,
            distance,
            distance**2,
            float(conformer_id),  # Conformer index as feature
        ])
    
    features = np.array(features)
    
    sr = SimplifiedSymbolicRegressor(degree=3)
    sr.fit(features, rewards)
    
    # Results
    print(f"\n{'='*70}")
    print(f"ENSEMBLE DOCKING RESULTS")
    print(f"{'='*70}")
    print(f"\nSymbolic Regression:")
    print(f"   • R² Score: {sr.r2_score:.4f}")
    print(f"   • Model: {sr.get_equation_string()}")
    print(f"   • Features: [x, y, z, distance, distance², conformer_id]")
    
    print(f"\nEnsemble Statistics:")
    print(f"   • Total conformations: {len(ensemble_paths)}")
    print(f"   • Conformations sampled: {unique_conformers}")
    print(f"   • Mean reward: {rewards.mean():.2f} ± {rewards.std():.2f}")
    
    # Binding population analysis
    binding_threshold = -50.0
    binding_fraction = (rewards < binding_threshold).mean()
    print(f"\nBinding Analysis:")
    print(f"   • Binding threshold: {binding_threshold} kcal/mol")
    print(f"   • Binding population: {binding_fraction*100:.1f}%")
    if rewards.mean() < 0:
        print(f"   • Est. Kd: ~{10**((rewards.mean())/1.36):.2e} M")
    
    print(f"\n🎯 KEY IMPROVEMENT:")
    print(f"   • Single structure R²: ~0.39")
    print(f"   • Ensemble R² (this run): {sr.r2_score:.4f}")
    if sr.r2_score > 0.01:
        improvement = ((sr.r2_score/0.39 - 1)*100)
        print(f"   • Improvement: {improvement:.1f}%")
    
    print(f"\n✅ Now accounts for protein conformational dynamics!")

if __name__ == "__main__":
    main()
