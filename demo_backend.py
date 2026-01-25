#!/usr/bin/env python3
"""
Quick Backend Demo - Real Drug Discovery
Runs a simplified version of the full pipeline for rapid testing
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import json
from datetime import datetime

from src.environments.protein_docking_env import ProteinDockingEnv
from src.agents.rl_trainer import RLTrainer
from src.utils.ensemble_utils import load_ensemble

def main():
    print("="*60)
    print("QUICK BACKEND DEMO - DRUG DISCOVERY ENGINE")
    print("="*60)
    
    # Load ligands
    with open("data/raw/ligands/example_ligands.json", 'r') as f:
        ligands = json.load(f)
    
    # Let user choose
    print("\nAvailable ligands:")
    for i, (name, smiles) in enumerate(ligands.items(), 1):
        print(f"  {i}. {name.upper()}: {smiles[:40]}...")
    
    # For demo, use fasudil
    ligand_name = "fasudil"
    ligand_smiles = ligands[ligand_name]
    
    print(f"\n🎯 Testing with: {ligand_name.upper()}")
    print(f"   SMILES: {ligand_smiles}")
    
    # Load ensemble
    print("\n📂 Loading Alpha-Synuclein ensemble...")
    ensemble_paths = load_ensemble("data/raw/ped/ensemble")
    print(f"   ✅ Loaded {len(ensemble_paths)} conformations")
    
    # Create environment
    print("\n🔬 Creating RL environment...")
    env = ProteinDockingEnv(
        protein_ensemble=ensemble_paths,
        ligand_smiles=ligand_smiles,
    )
    print(f"   ✅ Environment ready")
    
    # Train RL agent
    print("\n🚀 Training RL agent (simplified)...")
    print("   Algorithm: PPO")
    print("   Timesteps: 5,000 (quick demo)")
    
    trainer = RLTrainer(env, algorithm="PPO")
    trainer.train(total_timesteps=5000)
    
    print("\n✅ Training complete!")
    
    # Collect results
    print("\n📊 Collecting results from 50 episodes...")
    rewards = []
    conformers = []
    
    for episode in range(50):
        obs, info = env.reset()
        action, _ = trainer.model.predict(obs, deterministic=True)
        _, reward, _, _, info = env.step(action)
        
        rewards.append(reward)
        conformers.append(info['conformer_id'])
    
    rewards = np.array(rewards)
    conformers = np.array(conformers)
    
    # Results
    best_idx = rewards.argmin()
    best_affinity = rewards[best_idx]
    best_conformer = conformers[best_idx]
    
    print("\n" + "="*60)
    print("🏆 RESULTS")
    print("="*60)
    print(f"\nBest binding affinity: {best_affinity:.2f} kcal/mol")
    print(f"Best conformer: #{best_conformer}")
    print(f"\nMean affinity: {rewards.mean():.2f} ± {rewards.std():.2f} kcal/mol")
    print(f"Unique conformers sampled: {len(set(conformers))} / {len(ensemble_paths)}")
    print(f"Coverage: {100*len(set(conformers))/len(ensemble_paths):.1f}%")
    
    # Save quick results
    results = {
        "timestamp": datetime.now().isoformat(),
        "ligand": ligand_name,
        "best_affinity": float(best_affinity),
        "best_conformer": int(best_conformer),
        "mean_affinity": float(rewards.mean()),
        "std_affinity": float(rewards.std()),
    }
    
    with open("results/data/quick_demo_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n💾 Results saved to: results/data/quick_demo_results.json")
    print("\n" + "="*60)
    print("✅ DEMO COMPLETE")
    print("="*60)

if __name__ == "__main__":
    main()
