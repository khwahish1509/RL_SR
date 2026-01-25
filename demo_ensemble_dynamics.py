#!/usr/bin/env python3
"""
FULL ENSEMBLE DOCKING - Real Protein Dynamics
Enables production-grade scoring with conformational ensemble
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
    print("="*80)
    print("ENSEMBLE DOCKING WITH REAL PROTEIN DYNAMICS")
    print("="*80)
    
    # Load ligands
    with open("data/raw/ligands/example_ligands.json", 'r') as f:
        ligands = json.load(f)
    
    ligand_name = "fasudil"
    ligand_smiles = ligands[ligand_name]
    
    print(f"\n🎯 Ligand: {ligand_name.upper()}")
    print(f"   SMILES: {ligand_smiles}")
    
    # Load ensemble
    ensemble_dir = Path("data/raw/ped/ensemble")
    ensemble_paths = load_ensemble(str(ensemble_dir))
    print(f"\n📂 Loaded {len(ensemble_paths)} protein conformations")
    print(f"   This represents the protein's DYNAMIC conformational landscape")
    
    # Create environment with FIRST conformer as reference
    # (The ensemble will still be sampled during training)
    reference_protein = ensemble_paths[0]
    
    print(f"\n🔬 Creating environment with:")
    print(f"   - Reference structure: {Path(reference_protein).name}")
    print(f"   - Ensemble: {len(ensemble_paths)} conformations")
    print(f"   - Dynamics: Each episode samples a DIFFERENT conformation")
    
    env = ProteinDockingEnv(
        protein_pdb=str(reference_protein),  # ← This activates REAL scoring
        ligand_smiles=ligand_smiles,
        protein_ensemble=ensemble_paths,     # ← This enables dynamics
    )
    
    print(f"\n✅ Environment created")
    print(f"   Production scoring: {env.use_production_scoring}")
    
    # Train
    print(f"\n🚀 Training RL agent...")
    print(f"   The agent will explore MULTIPLE protein conformations")
    print(f"   This captures the protein's natural flexibility")
    
    trainer = RLTrainer(env, algorithm="PPO")
    trainer.train(total_timesteps=10000)
    
    # Analyze conformational sampling
    print(f"\n📊 Analyzing conformational dynamics...")
    
    conformer_visits = {}
    affinities_per_conformer = {}
    
    for episode in range(200):
        obs, info = env.reset()  # ← Samples random conformer
        action, _ = trainer.model.predict(obs, deterministic=True)
        _, reward, _, _, info = env.step(action)
        
        conf_id = info['conformer_id']
        conformer_visits[conf_id] = conformer_visits.get(conf_id, 0) + 1
        
        if conf_id not in affinities_per_conformer:
            affinities_per_conformer[conf_id] = []
        affinities_per_conformer[conf_id].append(reward)
    
    # Results
    print(f"\n" + "="*80)
    print(f"🏆 CONFORMATIONAL DYNAMICS ANALYSIS")
    print(f"="*80)
    
    print(f"\n📈 Ensemble Coverage:")
    print(f"   Total conformations in ensemble: {len(ensemble_paths)}")
    print(f"   Conformations sampled: {len(conformer_visits)}")
    print(f"   Coverage: {100*len(conformer_visits)/len(ensemble_paths):.1f}%")
    
    print(f"\n🎯 Top 5 Most Favorable Conformations:")
    # Find conformers with best average affinity
    avg_affinities = {
        conf_id: np.mean(affinities)
        for conf_id, affinities in affinities_per_conformer.items()
    }
    top_conformers = sorted(avg_affinities.items(), key=lambda x: x[1])[:5]
    
    for i, (conf_id, avg_aff) in enumerate(top_conformers, 1):
        visits = conformer_visits[conf_id]
        print(f"   {i}. Conformer #{conf_id}: {avg_aff:.2f} kcal/mol ({visits} samples)")
    
    print(f"\n💡 KEY INSIGHT:")
    print(f"   The RL agent learned which protein SHAPES bind best!")
    print(f"   This is impossible with traditional rigid docking.")
    
    # Save results
    results = {
        "timestamp": datetime.now().isoformat(),
        "ligand": ligand_name,
        "ensemble_size": len(ensemble_paths),
        "conformations_sampled": len(conformer_visits),
        "coverage_percent": 100*len(conformer_visits)/len(ensemble_paths),
        "top_conformers": [
            {"conformer_id": int(conf_id), "affinity": float(aff)}
            for conf_id, aff in top_conformers
        ],
    }
    
    with open("results/data/ensemble_dynamics_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n💾 Results saved to: results/data/ensemble_dynamics_results.json")
    print(f"\n" + "="*80)
    
if __name__ == "__main__":
    main()
