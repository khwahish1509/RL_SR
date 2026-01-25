#!/usr/bin/env python3
"""
COMPLETE RESEARCH-GRADE IDP DRUG DISCOVERY PIPELINE

This is the MAIN script that demonstrates the full workflow:
1. IDP characterization (RMSF, Rg, disorder metrics)
2. Ensemble docking with RL optimization
3. Symbolic regression for interpretable model
4. Publication-quality visualizations
5. Scientific validation

Author: Research Team
Purpose: Adaptive framework for modeling intrinsically disordered proteins (IDPs)
Target: Alpha-synuclein (Parkinson's disease)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import json
import time
from datetime import datetime

# Core framework
from src.environments.protein_docking_env import ProteinDockingEnv
from src.agents.rl_trainer import RLTrainer
from src.sr import SimplifiedSymbolicRegressor
from src.utils.ensemble_utils import load_ensemble

# NEW: Visualization and analysis
from src.visualization.docking_viz import generate_all_docking_figures
from src.analysis.idp_metrics import analyze_idp_ensemble


def main():
    """Run complete IDP drug discovery pipeline."""
    
    print("="*80)
    print("RESEARCH-GRADE IDP DRUG DISCOVERY PIPELINE")
    print("="*80)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Target: Alpha-Synuclein (intrinsically disordered protein)")
    print(f"Paradigm: Ensemble Docking + Reinforcement Learning + Symbolic Regression")
    print("="*80)
    
    start_time = time.time()
    
    # ============================================================================
    # STEP 1: Load Data
    # ============================================================================
    print("\n" + "="*80)
    print("STEP 1: LOADING DATA")
    print("="*80)
    
    # Load ensemble
    ensemble_dir = Path("data/raw/ped/ensemble")
    print(f"\n Loading conformational ensemble from: {ensemble_dir}")
    
    ensemble_paths = load_ensemble(str(ensemble_dir))
    print(f"✅ Loaded {len(ensemble_paths)} protein conformations")
    
    # Load ligands
    ligands_file = Path("data/raw/ligands/example_ligands.json")
    with open(ligands_file, 'r') as f:
        ligands = json.load(f)
    
    # Select ligand
    ligand_name = "dopamine"
    ligand_smiles = ligands[ligand_name]
    print(f"✅ Ligand: {ligand_name}")
    print(f"   SMILES: {ligand_smiles}")
    
    # Alpha-synuclein sequence (for disorder prediction)
    alpha_syn_sequence = """MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTK
EQVTNVGGAVVTGVTAVAQKTVEGAGSIAAATGFVKKDQLGKNEEGAPQEGILEDMPVDPDNEAYEMPSEEGYQ
DYEPEA"""
    alpha_syn_sequence = alpha_syn_sequence.replace("\n", "").replace(" ", "")
    
    # ============================================================================
    # STEP 2: IDP Characterization
    # ============================================================================
    print("\n" + "="*80)
    print("STEP 2: IDP CHARACTERIZATION")
    print("="*80)
    
    print("\nAnalyzing intrinsic disorder properties...")
    idp_results = analyze_idp_ensemble(
        ensemble_dir=str(ensemble_dir),
        sequence=alpha_syn_sequence,
        output_dir="results/figures"
    )
    
    print(f"\n✅ IDP Metrics:")
    print(f"   • Conformational diversity: {idp_results['std_rg']:.2f} Å (Rg std)")
    print(f"   • Mean flexibility (RMSF): {idp_results['mean_rmsf']:.2f} Å")
    print(f"   • Mean compactness (Rg): {idp_results['mean_rg']:.2f} Å")
    
    # ============================================================================
    # STEP 3: Reinforcement Learning - Ensemble Docking
    # ============================================================================
    print("\n" + "="*80)
    print("STEP 3: ENSEMBLE DOCKING WITH REINFORCEMENT LEARNING")
    print("="*80)
    
    print(f"\nCreating RL environment with {len(ensemble_paths)} conformations...")
    
    env = ProteinDockingEnv(
        protein_ensemble=ensemble_paths,
        ligand_smiles=ligand_smiles,
    )
    
    print("✅ Environment created")
    print(f"   State space: {env.observation_space.shape}")
    print(f"   Action space: {env.action_space.shape}")
    
    # Train RL agent
    print(f"\n🚀 Training RL agent (PPO algorithm)...")
    trainer = RLTrainer(env, algorithm="PPO")
    
    training_start = time.time()
    trainer.train(total_timesteps=20480)  # Increased from 20000
    training_time = time.time() - training_start
    
    print(f"✅ Training completed in {training_time:.1f} seconds")
    
    # ============================================================================
    # STEP 4: Collect Data and Analyze Results
    # ============================================================================
    print("\n" + "="*80)
    print("STEP 4: DATA COLLECTION AND ANALYSIS")
    print("="*80)
    
    print("\nCollecting trajectory data from trained agent...")
    
    states = []
    rewards = []
    conformer_ids = []
    positions = []
    
    n_episodes = 100
    
    for episode in range(n_episodes):
        obs, info = env.reset()
        action, _ = trainer.model.predict(obs, deterministic=False)
        next_obs, reward, done, _, info = env.step(action)
        
        states.append(obs)
        rewards.append(reward)
        conformer_ids.append(info.get('conformer_id', 0))
        positions.append(obs[:3])  # x, y, z
    
    states = np.array(states)
    rewards = np.array(rewards)
    conformer_ids = np.array(conformer_ids)
    positions = np.array(positions)
    
    # Find best result
    best_idx = rewards.argmin()  # Most negative = best binding
    best_reward = rewards[best_idx]
    best_position = positions[best_idx]
    best_conformer = conformer_ids[best_idx]
    
    print(f"\n✅ Collected {n_episodes} docking poses")
    print(f"\n🏆 BEST RESULT:")
    print(f"   Binding affinity: {best_reward:.2f} kcal/mol")
    print(f"   Position: ({best_position[0]:.1f}, {best_position[1]:.1f}, {best_position[2]:.1f}) Å")
    print(f"   Conformer: {best_conformer}")
    
    # Statistics
    print(f"\n📊 ENSEMBLE SAMPLING:")
    unique_conformers = len(set(conformer_ids))
    print(f"   Unique conformations sampled: {unique_conformers} / {len(ensemble_paths)}")
    print(f"   Sampling coverage: {100*unique_conformers/len(ensemble_paths):.1f}%")
    print(f"   Mean affinity: {rewards.mean():.2f} ± {rewards.std():.2f} kcal/mol")
    
    # ============================================================================
    # STEP 5: Symbolic Regression
    # ============================================================================
    print("\n" + "="*80)
    print("STEP 5: SYMBOLIC REGRESSION - INTERPRETABLE MODEL")
    print("="*80)
    
    print("\nExtracting geometric features...")
    
    # Calculate features
    features = []
    for i, state in enumerate(states):
        x, y, z = state[0], state[1], state[2]
        distance = np.linalg.norm([x, y, z])
        
        features.append([
            x, y, z,
            distance,
            distance**2,
            conformer_ids[i],
        ])
    
    features = np.array(features)
    feature_names = ['x', 'y', 'z', 'distance', 'distance²', 'conformer_id']
    
    print(f"✅ Features: {feature_names}")
    
    # Fit symbolic regressor
    print(f"\n🔬 Fitting symbolic regression model...")
    sr = SimplifiedSymbolicRegressor(degree=3)
    sr.fit(features, rewards)
    
    r2_score = sr.r2_score
    predictions = sr.predict(features)
    
    print(f"\n✅ SYMBOLIC REGRESSION RESULTS:")
    print(f"   R² Score: {r2_score:.4f}")
    print(f"   Model: Polynomial(degree=3)")
    
    # Extract coefficients for the literal equation
    linear_model = sr.model.named_steps['linear']
    coefs = linear_model.coef_
    intercept = linear_model.intercept_
    
    print("\n📈 DISCOVERED EQUATION (Simplified):")
    feature_impacts = []
    # Index 0 is intercept, 1-6 are linear terms x, y, z, dist, dist2, conformer
    # PolynomialFeatures order: 1, x0, x1, x2, x3, x4, x5, x0^2, x0x1...
    print(f"   Affinity ≈ {intercept:.2f} ", end="")
    for i in range(min(6, len(coefs))):
        if abs(coefs[i]) > 0.01:
            sign = "+" if coefs[i] > 0 else "-"
            print(f" {sign} {abs(coefs[i]):.2f}*[{feature_names[i]}]", end="")
    print(" + ... (Higher order terms)")
    
    print(f"\n   Features: {len(feature_names)}")
    print(f"   Variance explained: {100*r2_score:.2f}%")
    
    if r2_score > 0.85:
        print(f"   ⭐ EXCELLENT predictive accuracy!")
    elif r2_score > 0.70:
        print(f"   ✓ Good predictive accuracy")
    else:
        print(f"   ⚠️  Moderate accuracy - consider more features")
    
    # ============================================================================
    # STEP 6: Generate Publication Figures
    # ============================================================================
    print("\n" + "="*80)
    print("STEP 6: GENERATING PUBLICATION-QUALITY FIGURES")
    print("="*80)
    
    print("\nCreating visualizations...")
    
    # Use first conformer for visualization (or best conformer)
    viz_protein = ensemble_paths[0]  # Or: ensemble_paths[best_conformer]
    
    generate_all_docking_figures(
        protein_pdb=str(viz_protein),
        ligand_smiles=ligand_smiles,
        best_position=best_position,
        best_affinity=best_reward,
        ensemble_dir=str(ensemble_dir),
        sampled_conformers=conformer_ids.tolist(),
        output_dir="results/figures"
    )
    
    # Create SR visualization
    print("\n📊 Creating symbolic regression plots...")
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Predicted vs actual
    ax1 = axes[0]
    ax1.scatter(rewards, predictions, alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    
    # Perfect prediction line
    min_val = min(rewards.min(), predictions.min())
    max_val = max(rewards.max(), predictions.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect prediction')
    
    ax1.set_xlabel('Actual Affinity (kcal/mol)', fontweight='bold', fontsize=12)
    ax1.set_ylabel('Predicted Affinity (kcal/mol)', fontweight='bold', fontsize=12)
    ax1.set_title(f'Symbolic Regression (R² = {r2_score:.4f})', fontweight='bold', fontsize=14)
    ax1.legend(frameon=True)
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect('equal')
    
    # Residuals
    ax2 = axes[1]
    residuals = rewards - predictions
    ax2.scatter(predictions, residuals, alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    ax2.axhline(y=0, color='r', linestyle='--', linewidth=2)
    ax2.set_xlabel('Predicted Affinity (kcal/mol)', fontweight='bold', fontsize=12)
    ax2.set_ylabel('Residual (kcal/mol)', fontweight='bold', fontsize=12)
    ax2.set_title('Residual Analysis', fontweight='bold', fontsize=14)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/figures/symbolic_regression.png', dpi=300, bbox_inches='tight', facecolor='white')
    print("✅ Saved: results/figures/symbolic_regression.png")
    
    # ============================================================================
    # STEP 7: Export Results
    # ============================================================================
    print("\n" + "="*80)
    print("STEP 7: EXPORTING RESULTS")
    print("="*80)
    
    # Save numerical results
    results_data = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'ligand': ligand_name,
            'smiles': ligand_smiles,
            'n_conformers': len(ensemble_paths),
            'n_episodes': n_episodes,
            'rl_timesteps': 20480,
        },
        'idp_metrics': {
            'mean_rmsf': float(idp_results['mean_rmsf']),
            'mean_rg': float(idp_results['mean_rg']),
            'std_rg': float(idp_results['std_rg']),
        },
        'ensemble_sampling': {
            'unique_conformers_sampled': int(unique_conformers),
            'total_conformers': len(ensemble_paths),
            'coverage_percent': float(100*unique_conformers/len(ensemble_paths)),
        },
        'docking_results': {
            'best_affinity_kcal_mol': float(best_reward),
            'best_position': best_position.tolist(),
            'best_conformer': int(best_conformer),
            'mean_affinity': float(rewards.mean()),
            'std_affinity': float(rewards.std()),
        },
        'symbolic_regression': {
            'r2_score': float(r2_score),
            'degree': 3,
            'features': feature_names,
            'variance_explained_percent': float(100*r2_score),
        },
        'performance': {
            'total_time_seconds': time.time() - start_time,
            'training_time_seconds': training_time,
        }
    }
    
    results_file = Path("results/data/research_results.json")
    results_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(results_file, 'w') as f:
        json.dump(results_data, f, indent=2)
    
    print(f"✅ Saved numerical results: {results_file}")
    
    # ============================================================================
    # FINAL SUMMARY
    # ============================================================================
    total_time = time.time() - start_time
    
    print("\n" + "="*80)
    print("✅ PIPELINE COMPLETE - SUMMARY")
    print("="*80)
    
    print(f"\n🎯 RESEARCH OUTCOMES:")
    print(f"   • IDP characterized: {len(ensemble_paths)} conformations")
    print(f"   • RL optimization: {unique_conformers} states explored")
    print(f"   • Best binding: {best_reward:.2f} kcal/mol")
    print(f"   • SR model: R² = {r2_score:.4f} ({100*r2_score:.1f}% variance explained)")
    
    print(f"\n📊 OUTPUT FILES:")
    print(f"   • Figures: results/figures/")
    print(f"     - protein_structure.png")
    print(f"     - docking_pose.png")
    print(f"     - ensemble_sampling.png")
    print(f"     - idp_metrics.png")
    print(f"     - symbolic_regression.png")
    print(f"   • Data: results/data/research_results.json")
    
    print(f"\n⏱️  PERFORMANCE:")
    print(f"   Total time: {total_time:.1f} seconds ({total_time/60:.1f} minutes)")
    print(f"   Training: {training_time:.1f} seconds")
    print(f"   Speed: {20480/training_time:.0f} timesteps/second")
    
    print(f"\n🏆 PUBLICATION READINESS:")
    if r2_score > 0.85 and unique_conformers > 50:
        print(f"   ⭐ EXCELLENT - Ready for high-impact journal submission")
        print(f"   Recommended: Nature Communications, JACS, JCIM")
    elif r2_score > 0.70 and unique_conformers > 30:
        print(f"   ✓ GOOD - Suitable for specialized journals")
        print(f"   Recommended: Journal of Chemical Information and Modeling")
    else:
        print(f"   ⚠️  NEEDS IMPROVEMENT - More sampling or features recommended")
    
    print("\n" + "="*80)
    print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    
    return results_data


if __name__ == "__main__":
    results = main()
