#!/usr/bin/env python3
"""
Simplified Protein Docking Example.

Demonstrates docking optimization with the ProteinDockingEnv.
"""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from environments import ProteinDockingEnv
from agents import RLTrainer
from sr import SymbolicRegressor, SimplifiedSymbolicRegressor, FeatureExtractor
from utils import plot_rmsd_distribution
from config import config


def main():
    print("="*70)
    print("PROTEIN DOCKING OPTIMIZATION EXAMPLE")
    print("="*70)
    print("\nGoal: Optimize ligand pose for binding affinity")
    print("(Simplified environment without actual protein structure)\n")
    
    # 1. Create docking environment
    print("[1/4] Creating docking environment...")
    env = ProteinDockingEnv(
        state_dim=10,
        action_dim=6,
        max_steps=100,
        target_affinity=-58.0,
        affinity_threshold=-45.0,
    )
    print(f"  State dim: {env.state_dim}")
    print(f"  Action dim: {env.action_dim}")
    print(f"  Target affinity: {env.target_affinity} kcal/mol")
    
    # 2. Train docking agent
    print("\n[2/4] Training docking optimizer...")
    trainer = RLTrainer(
        env=env,
        algorithm="PPO",
        config={
            "learning_rate": 3e-4,
            "n_steps": 1024,
            "batch_size": 64,
            "n_epochs": 10,
            "gamma": 0.99,
        },
        log_dir=config.LOGS_DIR / "docking",
        checkpoint_dir=config.CHECKPOINT_DIR / "docking",
    )
    
    trainer.train(total_timesteps=50000, checkpoint_freq=10000)
    
    # 3. Evaluate and collect data
    print("\n[3/4] Evaluating and collecting docking data...")
    metrics = trainer.evaluate(n_episodes=50)
    
    # Collect poses and affinities
    states_list = []
    affinities_list = []
    rmsds_list = []
    
    for episode in range(100):
        state, _ = env.reset()
        done = False
        episode_best_affinity = -np.inf
        
        while not done:
            action, _ = trainer.model.predict(state, deterministic=False)
            next_state, reward, terminated, truncated, info = env.step(action)
            
            states_list.append(state)
            affinities_list.append(info.get('current_affinity', reward))
            rmsds_list.append(info.get('rmsd', 0.0))
            
            if info.get('current_affinity', reward) > episode_best_affinity:
                episode_best_affinity = info.get('current_affinity', reward)
            
            state = next_state
            done = terminated or truncated
    
    states = np.array(states_list)
    affinities = np.array(affinities_list)
    rmsds = np.array(rmsds_list)
    
    print(f"\n  Collected {len(states)} samples")
    print(f"  Affinity range: [{affinities.min():.2f}, {affinities.max():.2f}] kcal/mol")
    print(f"  RMSD range: [{rmsds.min():.2f}, {rmsds.max():.2f}] Å")
    print(f"  Best affinity found: {affinities.max():.2f} kcal/mol")
    
    # 4. Fit affinity equation
    print("\n[4/4] Fitting binding affinity equation...")
    
    feature_extractor = FeatureExtractor()
    features, feature_names = feature_extractor.extract_docking_features(states[:, :6])
    
    # Fit SR
    try:
        sr = SymbolicRegressor(config={
            "population_size": 25,
            "niterations": 30,
            "binary_operators": ["+", "-", "*"],
            "unary_operators": ["exp"],
            "maxsize": 15,
        })
        sr.fit(features, affinities, feature_names=feature_names)
    except Exception as e:
        print(f"  Using simplified SR: {e}")
        sr = SimplifiedSymbolicRegressor(degree=2)
        sr.fit(features, affinities)
    
    print(f"\n  R² score: {sr.r2_score:.4f}")
    print(f"  Affinity equation: {sr.get_equation_string()}")
    
    # Save results
    results_dir = config.RESULTS_DIR / "docking"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Plot RMSD distribution
    try:
        plot_rmsd_distribution(
            rmsds,
            target_rmsd=6.3,
            save_path=str(results_dir / "rmsd_distribution.png")
        )
    except Exception as e:
        print(f"Could not create plot: {e}")
    
    print(f"\n{'='*70}")
    print("DOCKING EXAMPLE COMPLETE!")
    print(f"{'='*70}")
    print(f"Results in: {results_dir}")
    print(f"Best affinity: {affinities.max():.2f} kcal/mol (target: {env.target_affinity})")
    print(f"SR equation R²: {sr.r2_score:.4f}")
    
    return metrics, sr


if __name__ == "__main__":
    main()
