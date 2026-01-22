#!/usr/bin/env python3
"""
Toy Docking Example: Simple 2D docking environment.

Demonstrates the full RL-SR framework on a trivial problem where
a ligand (point) learns to move to the binding site (origin).
"""

import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from environments import ToyDockingEnv
from agents import RLTrainer
from sr import (
    SymbolicRegressor,
    SimplifiedSymbolicRegressor,
    FeatureExtractor,
)
from utils import plot_training_curves, plot_sr_equation_fit
from config import config


def main():
    """Run toy docking example."""
    print("="*70)
    print("TOY DOCKING EXAMPLE")
    print("="*70)
    print("\nGoal: Train RL agent to dock a point ligand to origin (0,0)")
    print("Then fit SR equation to predict rewards from positions.\n")
    
    # 1. Create environment
    print("[1/5] Creating environment...")
    env = ToyDockingEnv(max_steps=50)
    print(f"  State space: {env.observation_space}")
    print(f"  Action space: {env.action_space}")
    
    # 2. Train RL agent
    print("\n[2/5] Training PPO agent...")
    trainer = RLTrainer(
        env=env,
        algorithm="PPO",
        config={
            "learning_rate": 3e-4,
            "n_steps": 512,
            "batch_size": 64,
            "n_epochs": 10,
            "verbose": 1,
        },
        log_dir=config.LOGS_DIR / "toy_docking",
        checkpoint_dir=config.CHECKPOINT_DIR / "toy_docking",
    )
    
    trainer.train(total_timesteps=10000, checkpoint_freq=2000)
    
    # 3. Evaluate agent
    print("\n[3/5] Evaluating trained agent...")
    metrics = trainer.evaluate(n_episodes=20)
    
    # 4. Collect data for SR
    print("\n[4/5] Collecting data for symbolic regression...")
    states_list = []
    rewards_list = []
    
    for episode in range(100):
        state, _ = env.reset()
        done = False
        
        while not done:
            action, _ = trainer.model.predict(state, deterministic=False)
            next_state, reward, terminated, truncated, _ = env.step(action)
            
            states_list.append(state)
            rewards_list.append(reward)
            
            state = next_state
            done = terminated or truncated
    
    states = np.array(states_list)
    rewards = np.array(rewards_list)
    
    print(f"  Collected {len(states)} samples")
    print(f"  State range: x=[{states[:,0].min():.2f}, {states[:,0].max():.2f}], "
          f"y=[{states[:,1].min():.2f}, {states[:,1].max():.2f}]")
    print(f"  Reward range: [{rewards.min():.2f}, {rewards.max():.2f}]")
    
    # 5. Fit SR equation
    print("\n[5/5] Fitting symbolic regression...")
    
    # Extract features
    feature_extractor = FeatureExtractor()
    features = states.copy()  # For 2D case, states are features
    # Add distance feature
    distances = np.linalg.norm(states, axis=1, keepdims=True)
    features = np.hstack([states, distances, distances**2])
    feature_names = ["x", "y", "distance", "distance_sq"]
    
    # Try PySR first, fall back to simplified
    try:
        sr = SymbolicRegressor(config={
            "population_size": 20,
            "niterations": 20,
            "binary_operators": ["+", "-", "*"],
            "unary_operators": [],
            "maxsize": 10,
        })
        sr.fit(features, rewards, feature_names=feature_names)
    except Exception as e:
        print(f"  PySR not available, using simplified SR: {e}")
        sr = SimplifiedSymbolicRegressor(degree=2)
        sr.fit(features, rewards)
    
    print(f"\n  R² score: {sr.r2_score:.4f}")
    print(f"  Equation: {sr.get_equation_string()}")
    
    # Visualize fit
    y_pred = sr.predict(features)
    
    # Save results
    results_dir = config.RESULTS_DIR / "toy_docking"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*70}")
    print("EXAMPLE COMPLETE!")
    print(f"{'='*70}")
    print(f"\nResults saved to: {results_dir}")
    print(f"\nExpected equation: reward ≈ -distance")
    print(f"Fitted equation: {sr.get_equation_string()}")
    print(f"R² = {sr.r2_score:.4f}")
    
    # Plot SR fit
    try:
        plot_sr_equation_fit(
            rewards, y_pred,
            equation=sr.get_equation_string(),
            r2=sr.r2_score,
            save_path=str(results_dir / "sr_fit.png")
        )
        print(f"\nSR fit plot saved to: {results_dir / 'sr_fit.png'}")
    except Exception as e:
        print(f"Could not create plot: {e}")
    
    return metrics, sr


if __name__ == "__main__":
    main()
