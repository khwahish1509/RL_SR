"""Feedback loop integrating RL and SR for adaptive learning."""

import numpy as np
from typing import Dict, Any, Optional, Callable, List, Tuple
from pathlib import Path

from .symbolic_regressor import SymbolicRegressor
from .feature_extractor import FeatureExtractor


class RLSRFeedbackLoop:
    """
    Implements the adaptive "stencil" framework by coupling RL and SR.
    
    Workflow:
    1. Train RL agent with initial reward function
    2. Collect trajectory data
    3. Fit SR equation to data
    4. Update RL reward function with SR equation
    5. Retrain RL agent
    6. Repeat until convergence
    """
    
    def __init__(
        self,
        feature_extractor: FeatureExtractor,
        sr_config: Optional[Dict] = None,
        convergence_threshold: float = 0.02,
        max_iterations: int = 5,
    ):
        """
        Initialize feedback loop.
        
        Args:
            feature_extractor: FeatureExtractor instance
            sr_config: Configuration for symbolic regression
            convergence_threshold: R² improvement threshold for convergence
            max_iterations: Maximum feedback iterations
        """
        self.feature_extractor = feature_extractor
        self.sr_config = sr_config or {}
        self.convergence_threshold = convergence_threshold
        self.max_iterations = max_iterations
        
        self.iteration = 0
        self.history = {
            "r2_scores": [],
            "equations": [],
            "rewards": [],
        }
        
    def collect_rl_data(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        feature_type: str = "docking"
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Process RL trajectory data for SR fitting.
        
        Args:
            states: State observations from RL
            actions: Actions taken
            rewards: Rewards received
            feature_type: Type of features ("docking", "conformational", "molecular")
            
        Returns:
            Features, targets, feature names
        """
        # Extract features based on type
        if feature_type == "docking":
            features, feature_names = self.feature_extractor.extract_docking_features(states)
        elif feature_type == "conformational":
            features, feature_names = self.feature_extractor.extract_conformational_features(states)
        elif feature_type == "molecular":
            features, feature_names = self.feature_extractor.extract_molecular_descriptors(
                descriptor_arrays=states
            )
        else:
            raise ValueError(f"Unknown feature type: {feature_type}")
        
        # Use rewards as targets
        targets = rewards
        
        return features, targets, feature_names
    
    def fit_sr_equation(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        feature_names: List[str]
    ) -> SymbolicRegressor:
        """
        Fit symbolic regression equation to data.
        
        Args:
            features: Feature matrix
            targets: Target values
            feature_names: Feature names
            
        Returns:
            Fitted SymbolicRegressor
        """
        sr = SymbolicRegressor(config=self.sr_config)
        sr.fit(features, targets, feature_names=feature_names)
        
        # Store in history
        self.history["r2_scores"].append(sr.r2_score)
        self.history["equations"].append(sr.get_equation_string())
        
        print(f"\n[Iteration {self.iteration}] Fitted SR equation:")
        print(f"  R² = {sr.r2_score:.4f}")
        print(f"  Equation: {sr.get_equation_string()}")
        
        return sr
    
    def create_sr_reward_function(
        self,
        sr_model: SymbolicRegressor,
        feature_type: str = "docking"
    ) -> Callable:
        """
        Create reward function from SR equation.
        
        Args:
            sr_model: Fitted SymbolicRegressor
            feature_type: Type of features
            
        Returns:
            Callable reward function
        """
        def sr_reward_fn(state: np.ndarray, action: np.ndarray = None) -> float:
            """SR-derived reward function."""
            # Ensure state is 2D
            if state.ndim == 1:
                state = state.reshape(1, -1)
            
            # Extract features
            if feature_type == "docking":
                features, _ = self.feature_extractor.extract_docking_features(state)
            elif feature_type == "conformational":
                features, _ = self.feature_extractor.extract_conformational_features(state)
            elif feature_type == "molecular":
                features, _ = self.feature_extractor.extract_molecular_descriptors(
                    descriptor_arrays=state
                )
            else:
                features = state
            
            # Predict reward using SR model
            reward = sr_model.predict(features)
            
            return float(reward[0]) if len(reward) == 1 else float(reward.mean())
        
        return sr_reward_fn
    
    def check_convergence(self) -> bool:
        """Check if SR fitting has converged."""
        if len(self.history["r2_scores"]) < 2:
            return False
        
        r2_improvement = self.history["r2_scores"][-1] - self.history["r2_scores"][-2]
        
        print(f"  R² improvement: {r2_improvement:+.4f}")
        
        return abs(r2_improvement) < self.convergence_threshold
    
    def update_iteration(self, avg_reward: float):
        """Update iteration counter and history."""
        self.iteration += 1
        self.history["rewards"].append(avg_reward)
    
    def should_continue(self) -> bool:
        """Check if feedback loop should continue."""
        if self.iteration >= self.max_iterations:
            print(f"\nReached max iterations ({self.max_iterations})")
            return False
        
        if self.check_convergence():
            print(f"\nConverged after {self.iteration} iterations")
            return False
        
        return True
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of feedback loop results."""
        return {
            "iterations": self.iteration,
            "final_r2": self.history["r2_scores"][-1] if self.history["r2_scores"] else None,
            "final_equation": self.history["equations"][-1] if self.history["equations"] else None,
            "r2_history": self.history["r2_scores"],
            "reward_history": self.history["rewards"],
        }
    
    def save_history(self, path: str):
        """Save feedback loop history."""
        import json
        
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)
        
        print(f"\nSaved feedback loop history to {path}")


def run_feedback_loop_example(
    env,
    agent,
    n_episodes_per_iteration: int = 100,
    sr_config: Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    Example function demonstrating full RL-SR feedback loop.
    
    Args:
        env: Gymnasium environment
        agent: RL agent (should have .learn() and .predict() methods)
        n_episodes_per_iteration: Episodes to collect per iteration
        sr_config: SR configuration
        
    Returns:
        Feedback loop summary
    """
    feature_extractor = FeatureExtractor()
    feedback_loop = RLSRFeedbackLoop(
        feature_extractor=feature_extractor,
        sr_config=sr_config,
    )
    
    print("="*60)
    print("Starting RL-SR Feedback Loop")
    print("="*60)
    
    while feedback_loop.should_continue():
        print(f"\n{'='*60}")
        print(f"Iteration {feedback_loop.iteration + 1}")
        print(f"{'='*60}")
        
        # 1. Collect RL data
        print("\n[1/4] Collecting RL trajectory data...")
        states, actions, rewards = collect_rollouts(
            env, agent, n_episodes=n_episodes_per_iteration
        )
        
        print(f"  Collected {len(states)} samples")
        print(f"  Avg reward: {np.mean(rewards):.3f}")
        
        # 2. Extract features and fit SR
        print("\n[2/4] Extracting features...")
        features, targets, feature_names = feedback_loop.collect_rl_data(
            states, actions, rewards, feature_type="docking"
        )
        
        print("\n[3/4] Fitting symbolic regression equation...")
        sr_model = feedback_loop.fit_sr_equation(features, targets, feature_names)
        
        # 3. Create new reward function
        print("\n[4/4] Updating reward function...")
        new_reward_fn = feedback_loop.create_sr_reward_function(sr_model)
        
        # Update environment with new reward (would need env support)
        # env.set_reward_function(new_reward_fn)
        
        feedback_loop.update_iteration(np.mean(rewards))
    
    summary = feedback_loop.get_summary()
    
    print("\n" + "="*60)
    print("Feedback Loop Complete!")
    print("="*60)
    print(f"Final R²: {summary['final_r2']:.4f}")
    print(f"Final equation: {summary['final_equation']}")
    
    return summary


def collect_rollouts(env, agent, n_episodes: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Helper to collect rollout data from agent."""
    states_list = []
    actions_list = []
    rewards_list = []
    
    for episode in range(n_episodes):
        state, _ = env.reset()
        done = False
        
        while not done:
            action, _ = agent.predict(state, deterministic=False)
            next_state, reward, terminated, truncated, _ = env.step(action)
            
            states_list.append(state)
            actions_list.append(action)
            rewards_list.append(reward)
            
            state = next_state
            done = terminated or truncated
    
    return (
        np.array(states_list),
        np.array(actions_list),
        np.array(rewards_list)
    )
