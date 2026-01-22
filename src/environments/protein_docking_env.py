"""Protein-ligand docking environment for the Docking Optimizer Agent."""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Any, Tuple, Optional, List

from .environment_base import ProteinEnvBase


class ProteinDockingEnv(ProteinEnvBase):
    """
    Environment for protein-ligand docking optimization using RL.
    
    State: Ligand pose (position, orientation) + protein conformation features
    Action: Δpose adjustments (translation + rotation)
    Reward: Negative binding affinity (lower is better, targeting -58 kcal/mol)
    
    This is a simplified version that uses a scoring function approximation.
    Full implementation would integrate AutoDock Vina or similar tools.
    """
    
    def __init__(
        self,
        state_dim: int = 10,
        action_dim: int = 6,  # 3D translation + 3D rotation
        max_steps: int = 100,
        target_affinity: float = -58.0,
        affinity_threshold: float = -45.0,
        protein_ensemble: Optional[List] = None,
    ):
        """
        Initialize docking environment.
        
        Args:
            state_dim: Dimension of state (pose + features)
            action_dim: Action dimension (6 for rigid body)
            max_steps: Maximum optimization steps
            target_affinity: Target binding affinity (kcal/mol)
            affinity_threshold: Threshold for successful docking
            protein_ensemble: List of protein conformations (future use)
        """
        super().__init__(state_dim, action_dim, max_steps)
        
        self.target_affinity = target_affinity
        self.affinity_threshold = affinity_threshold
        self.protein_ensemble = protein_ensemble or []
        
        # Ligand pose: [x, y, z, roll, pitch, yaw]
        self.pose_dim = 6
        
        # Action space: small adjustments to pose
        self.action_space = spaces.Box(
            low=-0.5,  # Max translation: 0.5 Å, rotation: 0.5 rad per step
            high=0.5,
            shape=(action_dim,),
            dtype=np.float32
        )
        
        # Current best affinity found
        self.best_affinity = -np.inf
        
    def _initialize_state(self, options: Optional[Dict] = None) -> np.ndarray:
        """
        Initialize ligand pose randomly in binding site vicinity.
        
        In full implementation, this would:
        - Select protein conformation from ensemble
        - Initialize ligand near binding site centroid
        - Extract protein features (electrostatics, hydrophobicity, etc.)
        """
        state = np.zeros(self.state_dim, dtype=np.float32)
        
        # Random initial pose near origin (binding site)
        state[:3] = np.random.randn(3) * 5.0  # Position (Angstroms)
        state[3:6] = np.random.rand(3) * 2 * np.pi  # Orientation (radians)
        
        # Protein features (simplified - would be computed from structure)
        if self.state_dim > 6:
            state[6:] = np.random.randn(self.state_dim - 6) * 0.5
        
        self.best_affinity = -np.inf
        
        return state
    
    def _update_state(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """Update ligand pose based on action."""
        new_state = state.copy()
        
        # Apply action to pose
        new_state[:self.action_dim] += action
        
        # Normalize angles to [-π, π]
        if self.action_dim >= 6:
            angles = new_state[3:6]
            new_state[3:6] = np.arctan2(np.sin(angles), np.cos(angles))
        
        return new_state
    
    def _compute_reward(self, state: np.ndarray, action: np.ndarray) -> float:
        """
        Compute reward based on binding affinity estimate.
        
        In full implementation, this would call:
        - AutoDock Vina scoring function
        - MM-PBSA energy calculation
        - Learned scoring function
        
        For now, uses simplified function based on distance from origin
        and feature overlap.
        """
        # Extract pose
        position = state[:3]
        orientation = state[3:6] if self.state_dim >= 6 else np.zeros(3)
        
        # Simplified affinity model: prefer positions near origin
        # with specific orientation
        distance_penalty = np.linalg.norm(position)
        
        # Orientation preference (simplified)
        orientation_score = -np.sum(np.abs(orientation - np.pi/4))
        
        # Feature interaction score (if features present)
        feature_score = 0.0
        if self.state_dim > 6:
            features = state[6:]
            # Simplified: prefer features close to target values
            target_features = np.ones_like(features) * 0.5
            feature_score = -np.linalg.norm(features - target_features)
        
        # Combine into affinity estimate (kcal/mol)
        # Scale to realistic range (-80 to 0)
        raw_score = -distance_penalty + orientation_score * 0.5 + feature_score
        affinity = raw_score * 10.0  # Scale
        
        # Clip to realistic range
        affinity = np.clip(affinity, -80.0, 0.0)
        
        # Track best affinity
        if affinity > self.best_affinity:
            self.best_affinity = affinity
        
        # Reward is the affinity (negative energy)
        # Additional bonus for reaching threshold
        reward = affinity
        if affinity < self.affinity_threshold:  # Remember: more negative is better
            reward += 10.0
        
        return float(reward)
    
    def _is_terminal(self) -> bool:
        """Terminate if excellent affinity achieved."""
        current_affinity = self._estimate_current_affinity()
        return current_affinity < self.affinity_threshold
    
    def _estimate_current_affinity(self) -> float:
        """Estimate affinity for current state."""
        # Recompute using same logic as reward
        position = self.state[:3]
        distance_penalty = np.linalg.norm(position)
        orientation = self.state[3:6] if self.state_dim >= 6 else np.zeros(3)
        orientation_score = -np.sum(np.abs(orientation - np.pi/4))
        
        feature_score = 0.0
        if self.state_dim > 6:
            features = self.state[6:]
            target_features = np.ones_like(features) * 0.5
            feature_score = -np.linalg.norm(features - target_features)
        
        raw_score = -distance_penalty + orientation_score * 0.5 + feature_score
        affinity = raw_score * 10.0
        return float(np.clip(affinity, -80.0, 0.0))
    
    def _get_info(self) -> Dict[str, Any]:
        """Return docking-specific info."""
        current_affinity = self._estimate_current_affinity()
        
        return {
            "current_affinity": current_affinity,
            "best_affinity": self.best_affinity,
            "position": self.state[:3].tolist(),
            "rmsd": float(np.linalg.norm(self.state[:3])),  # Simplified RMSD
            "episode_reward": self.episode_reward,
            "step": self.current_step,
        }


class ToyDockingEnv(gym.Env):
    """
    Ultra-simplified 2D docking environment for rapid testing.
    
    Ligand is a point in 2D space, binding site is at origin.
    Goal: Move ligand to origin.
    """
    
    def __init__(self, max_steps: int = 50):
        super().__init__()
        
        self.max_steps = max_steps
        self.current_step = 0
        
        # State: [x, y] position
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(2,), dtype=np.float32
        )
        
        # Action: [dx, dy] movement
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )
        
        self.state = None
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Random initial position
        self.state = np.random.uniform(-8.0, 8.0, size=2).astype(np.float32)
        self.current_step = 0
        
        return self.state.copy(), {}
    
    def step(self, action):
        # Update position
        self.state += action * 0.5
        self.state = np.clip(self.state, -10.0, 10.0)
        
        # Reward: negative distance to origin
        distance = np.linalg.norm(self.state)
        reward = -distance
        
        # Bonus for getting very close
        if distance < 0.5:
            reward += 10.0
        
        self.current_step += 1
        terminated = distance < 0.5
        truncated = self.current_step >= self.max_steps
        
        info = {"distance": float(distance)}
        
        return self.state.copy(), reward, terminated, truncated, info
