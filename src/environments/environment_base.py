"""Base Gymnasium environment for protein modeling tasks."""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Any, Tuple, Optional
from abc import ABC, abstractmethod


class ProteinEnvBase(gym.Env, ABC):
    """
    Abstract base class for protein modeling environments.
    
    Provides common interface and utilities for RL environments in the framework.
    """
    
    metadata = {"render_modes": ["human", "rgb_array"]}
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_steps: int = 100,
        render_mode: Optional[str] = None,
    ):
        """
        Initialize base environment.
        
        Args:
            state_dim: Dimension of observation space
            action_dim: Dimension of action space
            max_steps: Maximum steps per episode
            render_mode: Rendering mode
        """
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_steps = max_steps
        self.render_mode = render_mode
        
        # Define spaces (continuous by default)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(state_dim,),
            dtype=np.float32
        )
        
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(action_dim,),
            dtype=np.float32
        )
        
        # Episode tracking
        self.current_step = 0
        self.state = None
        self.episode_reward = 0.0
        
    @abstractmethod
    def _compute_reward(self, state: np.ndarray, action: np.ndarray) -> float:
        """Compute reward for current state-action pair."""
        pass
    
    @abstractmethod
    def _is_terminal(self) -> bool:
        """Check if episode should terminate."""
        pass
    
    @abstractmethod
    def _get_info(self) -> Dict[str, Any]:
        """Get additional info dictionary."""
        pass
    
    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        """
        Reset environment to initial state.
        
        Args:
            seed: Random seed
            options: Additional options
            
        Returns:
            Initial observation and info dict
        """
        super().reset(seed=seed)
        
        if seed is not None:
            np.random.seed(seed)
        
        self.current_step = 0
        self.episode_reward = 0.0
        
        # Initialize state (subclass specific)
        self.state = self._initialize_state(options)
        
        info = self._get_info()
        
        return self.state.copy(), info
    
    @abstractmethod
    def _initialize_state(self, options: Optional[Dict] = None) -> np.ndarray:
        """Initialize state vector (implemented by subclasses)."""
        pass
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one timestep.
        
        Args:
            action: Action to take
            
        Returns:
            observation, reward, terminated, truncated, info
        """
        if self.state is None:
            raise RuntimeError("Environment not reset. Call reset() first.")
        
        # Clip action to valid range
        action = np.clip(action, self.action_space.low, self.action_space.high)
        
        # Update state (subclass specific)
        self.state = self._update_state(self.state, action)
        
        # Compute reward
        reward = self._compute_reward(self.state, action)
        self.episode_reward += reward
        
        # Check termination
        self.current_step += 1
        terminated = self._is_terminal()
        truncated = self.current_step >= self.max_steps
        
        info = self._get_info()
        
        return self.state.copy(), reward, terminated, truncated, info
    
    @abstractmethod
    def _update_state(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """Update state based on action (implemented by subclasses)."""
        pass
    
    def render(self):
        """Render environment (optional, can be overridden)."""
        if self.render_mode == "human":
            print(f"Step: {self.current_step}, State: {self.state[:3]}...")
    
    def close(self):
        """Clean up resources."""
        pass


class SimplifiedProteinEnv(ProteinEnvBase):
    """
    Simplified protein environment for testing and prototyping.
    
    Implements a toy problem where the goal is to minimize state magnitude,
    simulating optimization toward a stable configuration.
    """
    
    def __init__(
        self,
        state_dim: int = 10,
        action_dim: int = 3,
        max_steps: int = 100,
        target_threshold: float = 0.5,
    ):
        """
        Initialize simplified environment.
        
        Args:
            state_dim: State dimension
            action_dim: Action dimension
            max_steps: Max steps per episode
            target_threshold: Threshold for successful termination
        """
        super().__init__(state_dim, action_dim, max_steps)
        self.target_threshold = target_threshold
        self.target_state = np.zeros(state_dim)
    
    def _initialize_state(self, options: Optional[Dict] = None) -> np.ndarray:
        """Initialize with random state."""
        return np.random.randn(self.state_dim).astype(np.float32)
    
    def _update_state(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """Simple state update: move in action direction."""
        # Action influences a subset of state dimensions
        new_state = state.copy()
        new_state[:self.action_dim] += action * 0.1
        
        # Add small noise
        new_state += np.random.randn(self.state_dim) * 0.01
        
        return new_state.astype(np.float32)
    
    def _compute_reward(self, state: np.ndarray, action: np.ndarray) -> float:
        """Reward = negative distance to target state."""
        distance = np.linalg.norm(state - self.target_state)
        reward = -distance
        
        # Bonus for reaching target
        if distance < self.target_threshold:
            reward += 10.0
        
        return float(reward)
    
    def _is_terminal(self) -> bool:
        """Terminate if close enough to target."""
        distance = np.linalg.norm(self.state - self.target_state)
        return distance < self.target_threshold
    
    def _get_info(self) -> Dict[str, Any]:
        """Return distance to target."""
        distance = np.linalg.norm(self.state - self.target_state)
        return {
            "distance_to_target": float(distance),
            "episode_reward": self.episode_reward,
            "step": self.current_step,
        }
