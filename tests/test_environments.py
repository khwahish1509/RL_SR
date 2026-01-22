"""Unit tests for Gymnasium environments."""

import pytest
import numpy as np
from gymnasium import spaces

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from environments import (
    SimplifiedProteinEnv,
    ToyDockingEnv,
    ProteinDockingEnv,
    ConformationalExplorerEnv,
    DrugDiscoveryEnv,
)


class TestSimplifiedProteinEnv:
    """Tests for SimplifiedProteinEnv."""
    
    def test_initialization(self):
        env = SimplifiedProteinEnv(state_dim=10, action_dim=3)
        assert env.state_dim == 10
        assert env.action_dim == 3
        assert isinstance(env.observation_space, spaces.Box)
        assert isinstance(env.action_space, spaces.Box)
    
    def test_reset(self):
        env = SimplifiedProteinEnv()
        state, info = env.reset(seed=42)
        assert state.shape == (10,)
        assert isinstance(info, dict)
    
    def test_step(self):
        env = SimplifiedProteinEnv()
        state, _ = env.reset(seed=42)
        
        action = env.action_space.sample()
        next_state, reward, terminated, truncated, info = env.step(action)
        
        assert next_state.shape == state.shape
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)
    
    def test_episode_completion(self):
        env = SimplifiedProteinEnv(max_steps=10)
        state, _ = env.reset(seed=42)
        
        steps = 0
        done = False
        while not done:
            action = env.action_space.sample()
            _, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            steps += 1
        
        assert steps <= 10  # Should terminate by max_steps


class TestToyDockingEnv:
    """Tests for ToyDockingEnv."""
    
    def test_initialization(self):
        env = ToyDockingEnv(max_steps=50)
        assert env.max_steps == 50
        assert env.observation_space.shape == (2,)
        assert env.action_space.shape == (2,)
    
    def test_reset(self):
        env = ToyDockingEnv()
        state, info = env.reset(seed=42)
        assert state.shape == (2,)
        assert -10 <= state[0] <= 10
        assert -10 <= state[1] <= 10
    
    def test_reward_closer_to_origin(self):
        env = ToyDockingEnv()
        
        # State far from origin
        env.state = np.array([5.0, 5.0], dtype=np.float32)
        env.current_step = 0
        action = np.array([-1.0, -1.0])  # Move toward origin
        _, reward1, _, _, _ = env.step(action)
        
        # State close to origin
        env.state = np.array([0.3, 0.3], dtype=np.float32)
        env.current_step = 0
        action = np.array([-0.5, -0.5])
        _, reward2, _, _, _ = env.step(action)
        
        # Closer to origin should give better reward
        assert reward2 > reward1


class TestProteinDockingEnv:
    """Tests for ProteinDockingEnv."""
    
    def test_initialization(self):
        env = ProteinDockingEnv(state_dim=10, action_dim=6)
        assert env.state_dim == 10
        assert env.action_dim == 6
    
    def test_pose_update(self):
        env = ProteinDockingEnv()
        state, _ = env.reset(seed=42)
        initial_pose = state[:6].copy()
        
        action = np.ones(6) * 0.1
        next_state, _, _, _, _ = env.step(action)
        final_pose = next_state[:6]
        
        # Pose should have changed
        assert not np.allclose(initial_pose, final_pose)
    
    def test_info_contains_affinity(self):
        env = ProteinDockingEnv()
        env.reset(seed=42)
        
        action = env.action_space.sample()
        _, _, _, _, info = env.step(action)
        
        assert 'current_affinity' in info
        assert 'best_affinity' in info
        assert 'rmsd' in info


class TestConformationalExplorerEnv:
    """Tests for ConformationalExplorerEnv."""
    
    def test_initialization(self):
        env = ConformationalExplorerEnv(state_dim=50, action_dim=10)
        assert env.state_dim == 50
        assert env.action_dim == 10
    
    def test_exploration_tracking(self):
        env = ConformationalExplorerEnv()
        env.reset(seed=42)
        
        # Take several steps
        for _ in range(10):
            action = env.action_space.sample()
            _, _, _, _, info = env.step(action)
        
        # Should have visited some states
        assert info['unique_states_visited'] > 0


class TestDrugDiscoveryEnv:
    """Tests for DrugDiscoveryEnv."""
    
    def test_initialization(self):
        env = DrugDiscoveryEnv(max_steps=20)
        assert env.max_steps == 20
        assert env.observation_space.shape == (10,)
    
    def test_druglikeness_scoring(self):
        env = DrugDiscoveryEnv()
        state, _ = env.reset(seed=42)
        
        # Modify to violate Lipinski rules
        env.state = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 5.0, 0.0, 1.0, 5.0])
        druglikeness = env._compute_druglikeness(env.state)
        
        # Should have low druglikeness
        assert 0.0 <= druglikeness <= 1.0
    
    def test_info_contains_descriptors(self):
        env = DrugDiscoveryEnv()
        env.reset(seed=42)
        
        action = env.action_space.sample()
        _, _, _, _, info = env.step(action)
        
        assert 'predicted_affinity' in info
        assert 'druglikeness_score' in info
        assert 'molecular_weight' in info


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
