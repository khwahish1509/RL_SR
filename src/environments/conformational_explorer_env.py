"""Conformational exploration environment for IDP dynamics."""

import numpy as np
from typing import Dict, Any, Optional, List

from .environment_base import ProteinEnvBase


class ConformationalExplorerEnv(ProteinEnvBase):
    """
    Environment for exploring conformational space of intrinsically disordered proteins.
    
    State: Protein conformation (dihedral angles, RMSD, RMSF, secondary structure)
    Action: Bias forces on collective variables to guide MD trajectory
    Reward: Exploration bonus for rare conformations + stability bonuses
    
    Simulates enhanced sampling methods like MetaD or REMD using RL.
    """
    
    def __init__(
        self,
        state_dim: int = 50,
        action_dim: int = 10,
        max_steps: int = 500,
        exploration_bonus_coef: float = 0.1,
        stability_coef: float = 0.05,
        n_residues: int = 140,  # Alpha-synuclein length
    ):
        """
        Initialize conformational explorer.
        
        Args:
            state_dim: State dimension (conformational features)
            action_dim: Action dimension (bias forces)
            max_steps: Max trajectory steps
            exploration_bonus_coef: Weight for exploration reward
            stability_coef: Weight for stability reward
            n_residues: Number of residues in protein
        """
        super().__init__(state_dim, action_dim, max_steps)
        
        self.exploration_bonus_coef = exploration_bonus_coef
        self.stability_coef = stability_coef
        self.n_residues = n_residues
        
        # Track visited states for exploration bonus
        self.visited_states = []
        self.state_visit_counts = {}
        
        # Energy tracking
        self.min_energy = np.inf
        
    def _initialize_state(self, options: Optional[Dict] = None) -> np.ndarray:
        """
        Initialize protein conformation.
        
        In full implementation:
        - Load from PED00006 ensemble
        - Extract dihedral angles
        - Calculate initial structural features
        """
        state = np.zeros(self.state_dim, dtype=np.float32)
        
        # Simplified initialization: random dihedral angles
        # First 20 dims: selected dihedral angles (phi, psi for 10 residues)
        state[:20] = np.random.uniform(-np.pi, np.pi, 20)
        
        # Next 10 dims: RMSD-like features
        state[20:30] = np.random.randn(10) * 2.0
        
        # Next 10 dims: RMSF-like features
        state[30:40] = np.abs(np.random.randn(10)) * 3.0
        
        # Remaining: secondary structure fractions, Rg, etc.
        state[40:] = np.random.rand(self.state_dim - 40) * 0.5
        
        # Reset tracking
        self.visited_states = []
        self.state_visit_counts = {}
        self.min_energy = np.inf
        
        return state
    
    def _update_state(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """
        Update conformation based on bias forces.
        
        Simulates MD step with RL-guided biasing.
        """
        new_state = state.copy()
        
        # Action applies bias to subset of degrees of freedom
        # Simplified: add action to first action_dim features
        new_state[:self.action_dim] += action * 0.1
        
        # Normalize angles
        angle_dims = min(20, self.action_dim)
        new_state[:angle_dims] = np.arctan2(
            np.sin(new_state[:angle_dims]),
            np.cos(new_state[:angle_dims])
        )
        
        # Add stochastic dynamics (thermal fluctuations)
        noise = np.random.randn(self.state_dim) * 0.05
        new_state += noise
        
        # Update structural features (simplified autodependencies)
        # RMSD features depend on conformation changes
        if self.state_dim > 20:
            conformational_change = np.linalg.norm(new_state[:20] - state[:20])
            new_state[20:30] += conformational_change * 0.1
        
        return new_state.astype(np.float32)
    
    def _compute_reward(self, state: np.ndarray, action: np.ndarray) -> float:
        """
        Compute reward for conformational exploration.
        
        Components:
        1. Exploration bonus: Reward for visiting rare states
        2. Stability reward: Penalize high-energy conformations
        3. Diversity reward: Encourage sampling diverse structures
        """
        # 1. Exploration bonus using state discretization
        state_hash = self._hash_state(state)
        visit_count = self.state_visit_counts.get(state_hash, 0)
        self.state_visit_counts[state_hash] = visit_count + 1
        
        # Inverse count bonus (more reward for less-visited states)
        exploration_reward = self.exploration_bonus_coef / np.sqrt(visit_count + 1)
        
        # 2. Stability reward (based on simplified energy function)
        # Energy ~ sum of squared deviations from a preferred conformation
        energy = self._estimate_energy(state)
        
        if energy < self.min_energy:
            self.min_energy = energy
        
        # Penalize high energy, but not too harshly (we want exploration)
        stability_reward = -self.stability_coef * energy
        
        # 3. Diversity reward: distance from previously visited states
        diversity_reward = 0.0
        if len(self.visited_states) > 0:
            distances = [np.linalg.norm(state - s) for s in self.visited_states[-10:]]
            avg_distance = np.mean(distances)
            diversity_reward = 0.01 * avg_distance
        
        # Store state
        self.visited_states.append(state.copy())
        
        total_reward = exploration_reward + stability_reward + diversity_reward
        
        return float(total_reward)
    
    def _estimate_energy(self, state: np.ndarray) -> float:
        """
        Estimate conformational energy.
        
        Simplified model. Full implementation would use force field.
        """
        # Dihedral energy (prefer certain angles)
        dihedral_energy = np.sum(np.cos(state[:20]) - 1)  # Prefer 0, ±2π
        
        # Compactness energy (based on RMSD/Rg features)
        if self.state_dim > 20:
            compactness = np.mean(state[20:30])
            compactness_energy = 0.1 * compactness**2
        else:
            compactness_energy = 0.0
        
        total_energy = dihedral_energy + compactness_energy
        
        return float(total_energy)
    
    def _hash_state(self, state: np.ndarray, precision: int = 1) -> str:
        """Create hash for state discretization."""
        # Round state to precision decimal places
        rounded = np.round(state, decimals=precision)
        return str(rounded.tobytes())
    
    def _is_terminal(self) -> bool:
        """
        No natural termination - runs for max_steps.
        
        Could add termination for:
        - Aggregation detection
        - Specific conformational targets
        """
        return False
    
    def _get_info(self) -> Dict[str, Any]:
        """Return exploration statistics."""
        unique_states = len(self.state_visit_counts)
        
        # Estimate disorder from RMSF-like features
        disorder_score = float(np.mean(self.state[30:40])) if self.state_dim > 40 else 0.0
        
        return {
            "unique_states_visited": unique_states,
            "current_energy": self._estimate_energy(self.state),
            "min_energy": self.min_energy,
            "disorder_score": disorder_score,
            "episode_reward": self.episode_reward,
            "step": self.current_step,
        }
